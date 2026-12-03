"""Stale trial reaper: detect RUNNING Optuna trials whose orchestrator died, kill any leaked process group (PID-reuse-safe via starttime check), and mark the trial FAIL. Fail-closed throughout — never silently advance the study while a leaked process may be live."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Container, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import NoReturn

import optuna
import pytest

import phasesweep.engine.ledger as engine_ledger
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.attempts import (
    _AttemptRecord,
    _preflight_active_attempts,
    _PreflightCleanupReport,
    _record_stale_trial_outcome,
    _register_active_attempt,
)
from phasesweep.engine.cleanup import _recover_study_trials
from phasesweep.engine.errors import (
    ActiveAttemptPersistenceError,
    ArtifactRootConflictError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.fingerprints import _stamp_identity
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.guards import _preflight_existing_studies
from phasesweep.engine.paths import _attempts_dir, _experiment_dir
from phasesweep.engine.phase import _run_phase
from phasesweep.engine.run import run_experiment
from phasesweep.engine.selection import PhaseAbortRefusedError
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CLEANUP_CONFIRMED_ATTR,
    CLEANUP_RECOVERED_TRIALS_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    STUDY_SCHEMA_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
)
from phasesweep.engine.trial import _environment_identity
from phasesweep.errors import OperatorAction, PhaseSweepError, ProcessCleanupUncertainError
from phasesweep.formats import PROCESS_IDENTITY_SCHEMA_VERSION, STUDY_SCHEMA_VERSION
from phasesweep.mcp.recovery import RunRecoveryError, recover_run
from phasesweep.mcp.runs import RunStore
from phasesweep.runtime.json import JsonObject, RecordFormatError
from phasesweep.runtime.process import write_attempt_lifecycle
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    StaleProcessIdentity,
    cleanup_stale_trial_process,
    is_same_live_process,
    kill_stale_group,
    process_info,
    read_proc_starttime,
    read_stale_process_identity,
    stale_trial_process_decision,
)
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from tests.conftest import (
    addressed_phase_study,
    cli_refusal_text,
    fresh_identity,
    make_experiment,
    mark_current_format,
    new_phase_study,
    patch_rejected_trial_user_attr,
    reaped_pid,
    study_name,
    write_constant_trainer,
    write_trainer,
)
from tests.ledger_fixtures import append_journal_tail, write_fixture_config
from tests.mcp_helpers import stage_dead_run
from tests.recovery_helpers import (
    fabricate_registered_attempt,
    fabricate_stale_trial,
    make_stale_trial_dirs,
    stamp_artifact_root,
    write_trial_identity,
)

#: A PID namespace recorded with a fabricated identity whose cleanup is stubbed or settled by boot.
_RECORDED_NAMESPACE = "pid:[4026539001]@100"


def test_read_proc_starttime_self():
    """A process can read its own start time."""
    st = read_proc_starttime(os.getpid())
    assert st is not None and st > 0


@pytest.mark.skipif(sys.platform != "linux", reason="renames a process through Linux prctl")
def test_process_info_tolerates_non_utf8_comm() -> None:
    """A process whose command name is not UTF-8, with spaces and ``)``, still reads."""
    script = (
        "import ctypes, sys, time\n"
        "ctypes.CDLL(None).prctl(15, b'tr) \\xff (w', 0, 0, 0)\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE)
    try:
        assert proc.stdout is not None and proc.stdout.readline() == b"ready\n"
        assert Path(f"/proc/{proc.pid}/comm").read_bytes() == b"tr) \xff (w\n"

        info = process_info(proc.pid)

        assert info is not None
        assert info.state in {"S", "R"}
        assert info.pgrp == os.getpgrp()
        assert info.starttime == read_proc_starttime(proc.pid) > 0
    finally:
        proc.kill()
        proc.wait(timeout=5)


@pytest.mark.skipif(sys.platform != "linux", reason="denies reads from the real Linux procfs")
def test_is_same_live_process_fails_closed_when_proc_entry_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable ``/proc/<pid>/stat`` must never confirm process identity.

    The PID is alive and the saved starttime is genuinely ours, so the only
    thing that changes is that the ``/proc`` read is denied. Identity is then
    unverifiable, and callers (stale-trial cleanup, MCP run supervision) must
    see ``False`` - never a permissive ``True`` and never a raised
    ``PermissionError`` from a liveness probe.
    """
    pid = os.getpid()
    saved_starttime = read_proc_starttime(pid)
    if saved_starttime is None:
        pytest.skip("/proc process identity is unavailable on this platform")
    assert is_same_live_process(pid, saved_starttime) is True  # control: readable /proc matches

    def deny_proc_reads(path: str, *_args: object) -> NoReturn:
        raise PermissionError(f"{path} is unreadable")

    monkeypatch.setattr("phasesweep.runtime.supervisor.open", deny_proc_reads, raising=False)

    assert is_same_live_process(pid, saved_starttime) is False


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
        binding_state="bound",
        format_scan_failure=None,
        studies=MappingProxyType({name: (study,) for name, study in studies.items()}),
        memory_storage=None,
    )


def test_reap_runs_before_fingerprint_check(tmp_path, monkeypatch):
    """If config changed AND a stale RUNNING trial exists, reap must happen first.

    If _verify_fingerprint raised before _recover_study_trials could run, the
    prior orchestrator's training process would keep holding the GPU.
    """
    storage = f"journal:///{tmp_path / 'p.journal'}"

    exp = make_experiment(
        storage=storage,
        workdir=tmp_path / "runs",
        trainer=write_constant_trainer(tmp_path),
        name="a",
        n_trials=1,
    )

    # Manually create a study and inject a RUNNING trial + fingerprint.
    study = optuna.create_study(
        study_name=study_name(exp, "a"),
        storage=engine_ledger._resolve_storage(storage),
        direction="minimize",
    )
    study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    t = study.ask({"x": optuna.distributions.FloatDistribution(0, 1)})
    # Don't call study.tell — leave it RUNNING.

    trial_dir = tmp_path / "runs" / "a" / f"trial_{t.number:05d}"
    trial_dir.mkdir(parents=True)

    reap_called = {"flag": False}
    fingerprint_called = {"flag": False}

    import phasesweep.engine.phase as orch

    real_verify = orch._verify_fingerprint

    def spy_reap(*args, **kwargs):
        reap_called["flag"] = True
        # Don't actually call the real reaper; just mark FAIL.
        for t_ in args[0].get_trials(deepcopy=False):
            if t_.state == optuna.trial.TrialState.RUNNING:
                _record_stale_trial_outcome(args[0], t_)
                args[0].tell(t_.number, state=optuna.trial.TrialState.FAIL)
        return 0, 1

    def spy_verify(*args, **kwargs):
        fingerprint_called["flag"] = True
        # Reap must have happened first.
        assert reap_called["flag"], (
            "_verify_fingerprint was called before _recover_study_trials — "
            "config-mismatch errors will leave stale processes alive on the GPU."
        )
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(orch, "_recover_study_trials", spy_reap)
    monkeypatch.setattr(orch, "_verify_fingerprint", spy_verify)

    stamp_artifact_root(study, exp)
    _stamp_identity(
        study, {**fresh_identity(exp, exp.phases[0], {}), "fingerprint": "OLD-FINGERPRINT"}
    )
    identity = _environment_identity(exp, "a")
    t.set_user_attr(TRAINER_ENV_DIGEST_ATTR, identity.digest)
    t.set_user_attr(TRAINER_ENV_ATTR, dict(identity.tracked))
    claimed = engine_ledger.claim_ledger(engine_ledger.validate_ledger(exp))

    # Will raise on fingerprint mismatch, but reap must have run first.
    with pytest.raises(RuntimeError, match="different config"):
        _run_phase(
            exp,
            exp.phases[0],
            inherited_winners={},
            generation=InvocationGeneration(
                exp,
                requested_id="generation-test",
                from_phase=None,
                config_file=None,
            ),
            ledger=claimed,
        )
    assert reap_called["flag"]
    assert fingerprint_called["flag"]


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


def test_current_schema_rejects_terminal_trial_without_policy_outcome(
    tmp_path: Path,
) -> None:
    """Current-schema terminal rows must carry reconstructable policy state."""
    storage = f"journal:///{tmp_path / 'studies.journal'}"
    experiment = make_experiment(
        experiment="missing_outcome",
        storage=storage,
        workdir=tmp_path / "runs",
        n_trials=1,
    )
    study = optuna.create_study(
        study_name=study_name(experiment),
        storage=engine_ledger._resolve_storage(storage),
        direction="minimize",
    )
    study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    study.set_user_attr(TRIAL_TARGET_ATTR, experiment.phases[0].n_trials)
    stamp_artifact_root(study, experiment)
    study.add_trial(optuna.trial.create_trial(value=0.25, state=optuna.trial.TrialState.COMPLETE))

    with pytest.raises(
        RuntimeError,
        match=rf"malformed '{TRIAL_OUTCOME_ATTR}' record: terminal trial 0 holds None",
    ):
        run_experiment(experiment)


@pytest.mark.parametrize("stage", ["load", "get_trials", "stale_reaper", "schema_validation"])
def test_recovery_preflight_preserves_shutdown_control_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    experiment = make_experiment(workdir=tmp_path / "runs")
    shutdown = PhaseSweepShutdown(
        signal.SIGINT,
        ShutdownCleanupReport(
            signum=signal.SIGINT,
            cleanup_confirmed=True,
            child_pgids=(),
        ),
    )

    if stage == "load":

        def claim(*_args: object, **_kwargs: object) -> engine_ledger.ClaimedLedger:
            raise shutdown

        monkeypatch.setattr("phasesweep.engine.guards.claim_ledger", claim)
    elif stage == "get_trials":
        study = SimpleNamespace(
            study_name="shutdown::p",
            user_attrs={},
            get_trials=lambda **_kwargs: (_ for _ in ()).throw(shutdown),
        )

        def claim(*_args: object, **_kwargs: object) -> engine_ledger.ClaimedLedger:
            return _claimed_over(experiment, {"p": study})

        monkeypatch.setattr("phasesweep.engine.guards.claim_ledger", claim)
    else:
        study = optuna.create_study(direction="minimize")

        def claim(*_args: object, **_kwargs: object) -> engine_ledger.ClaimedLedger:
            return _claimed_over(experiment, {"p": study})

        monkeypatch.setattr("phasesweep.engine.guards.claim_ledger", claim)
        if stage == "stale_reaper":
            monkeypatch.setattr(
                "phasesweep.engine.guards._recover_study_trials",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(shutdown),
            )
        else:
            monkeypatch.setattr(
                "phasesweep.engine.guards._recover_study_trials",
                lambda *_args, **_kwargs: (0, 0),
            )
            monkeypatch.setattr(
                "phasesweep.engine.guards._validate_study_schema",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(shutdown),
            )

    cleanup = _PreflightCleanupReport()
    with pytest.raises(PhaseSweepShutdown) as exc_info:
        _preflight_existing_studies(
            _claimed_over(experiment, {}), cleanup_report=cleanup, after_run=True
        )

    assert exc_info.value is shutdown
    assert cleanup.cleanup_confirmed is True
    assert cleanup.error is None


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

    monkeypatch.setattr("phasesweep.engine.guards._recover_study_trials", reap)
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

    monkeypatch.setattr("phasesweep.engine.guards._recover_study_trials", reap_one_then_refuse)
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
        "phasesweep.engine.guards._preflight_active_attempts",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
    )
    report = _PreflightCleanupReport()

    with pytest.raises(StudyStorageUnavailableError, match="registry storage unavailable"):
        _preflight_existing_studies(_claimed_over(experiment, {}), cleanup_report=report)

    assert report.cleanup_confirmed is False
    assert report.error is failure


@pytest.mark.parametrize(
    ("secondary_error", "expected_type", "operational"),
    [
        pytest.param(
            StudyStorageUnavailableError("storage unavailable"),
            PhaseSweepError,
            True,
            id="all-operational",
        ),
        pytest.param(
            RuntimeError("injected implementation bug"),
            RuntimeError,
            False,
            id="contains-internal-error",
        ),
    ],
)
def test_mixed_preflight_error_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    secondary_error: Exception,
    expected_type: type[Exception],
    operational: bool,
) -> None:
    """A mixed aggregate is operational only when every cause is expected."""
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

    def reject_differently(study: optuna.Study) -> None:
        if study.study_name == "a":
            raise StudySchemaMismatchError("schema mismatch")
        raise secondary_error

    monkeypatch.setattr("phasesweep.engine.guards._validate_study_schema", reject_differently)
    with pytest.raises(expected_type, match="multiple unsafe studies") as exc_info:
        _preflight_existing_studies(_claimed_over(experiment, studies))
    assert isinstance(exc_info.value, PhaseSweepError) is operational
    if operational:
        assert type(exc_info.value) is PhaseSweepError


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


@pytest.mark.integration
def test_kill_stale_group_uses_pgid_when_root_pid_gone() -> None:
    """If the root PID has exited but pgid is known, reaper still kills the group.

    Simulates the shell=True case where the shell exits but a long-lived
    descendant remains in the same process group.
    """
    # Spawn a process group, then kill only the root, leaving the descendant alive.
    parent = subprocess.Popen(
        [
            "python3",
            "-c",
            (
                "import os, subprocess, time, sys;"
                "child = subprocess.Popen(['sleep', '60']);"
                # parent prints child's PID then exits, leaving child in our PGID.
                "sys.stdout.write(str(child.pid) + '\\n'); sys.stdout.flush();"
                "time.sleep(0.3); sys.exit(0)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pgid = os.getpgid(parent.pid)
    starttime = read_proc_starttime(parent.pid)
    assert starttime is not None
    child_pid = int(parent.stdout.readline().strip())
    parent.wait(timeout=5)  # parent is dead now
    assert parent.poll() is not None

    # Child should be alive in the same group.
    try:
        os.kill(child_pid, 0)
    except ProcessLookupError:
        pytest.fail("Test setup error: child died too early")

    # PID-based recovery would fail (parent's PID is dead), but pgid fallback works.
    sent = kill_stale_group(parent.pid, starttime, pgid=pgid, grace_seconds=1.0)
    assert sent is True

    # Confirm child is actually dead.
    deadline = time.time() + 3.0
    while time.time() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"Descendant child {child_pid} survived pgid-based kill")


@pytest.mark.parametrize(
    "content",
    [
        None,
        "{",
        '{"schema_version": 1, "attempt_id": "attempt"}',
        (
            '{"schema_version": 1, "attempt_id": "attempt", "pid": 12345, '
            '"pid": 54321, "pgid": 12345, "proc_starttime": 111, '
            '"boot_id": "boot"}'
        ),
    ],
)
def test_read_stale_process_identity_rejects_malformed_or_partial_records(
    tmp_path: Path,
    content: str | None,
) -> None:
    if content is not None:
        (tmp_path / PROCESS_IDENTITY_FILE).write_text(content)

    with pytest.raises((OSError, ValueError)):
        read_stale_process_identity(tmp_path, expected_attempt_id="attempt")


def test_read_stale_process_identity_calls_a_missing_version_damage(tmp_path: Path) -> None:
    """An identity with no schema_version is malformed, not written by another PhaseSweep."""
    write_trial_identity(tmp_path, attempt_id="attempt", pid=12345, pgid=12345, starttime=111)
    path = tmp_path / PROCESS_IDENTITY_FILE
    payload = json.loads(path.read_text())
    del payload["schema_version"]
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="is malformed: it has no schema_version") as caught:
        read_stale_process_identity(tmp_path, expected_attempt_id="attempt")
    assert not isinstance(caught.value.__cause__, RecordFormatError)


def test_read_stale_process_identity_rejects_wrong_attempt(tmp_path: Path) -> None:
    write_trial_identity(
        tmp_path,
        attempt_id="first-attempt",
        pid=12345,
        pgid=12345,
        starttime=111,
    )

    with pytest.raises(ValueError, match="another attempt"):
        read_stale_process_identity(tmp_path, expected_attempt_id="second-attempt")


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


@dataclass(frozen=True)
class _KillStaleGroupCase:
    pid: int | None
    saved_starttime: int | None
    pgid: int | None
    pid_alive: bool | object = _MISSING
    proc_starttime: int | None | object = _MISSING
    proc_stat: object = _MISSING
    group_alive: bool | object = _MISSING
    derived_pgid: int | object = _MISSING
    expected: bool = False
    expected_calls: tuple[int, ...] = ()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _KillStaleGroupCase(
                pid=12345,
                saved_starttime=111,
                pgid=None,
                pid_alive=True,
                proc_starttime=999,
            ),
            id="refuse-pid-reuse-without-pgid",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=12345,
                saved_starttime=111,
                pgid=12345,
                pid_alive=True,
                proc_starttime=None,
                derived_pgid=7777,
            ),
            id="refuse-unreadable-live-pid-identity",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=None,
                saved_starttime=111,
                pgid=12345,
                pid_alive=True,
                proc_stat=None,
                group_alive=True,
            ),
            id="refuse-unreadable-live-pgid-leader",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=12345,
                saved_starttime=111,
                pgid=12345,
                pid_alive=False,
                group_alive=True,
                proc_stat=SimpleNamespace(state="S", pgrp=12345, starttime=999),
            ),
            id="refuse-reused-pgid-leader",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=12345,
                saved_starttime=111,
                pgid=12345,
                pid_alive=True,
                proc_starttime=999,
                group_alive=False,
                expected=True,
            ),
            id="accept-reused-pgid-when-group-gone",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=None,
                saved_starttime=111,
                pgid=12345,
                group_alive=False,
                proc_stat=SimpleNamespace(state="S", pgrp=7777, starttime=999),
                expected=True,
            ),
            id="accept-stored-pgid-when-group-gone",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=12345,
                saved_starttime=111,
                pgid=12345,
                pid_alive=True,
                proc_stat=SimpleNamespace(state="S", pgrp=7777, starttime=999),
                group_alive=True,
                expected=True,
                expected_calls=(12345,),
            ),
            id="use-pgid-when-reused-pid-is-outside-group",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=99999,
                saved_starttime=111,
                pgid=42,
                pid_alive=False,
                proc_stat=None,
                group_alive=True,
                expected=True,
                expected_calls=(42,),
            ),
            id="use-stored-pgid-when-pid-dead",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=12345,
                saved_starttime=111,
                pgid=12345,
                pid_alive=True,
                proc_starttime=111,
                group_alive=True,
                derived_pgid=7777,
                expected=True,
                expected_calls=(7777,),
            ),
            id="use-live-pid-when-starttime-matches",
        ),
        pytest.param(
            _KillStaleGroupCase(
                pid=12345,
                saved_starttime=None,
                pgid=12345,
                pid_alive=True,
                group_alive=True,
            ),
            id="refuse-live-pid-without-starttime",
        ),
        # No PID, no PGID: nothing alive to clean up. Safe to mark FAIL.
        pytest.param(
            _KillStaleGroupCase(pid=None, saved_starttime=None, pgid=None, expected=True),
            id="accept-no-identity",
        ),
    ],
)
def test_kill_stale_group_pid_pgid_decision_matrix(
    monkeypatch: pytest.MonkeyPatch,
    case: _KillStaleGroupCase,
) -> None:
    """Exercise every PID/PGID identity branch and its signal decision."""
    monkeypatch.setattr("phasesweep.runtime.reaper.sys", SimpleNamespace(platform="linux"))
    calls: list[int] = []
    if case.pid_alive is not _MISSING:
        monkeypatch.setattr(
            "phasesweep.runtime.reaper.is_pid_alive",
            lambda _pid, value=case.pid_alive: value,
        )
    if case.proc_starttime is not _MISSING:
        monkeypatch.setattr(
            "phasesweep.runtime.reaper.read_proc_starttime",
            lambda _pid, value=case.proc_starttime: value,
        )
    if case.proc_stat is not _MISSING:
        monkeypatch.setattr(
            "phasesweep.runtime.reaper.process_info",
            lambda _pid, value=case.proc_stat: value,
        )
    if case.group_alive is not _MISSING:
        monkeypatch.setattr(
            "phasesweep.runtime.supervisor.group_alive",
            lambda _pgid, value=case.group_alive: value,
        )
    if case.derived_pgid is not _MISSING:
        monkeypatch.setattr("os.getpgid", lambda _pid, value=case.derived_pgid: value)
    monkeypatch.setattr(
        "phasesweep.runtime.reaper._terminate_process_groups",
        lambda pgids, *, grace_seconds: {pgid: calls.append(pgid) or True for pgid in pgids},
    )

    confirmed = kill_stale_group(
        pid=case.pid,
        saved_starttime=case.saved_starttime,
        pgid=case.pgid,
    )

    assert confirmed is case.expected
    assert calls == list(case.expected_calls)


@pytest.mark.integration
def test_allocation_context_recovers_repeated_optuna_allocation_interruptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allocations interrupted before the objective retain environment provenance."""

    class PowerLoss(BaseException):
        pass

    trainer = write_trainer(tmp_path, "print('x=1.0')")
    exp = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'allocation.journal'}",
        trainer=trainer,
        n_trials=3,
        sampler=Sampler(type="random", seed=1),
    )

    def allocate_then_die(self: optuna.Study, _objective: object, **_kwargs: object) -> None:
        self.ask()
        raise PowerLoss("after allocation, before objective metadata")

    for _ in range(2):
        with monkeypatch.context() as patch:
            patch.setattr(optuna.Study, "optimize", allocate_then_die)
            with pytest.raises(PowerLoss, match="after allocation"):
                run_experiment(exp)

    winners = run_experiment(exp)

    assert winners["p"].metric == pytest.approx(1.0)
    study = addressed_phase_study(exp)
    trials = study.get_trials(deepcopy=False)
    # Each interrupted allocation reruns: the second run popped the first's
    # rerun before dying, and the last run reruns that one before two new draws.
    assert [trial.state for trial in trials] == [
        optuna.trial.TrialState.FAIL,
        optuna.trial.TrialState.FAIL,
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.COMPLETE,
    ]
    assert [trial.user_attrs.get(RERUN_OF_ATTR) for trial in trials] == [None, 0, 1, None, None]
    identity = _environment_identity(exp, "p")
    assert all(trial.user_attrs[TRAINER_ENV_DIGEST_ATTR] == identity.digest for trial in trials)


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


@pytest.mark.parametrize("bad_value", ["", 123])
def test_reaper_raises_for_malformed_trial_dir_attr(
    tmp_path: Path,
    bad_value: object,
) -> None:
    """Malformed persisted trial dirs are storage corruption, not prelaunch recovery."""
    exp = make_experiment(workdir=tmp_path / "runs")
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    trial.set_user_attr(TRIAL_DIR_ATTR, bad_value)

    with pytest.raises(RuntimeError, match="user attribute is missing or invalid"):
        _recover_study_trials(study, exp, exp.phases[0].name, confirm=True)

    assert study.trials[trial.number].state == optuna.trial.TrialState.RUNNING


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


@pytest.mark.integration
def test_prelaunch_allocated_attempt_recovers_without_identity(tmp_path: Path) -> None:
    """A worker killed while queued for a GPU leaves 'allocated' and no identity.

    Recovery must not treat the missing process identity as unverifiable
    cleanup and fail closed forever. The durable 'allocated' marker proves no
    process was ever created, so the stale trial is failed safely and the
    study unwedges.
    """
    trainer = write_trainer(tmp_path, "print('x=1.0')")
    exp = make_experiment(
        experiment="prelaunch",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'p.journal'}",
        trainer=trainer,
        n_trials=2,
        sampler=Sampler(type="random", seed=1),
    )
    study, _trial_dir, stale_number, attempt_dir = fabricate_stale_trial(
        exp, "p", attempt_id="queued-attempt"
    )
    _stamp_identity(study, fresh_identity(exp, exp.phases[0], {}))
    write_attempt_lifecycle(attempt_dir, attempt_id="queued-attempt", state="allocated")

    winners = run_experiment(exp)

    assert "p" in winners
    states = {t.number: t.state for t in study.get_trials(deepcopy=False)}
    assert states[stale_number] == optuna.trial.TrialState.FAIL
    assert optuna.trial.TrialState.COMPLETE in states.values()


@pytest.mark.integration
def test_exited_attempt_recovers_without_signalling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between process exit and the Optuna commit recovers via 'exited'.

    The retained identity plus the durable 'exited' transition prove the group
    is gone; recovery must fail the trial without sending any signal.
    """
    exp = make_experiment(
        experiment="exited",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'e.journal'}",
    )
    study, _trial_dir, stale_number, attempt_dir = fabricate_stale_trial(
        exp, "p", attempt_id="exited-attempt"
    )
    child = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        starttime = read_proc_starttime(child.pid)
        pgid = os.getpgid(child.pid)
    finally:
        child.kill()
        child.wait(timeout=5)
    write_trial_identity(
        attempt_dir,
        attempt_id="exited-attempt",
        pid=child.pid,
        pgid=pgid,
        starttime=starttime,
    )
    write_attempt_lifecycle(
        attempt_dir,
        attempt_id="exited-attempt",
        state="exited",
        ended_by="trainer",
        return_code=0,
        cleanup_confirmed=True,
    )

    def _no_signal(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("an 'exited' attempt must never be signalled")

    monkeypatch.setattr("phasesweep.engine.attempts.cleanup_stale_trial_process", _no_signal)

    assert _recover_study_trials(study, exp, "p", confirm=True) == (0, 1)
    assert study.get_trials(deepcopy=False)[stale_number].state == optuna.trial.TrialState.FAIL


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
    healthy_experiment, healthy_ledger, healthy_entry = _fabricate_registered_journal_attempt(
        tmp_path / "healthy", attempt_id="journal-attempt"
    )
    _preflight_active_attempts(healthy_experiment, _PreflightCleanupReport(), confirm=True)
    experiment, ledger, entry_path = _fabricate_registered_journal_attempt(
        tmp_path / "torn", attempt_id="journal-attempt"
    )
    complete, _ = append_journal_tail(ledger, tail)

    _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)

    (backup,) = ledger.parent.glob(f"{ledger.name}.*.bak")
    assert backup.read_bytes() == complete + tail
    assert ledger.read_bytes().startswith(complete)
    assert not list(healthy_ledger.parent.glob(f"{healthy_ledger.name}.*.bak"))
    assert not entry_path.exists()
    assert not healthy_entry.exists()

    def trial_states(experiment: Experiment) -> list[optuna.trial.TrialState]:
        study = addressed_phase_study(experiment)
        return [trial.state for trial in study.get_trials(deepcopy=False)]

    assert trial_states(experiment) == trial_states(healthy_experiment)


def test_registry_retains_attempt_when_live_journal_loses_snapshotted_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later live replay cannot erase snapshot-proven recovery evidence."""
    experiment, ledger, entry_path = _fabricate_registered_journal_attempt(
        tmp_path, attempt_id="changed-journal-attempt"
    )
    create_study_only = ledger.read_bytes().splitlines(keepends=True)[0]
    entry_before = entry_path.read_bytes()
    real_snapshot = engine_ledger._load_snapshot_study

    def snapshot_then_truncate(storage: optuna.storages.BaseStorage, study_name: str):
        snapshot = real_snapshot(storage, study_name)
        ledger.write_bytes(create_study_only)
        return snapshot

    monkeypatch.setattr(engine_ledger, "_load_snapshot_study", snapshot_then_truncate)

    _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)

    assert ledger.read_bytes() == create_study_only
    assert entry_path.read_bytes() == entry_before


def test_registry_discards_attempt_for_a_confirmed_missing_journal_study(tmp_path: Path) -> None:
    """A valid journal can still prove that a named stale study is gone."""
    experiment, _ledger, entry_path = _fabricate_registered_journal_attempt(
        tmp_path, attempt_id="missing-journal-attempt"
    )
    storage = engine_ledger._resolve_storage(experiment.resolved_storage)
    optuna.delete_study(study_name=study_name(experiment), storage=storage)

    _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)

    assert not entry_path.exists()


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


def test_registry_refuses_a_foreign_ledger_holding_unsupported_state(tmp_path: Path) -> None:
    """A registry entry cannot reap through a ledger with unsupported state.

    Refusal preserves both the registry entry and the foreign ledger's bytes.
    """

    def _exp(db_name: str) -> Experiment:
        return make_experiment(
            experiment="foreign-ledger",
            workdir=tmp_path / "runs",
            storage=f"journal:///{tmp_path / db_name}",
            n_trials=1,
        )

    current = _exp("current.journal")
    foreign_db = tmp_path / "foreign.journal"
    foreign_url = f"journal:///{foreign_db}"
    foreign_storage = engine_ledger._resolve_storage(foreign_url)
    # The tree belongs to the configured ledger, so the run passes its own
    # validation and claim and reaches the registry scan.
    mark_current_format(current)
    stale = optuna.create_study(
        study_name="foreign-ledger::p", storage=foreign_storage, direction="minimize"
    )
    stale.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    stale_trial = stale.ask()
    foreign_unmarked_study = optuna.create_study(study_name="legacy::p", storage=foreign_storage)
    foreign_unmarked_study.add_trial(
        optuna.trial.create_trial(value=0.5, state=optuna.trial.TrialState.COMPLETE)
    )
    attempt_dir = tmp_path / "foreign-attempt"
    attempt_dir.mkdir()
    write_attempt_lifecycle(attempt_dir, attempt_id="foreign-attempt", state="allocated")
    # Registered through the foreign config, so the entry records that ledger.
    _register_active_attempt(
        _exp("foreign.journal"),
        attempt_id="foreign-attempt",
        phase_name="p",
        study_name="foreign-ledger::p",
        trial_number=stale_trial.number,
        trial_dir=attempt_dir,
        attempt_dir=attempt_dir,
        generation_id="old-generation",
    )
    entry_path = _attempts_dir(current) / "foreign-attempt.json"
    entry_before = entry_path.read_bytes()
    ledger_before = foreign_db.read_bytes()

    with pytest.raises(StudySchemaMismatchError, match=r"unsupported.*'legacy::p'"):
        run_experiment(current)

    assert entry_path.read_bytes() == entry_before
    assert foreign_db.read_bytes() == ledger_before


@pytest.mark.parametrize(
    "identity_change", [None, "attempt", "generation", "missing-attempt", "missing-generation"]
)
def test_registry_terminal_cleanup_requires_matching_attempt_identity(
    tmp_path: Path, identity_change: str | None
) -> None:
    """A stale registry entry cannot consume a replacement trial's cleanup evidence."""
    experiment = make_experiment(
        experiment="terminal-identity",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'ledger.journal'}",
    )
    old_dir = tmp_path / "old-attempt"
    old_dir.mkdir()
    old_attempt_dir = tmp_path / "old-attempt-records"
    old_attempt_dir.mkdir()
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
    else:
        _preflight_active_attempts(experiment, report, confirm=True)

    if identity_change is None:
        assert study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [0]
        assert report.recovered_attempt_ids == {"old-attempt"}
        assert _recover_study_trials(
            study, experiment, experiment.phases[0].name, confirm=False
        ) == (0, 0)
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
        identity_change in {"generation", "missing-attempt", "missing-generation"}
    )


@pytest.mark.parametrize(
    "mutation",
    ["directory_mode", "file_mode", "directory_symlink", "entry_symlink"],
)
def test_attempt_registry_refuses_unsafe_private_authority(
    tmp_path: Path,
    mutation: str,
) -> None:
    """Recovery never follows or trusts a registry outside its private namespace."""
    experiment = make_experiment(
        experiment="unsafe-registry",
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'study.journal'}",
    )
    trial_dir, attempt_dir = make_stale_trial_dirs(experiment, "p", 0, "unsafe-attempt")
    _register_active_attempt(
        experiment,
        attempt_id="unsafe-attempt",
        phase_name="p",
        study_name="unsafe-registry::p",
        trial_number=0,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        generation_id="unsafe-generation",
    )
    attempts_dir = _attempts_dir(experiment)
    entry_path = attempts_dir / "unsafe-attempt.json"

    if mutation == "directory_mode":
        attempts_dir.chmod(0o755)
    elif mutation == "file_mode":
        entry_path.chmod(0o644)
    elif mutation == "directory_symlink":
        redirected = attempts_dir.with_name("redirected-attempts")
        attempts_dir.rename(redirected)
        attempts_dir.symlink_to(redirected, target_is_directory=True)
    else:
        target = attempts_dir.parent / "redirected-attempt.json"
        entry_path.rename(target)
        entry_path.symlink_to(target)

    with pytest.raises(ProcessCleanupUncertainError, match="registry|entry"):
        _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=False)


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


def test_in_memory_attempt_registry_accepts_locatorless_entries(tmp_path: Path) -> None:
    """In-memory attempts have neither a storage identity nor a recovery locator."""
    experiment = make_experiment(
        experiment="memory-registry",
        workdir=tmp_path / "runs",
        storage=None,
    )
    trial_dir, attempt_dir = make_stale_trial_dirs(experiment, "p", 0, "memory-attempt")
    write_attempt_lifecycle(attempt_dir, attempt_id="memory-attempt", state="allocated")
    _register_active_attempt(
        experiment,
        attempt_id="memory-attempt",
        phase_name="p",
        study_name="memory-registry::p",
        trial_number=0,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        generation_id="memory-generation",
    )

    _preflight_active_attempts(experiment, _PreflightCleanupReport(), confirm=True)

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
