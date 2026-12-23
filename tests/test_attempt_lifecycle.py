"""Attempt lifecycle reader refusal contracts and the recovery authority each state grants."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep.engine import attempts
from phasesweep.engine.cleanup import project_stale_trials
from phasesweep.engine.errors import StudyStorageUnavailableError
from phasesweep.engine.paths import _attempts_dir, _experiment_dir
from phasesweep.engine.state import _trial_interrupted
from phasesweep.formats import PROCESS_IDENTITY_SCHEMA_VERSION
from phasesweep.runtime import reaper
from phasesweep.runtime.process import (
    _write_process_identity,
    read_attempt_lifecycle,
    write_attempt_lifecycle,
)
from phasesweep.runtime.reaper import (
    PROCESS_IDENTITY_FILE,
    StaleProcessIdentity,
)
from tests.conftest import make_experiment
from tests.recovery_helpers import fabricate_registered_attempt, fabricate_stale_trial


@pytest.mark.parametrize("unaccepted", ["no-baseline", "no-generation"])
def test_the_recovery_projection_settles_a_finished_trainer_as_recovery_does(
    tmp_path: Path, unaccepted: str
) -> None:
    """A trainer that exited 0 but whose training recovery cannot accept, for want of an evidence baseline or a generation, projects as the interruption recovery records."""
    experiment = make_experiment(persistent=tmp_path, gpu_policy="none")
    stale = fabricate_stale_trial(
        experiment,
        "p",
        attempt_id="finished-attempt",
        persist_generation_id=unaccepted != "no-generation",
    )
    write_attempt_lifecycle(
        stale.attempt_dir,
        attempt_id="finished-attempt",
        state="exited",
        ended_by="trainer",
        return_code=0,
        cleanup_confirmed=True,
        duration_seconds=3.0,
    )

    projection = project_stale_trials(experiment, "p", [stale.study])
    trial = stale.study.trials[stale.number]
    assert attempts._fail_stale_running_trial(
        stale.study,
        trial,
        record=attempts._trial_attempt(trial, "p", _experiment_dir(experiment)),
        experiment=experiment,
        report=attempts._PreflightCleanupReport(),
    )

    assert _trial_interrupted(stale.study.trials[stale.number])
    assert not projection.evidence_pending
    (projected,) = projection.studies
    assert _trial_interrupted(projected.trials[stale.number])


def test_unreadable_ledger_blocks_stale_guardian_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live guardian receives no request while its owning study is unreadable."""
    experiment = make_experiment(persistent=tmp_path)
    stale = fabricate_registered_attempt(experiment, "p", attempt_id="a1")
    identity = StaleProcessIdentity(
        schema_version=PROCESS_IDENTITY_SCHEMA_VERSION,
        attempt_id="a1",
        pid=41,
        pgid=41,
        proc_starttime=11,
        boot_id="boot",
        pid_namespace="pid:[1]@0",
        guardian_pid=42,
        guardian_starttime=10,
    )
    _write_process_identity(stale.attempt_dir / PROCESS_IDENTITY_FILE, identity)
    write_attempt_lifecycle(stale.attempt_dir, attempt_id="a1", state="launching")
    monkeypatch.setattr(reaper, "read_boot_id", lambda: identity.boot_id)
    monkeypatch.setattr(reaper, "read_pid_namespace", lambda: identity.pid_namespace)
    monkeypatch.setattr(reaper, "_stale_guardian_state", lambda _: "alive")
    monkeypatch.setattr(
        reaper, "_stop_stale_guardian", lambda _: pytest.fail("guardian received a signal")
    )

    def unreadable(locator: str, study_name: str) -> None:
        """Fail the registry's owning study read.

        :param str locator: The tree's journal.
        :param str study_name: Recorded owning study.
        :raises StudyStorageUnavailableError: The ledger cannot answer.
        """
        raise StudyStorageUnavailableError("ledger cannot be read")

    monkeypatch.setattr(attempts, "open_registry_study", unreadable)
    with pytest.raises(StudyStorageUnavailableError, match="ledger cannot be read"):
        attempts._preflight_active_attempts(
            experiment, attempts._PreflightCleanupReport(), confirm=True
        )

    assert (_attempts_dir(experiment) / "a1.json").is_file()
    assert stale.study.get_trials()[0].state.name == "RUNNING"


def test_read_attempt_lifecycle_rejects_unrepresentable_duration(tmp_path: Path) -> None:
    """A saved elapsed value outside the float range is a malformed record."""

    write_attempt_lifecycle(tmp_path, attempt_id="a1", state="allocated", duration_seconds=10**400)
    with pytest.raises(ValueError, match="duration_seconds"):
        read_attempt_lifecycle(tmp_path, expected_attempt_id="a1")
