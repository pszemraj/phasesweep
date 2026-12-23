"""The stage an MCP run's failure reports follows whether the run claimed its generation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from phasesweep.config.models import Phase
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    StudyFingerprintMismatchError,
    TrackingTargetUnavailableError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.paths import _artifact_root_binding_path, _generation_path
from phasesweep.engine.run import run_experiment
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.runs import RunStore
from tests.conftest import make_experiment, write_experiment_config
from tests.ledger_fixtures import golden_publication
from tests.mcp_helpers import SEEDED_RANDOM, run_claimed_runner
from tests.tracking_helpers import switchable_wandb, wandb_objective_experiment


def test_format_refusal_names_a_fresh_experiment_and_explicit_ledger(tmp_path: Path) -> None:
    """An old binding sends the MCP operator to a fresh tree and journal without revealing either path."""
    experiment, _ = golden_publication(tmp_path)
    binding = _artifact_root_binding_path(experiment)
    record = json.loads(binding.read_text())
    record["schema_version"] -= 1
    binding.write_text(json.dumps(record))
    with pytest.raises(ArtifactRootConflictError) as refusal:
        validate_ledger(experiment)

    failure = terminal_failure_payload(
        refusal.value, run_id="refused", stage="preflight", cleanup_confirmed=True
    )
    assert failure["code"] == "artifact_root_conflict"
    step = str(failure["remediation"])
    assert "new `experiment` name" in step and "new ledger if `storage` names one" in step
    assert str(tmp_path) not in step


@pytest.mark.integration
def test_fingerprint_refusal_on_an_existing_tree_reports_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later phase's fingerprint refusal is raised inside the phase, before it launches a trial."""
    monkeypatch.chdir(tmp_path)
    base = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'fingerprint.journal'}",
        n_trials=1,
        trial_command="echo x=0.5 {overrides}",
    )
    experiment = base.model_copy(
        update={
            "phases": [
                *base.phases,
                Phase(name="q", n_trials=1, inherits=["p"], sampler=SEEDED_RANDOM),
            ]
        }
    )
    run_experiment(experiment)
    generation_before = _generation_path(experiment).read_bytes()
    edited = experiment.model_copy(
        update={
            "phases": [
                experiment.phases[0],
                Phase(name="q", n_trials=1, inherits=["p"], sampler={"type": "random", "seed": 1}),
            ]
        }
    )
    config_path = tmp_path / "experiment.yaml"
    write_experiment_config(config_path, edited)
    store = RunStore(tmp_path / "state")

    with pytest.raises(StudyFingerprintMismatchError):
        run_claimed_runner(store, "refused", config_path, experiment_id="t", cwd=tmp_path)

    failure = json.loads(store.status_path("refused").read_text())["failure"]
    assert (failure["code"], failure["stage"]) == ("fingerprint_mismatch", "preflight")
    assert _generation_path(experiment).read_bytes() == generation_before


@pytest.mark.integration
def test_an_unreadable_tracker_stops_the_live_run_and_refuses_the_next_at_preflight(
    tmp_path: Path, wandb_worker_sdk: Callable[[str], None]
) -> None:
    """The run that met the outage claimed its generation; the next is refused before claiming one."""
    tracker = switchable_wandb(wandb_worker_sdk, tmp_path)
    experiment, _launches = wandb_objective_experiment(tmp_path, n_trials=1)
    config_path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    store = RunStore(tmp_path / "state")
    tracker.switch("denied")

    for run_id, stage in (("live", "execution"), ("next", "preflight")):
        with pytest.raises(TrackingTargetUnavailableError):
            run_claimed_runner(store, run_id, config_path, experiment_id="t", cwd=tmp_path)
        failure = json.loads(store.status_path(run_id).read_text())["failure"]
        assert (failure["code"], failure["stage"]) == ("tracking_unavailable", stage)
        assert failure["retryable"] is True
        assert failure["remediation"].startswith("The experiment tracker cannot be used")
