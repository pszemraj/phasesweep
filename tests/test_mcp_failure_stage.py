"""The stage an MCP run's failure reports follows whether the run claimed its generation."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from phasesweep.engine.errors import ArtifactRootConflictError, TrackingTargetUnavailableError
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.paths import _artifact_root_binding_path
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.mcp.runs import RunStore
from tests.conftest import write_experiment_config
from tests.ledger_fixtures import golden_publication
from tests.mcp_helpers import run_claimed_runner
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
