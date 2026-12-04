"""Exercise mutation and revalidation at the public Python run boundary."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from phasesweep import run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import Sampler
from tests.conftest import make_experiment


@pytest.mark.integration
def test_revalidation_preserves_attached_fixed_override(tmp_path: Path) -> None:
    """A late bound override survives revalidation and reaches the published winner."""
    phase = Phase(name="p", n_trials=1, sampler=Sampler(type="grid"), gpu_policy="none")
    phase.fixed_overrides["temperature"] = 0.125
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trial_command="echo x=1 {overrides}",
        phases=[phase],
    )

    assert run_experiment(experiment)["p"].effective_overrides == {"temperature": 0.125}


def test_revalidation_rejects_invalid_copied_field(tmp_path: Path) -> None:
    """An unvalidated update to a phase's trial count cannot create artifacts."""
    phase = Phase(name="p", n_trials=1).model_copy(update={"n_trials": True})
    experiment = make_experiment(workdir=tmp_path / "runs").model_copy(update={"phases": [phase]})

    with pytest.raises(ValidationError, match="boolean"):
        run_experiment(experiment)

    assert not (tmp_path / "runs").exists()
