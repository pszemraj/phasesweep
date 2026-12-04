"""Trial-state names and durable trainer-completion evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep.engine.state import (
    DURATION_ATTR,
    RETURN_CODE_ATTR,
    _completed_trainer_duration,
)
from tests.conftest import (
    make_experiment,
    new_phase_study,
    phase_trials,
)


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        pytest.param(10**400, None, id="positive-overflow"),
        pytest.param(-(10**400), None, id="negative-overflow"),
        pytest.param(float("nan"), None, id="nan"),
        pytest.param(-1.0, None, id="negative"),
        pytest.param(0, 0.0, id="zero"),
        pytest.param(1.25, 1.25, id="finite"),
    ],
)
def test_completed_trainer_duration_requires_representable_time(
    tmp_path: Path, duration: int | float, expected: float | None
) -> None:
    """Reopened trainer metadata supplies completion evidence only with a finite duration."""
    experiment = make_experiment(persistent=tmp_path)
    trial = new_phase_study(experiment, "p").ask()
    trial.set_user_attr(RETURN_CODE_ATTR, 0)
    trial.set_user_attr(DURATION_ATTR, duration)

    (recorded,) = phase_trials(experiment)

    assert _completed_trainer_duration(recorded, None) == expected
