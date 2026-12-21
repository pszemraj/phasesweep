"""Trial directory references: the ``<phase>/<name>`` form winner records name a directory by."""

from __future__ import annotations

from pathlib import Path

import pytest

from phasesweep.engine.paths import (
    _parse_trial_dir_reference,
    _trial_dir_for,
    _trial_dir_name,
    _trial_dir_reference,
)
from tests.conftest import make_experiment

# Selection writes the reference and publication, prune, evidence and show-winners read it.
pytestmark = pytest.mark.contract

_NAME = _trial_dir_name(3, "0123abcd")


def test_a_reference_round_trips_and_resolves_to_the_trial_directory(tmp_path: Path) -> None:
    """A trial directory's reference parses unchanged and resolves under the experiment directory."""
    experiment = make_experiment(persistent=tmp_path)
    directory = _trial_dir_for(experiment, "depth", 3, attempt_id="0123abcd")
    reference = _trial_dir_reference(directory)
    assert reference == f"depth/{_NAME}"
    assert _parse_trial_dir_reference(reference, label="winner trial_dir") == reference
    assert directory.parent.parent / reference == directory


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(_NAME, id="bare-name"),
        pytest.param(f"/depth/{_NAME}", id="absolute"),
        pytest.param(f"../{_NAME}", id="parent"),
        pytest.param(f"depth/../{_NAME}", id="parent-inside"),
        pytest.param(f"t/depth/{_NAME}", id="three-components"),
        pytest.param(f"/{_NAME}", id="empty-phase"),
        pytest.param("depth/", id="empty-name"),
        pytest.param("depth/..", id="parent-name"),
        pytest.param(f"depth/{_NAME}/", id="trailing-slash"),
        pytest.param(None, id="not-text"),
    ],
)
def test_a_value_that_is_not_two_safe_components_is_refused(value: object) -> None:
    """Anything but a safe phase name and a trial directory name is refused with the format."""
    with pytest.raises(
        ValueError,
        match=r"^invalid winner trial_dir .*: expected <phase>/<trial directory name>$",
    ):
        _parse_trial_dir_reference(value, label="winner trial_dir")
