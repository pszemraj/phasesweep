"""Engine result, status and continuation behavior over damaged publications."""

import shutil
from pathlib import Path

import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import Experiment
from phasesweep.engine.errors import PublicationIntegrityError
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
    _generation_path,
    _generation_summary_path,
    _generation_winner_path,
    _generations_dir,
    _last_successful_generation_path,
)
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.engine.read import read_result, read_status
from tests.ledger_fixtures import (
    golden_publication,
    published_generation_id,
    reanchor_summary_pointer,
    reseal_winner,
)

_WINNER_SURFACES = ("result", "status", "resume")
_DAMAGE_CASES = (
    ("summary-identity", "does not name experiment", ("result",)),
    ("hash", "does not match its recorded hash", _WINNER_SURFACES),
    ("metric-overflow", "disagrees with the summary metric value", _WINNER_SURFACES),
    ("missing-directory", "invalid winner trial_dir", _WINNER_SURFACES),
    ("different-directory", "disagrees with the summary trial_dir", _WINNER_SURFACES),
    ("deleted-target", "the summary is missing, unreadable", ("result", "status")),
    ("missing-generation-root", "the summary is missing, unreadable", ("result", "status")),
)


def _damage_publication(experiment: Experiment, generation_id: str, damage: str) -> None:
    """Damage the published generation so the intended integrity check refuses it.

    :param Experiment experiment: Experiment owning the publication.
    :param str generation_id: Published generation to damage.
    :param str damage: Mutation named in the case table.
    """
    summary_path = _generation_summary_path(experiment, generation_id)
    pointer_path = _last_successful_generation_path(experiment)
    if damage == "summary-identity":
        summary = yaml.safe_load(summary_path.read_text())
        summary["generation_id"] = "not-this-generation"
        summary_path.write_text(yaml.safe_dump(summary))
        reanchor_summary_pointer(pointer_path, summary_path)
    elif damage == "deleted-target":
        shutil.rmtree(_generation_dir(_experiment_dir(experiment), generation_id))
    elif damage == "missing-generation-root":
        _generation_path(experiment).unlink()
        generations = _generations_dir(_experiment_dir(experiment))
        generations.rename(generations.with_name(f"saved-{generations.name}"))
    else:
        winner_path = _generation_winner_path(experiment, generation_id, "p")
        if damage == "hash":
            winner_path.write_text(winner_path.read_text() + "\n# edited after publication\n")
            # Authenticate the summary while leaving its recorded winner hash intact.
            reanchor_summary_pointer(pointer_path, summary_path)
            return
        winner = yaml.safe_load(winner_path.read_text())
        if damage == "missing-directory":
            del winner["trial_dir"]
        elif damage == "different-directory":
            winner["trial_dir"] = "trial_00099__" + "a" * 32
        else:
            winner["metric"][experiment.metric.name] = 10**400
        reseal_winner(experiment, generation_id, winner)


@pytest.mark.parametrize(
    ("damage", "reason", "surface"),
    [
        pytest.param(damage, reason, surface, id=f"{damage}-{surface}")
        for damage, reason, surfaces in _DAMAGE_CASES
        for surface in surfaces
    ],
)
def test_damaged_publication(tmp_path: Path, damage: str, reason: str, surface: str) -> None:
    """A failed publication withholds its results, reports the fault and blocks continuation."""
    experiment, generation_id = golden_publication(tmp_path)
    _damage_publication(experiment, generation_id, damage)

    pointer = _resolve_publication_pointer(experiment)
    assert pointer.state == "failed"
    assert pointer.generation_id == generation_id
    assert pointer.error is not None
    assert reason in pointer.error
    assert published_generation_id(experiment) is None

    if surface == "result":
        assert read_result(experiment)[1] == []
    elif surface == "status":
        status = read_status(experiment)
        assert status["publication_integrity"] == "failed"
        assert status["is_published"] is False
        assert status["phases"][0]["winner_present"] is False
        if damage in {"deleted-target", "missing-generation-root"}:
            assert status["publication_error"] == pointer.error
        else:
            assert reason in status["publication_error"]
            assert status["published_generation_id"] is None
            assert status["represented_generation_id"] is None
    else:
        pointer_path = _last_successful_generation_path(experiment)
        pointer_bytes = pointer_path.read_bytes()
        generations = _generations_dir(_experiment_dir(experiment))
        generations_before = set(generations.iterdir())
        with pytest.raises(PublicationIntegrityError, match=reason):
            run_experiment(experiment)
        assert pointer_path.read_bytes() == pointer_bytes
        assert set(generations.iterdir()) == generations_before
