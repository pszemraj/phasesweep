"""Meaningful scoring changes move study or publication identity."""

from __future__ import annotations

import pytest

from phasesweep.config.models import Experiment, Metric
from phasesweep.config.search import Repeats, Sampler
from phasesweep.engine.fingerprints import _experiment_semantic_fingerprint, _phase_fingerprint
from phasesweep.evidence.models import JsonEqualsGate, WandbExtractor
from tests.conftest import bounded_metric, make_experiment


def _identity(experiment: Experiment) -> tuple[str, str]:
    """Return the study and publication identities for the single phase."""
    return (
        _phase_fingerprint(experiment, experiment.phases[0], {}),
        _experiment_semantic_fingerprint(experiment),
    )


def test_bounds_judge_results_so_only_a_published_result_records_them() -> None:
    """Moving a bound leaves the training study available for reselection."""
    study, publication = _identity(make_experiment(metric=bounded_metric(max=2.0)))
    updated_study, updated_publication = _identity(make_experiment(metric=bounded_metric(max=3.0)))
    assert study == updated_study
    assert publication != updated_publication


@pytest.mark.parametrize("key", ["poll_seconds", "evaluation_axis"])
def test_wandb_identity_separates_read_controls_from_the_evaluation_axis(key: str) -> None:
    """Polling only changes when to read; the axis changes what is measured."""
    source = WandbExtractor(
        type="wandb", entity="e", project="p", metric_key="m", evaluation_axis="_step"
    )
    before = make_experiment(metric=Metric(extractor=source))
    value = 3.0 if key == "poll_seconds" else "eval/step"
    after = make_experiment(metric=Metric(extractor=source.model_copy(update={key: value})))
    original = _identity(before)
    updated = _identity(after)
    assert (original[0] != updated[0]) is (key == "evaluation_axis")
    assert (original[1] != updated[1]) is (key == "evaluation_axis")


def test_trial_budget_topup_keeps_study_and_publication_identity() -> None:
    """More attempts reuse the study without changing how the result is read."""
    assert _identity(make_experiment(n_trials=3)) == _identity(make_experiment(n_trials=6))


def test_repeat_members_change_study_and_publication_identity() -> None:
    """Repeat inputs assign different work even when the number of members is unchanged."""
    sampler = Sampler(type="random", seed=0)
    first = make_experiment(n_trials=2, sampler=sampler, repeats=Repeats(key="seed", values=[0, 1]))
    second = make_experiment(
        n_trials=2, sampler=sampler, repeats=Repeats(key="seed", values=[2, 3])
    )
    assert all(a != b for a, b in zip(_identity(first), _identity(second), strict=True))


def test_gate_scalar_types_change_study_identity() -> None:
    """Distinct JSON booleans, integers and floats must not share trial evidence."""
    studies = {
        _identity(
            make_experiment(
                gates=[JsonEqualsGate(type="json_equals", path="r.json", key="k", value=value)]
            )
        )[0]
        for value in (True, 1, 1.0)
    }
    assert len(studies) == 3
