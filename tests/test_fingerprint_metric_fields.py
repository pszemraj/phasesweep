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


_REPEAT_SAMPLER = Sampler(type="random", seed=0)
_FIRST_GROUP = Repeats(key="seed", values=[0, 1], reduce="mean")
_TPE = Sampler(type="tpe", seed=1, n_startup_trials=2)


@pytest.mark.parametrize(
    ("before", "after", "new_study", "new_publication"),
    [
        pytest.param(
            make_experiment(metric=bounded_metric(max=2.0)),
            make_experiment(metric=bounded_metric(max=3.0)),
            False,
            True,
            id="bound",
        ),
        pytest.param(
            make_experiment(sampler=_REPEAT_SAMPLER, repeats=_FIRST_GROUP),
            make_experiment(
                sampler=_REPEAT_SAMPLER, repeats=Repeats(key="seed", values=[0, 1], reduce="median")
            ),
            False,
            True,
            id="reducer",
        ),
        pytest.param(
            make_experiment(sampler=_REPEAT_SAMPLER, repeats=_FIRST_GROUP),
            make_experiment(sampler=_REPEAT_SAMPLER, repeats=Repeats(key="seed", values=[2, 3])),
            True,
            True,
            id="members",
        ),
        pytest.param(
            make_experiment(sampler=_TPE),
            make_experiment(sampler=Sampler(type="tpe", seed=2, n_startup_trials=2)),
            True,
            True,
            id="seed",
        ),
        pytest.param(
            make_experiment(sampler=_TPE),
            make_experiment(sampler=Sampler(type="tpe", seed=1, n_startup_trials=5)),
            False,
            False,
            id="startup",
        ),
    ],
)
def test_study_and_publication_identity_after_edit(
    before: Experiment, after: Experiment, new_study: bool, new_publication: bool
) -> None:
    """Training inputs change both identities, ranking changes publication and TPE startup changes neither."""
    study, publication = _identity(before)
    updated_study, updated_publication = _identity(after)
    assert (study != updated_study) is new_study
    assert (publication != updated_publication) is new_publication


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
