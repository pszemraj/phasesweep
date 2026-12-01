"""The retryable payloads PhaseSweep sends an attempt's or a generation's MLflow run."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING

from phasesweep.runtime.json import JsonObject, json_number, json_object
from phasesweep.tracking.records import OUTCOME_TAG

if TYPE_CHECKING:
    from optuna.trial import FrozenTrial

    from phasesweep.config.models import Experiment
    from phasesweep.tracking.records import Projection, RunBinding


def _projection(
    *,
    metrics: dict[str, float],
    params: dict[str, str],
    tags: dict[str, str],
    summary: JsonObject,
) -> Projection:
    """Freeze a retryable result mirror with a stable metric timestamp.

    :param dict[str, float] metrics: Reserved scalar metrics.
    :param dict[str, str] params: Effective override parameters.
    :param dict[str, str] tags: Phase and winner references.
    :param JsonObject summary: Compact artifact contents.
    :return Projection: Retryable projection.
    """
    return {
        "timestamp": int(time.time() * 1000),
        "metrics": metrics,
        "params": params,
        "tags": tags,
        "summary": summary,
    }


def _accepted_projection(
    trial: FrozenTrial, inherits: Mapping[str, str], experiment: Experiment
) -> Projection:
    """Freeze an accepted trial projection from its persisted values and attributes.

    ``phasesweep.feasible`` is the verdict of the bounds of the reading the projection delivers;
    PhaseSweep never reads it back, and every PhaseSweep read judges the recorded values afresh.

    :param FrozenTrial trial: COMPLETE trial.
    :param Mapping[str, str] inherits: Native run of each parent winner the attempt inherited.
    :param Experiment experiment: Config of that reading, whose bounds give the verdict.
    :return Projection: The attempt's accepted projection.
    """
    from phasesweep.engine.bounds import trial_bound_violations
    from phasesweep.engine.selection import _observed_values
    from phasesweep.engine.state import CONSTRAINT_PREFIX, DURATION_ATTR, OVERRIDES_ATTR

    overrides = json_object(json.loads(trial.user_attrs[OVERRIDES_ATTR]))
    assert trial.value is not None
    constraints = {
        key.removeprefix(CONSTRAINT_PREFIX): json_number(trial.user_attrs, key)
        for key in sorted(trial.user_attrs)
        if key.startswith(CONSTRAINT_PREFIX) and trial.user_attrs[key] is not None
    }
    observed = _observed_values(trial, subject=f"Trial {trial.number}")
    return _projection(
        metrics={
            "phasesweep.objective": float(trial.value),
            "phasesweep.feasible": float(not trial_bound_violations(trial, experiment)),
            "phasesweep.duration_seconds": json_number(trial.user_attrs, DURATION_ATTR),
            **{f"phasesweep.constraint.{k}": v for k, v in constraints.items()},
            **{f"phasesweep.observed.{k}": v for k, v in observed.items()},
        },
        params={
            f"phasesweep.override.{k}": json.dumps(v, sort_keys=True) for k, v in overrides.items()
        },
        tags={
            "phasesweep.trial_number": str(trial.number),
            **{f"phasesweep.inherits.{name}": run_id for name, run_id in inherits.items()},
        },
        summary=json_object(
            {
                "trial_number": trial.number,
                "metric": trial.value,
                "constraints": constraints,
                "observed": observed,
                "effective_overrides": overrides,
            }
        ),
    )


def _unaccepted_projection(binding: RunBinding, status: str) -> Projection:
    """Freeze a reading of a bound attempt that produced no accepted result.

    :param RunBinding binding: The attempt's native run binding.
    :param str status: Outcome of the reading, applied as status only to a managed run.
    :return Projection: The attempt's outcome projection.
    """
    return _projection(
        metrics={},
        params={},
        tags={OUTCOME_TAG: status},
        summary={
            "phase": binding["phase"],
            "attempt_id": binding["attempt_id"],
            "status": status,
        },
    )
