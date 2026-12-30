"""Trainer-side helpers for publishing objective evidence."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

from phasesweep.formats import OBJECTIVE_ENVELOPE_SCHEMA_VERSION
from phasesweep.runtime.files import atomic_write_text
from phasesweep.runtime.json import nonempty_text, number_or_none

_IDENTITY_ENV = (
    "PHASESWEEP_GENERATION_ID",
    "PHASESWEEP_ATTEMPT_ID",
    "PHASESWEEP_OVERRIDES_SHA256",
)
_RESERVED_FIELDS = {
    "schema_version",
    "status",
    "generation_id",
    "attempt_id",
    "overrides_sha256",
    "objective",
    "evaluation",
}


def _required_trial_environment(name: str) -> str:
    """Read one nonempty value from the PhaseSweep-managed trial environment.

    :param str name: Environment variable required by the result-envelope contract.
    :raises RuntimeError: If the helper is called outside a compatible PhaseSweep trial.
    :return str: The environment value.
    """
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"report_objective() needs {name}, which PhaseSweep sets in a trial whose "
            "metric.extractor is json_envelope."
        )
    return value


def progress_values(progress: Mapping[str, object]) -> dict[str, int | float]:
    """Validate named training-progress counters reported beside the step.

    :param Mapping[str, object] progress: Axis name to position, such as
        ``{"tokens": 2_000_000}``.
    :raises ValueError: If a name is not a string, is empty or ``step`` (the
        envelope's own axis), or a position is not a finite, non-negative number.
    :return dict[str, int | float]: The validated counters as JSON numbers.
    """
    values: dict[str, int | float] = {}
    for axis, position in progress.items():
        if not isinstance(axis, str):
            raise ValueError(f"progress names must be strings, got {axis!r}.")
        if not axis or axis == "step":
            raise ValueError(
                f"progress names must be nonempty and not 'step' (the envelope's own "
                f"step), got {axis!r}."
            )
        number = number_or_none(position, nonnegative=True, real_scalar=True)
        if number is None:
            raise ValueError(
                f"progress[{axis!r}] must be a finite non-negative number, got {position!r}."
            )
        values[axis] = number
    return values


def report_objective(
    value: float,
    *,
    name: str,
    split: str,
    policy: str,
    checkpoint: str,
    step: int,
    progress: Mapping[str, int | float] | None = None,
    extra: Mapping[str, object] | None = None,
) -> Path:
    """Atomically publish this attempt's objective as a result envelope where the trial says.

    :param float value: Finite objective value produced by the evaluation. Here
        and in ``step`` and ``progress``, NumPy scalars count as numbers;
        call ``.item()`` on a tensor.
    :param str name: Objective name declared by the metric extractor.
    :param str split: Evaluated data split.
    :param str policy: Evaluation policy, the exact string the metric extractor's
        ``policy`` names, such as ``final`` or ``best``.
    :param str checkpoint: Nonempty checkpoint identity.
    :param int step: Non-negative evaluation step.
    :param Mapping[str, int | float] | None progress: Optional positions on other
        training-progress axes at this evaluation, such as ``{"tokens": n}``. An
        extractor whose ``evaluation_axis`` names one of them compares trials on
        it instead of ``step``.
    :param Mapping[str, object] | None extra: Optional additional top-level JSON fields, for
        constraints, observations or gates; they cannot replace envelope fields.
        Extra metrics may contain non-finite floats, which cannot be selected as measurements.
    :raises RuntimeError: If called outside a compatible PhaseSweep trial.
    :raises ValueError: If objective metadata is invalid or ``extra`` replaces a
        reserved envelope field.
    :raises TypeError: If ``extra`` cannot be encoded as JSON.
    :raises OSError: If the completed envelope cannot be written atomically.
    :return Path: The trial environment's objective path, its parents created, now holding
        the completed envelope.
    """
    number = number_or_none(value, real_scalar=True)
    if number is None:
        raise ValueError(f"value must be a real number, got {value!r}.")
    try:
        numeric_value = float(number)
    except OverflowError:
        numeric_value = math.inf
    if not math.isfinite(numeric_value):
        raise ValueError(f"value must be finite, got {value!r}.")
    step_number = number_or_none(step, real_scalar=True)
    if not isinstance(step_number, int) or step_number < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}.")
    evaluation: dict[str, object] = {
        "policy": nonempty_text(policy, label="policy"),
        "checkpoint": nonempty_text(checkpoint, label="checkpoint"),
        "step": step_number,
    }
    if progress is not None:
        evaluation["progress"] = progress_values(progress)

    destination = Path(_required_trial_environment("PHASESWEEP_OBJECTIVE_PATH"))
    identity = {key: _required_trial_environment(key) for key in _IDENTITY_ENV}
    additional = dict(extra or {})
    collisions = sorted(_RESERVED_FIELDS.intersection(additional))
    if collisions:
        raise ValueError(f"extra cannot replace reserved result field(s): {collisions!r}.")

    payload: dict[str, object] = {
        **additional,
        "schema_version": OBJECTIVE_ENVELOPE_SCHEMA_VERSION,
        "status": "complete",
        "generation_id": identity["PHASESWEEP_GENERATION_ID"],
        "attempt_id": identity["PHASESWEEP_ATTEMPT_ID"],
        "overrides_sha256": identity["PHASESWEEP_OVERRIDES_SHA256"],
        "objective": {
            "name": nonempty_text(name, label="name"),
            "split": nonempty_text(split, label="split"),
            "value": numeric_value,
        },
        "evaluation": evaluation,
    }
    atomic_write_text(destination, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return destination
