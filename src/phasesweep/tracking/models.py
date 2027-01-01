"""Import-safe configuration for native MLflow tracking."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from phasesweep.config.common import (
    ConfigFloat,
    _Frozen,
    _normalize_http_endpoint,
    has_userinfo,
)
from phasesweep.tracking.records import MlflowTarget, RunMode


class MlflowSettings(_Frozen):
    """One source and destination experiment for the trainer and PhaseSweep."""

    tracking_uri: str = Field(min_length=1)
    experiment_id: str | None = Field(default=None, min_length=1)
    experiment_name: str | None = Field(default=None, min_length=1)
    run_mode: RunMode = "managed"
    poll_seconds: ConfigFloat = Field(default=2.0, gt=0)
    timeout_seconds: ConfigFloat = Field(default=120.0, ge=1)

    @field_validator("tracking_uri")
    @classmethod
    def _target(cls, value: str) -> str:
        """Normalize HTTP targets and preserve native Databricks profile URIs.

        :param str value: Tracking URI supplied by the operator.
        :raises ValueError: Unsupported scheme or embedded HTTP credentials.
        :return str: Normalized tracking target.
        """
        if value == "databricks":
            return value
        parsed = urlsplit(value)
        if parsed.scheme == "databricks":
            # MLflow rejects whitespace in profile names at the first request.
            if (
                parsed.netloc
                and not any(c.isspace() for c in parsed.netloc)
                and not any((parsed.path, parsed.query, parsed.fragment))
                and not has_userinfo(parsed)
            ):
                return value
        elif (endpoint := _normalize_http_endpoint(parsed)) is not None:
            return endpoint
        raise ValueError(
            "MLflow tracking_uri requires HTTP(S), databricks, or databricks://profile (no spaces in the profile name) without embedded credentials, query, or fragment."
        )

    @model_validator(mode="after")
    def _experiment(self) -> MlflowSettings:
        """Require exactly one existing experiment selector.

        :raises ValueError: Both or neither experiment selectors were supplied.
        :return MlflowSettings: Validated settings.
        """
        if (self.experiment_id is None) == (self.experiment_name is None):
            raise ValueError("MLflow requires exactly one of experiment_id or experiment_name.")
        return self

    def target(self) -> MlflowTarget:
        """Return the target a supervised worker receives.

        Which runs a trial writes to is decided by what this resolves to, never by its
        spelling: ``tracking.session`` holds it to the tree's recorded runs at launch.

        :return MlflowTarget: Address, experiment selector and polling budgets.
        """
        return {
            "tracking_uri": self.tracking_uri,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "poll_seconds": self.poll_seconds,
            "timeout_seconds": self.timeout_seconds,
        }


# The MLflow target names PhaseSweep composes into the trainer environment from the config.
MLFLOW_TARGET_ENV = ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME")


def compose_mlflow_environment(
    settings: MlflowSettings, configured: Mapping[str, str], environment: Mapping[str, str]
) -> dict[str, str]:
    """Bind the MLflow target into the trainer environment, leaving the run ID to launch.

    :param MlflowSettings settings: The experiment's MLflow target.
    :param Mapping[str, str] configured: Explicit experiment environment entries.
    :param Mapping[str, str] environment: Already composed trainer environment.
    :raises ValueError: An explicit entry names the run or a different target than ``settings``.
    :return dict[str, str]: Environment bound to the target, without a run ID.
    """
    bindings = dict(
        zip(
            MLFLOW_TARGET_ENV,
            (settings.tracking_uri, settings.experiment_id, settings.experiment_name),
            strict=True,
        )
    )
    for key, value in configured.items():
        if key == "MLFLOW_RUN_ID":
            raise ValueError(f"PhaseSweep sets {key} itself; `env` cannot.")
        if key == "MLFLOW_TRACKING_URI":
            with suppress(ValueError):
                value = MlflowSettings._target(value)
        if key in bindings and value != bindings[key]:
            target = "does not" if bindings[key] is None else f"sets {bindings[key]!r}"
            raise ValueError(f"env.{key} is {value!r}, but the `mlflow` block {target}.")
    result = dict(environment)
    result.pop("MLFLOW_RUN_ID", None)
    for key, bound in bindings.items():
        if bound is None:
            result.pop(key, None)
        else:
            result[key] = bound
    return result
