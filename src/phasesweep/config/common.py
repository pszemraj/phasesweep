"""Shared config model primitives, scalar checks, and override-key validation."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Annotated, TypeAlias, TypeGuard
from urllib.parse import SplitResult, urlunsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationInfo,
)

SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")

#: Validation-context key holding the absolute directory of the config file being loaded.
CONFIG_DIR_CONTEXT = "config_dir"

#: Fields of a W&B or MLflow source that pace PhaseSweep's read of it and never change what it reads.
TRACKER_READ_CONTROLS = frozenset({"poll_seconds", "timeout_seconds"})


def _normalize_http_endpoint(parsed: SplitResult) -> str | None:
    """Lowercase an HTTP(S) endpoint's scheme and authority and strip trailing path slashes.

    :param SplitResult parsed: Parsed endpoint URL.
    :return str | None: Normalized endpoint, or None when it has credentials, a query, a
        fragment, no host or another scheme.
    """
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or any((parsed.username, parsed.password, parsed.query, parsed.fragment))
    ):
        return None
    return urlunsplit(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "")
    )


def anchor_relative_path(value: str, info: ValidationInfo) -> str:
    """Resolve a relative path against the directory of the config file being loaded.

    Without a config directory in the validation context a relative path stays relative to
    the process cwd.

    :param str value: Configured path.
    :param ValidationInfo info: Validation info whose context may hold the config directory.
    :raises ValueError: The path is empty, or it starts with ``~`` and HOME cannot be resolved.
    :return str: The anchored path, or the input when absolute or home-relative.
    """
    if value == "":
        raise ValueError(
            "must be a nonempty path; write '.' for the config file's directory, or omit the "
            "key for its default."
        )
    context = info.context
    config_dir = context.get(CONFIG_DIR_CONTEXT) if isinstance(context, dict) else None
    if value.startswith("~"):
        try:
            Path(value).expanduser()
        except RuntimeError as exc:
            raise ValueError(f"cannot resolve the home directory in {value!r}.") from exc
        return value
    if not isinstance(config_dir, Path) or Path(value).is_absolute():
        return value
    return str(config_dir / value)


ConfigPath: TypeAlias = Annotated[str, AfterValidator(anchor_relative_path)]

_SHA256_HEX_PATTERN = re.compile(r"[0-9a-f]{64}")


def is_sha256_hex(value: object) -> TypeGuard[str]:
    """Recognize a lowercase, 64-character SHA-256 hex digest.

    :param object value: Candidate digest.
    :return TypeGuard[str]: Whether the value is a string in that format.
    """
    return isinstance(value, str) and bool(_SHA256_HEX_PATTERN.fullmatch(value))


def _reject_boolean_number(value: object) -> object:
    """Refuse a YAML boolean before pydantic coerces it to a number.

    :param object value: Raw numeric configuration value.
    :raises ValueError: The value is a boolean.
    :return object: The value, unchanged.
    """
    if isinstance(value, bool):
        raise ValueError(f"must be a number, not the boolean {str(value).lower()}.")
    return value


ConfigInt: TypeAlias = Annotated[int, BeforeValidator(_reject_boolean_number)]
ConfigFloat: TypeAlias = Annotated[
    float, BeforeValidator(_reject_boolean_number), Field(allow_inf_nan=False)
]

#: Non-coercing JSON leaf scalars, which refuse booleans as integers and YAML dates.
StrictJsonScalar: TypeAlias = StrictBool | StrictInt | StrictFloat | StrictStr | None


class _Frozen(BaseModel):
    """Base for all config models: frozen, and unknown keys refused."""

    # Config values can hold credentials, so validation errors never repeat the input.
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


def _require_finite(label: str, value: float) -> None:
    """Refuse NaN and infinity.

    :param str label: Name of the value in the error.
    :param float value: Number to check.
    :raises ValueError: The value is NaN or infinite.
    """
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite; got {value!r}.")


def check_bounds(
    low: float | None,
    high: float | None,
    *,
    names: tuple[str, str] = ("min", "max"),
    required: bool = True,
) -> None:
    """Refuse inclusive bounds that are inverted, or both unset when one is required.

    :param float | None low: Lower bound.
    :param float | None high: Upper bound.
    :param tuple[str, str] names: The two bounds' keys, defaults to ``("min", "max")``.
    :param bool required: Whether at least one bound must be set, defaults to True.
    :raises ValueError: Both bounds are unset while required, or ``low`` exceeds ``high``.
    """
    low_name, high_name = names
    if required and low is None and high is None:
        raise ValueError(f"neither {low_name} nor {high_name} is set; set at least one.")
    if low is not None and high is not None and low > high:
        raise ValueError(f"{low_name} ({low}) exceeds {high_name} ({high}); swap them.")


def _validate_safe_name(kind: str, value: str) -> str:
    """Require a nonempty name of only ``[A-Za-z0-9_-]``.

    :param str kind: What the name names, for the error.
    :param str value: Candidate name.
    :raises ValueError: The name is empty or holds another character.
    :return str: The name, unchanged.
    """
    if not SAFE_NAME_PATTERN.fullmatch(value):
        raise ValueError(f"{kind} name {value!r} must be non-empty and [A-Za-z0-9_-] only.")
    return value


def _find_prefix_collisions(keys: set[str]) -> list[tuple[str, str]]:
    """Pair override keys where one is a strict dotted prefix of another.

    ``model`` collides with ``model.depth``; ``model.depths`` does not.

    :param set[str] keys: Dotted override keys.
    :return list[tuple[str, str]]: Sorted (parent, child) pairs.
    """
    collisions: list[tuple[str, str]] = []
    for key in keys:
        prefix = key
        while "." in prefix:
            prefix = prefix.rsplit(".", 1)[0]
            if prefix in keys:
                collisions.append((prefix, key))
    return sorted(collisions)
