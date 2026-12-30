"""JSON parsing shared by trainer evidence and runtime state."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Mapping
from typing import TYPE_CHECKING, NoReturn, TypeAlias, TypeVar

from phasesweep.errors import format_mismatch

if TYPE_CHECKING:
    from pydantic import BaseModel

JsonValue: TypeAlias = "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]"
"""Every value the JSON data model can carry, for payloads whose keys are open."""

JsonObject: TypeAlias = dict[str, JsonValue]
"""A JSON object: string keys over :data:`JsonValue`."""

T = TypeVar("T", bound=str | int | float | None)


def nonempty_text(value: object, *, label: str) -> str:
    """Require a nonempty string.

    :param object value: Candidate string.
    :param str label: Field name used in the refusal.
    :raises ValueError: The value is not a nonempty string.
    :return str: The supplied string, unchanged.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string.")
    return value


class NonFiniteJsonConstantError(ValueError):
    """Raised when a JSON document holds ``NaN``, ``Infinity`` or ``-Infinity``."""

    def __init__(self, constant: str) -> None:
        """Record the refused token, so a reader can say what the file holds.

        :param str constant: The token as the document writes it.
        """
        super().__init__(f"non-standard JSON constant {constant!r}")
        self.constant = constant


def _reject_constant(value: str) -> NoReturn:
    """Reject the non-standard constants Python's ``json.dumps`` writes for non-finite floats.

    :param str value: The token the decoder met.
    :raises NonFiniteJsonConstantError: Always.
    """
    raise NonFiniteJsonConstantError(value)


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    """Build an object with unique member names.

    :param list[tuple[str, JsonValue]] pairs: Decoded JSON members in source order.
    :raises ValueError: A member name occurs more than once.
    :return JsonObject: A mapping of the supplied member names to their values.
    """
    result: JsonObject = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> JsonValue:
    """Parse JSON with unique keys, rejecting Infinity, -Infinity and NaN.

    :param str text: JSON document to decode.
    :raises json.JSONDecodeError: The document has invalid JSON syntax.
    :raises NonFiniteJsonConstantError: A nonstandard numeric constant occurs.
    :raises ValueError: An object has duplicate keys.
    :return JsonValue: The decoded JSON value.
    """
    decoded: object = json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    return json_value(decoded)


def trainer_json_loads(text: str) -> JsonValue:
    """Read trainer metrics, whose writers may emit NaN and infinities in unused fields.

    :param str text: JSON evidence supplied by a trainer.
    :raises ValueError: The document is malformed or a member name occurs more than once.
    :return JsonValue: Decoded evidence whose selected values still need validation.
    """
    decoded: object = json.loads(text, object_pairs_hook=_unique_object)
    return json_value(decoded)


def number_or_none(
    value: object, *, nonnegative: bool = False, real_scalar: bool = False
) -> int | float | None:
    """Read a non-boolean number from JSON or a trainer's real scalar.

    :param object value: Candidate number.
    :param bool nonnegative: Require finite, nonnegative quantities and keep exact counts.
    :param bool real_scalar: Accept Python and NumPy real scalars, preserving integral values.
    :return int | float | None: A float by default, an integer where preserved, or None on failure.
    """
    if isinstance(value, bool):
        return None
    if not isinstance(value, int | float) and not (real_scalar and isinstance(value, numbers.Real)):
        return None
    try:
        if (real_scalar or nonnegative) and isinstance(value, numbers.Integral):
            number: int | float = int(value)
        else:
            number = float(value)
        if nonnegative and (not math.isfinite(number) or number < 0):
            return None
        return number
    except OverflowError:
        return None


def json_float(value: object, *, label: str, finite: bool = False) -> float:
    """Read a required JSON number as a float.

    :param object value: JSON scalar value to coerce.
    :param str label: Key or metric the value came from, for the message.
    :param bool finite: Reject NaN and infinities, defaults to False.
    :raises ValueError: The value is not a representable number or fails the finiteness check.
    :return float: The value as a float.
    """
    number = number_or_none(value)
    if finite and (number is None or not math.isfinite(number)):
        raise ValueError(f"{label} is not a finite number")
    if number is None:
        raise ValueError(f"{label!r} is not a number ({type(value).__name__}).")
    return number


def json_value(value: object) -> JsonValue:
    """Rebuild decoded JSON containers with narrowed types.

    :param object value: Decoded value whose containers need narrowing.
    :raises ValueError: An object key is not a string or a value is outside the JSON model.
    :return JsonValue: The scalar or recursively rebuilt JSON container.
    """
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        narrowed: JsonObject = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"JSON object keys must be strings, not {type(key).__name__}.")
            narrowed[key] = json_value(item)
        return narrowed
    raise ValueError(f"unsupported type {type(value).__name__}.")


def json_object(value: object) -> JsonObject:
    """Narrow a decoded JSON object.

    :param object value: Decoded value expected to be an object.
    :raises ValueError: The value is not an object or contains unsupported keys or values.
    :return JsonObject: The recursively narrowed object.
    """
    narrowed = json_value(value)
    if not isinstance(narrowed, dict):
        raise ValueError(f"Expected a JSON object, not {type(value).__name__}.")
    return narrowed


class RecordFormatError(ValueError):
    """Raised when a record's ``schema_version`` is not the version this PhaseSweep reads."""


def versioned_object(value: object, *, record: str, version: int) -> JsonObject:
    """Narrow a decoded record whose ``schema_version`` must be ``version``.

    :param object value: Decoded JSON or YAML value.
    :param str record: What the record is, as the subject of the message.
    :param int version: The format version this PhaseSweep reads.
    :raises RecordFormatError: The version is another integer, so another PhaseSweep wrote it.
    :raises ValueError: The value is not a JSON object, or its version is missing or not an
        integer, so the record is damaged.
    :return JsonObject: The narrowed record.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{record} is not a JSON object")
    if "schema_version" not in value:
        raise ValueError(f"{record} is malformed: it has no schema_version")
    found = value["schema_version"]
    if type(found) is not int:
        raise ValueError(f"{record} is malformed: its schema_version {found!r} is not an integer")
    if found != version:
        raise RecordFormatError(f"{record} {format_mismatch(found, version)}")
    return json_object(value)


def canonical_json_sha256(value: object) -> str:
    """Hash a value's sorted-key, compact JSON, the form every recorded identity digest uses.

    Stored fingerprints, study names and lock names hold these digests, so the encoding is fixed.

    :param object value: JSON value; anything else is hashed as its ``str()``.
    :return str: 64-character hexadecimal digest.
    """
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def json_text(value: object, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize a record the way PhaseSweep writes its JSON files: strict JSON and a final newline.

    :param object value: JSON value.
    :param int | None indent: Spaces per nesting level, or None for one line.
    :param bool sort_keys: Sort object keys; the MCP state files keep their insertion order.
    :raises ValueError: A number is NaN or infinite, which strict readers refuse.
    :return str: The file's text.
    """
    return json.dumps(value, indent=indent, sort_keys=sort_keys, allow_nan=False) + "\n"


def dump_json(model: BaseModel) -> JsonObject:
    """Dump a Pydantic model's fields as a JSON-mode object.

    :param BaseModel model: Model to serialize.
    :raises ValueError: The serialized value is not a JSON object.
    :return JsonObject: The model's JSON-mode fields.
    """
    dumped: object = model.model_dump(mode="json")
    return json_object(dumped)


def json_path(value: object, *keys: str) -> object:
    """Follow member names through nested objects, as chained subscripts do.

    :param object value: Decoded object at the start of the path.
    :param str keys: Member names, outermost first.
    :raises KeyError: A member on the path is absent.
    :raises TypeError: A value on the path is not an object.
    :return object: The value at the end of the path, unchanged and uncopied.
    """
    for key in keys:
        if not isinstance(value, Mapping):
            raise TypeError(f"{type(value).__name__!r} object is not subscriptable by {key!r}")
        value = value[key]
    return value


def json_required(value: object, *kinds: type[T], label: str) -> T:
    """Require a decoded value of one of ``kinds``, booleans excluded, and return it unchanged.

    :param object value: Decoded JSON value, such as ``record[key]``.
    :param type[T] kinds: Accepted types; ``int, float`` keeps an integer exact.
    :param str label: Member name or path, for the message.
    :raises ValueError: The value has another type.
    :return T: The value.
    """
    if isinstance(value, bool) or not isinstance(value, kinds):
        names = " or ".join("null" if kind is type(None) else kind.__name__ for kind in kinds)
        raise ValueError(f"JSON member {label!r} must be {names}, not {type(value).__name__}.")
    return value


def json_map(value: object, *kinds: type[T]) -> dict[str, T] | None:
    """Copy a string-keyed object whose values all have one of ``kinds``, booleans excluded.

    :param object value: Candidate object.
    :param type[T] kinds: Accepted value types.
    :return dict[str, T] | None: The copy, or None for another shape.
    """
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        return None
    items = json_list(list(value.values()), *kinds)
    return None if items is None else dict(zip(value, items, strict=True))


def json_list(value: object, *kinds: type[T]) -> list[T] | None:
    """Copy a list whose items all have one of ``kinds``, booleans excluded.

    :param object value: Candidate list.
    :param type[T] kinds: Accepted item types.
    :return list[T] | None: The copy, or None for another shape.
    """
    if not isinstance(value, list):
        return None
    items: list[T] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, kinds):
            return None
        items.append(item)
    return items
