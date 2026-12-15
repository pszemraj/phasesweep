"""Apply CLI ``--set KEY=VALUE`` assignments to a raw config mapping before validation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import yaml
from pydantic import ValidationError

from phasesweep.config.io import describe_yaml_error, load_yaml_document
from phasesweep.config.reference import pin_documentation_links
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam
from phasesweep.runtime.json import json_value
from phasesweep.runtime.terminal import shell_word

SET_SYNTAX = pin_documentation_links(
    "Syntax: https://github.com/pszemraj/phasesweep/blob/main/docs/config.md#run-time-overrides"
)

_INDEX = re.compile(r"[0-9]+")
_SHOWN_LIMIT = 100
_NAME_END = ".[]="

#: Phase maps keyed by whole dotted trainer keys, such as ``optimizer.lr``. A dotted step that
#: creates a key in one would split such a key into nested mappings.
_TRAINER_KEYED = frozenset({"fixed_overrides", "search_space"})

#: Fields of a ``search_space`` parameter, which follow its trainer key in a ``--set`` path.
_SEARCH_FIELDS = frozenset(
    name for model in (FloatParam, IntParam, CategoricalParam) for name in model.model_fields
)

Location = tuple[str | int, ...]


class SetPathError(ValueError):
    """A ``--set`` assignment that cannot be parsed or cannot address the config."""


@dataclass(frozen=True)
class CreatedKey:
    """A mapping key an assignment added to the config.

    :param str setting: The assignment as the user wrote it.
    :param str written: The key path up to and including the new key, as written.
    :param Location location: The same position as a validation error ``loc``.
    """

    setting: str
    written: str
    location: Location


@dataclass(frozen=True)
class _Segment:
    """One step of a ``--set`` key: a dotted name or a bracketed selector.

    :param str name: The name, index text or bracket contents with escapes resolved.
    :param bool bracketed: Whether it was written as ``[...]``.
    :param str text: The step as written, brackets included.
    :param int end: Offset in the key just past this step.
    """

    name: str
    bracketed: bool
    text: str
    end: int


def apply_set(payload: dict[object, object], setting: str) -> CreatedKey | None:
    """Assign one ``KEY=VALUE`` setting by editing the parsed mapping in place.

    :param dict[object, object] payload: Parsed config mapping to edit, in which no two positions share a mapping or list (:func:`phasesweep.config.io.load_yaml_document`). Absent mapping keys can be created, and list positions must already exist.
    :param str setting: ``KEY=VALUE`` with a YAML ``VALUE``.
    :raises SetPathError: The key is malformed or does not address the payload, the value is not valid YAML, or a dotted step would split a trainer key in a phase's ``fixed_overrides`` or ``search_space``.
    :return CreatedKey | None: The first mapping key this assignment created, so a later validation error there can name the setting.
    """
    segments, raw = _parse_key(setting)
    try:
        value = json_value(load_yaml_document(raw))
    except yaml.YAMLError as exc:
        raise SetPathError(
            f"{_shown(setting)}: the value is not valid YAML: {describe_yaml_error(exc, raw)}"
        ) from None
    except ValueError as exc:
        raise SetPathError(f"{_shown(setting)}: the value is not valid YAML: {exc}") from exc
    key = setting[: segments[-1].end]
    container: object = payload
    location: list[str | int] = []
    created: CreatedKey | None = None
    before = 0
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        prefix = key[:before]
        if isinstance(container, dict):
            name = segment.name
            if name not in container:
                keyed = _trainer_keyed_map(location)
                if keyed is not None and not last and not segment.bracketed:
                    _check_trainer_key(setting, segments, index, container, keyed)
                container[name] = {}
                if created is None:
                    created = CreatedKey(setting, key[: segment.end], (*location, name))
            if last:
                container[name] = value
            else:
                location.append(name)
                container = container[name]
        elif isinstance(container, list):
            position = _list_position(setting, segment, prefix, container)
            if last:
                container[position] = value
            else:
                location.append(position)
                container = container[position]
        else:
            kind = "null" if container is None else type(container).__name__
            raise _path_error(
                setting,
                f"segment {segment.text!r} cannot descend into the {kind} value at {prefix!r}",
            )
        before = segment.end
    return created


def created_key_notes(exc: ValidationError, created: Sequence[CreatedKey]) -> list[str]:
    """Name the assignments that created a key where validation failed.

    :param ValidationError exc: Validation failure of the derived config.
    :param Sequence[CreatedKey] created: Keys the run's assignments created.
    :return list[str]: One note per assignment whose new key holds or contains an error.
    """
    notes: list[str] = []
    for error in exc.errors(include_input=False):
        for key in created:
            if _at_or_below(error["loc"], key.location):
                note = (
                    f"note: --set {_shown(key.setting)} created {key.written!r} (the config "
                    "had no such key), and validation failed at or below it."
                )
                if note not in notes:
                    notes.append(note)
    return notes


def _at_or_below(loc: Location, location: Location) -> bool:
    """Report whether an error ``loc`` is the given position or lies beneath it, skipping pydantic union tags once the path has started.

    :param Location loc: Validation error location, including any union tags.
    :param Location location: Created config key's location without union tags.
    :return bool: Whether the error belongs to the created key or one of its descendants.
    """
    matched = 0
    for part in loc:
        if matched == len(location):
            return True
        if part == location[matched]:
            matched += 1
        elif matched == 0 or not isinstance(part, str):
            return False
    return matched == len(location)


def _parse_key(setting: str) -> tuple[list[_Segment], str]:
    """Split ``KEY=VALUE`` into key segments and the raw value text.

    :param str setting: Assignment containing a path and YAML value separated by equals.
    :raises SetPathError: The assignment lacks a key/value separator or has malformed selectors.
    :return tuple[list[_Segment], str]: Parsed path segments and the unparsed value.
    """
    segments: list[_Segment] = []
    pos = 0
    expect_name = True
    while pos < len(setting):
        char = setting[pos]
        if char == "=":
            break
        if char == "[":
            if expect_name:
                raise _path_error(setting, f"the '[' at offset {pos} has no name before it")
            end, name = _read_bracket(setting, pos)
            segments.append(_Segment(name, True, setting[pos:end], end))
            pos = end
        elif char == ".":
            if expect_name:
                raise _path_error(setting, f"empty path segment before the '.' at offset {pos}")
            expect_name = True
            pos += 1
        elif char == "]":
            raise _path_error(setting, f"unmatched ']' at offset {pos}")
        else:
            if not expect_name:
                raise _path_error(setting, f"{char!r} at offset {pos} must follow a '.'")
            end = pos
            while end < len(setting) and setting[end] not in _NAME_END:
                end += 1
            segments.append(_Segment(setting[pos:end], False, setting[pos:end], end))
            expect_name = False
            pos = end
    else:
        raise _path_error(setting, "expected KEY=VALUE")
    if not segments:
        raise _path_error(setting, "expected KEY=VALUE with a nonempty KEY")
    if expect_name:
        raise _path_error(setting, "empty path segment: the key ends with a '.'")
    return segments, setting[pos + 1 :]


def _read_bracket(setting: str, start: int) -> tuple[int, str]:
    """Read ``[...]`` from ``start`` and resolve escapes in its contents.

    :param str setting: Assignment containing the bracketed selector.
    :param int start: Offset of its opening bracket.
    :raises SetPathError: The selector has no closing bracket.
    :return tuple[int, str]: Offset after the closing bracket and the unescaped selector.
    """
    chars: list[str] = []
    pos = start + 1
    while pos < len(setting):
        char = setting[pos]
        if char == "\\" and setting[pos + 1 : pos + 2] in ("\\", "]"):
            chars.append(setting[pos + 1])
            pos += 2
        elif char == "]":
            return pos + 1, "".join(chars)
        else:
            chars.append(char)
            pos += 1
    raise _path_error(setting, f"the '[' at offset {start} has no closing ']'")


def _list_position(setting: str, segment: _Segment, prefix: str, items: list[object]) -> int:
    """Resolve an index or, for a bracketed name, the element whose ``name`` matches.

    :param str setting: Original assignment used to label path errors.
    :param _Segment segment: Numeric index or bracketed name to resolve.
    :param str prefix: Path identifying the list in an error message.
    :param list[object] items: Existing list elements; resolution never extends the list.
    :raises SetPathError: The index is out of range or the name does not identify exactly one element.
    :return int: Zero-based position of the selected element.
    """
    if _INDEX.fullmatch(segment.name):
        position = int(segment.name)
        if position >= len(items):
            size = f"has {len(items)} elements" if items else "is empty"
            raise _path_error(
                setting,
                f"segment {segment.text!r}: index {position} is out of range; {prefix!r} {size}",
            )
        return position
    if not segment.bracketed:
        raise _path_error(
            setting,
            f"segment {segment.text!r} is not a list index after {prefix!r}; "
            f"select an element by its name with [NAME]",
        )
    names = [item.get("name") if isinstance(item, dict) else None for item in items]
    matches = [i for i, name in enumerate(names) if name == segment.name]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise _path_error(
            setting,
            f"segment {segment.text!r}: {len(matches)} elements of {prefix!r} are named "
            f"{segment.name!r}; use an index",
        )
    known = ", ".join(name for name in names if isinstance(name, str)) or "none"
    raise _path_error(
        setting,
        f"segment {segment.text!r}: no element of {prefix!r} is named {segment.name!r}; "
        f"names: {known}",
    )


def _trainer_keyed_map(location: Sequence[str | int]) -> str | None:
    """Name the phase map at ``location`` when its keys are whole dotted trainer keys.

    :param Sequence[str | int] location: Config position of a mapping about to gain a key.
    :return str | None: ``fixed_overrides`` or ``search_space``, else None.
    """
    if len(location) != 3 or location[0] != "phases" or not isinstance(location[1], int):
        return None
    field = location[2]
    return field if isinstance(field, str) and field in _TRAINER_KEYED else None


def _check_trainer_key(
    setting: str,
    segments: Sequence[_Segment],
    start: int,
    mapping: dict[object, object],
    keyed: str,
) -> None:
    """Refuse dotted steps that would split one trainer key into nested mappings of a phase map.

    Split in ``fixed_overrides``, ``optimizer.weight_decay`` would become a key ``optimizer``
    whose mapping replaces the trainer's whole ``optimizer``. The trainer key is the longest run
    of steps naming a key ``mapping`` has, else every step but a trailing parameter field in
    ``search_space``, else every step; a single step is not split.

    :param str setting: The assignment as written.
    :param Sequence[_Segment] segments: Its parsed key.
    :param int start: Index of the unbracketed step that would create a key in ``mapping``.
    :param dict[object, object] mapping: The phase's ``fixed_overrides`` or ``search_space``.
    :param str keyed: Which of the two ``mapping`` is.
    :raises SetPathError: The steps split a trainer key; the message gives the bracket form.
    """
    rest = segments[start:]
    names = [segment.name for segment in rest]
    count = next(
        (size for size in range(len(names), 1, -1) if ".".join(names[:size]) in mapping), None
    )
    if count is None:
        trailing_field = (
            keyed == "search_space" and not rest[-1].bracketed and names[-1] in _SEARCH_FIELDS
        )
        count = len(names) - 1 if trailing_field else len(names)
    if count < 2:
        return
    key = setting[: segments[-1].end]
    trainer_key = ".".join(names[:count])
    escaped = trainer_key.replace("\\", "\\\\").replace("]", "\\]")
    corrected = f"{key[: segments[start - 1].end]}[{escaped}]{key[rest[count - 1].end :]}"
    added = (
        f"the key {names[0]!r} holding a mapping that replaces the trainer's whole {names[0]!r}"
        if keyed == "fixed_overrides"
        else f"a parameter for the trainer key {names[0]!r}"
    )
    raise _path_error(
        setting,
        f"{keyed} takes whole trainer keys, so the dots would add {added}; write "
        f"{trainer_key!r} in brackets: --set {shell_word(f'{corrected}=VALUE')}",
    )


def _path_error(setting: str, problem: str) -> SetPathError:
    """Build a path error that quotes the assignment key and points at the accepted syntax.

    :param str setting: Assignment whose value is omitted from the message.
    :param str problem: Explanation of the invalid path.
    :return SetPathError: Error containing the bounded key, problem and syntax pointer.
    """
    return SetPathError(f"{_shown(setting)}: {problem}. {SET_SYNTAX}")


def _shown(setting: str) -> str:
    """Quote an assignment's key for a message, shortening a long one and never showing the value, which can hold a credential.

    :param str setting: Assignment whose key should be displayed.
    :return str: Repr-quoted key truncated to the display limit, ending at the first ``=`` outside ``[...]`` (the first ``=`` when a ``[`` never closes).
    """
    key = setting.partition("=")[0]
    pos, inside = 0, False
    while pos < len(setting):
        char = setting[pos]
        if inside and char == "\\":
            pos += 1
        elif char == "[" or char == "]":
            inside = char == "["
        elif char == "=" and not inside:
            key = setting[:pos]
            break
        pos += 1
    if len(key) > _SHOWN_LIMIT:
        key = f"{key[:_SHOWN_LIMIT]}..."
    return repr(key)
