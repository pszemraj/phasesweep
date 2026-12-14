"""Strict YAML loading for phasesweep configs."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Hashable
from pathlib import Path

import yaml
from pydantic import ValidationError

from phasesweep.config.common import CONFIG_DIR_CONTEXT
from phasesweep.config.models import Experiment
from phasesweep.config.reference import loc_to_path
from phasesweep.runtime.terminal import command_line


class ConfigError(ValueError):
    """A source-labelled failure to read or parse experiment configuration."""


class _StrictMappingLoader(yaml.SafeLoader):
    """Load safe YAML while rejecting duplicate keys and non-UTF-8 strings."""


def _construct_mapping_strict(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Hashable, object]:
    """Construct a YAML mapping, rejecting unhashable or duplicate keys.

    :param yaml.SafeLoader loader: Active loader for nested values.
    :param yaml.MappingNode node: Mapping node to construct.
    :param bool deep: Whether to construct nested objects deeply.
    :raises yaml.constructor.ConstructorError: A key is unhashable or duplicated.
    :return dict[Hashable, object]: Constructed mapping.
    """
    literal_keys: set[object] = set()
    merge = object()
    for key_node, _ in node.value:
        key = (
            merge
            if key_node.tag == "tag:yaml.org,2002:merge"
            else loader.construct_object(key_node, deep=deep)
        )
        try:
            duplicate = key in literal_keys
            literal_keys.add(key)
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found unhashable key: {exc}",
                key_node.start_mark,
            ) from None
        if duplicate:
            shown = "'<<'" if key is merge else repr(key)
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {shown}",
                key_node.start_mark,
            )

    return yaml.constructor.SafeConstructor.construct_mapping(loader, node, deep=deep)


_StrictMappingLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_strict,
)


def _construct_str_strict(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> str:
    """Construct a YAML string that can be encoded as UTF-8.

    :param yaml.SafeLoader loader: Active YAML loader.
    :param yaml.ScalarNode node: String node to construct.
    :raises yaml.constructor.ConstructorError: The string contains a lone surrogate.
    :return str: Constructed UTF-8-compatible string.
    """
    value = yaml.constructor.SafeConstructor.construct_scalar(loader, node)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise yaml.constructor.ConstructorError(
            None,
            None,
            "found a string with a lone surrogate escape, which is not valid UTF-8 text",
            node.start_mark,
        ) from None
    return value


_StrictMappingLoader.add_constructor("tag:yaml.org,2002:str", _construct_str_strict)


def _unshared(value: object, ancestors: frozenset[int]) -> object:
    """Copy each mapping and sequence so no two positions in a parsed document hold one object.

    PyYAML builds an alias, and every value a merge key ``<<`` copies, as the anchored object
    itself, so a consumer that copies the config and edits one position would edit the other too.
    YAML means an alias as a repeat of the anchored values, which a copy at each position gives.
    A sequence or mapping that holds one of its own ancestors stays as written, so validation
    refuses that recursive value by its position.

    :param object value: Parsed YAML value.
    :param frozenset[int] ancestors: Identities of the containers enclosing ``value``.
    :return object: The value with fresh dicts and lists and the same keys and scalars.
    """
    if id(value) in ancestors:
        return value
    if isinstance(value, dict):
        inner = ancestors | {id(value)}
        return {key: _unshared(item, inner) for key, item in value.items()}
    if isinstance(value, list):
        inner = ancestors | {id(value)}
        return [_unshared(item, inner) for item in value]
    return value


def load_yaml_document(text: str) -> object:
    """Parse one safe YAML document with unique keys and UTF-8-compatible strings.

    Every config, snapshot and ``--set`` value is parsed here, so no two positions of a loaded
    config share a mutable object (:func:`_unshared`).

    :param str text: YAML document to parse.
    :raises yaml.YAMLError: Invalid YAML, duplicate keys, or non-UTF-8 strings.
    :return object: Parsed YAML value, with no mapping or sequence at two positions.
    """
    value: object = yaml.load(text, Loader=_StrictMappingLoader)
    return _unshared(value, frozenset())


def describe_yaml_error(exc: yaml.YAMLError, text: str) -> str:
    """Describe a YAML parse failure by its problem and the line and column of each mark.

    PyYAML's own text quotes the source lines around each mark, and a config line can hold a
    credential, so the description is built from the problem and positions alone.

    :param yaml.YAMLError exc: Failure raised by :func:`load_yaml_document`.
    :param str text: The document that failed, which places an unprintable character.
    :return str: ``context (line L, column C): problem (line L, column C)``, with quoting advice for an unquoted ``': '``; an unprintable character as its code and position; any other failure, which quotes no source line, keeps its own text.
    """
    if isinstance(exc, yaml.reader.ReaderError):
        # PyYAML stores the offending code point as an int for text input.
        position, code, reason = exc.position, exc.character, exc.reason
        if isinstance(position, int) and isinstance(code, int) and isinstance(reason, str):
            line = text.count("\n", 0, position)
            column = position - text.rfind("\n", 0, position) - 1
            return (
                f"unacceptable character #x{code:04x}: {reason} "
                f"(line {line + 1}, column {column + 1})"
            )
    if not isinstance(exc, yaml.MarkedYAMLError):
        return str(exc)
    problem_at = None if exc.problem_mark is None else _yaml_position(exc.problem_mark)
    parts: list[str] = []
    if exc.context:
        context_at = None if exc.context_mark is None else _yaml_position(exc.context_mark)
        # A context at the problem's own position is placed once, by the problem.
        shown = context_at not in (None, problem_at)
        parts.append(f"{exc.context} ({context_at})" if shown else exc.context)
    if exc.problem:
        parts.append(exc.problem if problem_at is None else f"{exc.problem} ({problem_at})")
    hint = (
        ". Quote text values containing ': ' with single or double quotes."
        if exc.problem == "mapping values are not allowed here"
        else ""
    )
    return ": ".join(parts) + hint


def _yaml_position(mark: yaml.Mark) -> str:
    """Name a YAML mark's one-based line and column.

    :param yaml.Mark mark: Position PyYAML recorded for a parse failure.
    :return str: ``line L, column C``.
    """
    return f"line {mark.line + 1}, column {mark.column + 1}"


def load_yaml_mapping(text: str, source: str | Path) -> dict[object, object]:
    """Parse YAML text whose top level must be a mapping.

    :param str text: YAML text to parse.
    :param str | Path source: Source label for errors.
    :raises ConfigError: Parsing fails or the top level is not a mapping.
    :return dict[object, object]: Parsed top-level mapping.
    """
    try:
        data = load_yaml_document(text)
    except yaml.YAMLError as exc:
        # The parser's own text is left off the chain too: it quotes the source lines.
        raise ConfigError(f"{source}: {describe_yaml_error(exc, text)}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: top level must be a mapping.")
    return data


def describe_validation_error(exc: ValidationError, *, hints: bool = True) -> str:
    """Render one ``location: message`` line per error, without library URLs.

    :param ValidationError exc: Model validation failure.
    :param bool hints: Append a backticked ``phasesweep explain KEY`` command for the first three distinct documented config keys; only an :class:`Experiment` failure has such keys.
    :return str: The error lines, then any hint lines.
    """
    lines: list[str] = []
    paths: list[str] = []
    for error in exc.errors(include_url=False):
        location = ".".join(str(part) for part in error["loc"])
        message = error["msg"].removeprefix("Value error, ")
        if error["type"] == "finite_number":
            message = f"must be finite; got {error['input']!r}"
        lines.append(f"{location}: {message}" if location else message)
        path = loc_to_path(error["loc"]) if hints else None
        if path is not None and path not in paths:
            paths.append(path)
    return "\n".join([*lines, *(f"see: `{command_line('explain', path)}`" for path in paths[:3])])


def load_experiment_bytes(
    data: bytes,
    source: str | Path = "<bytes>",
    *,
    config_dir: Path | None = None,
    edit: Callable[[dict[object, object]], None] | None = None,
) -> Experiment:
    """Parse and validate an already-read UTF-8 YAML snapshot.

    :param bytes data: Exact configuration bytes.
    :param str | Path source: Source label included in errors.
    :param Path | None config_dir: Absolute source directory for resolving relative workdir, storage, and execution.cwd paths; None keeps working-directory semantics.
    :param Callable[[dict[object, object]], None] | None edit: Edits the parsed mapping in place before the one validation, so a value the edit replaces is never validated.
    :raises ValueError: The supplied config directory is relative.
    :raises ConfigError: Invalid UTF-8, malformed YAML, duplicate keys, or a non-mapping root.
    :raises pydantic.ValidationError: Experiment model or cross-phase validation fails.
    :return Experiment: Validated experiment from exactly these bytes.
    """
    if config_dir is not None and not config_dir.is_absolute():
        raise ValueError(f"config_dir must be absolute; got {str(config_dir)!r}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{source}: config must be UTF-8 text: {exc}") from exc
    parsed = load_yaml_mapping(text, source)
    if edit is not None:
        edit(parsed)
    context = None if config_dir is None else {CONFIG_DIR_CONTEXT: config_dir}
    return Experiment.model_validate(parsed, context=context)


def load_experiment(
    path: str | Path, *, edit: Callable[[dict[object, object]], None] | None = None
) -> Experiment:
    """Read and validate experiment YAML, rejecting duplicate keys; relative paths resolve against the symlink-resolved file's directory.

    :param str | Path path: Experiment YAML file.
    :param Callable[[dict[object, object]], None] | None edit: Edits the parsed mapping in place before validation.
    :raises OSError: The file cannot be read.
    :raises ConfigError: Invalid YAML, duplicate keys, or a non-mapping root.
    :raises pydantic.ValidationError: Model or cross-phase validation fails.
    :return Experiment: Validated experiment.
    """
    path_obj = Path(path)
    return load_experiment_bytes(
        path_obj.read_bytes(), source=path_obj, config_dir=path_obj.resolve().parent, edit=edit
    )


def load_experiment_snapshot(
    path: Path, expected_sha256: str, *, source: str, config_dir: Path
) -> Experiment:
    """Read, verify, and parse one immutable experiment snapshot.

    :param Path path: Snapshot file to read.
    :param str expected_sha256: Digest recorded when the configuration was frozen.
    :param str source: Human-readable parser source label.
    :param Path config_dir: Absolute source directory for resolving relative config paths.
    :raises OSError: The snapshot cannot be read.
    :raises ValueError: Its digest or syntax is invalid, or ``config_dir`` is not absolute.
    :return Experiment: Verified experiment configuration from the hashed bytes.
    """
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("run snapshot hash mismatch")
    return load_experiment_bytes(data, source=source, config_dir=config_dir)
