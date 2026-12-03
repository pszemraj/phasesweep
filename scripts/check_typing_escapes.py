"""Refuse typing escapes anywhere in the src/ and tests/ Python files it is given.

``Any`` says nothing about a value, ``typing.cast`` asserts a type without
checking it, and ``# type: ignore`` silences the checker. None of them may
appear in ``src/`` or ``tests/``; the word in prose or inside a string is not
an escape.

Run by the ``typing-escapes`` pre-commit hook, which passes the staged
``src/`` and ``tests/`` Python files, or every one of them under
``--all-files``.
"""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from collections.abc import Sequence
from pathlib import Path

REMEDY = (
    "Narrow with isinstance and raise on the impossible branch, give a known shape a "
    "TypedDict, describe an external API with a Protocol, use JsonValue/JsonObject from "
    "phasesweep.runtime.json for open JSON, or object for a truly opaque value."
)

_DOC_TYPE = re.compile(r"^\s*:(?:param|return|rtype|type|var|ivar|cvar)\b([^:]*)")
_ANY_WORD = re.compile(r"\bAny\b")
_TYPE_IGNORE = re.compile(r"#\s*type:\s*ignore")


def _is_typing_name(node: ast.expr, name: str) -> bool:
    """Return whether ``node`` is ``name`` or ``typing.name``-style attribute access.

    :param ast.expr node: Expression to inspect.
    :param str name: Bare name to match, such as ``Any`` or ``cast``.
    :return bool: Whether the expression refers to that name.
    """
    if isinstance(node, ast.Name):
        return node.id == name
    return isinstance(node, ast.Attribute) and node.attr == name


def find_escapes(source: str) -> list[tuple[int, str]]:
    """Find every typing escape in one Python source.

    Imports are not flagged: an import only matters through a use, and every
    use is flagged. Each check runs only on text that contains what it looks
    for, so a whole-tree run parses the few files that mention one.

    :param str source: Full text of the file.
    :raises SyntaxError: ``source`` mentions an escape and is not valid Python.
    :return list[tuple[int, str]]: ``(line, problem)`` pairs in line order.
    """
    found: set[tuple[int, str]] = set()
    if "Any" in source or "cast" in source:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and _is_typing_name(node.func, "cast"):
                found.add((node.lineno, "typing.cast"))
            elif (
                isinstance(node, ast.Name | ast.Attribute)
                and not isinstance(node.ctx, ast.Store)
                and _is_typing_name(node, "Any")
            ):
                found.add((node.lineno, "Any"))
    if _TYPE_IGNORE.search(source):
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT and _TYPE_IGNORE.search(token.string):
                found.add((token.start[0], "# type: ignore"))
    if "Any" in source:
        for number, line in enumerate(source.splitlines(), start=1):
            doc_type = _DOC_TYPE.match(line)
            if doc_type is not None and _ANY_WORD.search(doc_type.group(1)):
                found.add((number, "Any in a docstring type"))
    return sorted(found)


def main(paths: Sequence[str]) -> int:
    """Check each given file and report every escape in it.

    :param Sequence[str] paths: Python files to check.
    :return int: 0 when no file carries an escape, otherwise 1.
    """
    problems = [
        f"{path}:{line}: {what}"
        for path in paths
        for line, what in find_escapes(Path(path).read_text(encoding="utf-8"))
    ]
    if not problems:
        return 0
    print("check_typing_escapes: typing escapes in src/ and tests/:", file=sys.stderr)
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    print(REMEDY, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
