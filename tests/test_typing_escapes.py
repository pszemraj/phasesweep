"""The typing-escapes hook flags Any, typing.cast and type: ignore anywhere in a checked file."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_typing_escapes.py"


def _load_checker() -> ModuleType:
    """Import the hook script, which lives outside any package.

    :raises ImportError: The script cannot be loaded.
    :return ModuleType: The loaded script module.
    """
    spec = importlib.util.spec_from_file_location("check_typing_escapes", SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("def f(x: Any) -> None: ...\n", [(1, "Any")], id="annotation"),
        pytest.param("x: dict[str, Any] = {}\n", [(1, "Any")], id="subscript"),
        pytest.param("import typing\nx: typing.Any = 1\n", [(2, "Any")], id="typing-attribute"),
        pytest.param("y = cast(int, x)\n", [(1, "typing.cast")], id="cast"),
        pytest.param(
            "import typing\ny = typing.cast(int, x)\n", [(2, "typing.cast")], id="qualified-cast"
        ),
        pytest.param(
            "y = f()  # type: ignore[attr-defined]\n", [(1, "# type: ignore")], id="ignore"
        ),
        pytest.param(
            'def f(x):\n    """Doc.\n\n    :param Any x: Value.\n    """\n',
            [(4, "Any in a docstring type")],
            id="docstring-param",
        ),
        pytest.param(
            'def f():\n    """Doc.\n\n    :return dict[str, Any]: Value.\n    """\n',
            [(4, "Any in a docstring type")],
            id="docstring-return",
        ),
        pytest.param("from typing import Any\n", [], id="import-alone"),
        pytest.param('"""Any value works here."""\n', [], id="prose"),
        pytest.param('y = "# type: ignore"\n', [], id="ignore-inside-string"),
        pytest.param("x: int = 1\n", [], id="clean"),
    ],
)
def test_find_escapes_flags_each_escape(source: str, expected: list[tuple[int, str]]) -> None:
    """Every escape is found by kind and line; prose, imports and strings are not escapes."""
    assert checker.find_escapes(source) == expected


def test_hook_refuses_every_escape_in_a_file_and_passes_a_clean_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole of each given file decides the outcome; each escape is named by file and line."""
    clean = tmp_path / "clean.py"
    clean.write_text("def g(y: int) -> None: ...\n")
    dirty = tmp_path / "dirty.py"
    dirty.write_text("def f(x: Any) -> None: ...\ndef g(y: dict[str, Any]) -> None: ...\n")

    assert checker.main([str(clean)]) == 0
    assert capsys.readouterr().err == ""

    assert checker.main([str(clean), str(dirty)]) == 1
    refused = capsys.readouterr().err
    assert f"{dirty}:1: Any" in refused
    assert f"{dirty}:2: Any" in refused
    assert str(clean) not in refused
    assert "TypedDict" in refused
