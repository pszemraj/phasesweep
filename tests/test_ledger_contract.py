"""Optuna storage construction belongs to the ledger boundary."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.contract


def test_storage_constructors_are_called_only_in_the_ledger_module() -> None:
    """Only the module that checks ownership opens Optuna storage."""
    package = Path(__file__).resolve().parents[1] / "src" / "phasesweep"
    ledger = package / "engine" / "ledger.py"
    constructors = {
        "create_study",
        "load_study",
        "delete_study",
        "copy_study",
        "get_all_study_names",
        "get_all_study_summaries",
        "get_storage",
        "InMemoryStorage",
        "JournalFileBackend",
        "JournalFileStorage",
        "JournalStorage",
        "Study",
    }
    misplaced = []
    for path in package.rglob("*.py"):
        nodes = tuple(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
        optuna_names = {
            alias.asname or alias.name.split(".")[0]
            for node in nodes
            if isinstance(node, ast.Import)
            for alias in node.names
            if alias.name.split(".")[0] == "optuna"
        }
        direct_names = {
            alias.asname or alias.name
            for node in nodes
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "optuna"
            for alias in node.names
            if alias.name in constructors
        }
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            target = ast.unparse(node.func).split(".")
            if path != ledger and (
                (len(target) == 1 and target[0] in direct_names)
                or (target[0] in optuna_names and target[-1] in constructors)
            ):
                misplaced.append((str(path.relative_to(package)), node.lineno))
    assert misplaced == []
