"""YAML parse errors identify their source file and explain how to fix them."""

from pathlib import Path

import pytest

from phasesweep import load_experiment
from phasesweep.config.io import ConfigError


def test_yaml_error_names_the_file_and_explains_colon_text(tmp_path: Path) -> None:
    """A malformed free-text comment shows the real source and quoting advice."""
    path = tmp_path / "broken.yaml"
    path.write_text(
        "experiment: demo\nphases:\n  - name: p\n    comment: text: with colon\n", encoding="utf-8"
    )

    with pytest.raises(ConfigError) as caught:
        load_experiment(path)

    message = str(caught.value)
    assert str(path) in message
    assert "<unicode string>" not in message
    assert "line 4" in message
    assert "quote" in message.lower()


def test_yaml_error_gives_positions_but_never_the_source_lines(tmp_path: Path) -> None:
    """A syntax error beside a credential names each position and quotes no line of the file."""
    path = tmp_path / "secret.yaml"
    path.write_text(
        'experiment: demo\nenv:\n  WANDB_API_KEY: "sk-secret-333\ntrial_command: "echo {x}"\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as caught:
        load_experiment(path)

    message = str(caught.value)
    assert message == (
        f"{path}: while parsing a block mapping (line 3, column 3): expected <block end>, "
        "but found '<scalar>' (line 4, column 17)"
    )
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


def test_unprintable_character_is_placed_by_line_and_column(tmp_path: Path) -> None:
    """A control character, which PyYAML reports by stream offset, is placed like any other error."""
    path = tmp_path / "control.yaml"
    path.write_text('experiment: demo\nenv:\n  TOKEN: "sk-1\x07"\n', encoding="utf-8")

    with pytest.raises(ConfigError) as caught:
        load_experiment(path)

    assert str(caught.value) == (
        f"{path}: unacceptable character #x0007: special characters are not allowed "
        "(line 3, column 15)"
    )
