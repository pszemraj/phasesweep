"""``phasesweep explain``: the configuration reference one key at a time."""

from __future__ import annotations

import shlex

import pytest
from click.testing import CliRunner

import phasesweep.config.reference as reference
from phasesweep.cli import cli as cli_main
from phasesweep.config.reference import (
    first_sentence,
    lookup,
    packaged_reference,
    plain_path,
    reference_notes,
    top_level_entries,
)
from phasesweep.mcp.tools import PhaseSweepMCP
from phasesweep.runtime.terminal import command_line
from tests.conftest import invoke_cli, invoke_cli_boundary, terminal_stream


def _explain(*args: str) -> tuple[int, str, str]:
    """Run ``phasesweep explain`` and capture its streams.

    :param str args: Arguments after the command name.
    :return tuple[int, str, str]: Exit code, stdout and stderr.
    """
    runner = CliRunner()
    if hasattr(runner, "mix_stderr"):
        runner.mix_stderr = False
    result = runner.invoke(cli_main, ["explain", *args], terminal_width=120)
    return result.exit_code, result.stdout, result.stderr


@pytest.mark.parametrize(
    ("version", "editable", "ref"),
    [
        ("0.3.11", False, "v0.3.11"),
        ("0.3.12.dev4+g123abcd.d20261023", False, "main"),
        ("0.3.13.dev0", False, "main"),
        ("0.0.0+unknown", False, "main"),
        ("0.3.11", True, "main"),
    ],
)
def test_explain_links_pin_installed_release_or_source_revision(
    monkeypatch: pytest.MonkeyPatch, version: str, editable: bool, ref: str
) -> None:
    """Release help pins its tag; development and editable installs use main."""
    with monkeypatch.context() as patch:
        patch.setattr(reference, "__version__", version)
        patch.setattr(reference, "_editable_install", lambda: editable)
        reference.packaged_reference.cache_clear()
        try:
            code, out, err = _explain("metric.extractor")
            assert code == 0 and not err
            assert f"https://github.com/pszemraj/phasesweep/blob/{ref}/docs/mlflow.md#" in out
            assert "See: docs/" not in out
        finally:
            reference.packaged_reference.cache_clear()


def test_explain_mlflow_mode_gives_the_native_environment_contract() -> None:
    """Managed-mode help keeps every log in the supplied native run."""
    code, out, err = _explain("mlflow.run_mode")
    assert code == 0 and not err
    assert "first mlflow.start_run() or mlflow.log_* resumes it" in out
    assert "mlflow.active_run().info.run_id" in out
    assert "mlflow.start_run(run_id=...)" in out
    assert "Do not call mlflow.set_experiment() with another name" in out


def test_explain_without_a_key_lists_each_section_and_top_level_key() -> None:
    """Every top-level key appears once under its section, with signature, summary and count."""
    code, out, err = _explain()
    assert code == 0
    assert err == ""
    lines = out.splitlines()
    for entry in top_level_entries():
        rows = [line for line in lines if line.startswith(f"  {entry.path} ")]
        assert len(rows) == 1, entry.path
        assert entry.signature in rows[0]
        assert lines.index(entry.section) < lines.index(rows[0])
    phases = next(line for line in lines if line.startswith("  phases "))
    assert "list[object] (required)" in phases
    assert "Ordered list of phase objects" in phases
    assert phases.endswith("sub-keys)")
    storage = next(line for line in lines if line.startswith("  storage "))
    assert "sub-key" not in storage
    assert "phasesweep explain 'phases[].sampler'" in out
    assert out.rstrip("\n").endswith("phasesweep explain --notes")
    assert "config_reference.yaml" not in out


@pytest.mark.parametrize("columns", [80, 60])
@pytest.mark.parametrize("key", [None, "phases"])
def test_explain_index_fits_the_terminal_and_keeps_every_key_and_signature(
    monkeypatch: pytest.MonkeyPatch, columns: int, key: str | None
) -> None:
    """On a terminal the index fits its width, cutting only summaries; redirected, it keeps 72-column summaries.

    A key and signature wider than the line overrun it whole, and a URL stays whole.
    """
    argv = ["explain"] if key is None else ["explain", key]
    if key is None:
        entries = top_level_entries()
        heads = {entry.path: f"  {entry.path} " for entry in entries}
    else:
        entries = tuple(entry for entry in lookup(key) if plain_path(entry.path).count(".") == 1)
        heads = {entry.path: f"{entry.path}: {entry.signature}" for entry in entries}
    redirected = invoke_cli(argv).output.splitlines()
    for entry in entries:
        assert any(first_sentence(entry, 72) in line for line in redirected), entry.path

    with terminal_stream("stdout", columns) as terminal:
        assert invoke_cli_boundary(argv, monkeypatch) == 0

    lines = terminal.text.splitlines()
    for entry in entries:
        (row,) = [line for line in lines if line.startswith(heads[entry.path])]
        assert entry.signature in row, entry.path
    for line in lines:
        whole = "https://" in line or any(
            line.startswith(heads[entry.path]) and line.endswith(entry.signature)
            for entry in entries
        )
        assert len(line) <= columns or whole, line


def test_explain_notes_prints_the_general_notes_and_not_the_title() -> None:
    """``--notes`` prints the header block that applies to every key, one line per note."""
    code, out, err = _explain("--notes")
    assert code == 0
    assert err == ""
    assert out.splitlines() == list(reference_notes())
    assert "Paths: a relative workdir" in out
    assert "YAML scalars follow PyYAML" in out
    assert "docs/runtime.md#environment-variables" in out
    for title_line in ("does not load", "signature form", "parsed by", "tests/"):
        assert title_line not in out


def test_explain_a_subtree_prints_each_entry_with_indented_comments() -> None:
    """The key and every key below it print as ``path: signature`` plus indented comments."""
    code, out, err = _explain("phases[].sampler")
    assert code == 0
    assert err == ""
    blocks = out.rstrip("\n").split("\n\n")
    expected = [
        entry for entry in packaged_reference().entries if entry.path.startswith("phases[].sampler")
    ]
    heads = [
        "\n".join([f"{rules.title}:", *(f"  {line}" for line in rules.lines)])
        for rules in packaged_reference().rules_for(expected)
    ]
    assert heads and heads[0].startswith("Section Phases:\n")
    assert blocks[: len(heads)] == heads
    blocks = blocks[len(heads) :]
    assert len(blocks) == len(expected) >= 2
    first = blocks[0].splitlines()
    assert first[0] == f"phases[].sampler: {expected[0].signature}"
    assert first[1:] == [f"  {comment}" for comment in expected[0].comments]
    assert blocks[1].startswith("phases[].sampler.type: ")


def test_explain_a_variant_field_prints_its_variant_entry_above_it() -> None:
    """A field of a variant shows that variant's ``type`` entry, which holds its requirements, once per variant."""
    code, out, err = _explain("phases[].gates[].metrics")

    assert code == 0 and not err
    blocks = out.rstrip("\n").split("\n\n")
    assert len(blocks) == 3
    assert blocks[1].startswith(
        'phases[].gates[][type=mlflow_required].type: "mlflow_required" (required)\n'
    )
    assert "Requires: the mlflow block, and at least one name across metrics" in blocks[1]
    assert blocks[2].startswith("phases[].gates[][type=mlflow_required].metrics: ")
    entries = PhaseSweepMCP.explain_config("phases[].gates[].metrics")["entries"]
    assert isinstance(entries, list)
    assert [entry["path"] for entry in entries if isinstance(entry, dict)] == [
        "phases[].gates[][type=mlflow_required].type",
        "phases[].gates[][type=mlflow_required].metrics",
    ]

    paths = [line.split(": ", 1)[0] for line in _explain("phases[].gates[].path")[1].splitlines()]
    fields = [path for path in paths if path.endswith("].path")]
    assert len(fields) >= 2
    assert [path for path in paths if path.endswith("].type")] == [
        path.removesuffix(".path") + ".type" for path in fields
    ]
    assert paths.index(fields[0].removesuffix(".path") + ".type") < paths.index(fields[0])


def test_explain_resolves_a_dotted_search_parameter_name() -> None:
    """A dotted trainer key resolves to its search-parameter reference."""
    code, out, err = _explain("phases[].search_space.optimizer.lr")

    assert code == 0
    assert not err
    assert "choices:" in out
    assert "low:" in out


@pytest.mark.parametrize(
    "key",
    [
        "n_trials",
        "sampler.sed",
        "phases.sampler.typ",
        "inherit_env",
        "phases[].observations",
        "phases.0.observe",
    ],
)
def test_every_suggestion_is_a_whole_command_that_a_shell_runs_and_explain_accepts(
    key: str,
) -> None:
    """Each suggestion is one line, quoted for the shell with nothing glued to it, and running it finds the key."""
    code, out, err = _explain(key)
    assert code == 2
    assert out == ""
    heading, *suggestions = err.splitlines()
    assert heading == f"phasesweep explain: no config key matches {key!r}. Closest:"
    assert err.endswith("\n")
    assert suggestions
    if key == "inherit_env":
        assert suggestions == ["phasesweep explain execution.inherit_env"]
    elif key in ("phases[].observations", "phases.0.observe"):
        assert suggestions[0] == "phasesweep explain observe"
    elif key == "phases.sampler.typ":
        assert suggestions == [
            "phasesweep explain 'phases[].sampler.type'",
            "phasesweep explain 'phases[].sampler'",
            "phasesweep explain 'phases[].sampler.seed'",
        ]
    for line in suggestions:
        words = shlex.split(line)
        assert words[:2] == ["phasesweep", "explain"]
        assert len(words) == 3
        assert line == command_line("explain", words[2])
        code, out, followed = _explain(words[2])
        assert code == 0 and out and not followed


def test_explain_prints_the_packaged_section_rules_and_shared_block_descriptions() -> None:
    """A field merged from a shared block shows its use site's section and the block's description."""
    code, out, err = _explain("constraints[].extractor.timeout_seconds")
    assert code == 0
    assert err == ""
    blocks = out.rstrip("\n").split("\n\n")
    assert blocks[0].startswith("Section Constraints:\n")
    assert blocks[1].startswith("Shared block WandbTarget:\n")
    assert blocks[2].startswith('constraints[].extractor[type=wandb].type: "wandb" (required)\n')
    assert blocks[3].startswith(
        "constraints[].extractor[type=wandb].timeout_seconds: float = 600.0\n"
    )
    assert len(blocks) == 4
    rules = PhaseSweepMCP.explain_config("phases[].gates[].entity")["rules"]
    assert [(group["kind"], group["name"]) for group in rules] == [
        ("section", "Phase gates"),
        ("block", "WandbTarget"),
    ]
