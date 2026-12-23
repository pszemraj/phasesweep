"""Command help text, the ``validate`` phase count, the quiet exit on a closed output pipe and the exit on a full output device."""

from __future__ import annotations

import contextlib
import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from phasesweep.cli import cli, main
from phasesweep.config.search import Sampler
from tests.conftest import console_script, make_experiment, write_experiment_config


def test_top_level_help_shows_the_whole_sync_tracking_summary() -> None:
    """The command list carries sync-tracking's own short help, not a truncated long help."""
    output = CliRunner().invoke(cli, ["--help"], terminal_width=80).output

    line = next(line for line in output.splitlines() if line.lstrip().startswith("sync-tracking"))

    assert line.split(None, 1)[1] == "Reconcile and retry MLflow uploads."
    assert "..." not in line
    assert all(len(line) <= 80 for line in output.splitlines())


def test_help_names_the_first_step_and_the_exit_statuses_a_caller_acts_on() -> None:
    """The group help points at ``init``; run, sync-tracking and prune say what 75 and a signal exit mean."""

    def help_text(*command: str) -> str:
        result = CliRunner().invoke(cli, [*command, "--help"], terminal_width=80)
        assert result.exit_code == 0
        assert all(len(line) <= 80 for line in result.output.splitlines() if "https://" not in line)
        return " ".join(result.output.split())

    assert "Start with phasesweep init" in help_text()
    for command in ("run", "sync-tracking", "prune"):
        assert "Exit status 75" in help_text(command), command
        assert "run the same command again" in help_text(command), command
    assert "128+N" in help_text("run")
    assert "resumes" in help_text("run")


def test_sync_tracking_help_names_the_omitted_generation_scope() -> None:
    """The generation filter's help describes the default synchronization scope."""
    result = CliRunner().invoke(cli, ["sync-tracking", "--help"])
    assert result.exit_code == 0
    assert "all generations when omitted" in " ".join(result.output.split())


def test_a_closed_output_pipe_ends_quietly_with_the_commands_own_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``phasesweep ... | head`` closes stdout early: no operational error, no traceback, status 0."""
    read_end, write_end = os.pipe()
    os.close(read_end)
    closed = os.fdopen(write_end, "w", encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", closed)
    monkeypatch.setattr(sys, "argv", ["phasesweep", "explain", "--notes"])

    try:
        with pytest.raises(SystemExit) as raised:
            main()
    finally:
        with contextlib.suppress(BrokenPipeError):
            closed.close()

    assert raised.value.code == 0
    assert capsys.readouterr().err == ""


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
@pytest.mark.parametrize("command", ["explain", "dry-run"])
def test_a_full_output_device_fails_the_command_once_with_status_1(
    tmp_path: Path, command: str
) -> None:
    """Output to a full device ends the command with the OS error and status 1, and nothing at exit.

    The interpreter's last flush of the text the failed write left behind reports nothing more,
    so the status stays the command's own instead of 120.
    """
    if command == "dry-run":
        config = write_experiment_config(
            tmp_path / "experiment.yaml",
            make_experiment(gpu_policy="none", sampler=Sampler(type="random", seed=0)),
        )
        args = ["run", str(config), "--dry-run"]
    else:
        args = ["explain", "--notes"]
    with Path("/dev/full").open("w", encoding="utf-8") as full:
        result = subprocess.run(
            [str(console_script("phasesweep")), *args],
            stdout=full,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_path,
            check=False,
        )

    assert (result.returncode, result.stderr) == (
        1,
        f"phasesweep: operational error: {OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))}\n"
        "fix: Delete something else on the full disk to free a little space, then run the same "
        "command again.\n",
    )
