"""The quiet exit on a closed output pipe and the exit on a full output device."""

from __future__ import annotations

import contextlib
import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from phasesweep.cli import main
from phasesweep.config.search import Sampler
from tests.conftest import console_script, make_experiment, write_experiment_config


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
def test_a_full_output_device_fails_the_command_once_with_status_1(tmp_path: Path) -> None:
    """Output to a full device ends the command with the OS error once and status 1, not the interpreter's 120 from its last flush."""
    config = write_experiment_config(
        tmp_path / "experiment.yaml",
        make_experiment(gpu_policy="none", sampler=Sampler(type="random", seed=0)),
    )
    with Path("/dev/full").open("w", encoding="utf-8") as full:
        result = subprocess.run(
            [str(console_script("phasesweep")), "run", str(config), "--dry-run"],
            stdout=full,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_path,
            check=False,
        )

    assert (result.returncode, result.stderr) == (
        1,
        f"phasesweep: operational error: {OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))}\n",
    )
