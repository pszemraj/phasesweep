"""Terminal primitives: colour decision, styling, width, wrapping, path display and plurals."""

from __future__ import annotations

import fcntl
import io
import os
import struct
import termios
from pathlib import Path

import pytest

from phasesweep.runtime.terminal import display_path, path_lines, terminal_width, wrap


@pytest.fixture(autouse=True)
def _no_inherited_terminal_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test without the developer's ``NO_COLOR`` or ``COLUMNS``."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("COLUMNS", raising=False)


def test_terminal_width_prefers_columns_then_the_stream_then_eighty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``COLUMNS`` wins, an unusable value is skipped, and a stream without a size reads 80."""
    redirected = io.StringIO()
    assert terminal_width(redirected) == 80
    monkeypatch.setenv("COLUMNS", "132")
    assert terminal_width(redirected) == 132
    for unusable in ("", "0", "wide", "-5"):
        monkeypatch.setenv("COLUMNS", unusable)
        assert terminal_width(redirected) == 80


def test_terminal_width_reads_the_size_of_the_stream_itself() -> None:
    """A pseudo-terminal's own column count is used when ``COLUMNS`` is absent."""
    master, slave = os.openpty()
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 67, 0, 0))
        with os.fdopen(slave, "w", closefd=False) as stream:
            assert terminal_width(stream) == 67
    finally:
        os.close(slave)
        os.close(master)


def test_a_refusal_without_a_label_keeps_its_own_line_breaks() -> None:
    """An unlabelled refusal lays out its lines as a labelled one does, not as one paragraph."""
    from phasesweep.errors import PhaseSweepError
    from phasesweep.next_steps import refusal_lines

    refusal = PhaseSweepError(
        "Phase 'a' waits.\n  phasesweep status --trials", remediation="Rerun."
    )

    assert refusal_lines(refusal, 80, indent="  ") == [
        "  Phase 'a' waits.",
        "    phasesweep status --trials",
        "  fix: Rerun.",
    ]


def test_wrap_keeps_a_backticked_command_whole_and_gives_one_line_without_a_width() -> None:
    """Keep a quoted command and its whitespace intact at any output width."""
    command = "`mkdir -p -m 700 '/scratch/a  long\tlock dir/locks'`,"
    step = f"  Create\tit with {command} then retry.  "

    for width in (40, 60):
        assert wrap(step, width, indent="fix: ", subsequent_indent="     ") == [
            "fix: Create it with",
            f"     {command}",
            "     then retry.",
        ]
    assert wrap(step, 80, indent="fix: ", subsequent_indent="     ") == [
        f"fix: Create it with {command} then",
        "     retry.",
    ]
    assert wrap(step, None, indent="  ") == [f"  Create it with {command} then retry."]
    assert wrap("  ", None) == []


def test_the_stop_sentence_stays_on_one_line_when_stderr_is_redirected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirected, the sentence a stopped command prints is one line whatever ``COLUMNS`` says."""
    from phasesweep.next_steps import stopped_text

    monkeypatch.setenv("COLUMNS", "40")

    assert stopped_text("phasesweep run cfg.yaml", step="resume").splitlines() == [
        "phasesweep: stopped. Rerun the same command to resume:",
        "phasesweep run cfg.yaml",
    ]


def test_path_lines_keep_a_path_whole_after_its_lead_or_alone_on_the_next_line() -> None:
    """A path stays on the lead's line when it fits and runs past the width on its own otherwise."""
    long = "/data/sweeps/phasesweep_starter/runs/phasesweep_starter/run.log"

    assert path_lines("log  ", "/a/run.log", 20, visible=5, under="", color=False) == [
        "log  /a/run.log"
    ]
    assert path_lines("log  ", long, 40, visible=5, under="", color=False) == ["log", long]
    assert path_lines("  ", long, 40, visible=2, under="  ", color=False) == [f"  {long}"]
    assert path_lines("  \x1b[1mlog\x1b[0m  ", long, 40, visible=7, under="  ", color=True) == [
        "  \x1b[1mlog\x1b[0m",
        f"  \x1b[2m{long}\x1b[0m",
    ]


def test_display_path_prefers_the_working_directory_then_home_then_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The working directory takes precedence even when it is inside the home directory."""
    home = tmp_path / "home"
    work = home / "work"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))

    assert display_path(work / "runs" / "p" / "trials.csv") == "runs/p/trials.csv"
    assert display_path(Path("runs/p/trials.csv")) == "runs/p/trials.csv"
    assert display_path(work) == "."
    assert display_path(home / "projects" / "a.yaml") == "~/projects/a.yaml"
    assert display_path(home) == "~"
    assert display_path(Path("/opt/elsewhere/trials.csv")) == "/opt/elsewhere/trials.csv"
    assert display_path(tmp_path / "other" / "a.yaml") == str(tmp_path / "other" / "a.yaml")
