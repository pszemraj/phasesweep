"""Terminal primitives: colour decision, styling, width, wrapping, path display and plurals."""

from __future__ import annotations

import fcntl
import io
import os
import struct
import termios
from pathlib import Path

import pytest

from phasesweep.runtime.terminal import directory_lines, display_path, terminal_width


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


def test_directory_lines_name_a_shared_parent_once_and_fit_or_keep_whole() -> None:
    """Directory lines fit the width, share a parent when possible, and dim only their text."""
    parent = "/data/sweeps/phasesweep_starter/runs/phasesweep_starter/depth"
    members = [f"{parent}/trial_0000{number}__attempt_{'f' * 40}" for number in (4, 5)]

    assert directory_lines(members, width=80, color=False) == [
        f"{parent}/",
        f"  {members[0].rsplit('/', 1)[1]}",
        f"  {members[1].rsplit('/', 1)[1]}",
    ]
    assert directory_lines(members, width=40, color=False)[:2] == [
        "/data/sweeps/phasesweep_starter/runs/",
        "phasesweep_starter/depth/",
    ]
    assert directory_lines(members[:1], width=None, color=False) == members[:1]
    assert directory_lines(members, width=None, color=False)[0] == f"{parent}/"
    assert directory_lines([], width=80, color=False) == []

    assert directory_lines(["/a/trial_1", "/a/trial_2"], width=40, color=True) == [
        "\x1b[2m/a/\x1b[0m",
        "  \x1b[2mtrial_1\x1b[0m",
        "  \x1b[2mtrial_2\x1b[0m",
    ]
    assert directory_lines(["a/trial_1", "b/trial_2"], width=40, color=False) == [
        "a/trial_1",
        "b/trial_2",
    ]
    assert directory_lines(["/a/trial_1"], width=40, color=False) == ["/a/trial_1"]
    assert directory_lines(["trial_1", "trial_2"], width=40, color=False) == ["trial_1", "trial_2"]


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
