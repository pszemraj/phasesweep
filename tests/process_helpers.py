"""Typed shapes for tests that intercept PhaseSweep's own process launches."""

from __future__ import annotations

from typing import IO, TypedDict


class PopenKwargs(TypedDict):
    """The keyword arguments ``runtime.process`` passes to ``subprocess.Popen`` for a guardian."""

    env: dict[str, str]
    stdout: IO[str]
    stderr: IO[str]
    start_new_session: bool
    pass_fds: tuple[int, ...]
