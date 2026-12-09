"""A run's log shapes: the report and its warnings on stderr, a dry run's plan on stdout, and the file line format."""

from __future__ import annotations

import contextlib
import logging
import sys
import time
from collections.abc import Iterator

from phasesweep.runtime.terminal import (
    GAP,
    REPORT_LOGGER,
    PhaseWarning,
    ReportBlock,
    Style,
    fit_lines,
    hang,
    paint_word,
    terminal_width,
    use_color,
)

# One log line shape for every file destination. ``run.log`` and the MCP runner's captured log
# carry the date (``%Y-%m-%d %H:%M:%S``) because those files outlive the day; the console prints
# its own clock-time layout.
LOG_FORMAT = "%(asctime)s %(levelname).1s %(name)s %(message)s"

_PACKAGE_LOGGER = "phasesweep"


class ConsoleHandler(logging.Handler):
    """Print a run's report lines and its warnings on stderr, and drop every other record.

    A dry run's plan is its output, so a handler built with ``dry_run=True`` prints that one block
    on stdout, sized and styled for it. Warnings, diagnostics and everything a real run prints
    stay on stderr.

    Each record is one write under the handler's lock, so parallel trials never interleave lines.
    """

    def __init__(self, *, dry_run: bool = False) -> None:
        """Choose whether lines carry a clock stamp and where the plan goes.

        :param bool dry_run: Print without the stamp, since a dry run's report is a plan, not a
            log, and print the plan on stdout.
        """
        super().__init__()
        self._dry_run = dry_run
        #: Width the phase name of a :class:`PhaseWarning` is padded to, so that it lines up with
        #: the progress lines; the command that knows the experiment sets it.
        self.phase_width = 0

    def emit(self, record: logging.LogRecord) -> None:
        """Write one record to stderr, or a dry run's plan to stdout, if the console shows it.

        :param logging.LogRecord record: The record being handled, under the handler's lock.
        :raises OSError: The dry run's plan could not be written to stdout.
        """
        report_line = record.name == REPORT_LOGGER
        # Report lines, warnings and errors always print.
        if not (report_line or record.levelno >= logging.WARNING):
            return
        is_plan = self._dry_run and isinstance(record.msg, ReportBlock) and record.msg.is_output
        try:
            stream = sys.stdout if is_plan else sys.stderr
            color = use_color(stream)
            stamp = (
                ""
                if self._dry_run
                else time.strftime("%H:%M:%S", time.localtime(record.created)) + GAP
            )
            room = terminal_width(stream) - len(stamp)
            if isinstance(record.msg, PhaseWarning):
                body = record.msg.render(room, color=color, phase_width=self.phase_width)
            elif isinstance(record.msg, ReportBlock):
                body = record.msg.render(room, color=color)
            elif report_line:
                body = fit_lines(record.getMessage(), room)
            else:
                # A diagnostic: its styled label, then its message under a hanging indent.
                style: Style = "error" if record.levelno >= logging.ERROR else "warning"
                body = fit_lines(record.getMessage(), room, label=f"{style}:")
                body[0] = paint_word(body[0], f"{style}:", style, color=color)
            stream.write("\n".join(line.rstrip() for line in hang(stamp, body)) + "\n")
            stream.flush()
        except Exception as exc:
            if is_plan and isinstance(exc, OSError):
                raise
            self.handleError(record)


class WarningHold(logging.Handler):
    """Collect the WARNING records logged under ``phasesweep``, for a plan that shows them itself."""

    def __init__(self) -> None:
        """Start with nothing held."""
        super().__init__(logging.WARNING)
        self.held: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep a WARNING record; an error is left to print as it is logged.

        :param logging.LogRecord record: The record being handled, under the handler's lock.
        """
        if record.levelno == logging.WARNING:
            self.held.append(record)


def _not_held(record: logging.LogRecord) -> bool:
    """Tell a console handler to skip the records a hold keeps.

    :param logging.LogRecord record: The record about to be printed.
    :return bool: ``False`` for a WARNING record of the ``phasesweep`` logger tree; another
        library's warning has no place in the plan and prints as it is logged.
    """
    in_package = record.name == _PACKAGE_LOGGER or record.name.startswith(f"{_PACKAGE_LOGGER}.")
    return not (in_package and record.levelno == logging.WARNING)


@contextlib.contextmanager
def held_warnings() -> Iterator[WarningHold]:
    """Keep the console from printing WARNING records while a dry run previews, and collect them.

    The caller puts the records in the plan it prints. When the preview ends in an exception the
    held records print first, so a refusal never hides what was logged before it.

    :return Iterator[WarningHold]: The hold the records collect in.
    """
    package = logging.getLogger(_PACKAGE_LOGGER)
    consoles = [h for h in logging.getLogger().handlers if isinstance(h, ConsoleHandler)]
    hold = WarningHold()
    package.addHandler(hold)
    for console in consoles:
        console.addFilter(_not_held)
    try:
        yield hold
    except BaseException:
        for console in consoles:
            console.removeFilter(_not_held)
        for record in hold.held:
            for console in consoles:
                console.handle(record)
        raise
    finally:
        package.removeHandler(hold)
        for console in consoles:
            console.removeFilter(_not_held)
