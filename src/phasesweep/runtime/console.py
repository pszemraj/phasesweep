"""A run's log shapes: the report and its warnings on stderr, and the file line format."""

from __future__ import annotations

import logging
import sys
import time

from phasesweep.runtime.terminal import (
    GAP,
    REPORT_LOGGER,
    ReportBlock,
    Style,
    fit_lines,
    hang,
    paint_word,
    terminal_width,
    use_color,
)

_PACKAGE_LOGGER = "phasesweep"
# One log line shape for every file destination. ``run.log`` and the MCP runner's captured log
# carry the date (``%Y-%m-%d %H:%M:%S``) because those files outlive the day; the console prints
# its own clock-time layout.
LOG_FORMAT = "%(asctime)s %(levelname).1s %(name)s %(message)s"


class ConsoleHandler(logging.Handler):
    """Print a run's report lines and its warnings on stderr, and drop every other record.

    Each record is one write under the handler's lock, so parallel trials never interleave lines.
    """

    def __init__(self, *, dry_run: bool = False) -> None:
        """Choose whether INFO records of the package print too.

        :param bool dry_run: Also print INFO records from every ``phasesweep`` logger.
        """
        super().__init__()
        self._dry_run = dry_run

    def emit(self, record: logging.LogRecord) -> None:
        """Write one record to stderr if the console shows it.

        :param logging.LogRecord record: The record being handled, under the handler's lock.
        """
        report_line = record.name == REPORT_LOGGER
        # Report lines, warnings and errors always print; a dry run adds the package's INFO.
        if not (
            report_line
            or record.levelno >= logging.WARNING
            or (
                self._dry_run
                and record.levelno >= logging.INFO
                and record.name.partition(".")[0] == _PACKAGE_LOGGER
            )
        ):
            return
        try:
            stream = sys.stderr
            color = use_color(stream)
            stamp = time.strftime("%H:%M:%S", time.localtime(record.created)) + GAP
            room = terminal_width(stream) - len(stamp)
            if isinstance(record.msg, ReportBlock):
                body = record.msg.render(room, color=color)
            elif report_line or record.levelno < logging.WARNING:
                body = fit_lines(record.getMessage(), room)
            else:
                # A diagnostic: its styled label, then its message under a hanging indent.
                style: Style = "error" if record.levelno >= logging.ERROR else "warning"
                body = fit_lines(record.getMessage(), room, label=f"{style}:")
                body[0] = paint_word(body[0], f"{style}:", style, color=color)
            stream.write("\n".join(line.rstrip() for line in hang(stamp, body)) + "\n")
            stream.flush()
        except Exception:
            self.handleError(record)
