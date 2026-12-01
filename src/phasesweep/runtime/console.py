"""The console half of a run's logging: the report and its warnings on stderr, nothing else.

``run.log`` receives every record with its logger name and level. The console receives only what a
person needs while the sweep runs, drawn for the terminal, with no traceback and no logger name.
A dry run adds the package's INFO records, which are its launch contract.
"""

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
    wrap_labeled,
)

_PACKAGE_LOGGER = "phasesweep"


class ConsoleHandler(logging.Handler):
    """Print a run's report lines and its warnings on stderr, and drop every other record.

    A record from the report logger prints as the time and its text, any later line indented
    under the first. A record at WARNING or above from any other logger prints as
    ``warning:`` or ``error:`` and its message, wrapped to the terminal with a hanging indent.
    Neither shows a traceback. A dry run is the launch contract, so there an INFO record from
    any ``phasesweep`` logger also prints, as the time and its text like a report line; a flush-left
    line wider than the terminal wraps under its first, and an indented one stays whole. Each
    record is one write under the handler's lock, so lines from parallel trials never
    interleave inside a record. The stream, its width and its colour decision are read at each
    emit, so a swapped ``sys.stderr`` is honoured.
    """

    def __init__(self, *, dry_run: bool = False) -> None:
        """Choose whether INFO records of the package print too.

        :param bool dry_run: Print INFO records from every ``phasesweep`` logger, not only the
            report logger's.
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
                body = wrap_labeled(f"{style}:", record.getMessage(), room)
                body[0] = paint_word(body[0], f"{style}:", style, color=color)
            stream.write("\n".join(line.rstrip() for line in hang(stamp, body)) + "\n")
            stream.flush()
        except Exception:
            self.handleError(record)
