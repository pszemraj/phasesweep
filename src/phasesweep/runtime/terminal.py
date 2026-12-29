"""Terminal primitives for CLI output: styling, width, wrapping and display text."""

from __future__ import annotations

import os
import re
import shlex
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import ClassVar, Literal, TextIO

#: Name of the logger whose records are a run's report: the lines a person reads on the console.
REPORT_LOGGER = "phasesweep.report"

Style = Literal["winner", "error", "warning", "label", "path"]

#: SGR parameters of each style: the winner mark is bold green, errors red, warnings yellow,
#: labels bold and paths dim. Every style keeps its meaning readable in words without colour.
_SGR: dict[Style, str] = {
    "winner": "1;32",
    "error": "31",
    "warning": "33",
    "label": "1",
    "path": "2",
}

#: Indent of the lines a block draws under its first, and of a table's rows.
INDENT = "  "

#: Separator of the facts on one line, and of the columns that follow a label.
GAP = "  "

_DEFAULT_WIDTH = 80

#: Columns kept for text after an indent, so a very narrow terminal wraps instead of failing.
MIN_TEXT_WIDTH = 20

#: A word can contain a backticked span, including its whitespace and adjacent punctuation.
_PROSE_WORD = re.compile(r"(?:`[^`]+`|\S)+")


def use_color(stream: TextIO) -> bool:
    """Decide whether styled text may be written to ``stream``.

    ``NO_COLOR`` follows https://no-color.org: unset or empty permits colour, and every nonempty
    value, ``0`` included, disables it.

    :param TextIO stream: Stream the text is about to be written to.
    :return bool: ``True`` when ANSI styling is appropriate for that stream.
    """
    return stream.isatty() and not os.environ.get("NO_COLOR")


def paint(text: str, style: Style, *, color: bool) -> str:
    """Wrap ``text`` in the escape sequences of ``style``, or return it unchanged without colour.

    :param str text: Visible text to style.
    :param Style style: Named style to apply.
    :param bool color: The result of :func:`use_color` for the destination stream.
    :return str: The styled text, or ``text`` when ``color`` is off or ``text`` is empty.
    """
    if not color or not text:
        return text
    return f"\x1b[{_SGR[style]}m{text}\x1b[0m"


def paint_word(line: str, word: str, style: Style, *, color: bool, start: int = 0) -> str:
    """Style the first ``word`` found at or after column ``start`` of an already laid-out line.

    :param str line: Plain text of one line.
    :param str word: Text to style.
    :param Style style: Style to apply.
    :param bool color: Whether styling is on.
    :param int start: Column to search from, so a phase name never matches, defaults to 0.
    :return str: The line with ``word`` styled, or unchanged when absent or colour is off.
    """
    index = line.find(word, start)
    if not color or index < 0:
        return line
    return line[:index] + paint(word, style, color=True) + line[index + len(word) :]


def terminal_width(stream: TextIO) -> int:
    """Return the column count to fit prose to: ``COLUMNS``, then the stream's own size, then 80.

    :param TextIO stream: Stream the text is about to be written to.
    :return int: Positive number of columns.
    """
    columns = os.environ.get("COLUMNS", "")
    if columns.isdecimal() and int(columns) > 0:
        return int(columns)
    try:
        size = os.get_terminal_size(stream.fileno()).columns
    except (OSError, ValueError, AttributeError):
        return _DEFAULT_WIDTH
    return size if size > 0 else _DEFAULT_WIDTH


def prose_width(stream: TextIO) -> int | None:
    """Return the width to wrap prose to on ``stream``, or ``None`` when it is not a terminal.

    Redirected output keeps each sentence on one line for the scripts that read it.

    :param TextIO stream: Stream the text is about to be written to.
    :return int | None: :func:`terminal_width` for a terminal, else ``None``.
    """
    return terminal_width(stream) if stream.isatty() else None


def wrap(
    text: str, width: int | None, *, indent: str = "", subsequent_indent: str = ""
) -> list[str]:
    """Wrap prose to ``width`` columns at spaces, never cutting a word or a backticked span.

    A word wider than the line, such as a path, stays whole so a person can copy it, and so
    does a command quoted in backticks. The command's whitespace is part of the copied text.

    :param str text: Prose to wrap.
    :param int | None width: Maximum visible width of each line, indent included, or None for
        one line, as :func:`prose_width` asks for redirected output.
    :param str indent: Prefix of the first line.
    :param str subsequent_indent: Prefix of every later line, the hanging indent.
    :return list[str]: The wrapped lines, empty when ``text`` has no words.
    """
    words = _PROSE_WORD.findall(text)
    if width is None:
        return [indent + " ".join(words)] if words else []
    limit = max(width, len(indent) + MIN_TEXT_WIDTH, len(subsequent_indent) + MIN_TEXT_WIDTH)
    return pack(words, limit, indent=indent, subsequent_indent=subsequent_indent, separator=" ")


def fit_lines(
    text: str, width: int, *, label: str = "", indent: str = "", hanging: str = ""
) -> list[str]:
    """Draw a message's own lines, wrapping each flush-left one that is wider than ``width``.

    A line that starts with whitespace holds text to copy, such as a command, so it stays whole.

    :param str text: The text, one logical line per line break.
    :param int width: Columns available to each line, every prefix included.
    :param str label: Leading text of the first line, such as ``fix:``; later lines hang under
        the text after it, defaults to none.
    :param str indent: Prefix of every line, defaults to none.
    :param str hanging: Extra prefix of a wrapped line's continuations, defaults to none.
    :return list[str]: The lines to print, at least one.
    """
    lead = f"{indent}{label} " if label else indent
    under = indent + " " * len(lead.removeprefix(indent))
    lines: list[str] = []
    for number, line in enumerate(text.splitlines() or [""]):
        first = lead if number == 0 else under
        if not line.strip():
            lines.append(first.rstrip() if number == 0 else "")
        elif line[0].isspace() or len(first + line) <= width:
            lines.append(first + line)
        else:
            lines.extend(wrap(line, width, indent=first, subsequent_indent=under + hanging))
    return lines


def hang(lead: str, lines: Sequence[str], *, visible: int | None = None) -> list[str]:
    """Put ``lead`` before the first of ``lines`` and blanks as wide as it before each later one.

    :param str lead: Text before the first line, possibly styled.
    :param Sequence[str] lines: The lines, with nothing reserved in front of them for the lead.
    :param int | None visible: Columns ``lead`` takes on screen, defaults to its length.
    :return list[str]: The lines, every later one hanging under the first.
    """
    pad = " " * (len(lead) if visible is None else visible)
    return [(lead if index == 0 else pad) + line for index, line in enumerate(lines)]


def display_path(path: Path) -> str:
    """Show ``path`` relative to the working directory, else under ``~``, else in full.

    :param Path path: A local path, absolute or relative to the working directory.
    :return str: The shortest of those three spellings that applies, with ``/`` separators.
    """
    absolute = path if path.is_absolute() else path.resolve()
    for base, prefix in ((Path.cwd(), ""), (Path.home(), "~")):
        if absolute == base:
            return prefix or "."
        if absolute.is_relative_to(base):
            relative = absolute.relative_to(base).as_posix()
            return f"{prefix}/{relative}" if prefix else relative
    return absolute.as_posix()


def shell_word(word: str) -> str:
    """Quote one word for a command the operator pastes, keeping it on one line.

    ANSI-C quoting keeps control characters and literal backticks from splitting a command
    when the surrounding prose wraps.

    :param str word: One argument, exactly as the program should receive it.
    :return str: The word quoted for a shell, without a line break.
    """
    if not any(ord(char) < 32 or ord(char) == 127 or char == "`" for char in word):
        return shlex.quote(word)
    escapes = {"\\": "\\\\", "'": "\\'", "\n": "\\n", "\t": "\\t", "\r": "\\r", "`": "\\x60"}
    body = "".join(
        escapes.get(char) or (f"\\x{ord(char):02x}" if ord(char) < 32 or ord(char) == 127 else char)
        for char in word
    )
    return f"$'{body}'"


def command_line(*words: str) -> str:
    """Build a ``phasesweep`` command for the operator to paste, quoting each word for a shell.

    :param str words: The subcommand and its arguments, each as one word.
    :return str: The command, program name first, on one line.
    """
    return " ".join(shell_word(word) for word in ("phasesweep", *words))


def path_word(path: Path) -> str:
    """Spell a path for a printed command's positional argument, where no option parser takes it.

    :class:`~pathlib.Path` drops a leading ``./``, so ``-sweep.yaml`` would read as an option.

    :param Path path: The path as the operator typed it, relative or absolute.
    :return str: The path, with ``./`` before a relative one that starts with ``-``.
    """
    text = str(path)
    return f"./{text}" if text.startswith("-") else text


def plural(count: int, noun: str) -> str:
    """Pair ``count`` with ``noun`` in the singular for one and the regular plural otherwise.

    :param int count: How many there are.
    :param str noun: Singular noun that takes a plain ``s``.
    :return str: The count and noun, such as ``1 trial`` or ``2,000 trials``.
    """
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def and_list(items: Sequence[str]) -> str:
    """Join items for a sentence: ``a``, ``a and b``, ``a, b and c``.

    :param Sequence[str] items: At least one item.
    :return str: The items, the last joined by "and".
    """
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def numbered(noun: str, numbers: Sequence[int], *, ranges: bool = False) -> str:
    """Name trials or groups by number, the noun in the plural for more than one.

    :param str noun: ``trial`` or ``group``.
    :param Sequence[int] numbers: Their trial numbers, at least one; ascending with ``ranges``.
    :param bool ranges: Write three or more consecutive numbers as ``first-last``.
    :return str: The noun and numbers, with consecutive runs collapsed under ``ranges``.
    """
    runs: list[list[int]] = []
    for number in numbers if ranges else ():
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    named = (
        [f"{run[0]}-{run[-1]}" if len(run) > 2 else ", ".join(map(str, run)) for run in runs]
        if ranges
        else list(map(str, numbers))
    )
    return f"{noun}{'' if len(numbers) == 1 else 's'} {', '.join(named)}"


def significant(value: float, digits: int) -> str:
    """Format a number to ``digits`` significant digits, never in positive-exponent form.

    :param float value: The number to show.
    :param int digits: Significant digits kept for a value that fits them.
    :return str: Terminal text for the number.
    """
    text = f"{value:.{digits}g}"
    if "e+" not in text:
        return text
    return format(Decimal(repr(value)).normalize(), "f")


def objective_text(value: float) -> str:
    """Format an objective, or a difference between objectives, to six significant digits.

    :param float value: The objective or gap to show.
    :return str: Terminal text for the number.
    """
    return significant(value, 6)


def param_text(value: object, digits: int | None = 4) -> str:
    """Format one sampled param for display.

    :param object value: The recorded param value.
    :param int | None digits: Significant digits, defaults to 4. Use ``None`` for a YAML float that round-trips.
    :return str: Terminal text for the value.
    """
    if not isinstance(value, float):
        return str(value)
    if digits is not None:
        return significant(value, digits)
    text = repr(value)
    mantissa, separator, exponent = text.partition("e")
    if separator and "." not in mantissa:
        return f"{mantissa}.0{separator}{exponent}"
    return text


def param_facts(params: Mapping[str, object], digits: int | None = 4) -> list[str]:
    """Spell each sampled param as ``key=value``, in the mapping's order.

    :param Mapping[str, object] params: Param values by name.
    :param int | None digits: Significant digits of a float, or ``None`` for exact YAML floats.
    :return list[str]: One fact per param, each value as :func:`param_text` formats it.
    """
    return [f"{key}={param_text(value, digits)}" for key, value in params.items()]


def pack(
    items: Sequence[str],
    width: int,
    *,
    indent: str = "",
    subsequent_indent: str | None = None,
    separator: str = GAP,
) -> list[str]:
    """Fill lines of ``width`` columns with whole items joined by ``separator``.

    :param Sequence[str] items: Texts to place, in order.
    :param int width: Maximum visible width of each line, indent included.
    :param str indent: Prefix of the first line.
    :param str | None subsequent_indent: Prefix of later lines, defaults to the first prefix.
    :param str separator: Text between two items on one line.
    :return list[str]: The lines, empty when there are no items.
    """
    lines: list[str] = []
    current = ""
    punctuation = separator.rstrip()
    for item in items:
        if current and len(indent + current + separator + item + punctuation) > width:
            lines.append(indent + current + punctuation)
            if subsequent_indent is not None:
                indent = subsequent_indent
            current = item
        else:
            current = f"{current}{separator}{item}" if current else item
    if current:
        lines.append(indent + current)
    return lines


def path_lines(
    lead: str, path: str, width: int, *, visible: int, under: str, color: bool
) -> list[str]:
    """Draw a path whole, never split: after ``lead`` when it fits, else alone on the next line.

    A path that does not fit even alone runs past ``width``, so a person can copy it from the
    terminal even where it soft-wraps.

    :param str lead: Text before the path, possibly styled; a blank lead is not drawn on its own.
    :param str path: The path, a journal location or a URI.
    :param int width: Columns available to each line.
    :param int visible: Columns ``lead`` takes on screen.
    :param str under: Prefix of the path when it goes on a line of its own.
    :param bool color: Whether to style the path.
    :return list[str]: One line, or the lead and then the path.
    """
    shown = paint(path, "path", color=color)
    if visible + len(path) <= width:
        return [lead + shown]
    return [*([lead.rstrip()] if lead.strip() else []), under + shown]


class ReportBlock(ABC):
    """A log message that draws itself on the console and reads as one line in a log file.

    ``str()`` is the plain one-line text logs receive; :meth:`render` is what the console prints.
    """

    #: Whether the block is the command's output rather than its log, so that a console in dry-run
    #: mode prints it on stdout, where a pipe or redirect captures it.
    is_output: ClassVar[bool] = False

    @abstractmethod
    def render(self, width: int, *, color: bool) -> list[str]:
        """Draw the block for a terminal.

        :param int width: Columns available to each line, after the time prefix.
        :param bool color: Whether to style the text, from :func:`use_color` on the stream.
        :return list[str]: The lines, without line breaks or the time prefix.
        """

    @abstractmethod
    def __str__(self) -> str:
        """Return the block as one plain line of text.

        :return str: Text without line breaks or styling.
        """


@dataclass(frozen=True)
class ReportText(ReportBlock):
    """A report line of prose: wrapped to the terminal on the console, as written in a log file."""

    text: str

    def render(self, width: int, *, color: bool) -> list[str]:
        """Wrap the text to the terminal, any later line under the first.

        :param int width: Columns available to each line.
        :param bool color: Unused; the line carries no styling.
        :return list[str]: The wrapped lines.
        """
        return wrap(self.text, width)

    def __str__(self) -> str:
        """Return the text as written.

        :return str: The one-line text.
        """
        return self.text


@dataclass(frozen=True)
class ReportFields(ReportBlock):
    """A line of configuration fields that can wrap between whole fields."""

    fields: tuple[str, ...]

    def render(self, width: int, *, color: bool, hanging: str = "") -> list[str]:
        """Wrap the fields to the terminal without changing any field.

        :param int width: Columns available to each line, the hanging indent included.
        :param bool color: Unused; configuration fields carry no styling.
        :param str hanging: Prefix of each line after the first.
        :return list[str]: The wrapped rows.
        """
        return pack(self.fields, width, subsequent_indent=hanging, separator=" ")

    def __str__(self) -> str:
        """Return the fields on one unstyled line.

        :return str: The fields separated by spaces.
        """
        return " ".join(self.fields)


@dataclass(frozen=True)
class PhaseWarning(ReportBlock):
    """A warning about one phase or one of its trials, drawn in the phase column of its lines.

    ``str()`` keeps the ``[phase] text`` form ``run.log`` readers match on. The record knows no
    experiment: the console pads the phase name to the column its progress lines share.
    """

    phase: str
    text: str
    trial: int | None = None

    @property
    def body(self) -> str:
        """Return the text led by its trial, for a place that already names the phase.

        :return str: For example ``trial 3: Reruns in ...``, or the text alone.
        """
        return self.text if self.trial is None else f"trial {self.trial}: {self.text}"

    def render(self, width: int, *, color: bool, phase_width: int = 0) -> list[str]:
        """Draw the warning beside the phase name, its continuation lines under its text.

        :param int width: Columns available to each line.
        :param bool color: Whether to style the ``warning:`` label.
        :param int phase_width: Width of the console's phase column; a longer name overflows it.
        :return list[str]: The lines of the block.
        """
        lead = f"{self.phase:<{phase_width}}{GAP}"
        lines = fit_lines(self.body, width - len(lead), label="warning:")
        lines[0] = paint_word(lines[0], "warning:", "warning", color=color)
        return hang(lead, lines)

    def __str__(self) -> str:
        """Return the warning on one line, led by the phase (and trial) in brackets.

        :return str: The one-line text.
        """
        tag = self.phase if self.trial is None else f"{self.phase}/trial_{self.trial}"
        return f"[{tag}] {self.text}"


@dataclass(frozen=True)
class Fact:
    """One line of a labelled block: prose, whole fields, or a path that stays whole."""

    #: The label, or empty for a line that continues the fact above it.
    label: str
    text: str | ReportFields
    is_path: bool = False
