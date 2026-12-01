"""Plain-text report of ``phasesweep prune``: each phase's trial directories, deleted or kept.

One row per directory names the action, the trial that opened it and its size, then the
measured state and params of a deleted trial or the reason a directory is kept. A deleted
directory's path follows on a line of its own, whole, so it can be copied. Prose wraps to the
terminal; rows wrap only their last column.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import click

from phasesweep.config.models import Experiment
from phasesweep.engine.prune import (
    PRUNING_DIR,
    PhasePrune,
    PruneEntry,
    PrunePlan,
    plan_prune,
    prune_trial_directories,
)
from phasesweep.runtime.terminal import (
    GAP,
    INDENT,
    display_path,
    paint,
    param_text,
    terminal_width,
    use_color,
    wrap,
)

#: The action column's width: the longest action word.
_ACTION_WIDTH = len("delete")


def _size_text(size: int) -> str:
    """Format a byte count in binary units, to one decimal place above bytes.

    :param int size: Bytes.
    :return str: ``512 B``, ``1.5 KiB`` up to ``TiB``.
    """
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        # Compare the value as it will print: 1023.96 KiB prints as 1024.0, which is 1.0 MiB.
        if round(value, 1) < 1024:
            return f"{size} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def _directories(count: int) -> str:
    """Pair a count with ``trial directory`` in the singular or plural.

    :param int count: How many.
    :return str: ``1 trial directory`` or ``3 trial directories``.
    """
    return f"{count:,} trial {'directory' if count == 1 else 'directories'}"


def _label(entry: PruneEntry) -> str:
    """Say what a row's last column holds: a deleted trial's state and params, or a reason.

    :param PruneEntry entry: The directory's entry.
    :return str: The text.
    """
    if entry.kept is not None:
        return entry.kept
    params = " ".join(f"{key}={param_text(value)}" for key, value in entry.params.items())
    return f"{entry.state} {params}" if params else entry.state


def _row(
    action: str,
    trial: str,
    size: str,
    label: str,
    *,
    widths: tuple[int, int],
    width: int,
    color: bool,
) -> list[str]:
    """Lay out one row, its label wrapping under itself.

    :param str action: ``delete``, ``keep`` or ``finish``.
    :param str trial: ``trial N``, or empty for a leftover.
    :param str size: The size text.
    :param str label: The last column's text.
    :param tuple[int, int] widths: The trial and size columns' widths.
    :param int width: Terminal width.
    :param bool color: Whether to style the action word.
    :return list[str]: The row's lines.
    """
    lead = f"{INDENT}{action.ljust(_ACTION_WIDTH)}{GAP}{trial.ljust(widths[0])}{GAP}"
    lead += f"{size.rjust(widths[1])}{GAP}"
    lines = wrap(label, width, indent=lead, subsequent_indent=" " * len(lead))
    if color and action != "keep":
        lines[0] = (
            INDENT + paint(action, "warning", color=True) + lines[0][len(INDENT) + len(action) :]
        )
    return lines


def _path_line(path: Path, *, color: bool) -> str:
    """Show a path whole under the trial column of its row.

    :param Path path: The directory.
    :param bool color: Whether to dim it.
    :return str: The line.
    """
    return f"{INDENT}{' ' * (_ACTION_WIDTH + len(GAP))}" + paint(
        display_path(path), "path", color=color
    )


def _phase_lines(
    phase: PhasePrune, *, widths: tuple[int, int], width: int, color: bool
) -> list[str]:
    """Render one phase's heading and rows.

    :param PhasePrune phase: The phase's entries and leftovers.
    :param tuple[int, int] widths: The trial and size columns' widths, shared by every phase.
    :param int width: Terminal width.
    :param bool color: Whether to style the text.
    :return list[str]: The lines.
    """
    deleted = sum(entry.kept is None for entry in phase.entries)
    if phase.entries:
        heading = f"{phase.phase.name}: delete {deleted} of {_directories(len(phase.entries))}"
    else:
        heading = f"{phase.phase.name}: no trial directories"
    lines = wrap(heading, width, subsequent_indent=INDENT)
    for path, size in phase.leftovers:
        lines.extend(
            _row(
                "finish",
                "",
                _size_text(size),
                f"left in {PRUNING_DIR}/ by a stopped prune",
                widths=widths,
                width=width,
                color=color,
            )
        )
        lines.append(_path_line(path, color=color))
    for entry in phase.entries:
        action = "keep" if entry.kept is not None else "delete"
        lines.extend(
            _row(
                action,
                f"trial {entry.trial}",
                _size_text(entry.size),
                _label(entry),
                widths=widths,
                width=width,
                color=color,
            )
        )
        if entry.kept is None:
            lines.append(_path_line(entry.path, color=color))
    return lines


def _widths(phases: Sequence[PhasePrune]) -> tuple[int, int]:
    """Size the trial and size columns to the longest text either holds.

    :param Sequence[PhasePrune] phases: Every phase.
    :return tuple[int, int]: The two widths.
    """
    trials = [f"trial {entry.trial}" for phase in phases for entry in phase.entries]
    sizes = [_size_text(entry.size) for phase in phases for entry in phase.entries]
    sizes += [_size_text(size) for phase in phases for _, size in phase.leftovers]
    return max(map(len, trials), default=0), max(map(len, sizes), default=0)


#: What every deleted trial keeps, after the one thing a deletion cannot undo.
_KEEPS = (
    "Each deleted trial keeps its recorded value, rank and attempt records, and a copy of the files its "
    "metric, constraints, observations and JSON gates read, so a changed reading setting can "
    "re-read it."
)


def _render_prune_plan(
    plan: PrunePlan,
    config: str,
    *,
    command: str,
    confirm: bool,
    busy: bool | None,
    width: int,
    color: bool,
) -> str:
    """Render the plan, and in report mode what deleting frees and the command that does it.

    :param PrunePlan plan: The plan.
    :param str config: The config path as typed.
    :param str command: The shell-quoted ``prune ... --confirm`` command.
    :param bool confirm: Whether the plan is being carried out rather than reported.
    :param bool | None busy: Whether another operation holds the experiment lock; ``None``
        when the probe could not run.
    :param int width: Terminal width prose wraps to.
    :param bool color: Whether to style the text.
    :return str: The report.
    """
    lines = [
        f"phasesweep prune{GAP}{config}{GAP}--confirm"
        if confirm
        else f"phasesweep prune{GAP}{config}"
    ]
    if not confirm:
        lines.extend(wrap("Report only: nothing is deleted without --confirm.", width))
    widths = _widths(plan.phases)
    for phase in plan.phases:
        lines.append("")
        lines.extend(_phase_lines(phase, widths=widths, width=width, color=color))
    lines.append("")
    deletes = bool(plan.deletions) or any(phase.leftovers for phase in plan.phases)
    if not deletes:
        lines.append("Nothing to delete.")
        return "\n".join(lines)
    if confirm:
        return "\n".join(lines)
    lines.extend(
        wrap(
            "Deleted trainer files cannot be restored: a run that would select a deleted trial "
            f"refuses and names it. Deleting these frees {_size_text(plan.freed)}. {_KEEPS}",
            width,
        )
    )
    if busy:
        lines.extend(
            wrap(
                "A run holds this experiment's lock, so --confirm is refused until it stops.",
                width,
            )
        )
    lines.extend(["", "Delete them:", f"{INDENT}{command}"])
    return "\n".join(lines)


def _deleted_line(path: Path, size: int, *, color: bool) -> str:
    """Report one removed directory as it goes.

    :param Path path: The directory's path before it was moved aside, or a leftover.
    :param int size: Its size.
    :param bool color: Whether to dim the path.
    :return str: ``deleted  <size>  <path>``.
    """
    return f"deleted{GAP}{_size_text(size)}{GAP}" + paint(display_path(path), "path", color=color)


def _freed_text(plan: PrunePlan, *, width: int) -> str:
    """Close a confirmed prune with what it freed.

    :param PrunePlan plan: The plan carried out.
    :param int width: Terminal width.
    :return str: The closing paragraph, empty when nothing was deleted.
    """
    count = len(plan.deletions) + sum(len(phase.leftovers) for phase in plan.phases)
    if not count:
        return ""
    return "\n".join(wrap(f"Freed {_size_text(plan.freed)} from {_directories(count)}.", width))


def prune_command(
    experiment: Experiment, config: str, *, command: str, busy: bool | None, confirm: bool
) -> None:
    """Print the plan on stdout, and with ``confirm`` carry it out, a line per removed directory.

    :param Experiment experiment: The config as the command resolved it.
    :param str config: The config path as typed.
    :param str command: The shell-quoted ``prune ... --confirm`` command.
    :param bool | None busy: Whether a run holds the experiment's lock, for the report.
    :param bool confirm: Delete the directories instead of only reporting them.
    :raises ExperimentLockBusyError: With ``confirm``, another operation holds the lock.
    """
    width, color = terminal_width(sys.stdout), use_color(sys.stdout)

    def show(plan: PrunePlan) -> None:
        """Print the plan.

        :param PrunePlan plan: The plan.
        """
        text = _render_prune_plan(
            plan, config, command=command, confirm=confirm, busy=busy, width=width, color=color
        )
        click.echo(text)

    if not confirm:
        show(plan_prune(experiment))
        return
    plan = prune_trial_directories(
        experiment,
        planned=show,
        deleted=lambda path, size: click.echo(_deleted_line(path, size, color=color)),
    )
    if closing := _freed_text(plan, width=width):
        click.echo(closing)
