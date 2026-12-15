"""Plain-text report of ``phasesweep prune``: each phase's trial directories, deleted or kept.

One row per directory names the action, the directory's ``trial_NNNNN`` prefix and size, then the
measured state and params of a deleted trial or the reason a directory is kept. The path follows on
its own line for deletions and any kept directories sharing a trial prefix in a phase. Prose wraps
to the terminal; rows wrap only their last column.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import click

from phasesweep.config.models import Experiment
from phasesweep.engine.prune import (
    PRUNING_DIR,
    PrunePlan,
    PruneReadingChangedError,
    plan_prune,
    prune_trial_directories,
)
from phasesweep.errors import operator_step
from phasesweep.runtime.terminal import (
    GAP,
    INDENT,
    display_path,
    paint,
    param_facts,
    prose_width,
    use_color,
    wrap,
)

#: The action column's width: the longest action word.
_ACTION_WIDTH = len("delete")

#: What every deleted trial keeps, after the one thing a deletion cannot undo.
_KEEPS = (
    "Each deleted trial keeps its recorded value, rank and attempt records, including stdout.log and stderr.log. "
    "A later reading can test those logs and re-read copies of the files its metric, constraints, "
    "observations and JSON gates read. File gates check those copies when available. "
    "For other artifacts, the original verdict stands. A later reading can supply a missing "
    "pass for the same attempt and identical gate. "
    "Without either record, the missing artifact fails the gate."
)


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


def _render_prune_plan(
    plan: PrunePlan,
    config: str,
    *,
    command: str,
    confirm: bool,
    busy: bool | None,
    width: int | None,
    color: bool,
) -> str:
    """Render the plan, and in report mode the size to delete and the command that deletes it.

    :param PrunePlan plan: The plan.
    :param str config: The config path as typed.
    :param str command: The shell-quoted ``prune ... --confirm`` command.
    :param bool confirm: Whether the plan is being carried out rather than reported.
    :param bool | None busy: Whether another operation holds the experiment lock; ``None``
        when the probe could not run.
    :param int | None width: Terminal width prose wraps to, or None for one line per statement.
    :param bool color: Whether to style the text.
    :return str: The report.
    """
    # Per phase, its heading and rows: action, trial, size, last column, and a path to show.
    sections: list[tuple[str, list[tuple[str, str, str, str, Path | None]]]] = []
    for phase in plan.phases:
        rows: list[tuple[str, str, str, str, Path | None]] = [
            ("finish", "", _size_text(size), f"left in {PRUNING_DIR}/ by a stopped prune", path)
            for path, size in phase.leftovers
        ]
        # The directory's own name, as `status` shows a winner's: a rerun that scored in a
        # directory another trial opened has a number of its own.
        directories = [entry.path.name.partition("__")[0] for entry in phase.entries]
        trial_counts = Counter(directories)
        for entry, directory in zip(phase.entries, directories, strict=True):
            # A rerun scored under its own number, which is the one `status` lists the state by.
            rerun = entry.scored is not None and entry.scored != entry.trial
            state = f"trial {entry.scored} {entry.state}" if rerun else entry.state
            action, label = "delete", " ".join([state, *param_facts(entry.params)]).strip()
            if entry.kept is not None:
                action, label = "keep", entry.kept
            shown = entry.path if entry.kept is None or trial_counts[directory] > 1 else None
            rows.append((action, directory, _size_text(entry.size), label, shown))
        deleted = sum(entry.kept is None for entry in phase.entries)
        heading = f"{phase.phase.name}: no trial directories"
        if phase.entries:
            heading = f"{phase.phase.name}: delete {deleted} of {_directories(len(phase.entries))}"
        sections.append((heading, rows))

    every_row = [row for _heading, rows in sections for row in rows]
    trial_width = max((len(row[1]) for row in every_row), default=0)
    size_width = max((len(row[2]) for row in every_row), default=0)
    lines = [f"phasesweep prune{GAP}{config}" + (f"{GAP}--confirm" if confirm else "")]
    if not confirm:
        lines.extend(wrap("Report only: nothing is deleted without --confirm.", width))
    for heading, rows in sections:
        lines.extend(["", *wrap(heading, width, subsequent_indent=INDENT)])
        for action, trial, size, label, path in rows:
            lead = f"{INDENT}{action.ljust(_ACTION_WIDTH)}{GAP}{trial.ljust(trial_width)}{GAP}"
            lead += f"{size.rjust(size_width)}{GAP}"
            drawn = wrap(label, width, indent=lead, subsequent_indent=" " * len(lead))
            if color and action != "keep":
                word = paint(action, "warning", color=True)
                drawn[0] = INDENT + word + drawn[0][len(INDENT) + len(action) :]
            lines.extend(drawn)
            if path is not None:
                # The path goes whole under the trial column, so it can be copied.
                dimmed = paint(display_path(path), "path", color=color)
                lines.append(f"{INDENT}{' ' * (_ACTION_WIDTH + len(GAP))}{dimmed}")
    lines.append("")
    if not every_row or all(row[0] == "keep" for row in every_row):
        lines.append("Nothing to delete.")
    elif not confirm:
        lines.extend(
            wrap(
                "Deleted trainer files cannot be restored: a run that would select a deleted "
                f"trial refuses and names it. The directories to delete total "
                f"{_size_text(plan.deletion_size)}. Retained copies and hard links affect how "
                "much space is reclaimed. "
                f"{_KEEPS}",
                width,
            )
        )
        if busy:
            refused = "A run holds this experiment's lock, so --confirm is refused until it stops."
            lines.extend(wrap(refused, width))
        lines.extend(["", "Delete them:", f"{INDENT}{command}"])
    return "\n".join(lines)


def prune_command(
    experiment: Experiment,
    config: str,
    *,
    command: str,
    rerun: str,
    busy: bool | None,
    confirm: bool,
) -> None:
    """Print the plan on stdout, and with ``confirm`` carry it out, a line per removed directory.

    :param Experiment experiment: The config as the command resolved it.
    :param str config: The config path as typed.
    :param str command: The shell-quoted ``prune ... --confirm`` command.
    :param str rerun: The shell-quoted ``run`` command for the same config.
    :param bool | None busy: Whether a run holds the experiment's lock, for the report and for
        the step of a refusal that waits on a run.
    :param bool confirm: Delete the directories instead of only reporting them.
    :raises ExperimentLockBusyError: With ``confirm``, another operation holds the lock.
    :raises PruneReadingChangedError: The next run of this config re-reads finished trials; the
        step ends with ``rerun`` on its own line.
    :raises PhaseSweepError: While a run holds the lock, the same wait, whose step is to prune
        again after that run.
    """
    width, color = prose_width(sys.stdout), use_color(sys.stdout)

    def show(plan: PrunePlan) -> None:
        """Print the plan.

        :param PrunePlan plan: The plan.
        """
        click.echo(
            _render_prune_plan(
                plan, config, command=command, confirm=confirm, busy=busy, width=width, color=color
            )
        )

    def deleted(path: Path, size: int) -> None:
        """Report one removed directory as it goes.

        :param Path path: The directory's path before it was moved aside, or a leftover.
        :param int size: Its size.
        """
        shown = paint(display_path(path), "path", color=color)
        click.echo(f"deleted{GAP}{_size_text(size)}{GAP}{shown}")

    try:
        if not confirm:
            show(plan_prune(experiment, active=busy is True))
            return
        plan = prune_trial_directories(experiment, planned=show, deleted=deleted)
    except PruneReadingChangedError as exc:
        # The engine knows the step but not the command line that names this config.
        raise PruneReadingChangedError(
            str(exc), remediation=f"{operator_step(exc)}\n{rerun}"
        ) from exc
    count = len(plan.deletions) + sum(len(phase.leftovers) for phase in plan.phases)
    if count:
        text = (
            f"Deleted {_directories(count)}. Their total size before deletion was "
            f"{_size_text(plan.deletion_size)}."
        )
        click.echo("\n".join(wrap(text, width)))
