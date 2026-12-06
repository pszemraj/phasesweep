"""The next steps the CLI prints: refusals with their fix, and commands spelled as typed.

Every command carries the config path and ``--set`` assignments from :func:`config_command`, so
it pastes as is.
"""

from __future__ import annotations

import stat
import sys
from collections.abc import Mapping
from pathlib import Path

import click

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import PublicationAccessError
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_summary_path,
    _trials_csv_path,
)
from phasesweep.engine.pending import PendingNotice, PendingRereadNotice
from phasesweep.engine.run import TerminalReport
from phasesweep.errors import PhaseSweepError, operator_step, uncounted_records, with_fix
from phasesweep.run_report import summary
from phasesweep.runtime.terminal import (
    command_line,
    display_path,
    fit_lines,
    path_word,
    plural,
    terminal_width,
    wrap,
)


def config_command(
    subcommand: str, config_path: Path, settings: tuple[str, ...], *options: str
) -> str:
    """Build a shell-quoted command that names the config and ``--set`` assignments as typed.

    :param str subcommand: The ``phasesweep`` subcommand.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :param str options: Arguments after the assignments.
    :return str: The command on one line.
    """
    assignments = (part for item in settings for part in ("--set", item))
    return command_line(subcommand, path_word(config_path), *assignments, *options)


def refusal_lines(
    refusal: PhaseSweepError | PendingNotice,
    width: int | None,
    *,
    label: str = "",
    indent: str = "",
    rerun: str | None = None,
) -> list[str]:
    """Draw a refusal, its ``fix:`` step and the commands the step sets off, which stay whole.

    :param PhaseSweepError | PendingNotice refusal: The refusal, or a status notice that carries
        its own step.
    :param int | None width: Columns to wrap the prose to, or None for one line per sentence.
    :param str label: Text before the diagnosis, such as ``phasesweep:``, defaults to none.
    :param str indent: Prefix of every line, defaults to none.
    :param str | None rerun: The run command a pending re-read asks for, defaults to None.
    :return list[str]: The lines.
    """
    fix = operator_step(refusal) if isinstance(refusal, PhaseSweepError) else refusal.remediation
    step, *commands = fix.split("\n")
    if isinstance(refusal, PendingRereadNotice) and rerun is not None:
        commands.append(rerun)
    if width is None:
        prose = with_fix(f"{label}{' ' if label else ''}{refusal}", step).splitlines()
    else:
        room = width - len(indent)
        prose = [
            *fit_lines(str(refusal), room, label=label),
            *fit_lines(step, room, label="fix:"),
        ]
    return [indent + line for line in (*prose, *commands)]


def stopped_text(command: str, *, step: str, done: str = "") -> str:
    """Say that a command was stopped by a signal and that rerunning it does ``step``.

    :param str command: The shell-quoted command that repeats the stopped one.
    :param str step: What rerunning it does, such as ``resume``.
    :param str done: What the stop left, appended to ``stopped``, defaults to nothing.
    :return str: The sentence wrapped to stderr's width, then the command whole on its own line.
    """
    sentence = f"phasesweep: stopped{done}. Rerun the same command to {step}:"
    return "\n".join([*wrap(sentence, terminal_width(sys.stderr)), command])


#: A file's inode, size, modification time and change time, which a rewrite changes.
OutputStamp = tuple[int, int, int, int]


def _output_stamp(path: Path) -> OutputStamp | None:
    """Stamp a run output file, or say there is none.

    :param Path path: An output file the closing block may list.
    :return OutputStamp | None: The stamp, or None when no regular file is there.
    """
    try:
        info = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def output_stamps(config: Experiment) -> dict[Path, OutputStamp | None]:
    """Stamp the per-phase output files before a run, to tell the files it writes from those it finds.

    :param Experiment config: The config about to run.
    :return dict[Path, OutputStamp | None]: Each phase's ``trials.csv`` with its stamp.
    """
    # Stamps, not the start time: one-second timestamps date a file written in the run's first
    # second before its start. The generation summary needs none: a non-replayed run writes it.
    return {
        path: _output_stamp(path)
        for path in (_trials_csv_path(config, phase.name) for phase in config.phases)
    }


def closing_block(
    config: Experiment,
    outcome: TerminalReport,
    *,
    elapsed: float,
    before: Mapping[Path, OutputStamp | None],
    config_path: Path,
    settings: tuple[str, ...],
    from_phase: str | None,
    width: int,
    color: bool,
) -> list[str]:
    """Build what a successful run closes with: its summary, or that it had nothing to run.

    :param Experiment config: The config that ran.
    :param TerminalReport outcome: The engine's report of the finished invocation.
    :param float elapsed: Seconds the engine took.
    :param Mapping[Path, OutputStamp | None] before: :func:`output_stamps` from before the
        run; a file is listed when it differs from its stamp there or had none.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :param str | None from_phase: The ``--from-phase`` value, if given.
    :param int width: Columns available to the summary.
    :param bool color: Whether to style the closing lines.
    :return list[str]: The summary lines.
    """
    next_command = config_command("status", config_path, settings, "--trials")
    written_root = ""
    written: list[str] = []
    if outcome.replayed_generation_id is None:
        root = _experiment_dir(config)
        written_root = display_path(root)
        candidates = [_generation_summary_path(config, outcome.generation_id), *before]
        written = [
            path.relative_to(root).as_posix()
            for path in candidates
            if path.is_relative_to(root)
            and (stamp := _output_stamp(path)) is not None
            and stamp != before.get(path)
        ]
    return summary(
        config,
        elapsed=elapsed,
        counts=outcome.phase_counts,
        winners=outcome.winners or {},
        from_phase=from_phase,
        written_root=written_root,
        written=written,
        next_command=next_command,
        show_winners_command=config_command("show-winners", config_path, settings),
        width=width,
        color=color,
        replayed_generation_id=outcome.replayed_generation_id,
        launch_free_generation_id=(
            outcome.generation_id if outcome.published_without_launch else None
        ),
    )


def echo_sync_step(config: Experiment, config_path: Path, settings: tuple[str, ...]) -> None:
    """Print the ``sync-tracking`` command, whole, when a run leaves MLflow work pending.

    :param Experiment config: The config the run was started with.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    """
    if config.mlflow is None:
        return
    from phasesweep.tracking.publication import delivery_counts

    try:
        pending = delivery_counts(config).pending
    except (OSError, ValueError):
        # The engine's closing lines already report a count that failed.
        return
    if pending:
        command = config_command("sync-tracking", config_path, settings)
        click.echo(f"MLflow: to send what is pending without training, run:\n{command}", err=True)


def unsaved_tracking_comment(
    config: Experiment, config_path: Path, settings: tuple[str, ...]
) -> str | None:
    """Name the missing MLflow summary records of ended runs in idle status.

    :param Experiment config: The config status reads.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :return str | None: The comment and its command, or ``None`` when no unsaved run can be shown.
    """
    if config.mlflow is None:
        return None
    from phasesweep.tracking.publication import owed_summaries

    try:
        count = len(owed_summaries(config)[0])
    except (OSError, PublicationAccessError):
        return None
    if not count:
        return None
    its, runs = ("its", "run") if count == 1 else ("their", "runs")
    command = config_command("sync-tracking", config_path, settings)
    return (
        f"# MLflow: {plural(count, 'run')} ended before saving {its} MLflow summary, so MLflow "
        f"may still show {its} summary {runs} as RUNNING, without winner tags. Save and send:\n"
        f"# {command}"
    )


def sync_stopped_text(config: Experiment, generation_id: str | None, command: str) -> str:
    """Say what a shutdown left pending in sync-tracking's scope, and how to send it.

    :param Experiment config: The config sync-tracking ran with.
    :param str | None generation_id: Its ``--generation`` value, if given.
    :param str command: The shell-quoted command that repeats it.
    :return str: The sentence, wrapped to the terminal, then the command on a line of its own.
    """
    from phasesweep.tracking.publication import delivery_counts
    from phasesweep.tracking.session import count_text

    try:
        counts = delivery_counts(config, generation_id, shared=True)
    except (OSError, ValueError) as exc:
        done = f"; {uncounted_records(exc)}"
    else:
        if not counts.pending:
            return "phasesweep: stopped with nothing pending."
        done = f" with {count_text(counts.records, counts.creations)} pending"
    return stopped_text(command, step="send what is left", done=done)
