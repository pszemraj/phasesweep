"""The next steps the CLI prints, each naming a command spelled as the operator typed it.

A run's closing block names ``status`` and ``show-winners``; a stopped run, a stopped
``sync-tracking`` and pending MLflow work name the command that continues; an idle ``status``
names ``sync-tracking`` for ended runs that saved none of their outcomes. Every command carries the
config path and ``--set`` assignments from :func:`_config_arguments`, so it pastes as is.
"""

from __future__ import annotations

import stat
import sys
from collections.abc import Mapping
from pathlib import Path

import click

from phasesweep.config.models import Experiment
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_summary_path,
    _trials_csv_path,
)
from phasesweep.engine.run import TerminalReport
from phasesweep.errors import STORAGE_NULL_KEEPS_NOTHING
from phasesweep.run_report import NothingToRun, Summary, nothing_to_run, summary
from phasesweep.runtime.terminal import (
    command_line,
    display_path,
    path_word,
    plural,
    terminal_width,
    wrap,
)


def _config_arguments(config_path: Path, settings: tuple[str, ...]) -> list[str]:
    """List the arguments that name an experiment's config on a command line, as typed.

    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :return list[str]: The path, with ``./`` before one that starts with ``-``, then each ``--set``
        and its assignment, ready for :func:`command_line`.
    """
    return [path_word(config_path), *(part for item in settings for part in ("--set", item))]


def _rerun_command(config_path: Path, settings: tuple[str, ...], from_phase: str | None) -> str:
    """Build the shell-quoted ``phasesweep run`` command that repeats an invocation.

    Only what decides which trials run is repeated; ``--verbose`` changes the log alone.

    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :param str | None from_phase: The ``--from-phase`` value, if given.
    :return str: The command, quoted so it can be pasted into a shell.
    """
    return command_line(
        "run",
        *_config_arguments(config_path, settings),
        *(() if from_phase is None else ("--from-phase", from_phase)),
    )


def _resume_hint(config: Experiment, *, command: str, width: int) -> str:
    """Name the next step after a run was stopped by SIGINT, SIGHUP or SIGTERM.

    :param Experiment config: The config the stopped run was started with.
    :param str command: The shell-quoted command that repeats the run.
    :param int width: Terminal columns the sentence wraps to; the command stays on one line.
    :return str: The sentence, then the command on a line of its own, printed last so the
        cleanup log above it is not the final word.
    """
    if config.persistent:
        sentence = "phasesweep: stopped. Rerun the same command to resume."
    else:
        sentence = (
            "phasesweep: stopped. Rerun the same command to start over: "
            f"{STORAGE_NULL_KEEPS_NOTHING}."
        )
    return "\n".join([*wrap(sentence, width), command])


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

    Stamps, not the time the run started: a filesystem with one-second timestamps dates a file
    written in the run's first second before the run's start time. A generation summary needs
    no stamp, since a run that did not replay its generation is the one that writes it.

    :param Experiment config: The config about to run.
    :return dict[Path, OutputStamp | None]: Each phase's ``trials.csv`` with its stamp.
    """
    paths = [_trials_csv_path(config, phase.name) for phase in config.phases]
    return {path: _output_stamp(path) for path in paths}


def _closing_block(
    config: Experiment,
    outcome: TerminalReport,
    *,
    elapsed: float,
    before: Mapping[Path, OutputStamp | None],
    config_path: Path,
    settings: tuple[str, ...],
    from_phase: str | None,
) -> Summary | NothingToRun:
    """Build what a successful run closes with: its summary, or that it had nothing to run.

    :param Experiment config: The config that ran.
    :param TerminalReport outcome: The engine's report of the finished invocation.
    :param float elapsed: Seconds the engine took.
    :param Mapping[Path, OutputStamp | None] before: :func:`output_stamps` from before the
        run; a file is listed when it differs from its stamp there or had none.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :param str | None from_phase: The ``--from-phase`` value, if given.
    :return Summary | NothingToRun: The block to print.
    """
    next_command = command_line("status", *_config_arguments(config_path, settings), "--trials")
    if outcome.replayed_generation_id is not None:
        return nothing_to_run(
            elapsed=elapsed,
            counts=outcome.phase_counts,
            generation_id=outcome.replayed_generation_id,
            next_command=next_command,
        )
    root = _experiment_dir(config)
    candidates = [
        _generation_summary_path(config, outcome.generation_id),
        *(_trials_csv_path(config, phase.name) for phase in config.phases),
    ]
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
        written_root=display_path(root),
        written=written,
        next_command=next_command,
        show_winners_command=command_line(
            "show-winners", *_config_arguments(config_path, settings)
        ),
        launch_free_generation_id=(
            outcome.generation_id if outcome.published_without_launch else None
        ),
    )


def _echo_sync_step(config: Experiment, config_path: Path, settings: tuple[str, ...]) -> None:
    """Print the ``sync-tracking`` command as typed when a run leaves MLflow work pending.

    The engine's closing warning says in words what that command needs, as it also goes to
    ``run.log``; this line gives the command itself, whole so it pastes. Nothing is printed when
    nothing is pending or the count fails, which the engine's closing lines already report.

    :param Experiment config: The config the run was started with.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    """
    if config.mlflow is None:
        return
    from phasesweep.tracking.publication import delivery_status

    try:
        pending = delivery_status(config)["pending"]
    except (OSError, ValueError):
        return
    if pending:
        command = command_line("sync-tracking", *_config_arguments(config_path, settings))
        click.echo(f"MLflow: to send what is pending without training, run:\n{command}", err=True)


def _unsaved_tracking_comment(
    config: Experiment, config_path: Path, settings: tuple[str, ...]
) -> str | None:
    """Say, for an idle status, that ended runs saved none of their MLflow outcomes.

    :param Experiment config: The config status reads.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :return str | None: The comment and its command, or ``None`` when every ended run saved them.
    """
    if config.mlflow is None:
        return None
    from phasesweep.tracking.publication import owed_summaries

    count = len(owed_summaries(config)[0])
    if not count:
        return None
    its = "its" if count == 1 else "their"
    command = command_line("sync-tracking", *_config_arguments(config_path, settings))
    return (
        f"# MLflow: {plural(count, 'ended run')} saved none of {its} outcomes, so {its} runs "
        f"may still show RUNNING. Save and send them:\n# {command}"
    )


def _sync_stopped_text(config: Experiment, generation_id: str | None, command: str) -> str:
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
        stopped = f"phasesweep: stopped; what stays pending could not be counted ({exc})."
    else:
        if not counts.pending:
            return "phasesweep: stopped with nothing pending."
        stopped = (
            f"phasesweep: stopped with {count_text(counts.records, counts.creations)} pending."
        )
    sentence = f"{stopped} Rerun the same command to send what is left:"
    return "\n".join([*wrap(sentence, terminal_width(sys.stderr)), command])
