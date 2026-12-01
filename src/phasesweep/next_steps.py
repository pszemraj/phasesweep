"""The next steps the CLI prints, each naming a command spelled as the operator typed it.

A run's closing block names ``status`` and ``show-winners``; a stopped run, a stopped
``sync-tracking`` and pending MLflow work name the command that continues; an idle ``status``
names ``sync-tracking`` for ended runs that saved none of their outcomes. Every command carries the
config path and ``--set`` assignments from :func:`config_arguments`, so it pastes as is.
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
from phasesweep.engine.reread import PendingRereadNotice
from phasesweep.engine.run import TerminalReport
from phasesweep.errors import PhaseSweepError, operator_step
from phasesweep.run_report import Summary, nothing_to_run, summary
from phasesweep.runtime.terminal import (
    command_line,
    display_path,
    path_word,
    plural,
    terminal_width,
    wrap,
    wrap_labeled,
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
    refusal: PhaseSweepError,
    width: int | None,
    *,
    label: str = "",
    indent: str = "",
    rerun: str | None = None,
) -> list[str]:
    """Draw a refusal, its ``fix:`` step and the commands the step sets off, which stay whole.

    :param PhaseSweepError refusal: The refusal or notice.
    :param int | None width: Columns to wrap the prose to, or None for one line per sentence.
    :param str label: Text before the diagnosis, such as ``phasesweep:``, defaults to none.
    :param str indent: Prefix of every line, defaults to none.
    :param str | None rerun: The run command a pending re-read asks for, defaults to None.
    :return list[str]: The lines.
    """
    step, *commands = operator_step(refusal).split("\n")
    if isinstance(refusal, PendingRereadNotice) and rerun is not None:
        commands.append(rerun)
    if width is None:
        prose = [*f"{label}{' ' if label else ''}{refusal}".splitlines(), f"fix: {step}"]
    else:
        room = width - len(indent)
        diagnosis = wrap_labeled(label, str(refusal), room) if label else wrap(str(refusal), room)
        prose = [*diagnosis, *wrap_labeled("fix:", step, room)]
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

    Stamps, not the time the run started: a filesystem with one-second timestamps dates a file
    written in the run's first second before the run's start time. A generation summary needs
    no stamp, since a run that did not replay its generation is the one that writes it.

    :param Experiment config: The config about to run.
    :return dict[Path, OutputStamp | None]: Each phase's ``trials.csv`` with its stamp.
    """
    paths = [_trials_csv_path(config, phase.name) for phase in config.phases]
    return {path: _output_stamp(path) for path in paths}


def closing_block(
    config: Experiment,
    outcome: TerminalReport,
    *,
    elapsed: float,
    before: Mapping[Path, OutputStamp | None],
    config_path: Path,
    settings: tuple[str, ...],
    from_phase: str | None,
) -> Summary:
    """Build what a successful run closes with: its summary, or that it had nothing to run.

    :param Experiment config: The config that ran.
    :param TerminalReport outcome: The engine's report of the finished invocation.
    :param float elapsed: Seconds the engine took.
    :param Mapping[Path, OutputStamp | None] before: :func:`output_stamps` from before the
        run; a file is listed when it differs from its stamp there or had none.
    :param Path config_path: The config path as typed.
    :param tuple[str, ...] settings: The ``--set`` assignments as typed.
    :param str | None from_phase: The ``--from-phase`` value, if given.
    :return Summary: The block to print.
    """
    next_command = config_command("status", config_path, settings, "--trials")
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
        show_winners_command=config_command("show-winners", config_path, settings),
        launch_free_generation_id=(
            outcome.generation_id if outcome.published_without_launch else None
        ),
    )


def echo_sync_step(config: Experiment, config_path: Path, settings: tuple[str, ...]) -> None:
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
        command = config_command("sync-tracking", config_path, settings)
        click.echo(f"MLflow: to send what is pending without training, run:\n{command}", err=True)


def unsaved_tracking_comment(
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
    command = config_command("sync-tracking", config_path, settings)
    return (
        f"# MLflow: {plural(count, 'ended run')} saved none of {its} outcomes, so {its} runs "
        f"may still show RUNNING. Save and send them:\n# {command}"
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
        done = f"; pending records could not be counted ({str(exc).rstrip('.')})"
    else:
        if not counts.pending:
            return "phasesweep: stopped with nothing pending."
        done = f" with {count_text(counts.records, counts.creations)} pending"
    return stopped_text(command, step="send what is left", done=done)
