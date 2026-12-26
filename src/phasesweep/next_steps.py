"""The next steps the CLI prints: refusals with their fix, and commands spelled as typed.

Every command carries the config path and ``--set`` assignments from :func:`config_command`, so
it pastes as is.
"""

from __future__ import annotations

import stat
import sys
from collections.abc import Mapping
from pathlib import Path

from phasesweep.config.models import Experiment
from phasesweep.engine.adoption_plan import PendingNotice
from phasesweep.engine.errors import PublicationAccessError
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_summary_path,
    _trials_csv_path,
)
from phasesweep.engine.run import TerminalReport
from phasesweep.errors import PhaseSweepError, uncounted_records, with_fix
from phasesweep.run_report import summary
from phasesweep.runtime.terminal import (
    command_line,
    display_path,
    fit_lines,
    path_word,
    plural,
    prose_width,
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
) -> list[str]:
    """Draw a refusal, its ``fix:`` step and the commands the step sets off, which stay whole.

    :param PhaseSweepError | PendingNotice refusal: The refusal, or a status notice, which has no
        step.
    :param int | None width: Columns to wrap the prose to, or None for one line per sentence.
    :param str label: Text before the diagnosis, such as ``phasesweep:``, defaults to none.
    :param str indent: Prefix of every line, defaults to none.
    :return list[str]: The lines.
    """
    fix = refusal.remediation if isinstance(refusal, PhaseSweepError) else None
    step, *commands = (fix or "").split("\n")
    if width is None:
        prose = with_fix(f"{label}{' ' if label else ''}{refusal}", step).splitlines()
    else:
        room = width - len(indent)
        prose = fit_lines(str(refusal), room, label=label)
        if step:
            prose = [*prose, *fit_lines(step, room, label="fix:")]
    return [indent + line for line in (*prose, *commands)]


def stopped_text(command: str, *, step: str, done: str = "") -> str:
    """Say that a command was stopped by a signal and that rerunning it does ``step``.

    :param str command: The shell-quoted command that repeats the stopped one.
    :param str step: What rerunning it does, such as ``resume``.
    :param str done: What the stop left, appended to ``stopped``, defaults to nothing.
    :return str: The sentence, wrapped when stderr is a terminal, then the command whole on its
        own line.
    """
    sentence = f"phasesweep: stopped{done}. Rerun the same command to {step}:"
    return "\n".join([*wrap(sentence, prose_width(sys.stderr)), command])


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
    written: list[str] = []
    if outcome.replayed_generation_id is None:
        root = _experiment_dir(config)
        candidates = [_generation_summary_path(config, outcome.generation_id), *before]
        written = [
            display_path(path)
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


def unsaved_tracking_comment(config: Experiment) -> str | None:
    """Count what idle status still owes MLflow, for a run that ended before it could say so.

    A run that saves its summary prints this line itself as it closes.

    :param Experiment config: The config status reads.
    :return str | None: The comment, or ``None`` when every ended run saved its summary or the
        records cannot be read.
    """
    if config.mlflow is None:
        return None
    from phasesweep.tracking.publication import delivery_counts, owed_summaries
    from phasesweep.tracking.session import SYNC_TRACKING_STEP

    try:
        if not owed_summaries(config)[0]:
            return None
        pending = delivery_counts(config).pending
    except (OSError, ValueError, PublicationAccessError):
        return None
    return f"# MLflow: {plural(pending, 'result')} pending; {SYNC_TRACKING_STEP} retries them."


def sync_stopped_text(config: Experiment, generation_id: str | None, command: str) -> str:
    """Say what a shutdown left pending in sync-tracking's scope, and how to send it.

    :param Experiment config: The config sync-tracking ran with.
    :param str | None generation_id: Its ``--generation`` value, if given.
    :param str command: The shell-quoted command that repeats it.
    :return str: The sentence, wrapped to the terminal, then the command on a line of its own.
    """
    from phasesweep.tracking.publication import delivery_counts

    try:
        counts = delivery_counts(config, generation_id, shared=True)
    except (OSError, ValueError) as exc:
        done = f"; {uncounted_records(exc)}"
    else:
        if not counts.pending:
            return "phasesweep: stopped with nothing pending."
        done = f" with {plural(counts.pending, 'result')} pending"
    return stopped_text(command, step="send what is left", done=done)
