"""The report of a ``phasesweep run``: the facts a person reads on the console, as blocks.

Each block is one fact of the run, held as plain values. The progress blocks (phase start, trial,
rerun, skipped phase and winner) are logged on ``phasesweep.report``: ``str()`` is the one-line
text that ``run.log`` and captured records carry, and ``render`` draws the same facts for a
terminal of a given width, styled only when the caller says so. The banner, the closing summary,
the replay sentence and the log line are written to stderr by the CLI and reach no log file, so
they have ``render`` alone. Nothing here touches a stream or a clock, so a block's text is a pure function
of its fields.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from phasesweep.config.models import Experiment, Phase, _wandb_query
from phasesweep.config.search import phase_draws
from phasesweep.engine.confound import _flagged_checks
from phasesweep.engine.state import InterruptedReruns, PhaseCounts, Winner
from phasesweep.runtime.terminal import (
    GAP,
    INDENT,
    MIN_TEXT_WIDTH,
    REPORT_LOGGER,
    ReportBlock,
    Style,
    break_path,
    directory_lines,
    display_path,
    hang,
    objective_text,
    pack,
    paint,
    paint_word,
    param_text,
    plural,
    significant,
    wrap,
    wrap_labeled,
)

report = logging.getLogger(REPORT_LOGGER)

#: The word that marks a winner's line, and so the width of the column its facts hang under.
_WINNER_WORD = "winner"

#: How the console styles a trial state that needs attention; other states print plain.
_STATE_STYLES: dict[str, Style] = {"FAIL": "error", "INFEASIBLE": "error", "INTERRUPTED": "warning"}


def _lay_out(
    label: str,
    label_width: int,
    head: Sequence[str],
    tail: Sequence[str],
    width: int,
    *,
    separator: str = GAP,
) -> list[str]:
    """Lay out facts after a padded label: on one line when it fits, else packed under the text.

    :param str label: Text of the label column.
    :param int label_width: Width the label column is padded to.
    :param Sequence[str] head: Facts packed first.
    :param Sequence[str] tail: Facts that start a line of their own when the whole would overrun.
    :param int width: Columns available to each line.
    :param str separator: Text between two facts, defaults to two spaces.
    :return list[str]: The lines, the label column blank after the first.
    """
    lead = f"{label:<{label_width}}{GAP}"
    line = lead + separator.join([*head, *tail])
    if len(line) <= width:
        return [line.rstrip()]
    room = width - len(lead)
    return hang(
        lead, [*pack(head, room, separator=separator), *pack(tail, room, separator=separator)]
    )


def rerun_clause(reruns: int) -> str:
    """Say how many of a phase's trials rerun an interrupted trial or retry a failed grid cell.

    :param int reruns: Reruns among the trials to run, at least one.
    :return str: ``1 of them a rerun``, or ``3 of them reruns``.
    """
    return f"{reruns:,} of them {'a rerun' if reruns == 1 else 'reruns'}"


@dataclass(frozen=True)
class ProgressLine(ReportBlock):
    """A progress line: facts beside a phase name, and a labelled note such as a trial's cause."""

    phase: str
    label_width: int
    head: tuple[str, ...]
    tail: tuple[str, ...] = ()
    #: Label and text of a note under the facts, or on the name's line when there are none.
    note: tuple[str, str] | None = None
    #: A word of the first line and the style the console gives it.
    marked: tuple[str, Style] | None = None
    separator: str = GAP

    def render(self, width: int, *, color: bool) -> list[str]:
        """Draw the facts beside the phase name or below it, and the note under them.

        :param int width: Columns available to each line.
        :param bool color: Whether to style the marked word.
        :return list[str]: The lines of the block.
        """
        lead = f"{self.phase:<{self.label_width}}{GAP}"
        if not self.head and self.note is not None:
            return hang(lead, wrap_labeled(*self.note, width - len(lead)))
        lines = _lay_out(
            self.phase, self.label_width, self.head, self.tail, width, separator=self.separator
        )
        if self.marked is not None:
            word, style = self.marked
            lines[0] = paint_word(lines[0], word, style, start=len(lead), color=color)
        if self.note is not None:
            lines.extend(wrap_labeled(*self.note, width, indent=" " * len(lead)))
        return lines

    def __str__(self) -> str:
        """Return the block on one line, the note last.

        :return str: The one-line text.
        """
        facts = self.separator.join([*self.head, *self.tail])
        note = () if self.note is None else (" ".join(self.note),)
        return GAP.join([self.phase, *([facts] if facts else []), *note])


def _line(
    experiment: Experiment,
    phase: Phase,
    head: Sequence[str],
    tail: Sequence[str] = (),
    *,
    reason: str | None = None,
    marked: tuple[str, Style] | None = None,
    separator: str = GAP,
) -> ProgressLine:
    """Build a progress line whose phase-name column fits every phase of the experiment.

    :param Experiment experiment: The experiment, for the width of the phase-name column.
    :param Phase phase: The phase the line names.
    :param Sequence[str] head: Facts packed first.
    :param Sequence[str] tail: Facts that may start a line of their own.
    :param str | None reason: First line of a recorded cause, if any.
    :param tuple[str, Style] | None marked: Word to style and its style, if any.
    :param str separator: Text between two facts, defaults to two spaces.
    :return ProgressLine: The block to log.
    """
    return ProgressLine(
        phase.name,
        max(len(item.name) for item in experiment.phases),
        tuple(head),
        tuple(tail),
        ("reason:", reason) if reason else None,
        marked,
        separator,
    )


def winner_facts(winner: Winner, metric_name: str) -> tuple[list[str], list[str]]:
    """Split a phase winner into the facts that stay with its line and those that may move below.

    The winner's trial, objective and an accepted partial result make the head. The sampled
    configuration and, for a repeats phase, the reducer, spread and member trials make the tail.

    :param Winner winner: The phase's selected winner.
    :param str metric_name: Name the objective is shown under.
    :return tuple[list[str], list[str]]: The head and the tail.
    """
    head = [f"trial {winner.trial_number}", f"{metric_name} {objective_text(winner.metric)}"]
    completion = winner.completion
    if completion.get("incomplete"):
        head += [
            f"INCOMPLETE {completion['finished_trials']}/{completion['requested_trials']} finished",
            f"timeout scope {completion['timeout_scope']}",
        ]
    tail = [f"{key}={param_text(value)}" for key, value in winner.params.items()]
    group = winner.repeats
    if group is not None:
        spread = group["spread"]
        tail += [
            f"{group['reduce']} of {spread['n']} repeats of {group['key']}",
            f"sd {significant(spread['sd'], 4)}",
            f"range {objective_text(spread['min'])}..{objective_text(spread['max'])}",
            f"members {', '.join(str(member['trial_number']) for member in group['members'])}",
        ]
    return head, tail


def phase_start(
    experiment: Experiment, phase: Phase, *, finished: int, remaining: int, reruns: int
) -> ProgressLine:
    """Build the line that opens a phase of a live run: what it will run, or that it replays.

    :param Experiment experiment: The experiment, for the width of the phase-name column.
    :param Phase phase: The phase about to run or replay.
    :param int finished: Trials that count toward its target already.
    :param int remaining: Trials still needed to reach ``phase.n_trials``.
    :param int reruns: Reruns among those, for interrupted trials and retried grid cells.
    :return ProgressLine: The block to log.
    """
    if remaining == 0:
        clauses = [
            "nothing to run",
            f"{plural(finished, 'trial')} already finished",
            "replaying the recorded result",
        ]
    else:
        clauses = [f"{plural(remaining, 'trial')} to run"]
        if reruns:
            clauses.append(rerun_clause(reruns))
        clauses.append(f"{phase.n_jobs} at a time")
        if finished:
            clauses.append(f"{finished} already finished")
    return _line(experiment, phase, clauses, separator=", ")


def _configuration_tail(params: dict[str, object], repeat: tuple[str, object] | None) -> list[str]:
    """Name what a trial runs, for the start of its line's tail: params, then its repeat.

    :param dict[str, object] params: Sampled configuration, repeat key excluded.
    :param tuple[str, object] | None repeat: Repeat key and value the trial runs, if any.
    :return list[str]: One ``key=value`` fact per param, then ``repeat key=value``.
    """
    tail = [f"{key}={param_text(item)}" for key, item in params.items()]
    if repeat is not None:
        tail.append(f"repeat {repeat[0]}={param_text(repeat[1])}")
    return tail


def trial_line(
    experiment: Experiment,
    phase: Phase,
    *,
    number: int,
    state: str,
    value: float | None,
    seconds: float | None,
    finished: int,
    params: dict[str, object],
    repeat: tuple[str, object] | None,
    rerun_of: object,
    reason: str | None,
    recovered: bool = False,
) -> ProgressLine:
    """Build the line for one finished trial from its recorded values.

    :param Experiment experiment: The experiment, for the objective's name and the label width.
    :param Phase phase: The trial's phase.
    :param int number: Trial number within the phase.
    :param str state: The state the trial is counted under.
    :param float | None value: The objective, ``None`` when the trial produced none.
    :param float | None seconds: Trainer wall-clock seconds, ``None`` when none were recorded.
    :param int finished: The trial's place in the phase's completion order.
    :param dict[str, object] params: Sampled configuration, repeat key excluded.
    :param tuple[str, object] | None repeat: Repeat key and value this trial ran, if any.
    :param object rerun_of: Trial number this one reruns, ``None`` for a first attempt.
    :param str | None reason: First line of the recorded cause, if any.
    :param bool recovered: Whether a later run's recovery settled the trial, not its own run.
    :return ProgressLine: The block to log.
    """
    facts = [
        f"trial {number}",
        state,
        None if value is None else f"{experiment.metric.name} {objective_text(value)}",
        None if seconds is None else duration_text(seconds),
        f"{finished}/{phase.n_trials}",
    ]
    tail = _configuration_tail(params, repeat)
    if rerun_of is not None:
        tail.append(f"rerun of {rerun_of}")
    if recovered:
        tail.append("recovered")
    style = _STATE_STYLES.get(state)
    return _line(
        experiment,
        phase,
        [fact for fact in facts if fact is not None],
        tail,
        reason=reason,
        marked=None if style is None else (state, style),
    )


def trial_start_line(
    experiment: Experiment,
    phase: Phase,
    *,
    number: int,
    gpu: str | None,
    params: dict[str, object],
    repeat: tuple[str, object] | None,
    resumes: object,
) -> ProgressLine:
    """Build the line for a trial whose trainer is about to start.

    :param Experiment experiment: The experiment, for the label width.
    :param Phase phase: The trial's phase.
    :param int number: Trial number within the phase.
    :param str | None gpu: The devices the trainer sees, ``None`` or empty when it leases none.
    :param dict[str, object] params: Sampled configuration, repeat key excluded.
    :param tuple[str, object] | None repeat: Repeat key and value this trial runs, if any.
    :param object resumes: The interrupted trial this rerun continues in its directory, ``None``
        for a trial that starts in a directory of its own.
    :return ProgressLine: The block to log.
    """
    tail = _configuration_tail(params, repeat)
    if resumes is not None:
        tail.append(f"resumes trial {resumes}")
    return _line(
        experiment, phase, [f"trial {number}", "RUNNING", *([f"gpu {gpu}"] if gpu else [])], tail
    )


def rerun_line(
    experiment: Experiment, phase: Phase, *, number: int, source: int, reason: str | None
) -> ProgressLine:
    """Build the line for a trial scheduled again.

    :param Experiment experiment: The experiment, for the label width.
    :param Phase phase: The rerun's phase.
    :param int number: Trial number of the rerun.
    :param int source: Trial number it repeats.
    :param str | None reason: First line of the source's recorded cause, if any.
    :return ProgressLine: The block to log.
    """
    return _line(experiment, phase, [f"trial {number}", f"RERUN of trial {source}"], reason=reason)


def skipped_line(experiment: Experiment, phase: Phase, why: str) -> ProgressLine:
    """Build the line for a phase a resumed run does not execute.

    :param Experiment experiment: The experiment, for the label width.
    :param Phase phase: The skipped phase.
    :param str why: Where its winner comes from, or that it has none.
    :return ProgressLine: The block to log.
    """
    return replace(_line(experiment, phase, ()), note=("skipped:", why))


def winner_line(experiment: Experiment, phase: Phase, winner: Winner) -> ProgressLine:
    """Build the line that closes a phase with its winner.

    :param Experiment experiment: The experiment, for the objective's name and the label width.
    :param Phase phase: The phase the winner belongs to.
    :param Winner winner: The selected winner.
    :return ProgressLine: The block to log.
    """
    head, tail = winner_facts(winner, experiment.metric.name)
    return _line(
        experiment,
        phase,
        [f"{_WINNER_WORD}: {head[0]}", *head[1:]],
        tail,
        marked=(_WINNER_WORD, "winner"),
    )


#: Width of the label column in the banner, after its two-column indent.
_BANNER_LABEL_WIDTH = 10


@dataclass(frozen=True)
class BannerRow:
    """One labelled value of the banner, drawn dim and broken at slashes when it is a path."""

    label: str
    text: str
    is_path: bool = False


def _value_lines(row: BannerRow, room: int, *, color: bool) -> list[str]:
    """Fit a row's value to ``room`` columns: a path dim and broken at slashes, prose wrapped.

    :param BannerRow row: The row.
    :param int room: Columns left after the label column.
    :param bool color: Whether to style a path.
    :return list[str]: The value's lines, without the label column.
    """
    if len(row.text) <= room:
        lines = [row.text]
    else:
        lines = break_path(row.text, room) if row.is_path else wrap(row.text, room)
    return [paint(line, "path", color=color) for line in lines] if row.is_path else lines


def _labelled(label: str, lines: list[str], *, indent: str, column: int, color: bool) -> list[str]:
    """Hang ``lines`` beside a styled label padded to ``column``.

    :param str label: The label text.
    :param list[str] lines: The value's lines.
    :param str indent: Prefix before the label.
    :param int column: Columns the indent and padded label take.
    :param bool color: Whether to style the label.
    :return list[str]: The lines, the label on the first only.
    """
    lead = indent + paint(label, "label", color=color) + " " * (column - len(indent) - len(label))
    return hang(lead, lines, visible=column)


@dataclass(frozen=True)
class Banner:
    """What a run is about to do: the experiment, its phases and where everything goes."""

    experiment: str
    #: Each phase's name and the facts of what it will run.
    phases: tuple[tuple[str, tuple[str, ...]], ...]
    #: The labelled values; the phases are drawn after the first.
    rows: tuple[BannerRow, ...]

    def render(self, width: int, *, color: bool) -> list[str]:
        """Draw the banner as labelled rows under its title.

        :param int width: Columns available to each line.
        :param bool color: Whether to style the labels and paths.
        :return list[str]: The lines, ending with a blank line that separates the progress.
        """
        column = len(INDENT) + _BANNER_LABEL_WIDTH
        room = max(width - column, MIN_TEXT_WIDTH)
        name_width = max(len(name) for name, _facts in self.phases)
        plans = [
            line
            for name, facts in self.phases
            for line in _lay_out(name, name_width, facts[:1], facts[1:], room)
        ]
        rows = [(row.label, _value_lines(row, room, color=color)) for row in self.rows]
        lines = [f"{paint('phasesweep run', 'label', color=color)}{GAP}{self.experiment}", ""]
        for label, drawn in [rows[0], ("phases", plans), *rows[1:]]:
            lines.extend(_labelled(label, drawn, indent=INDENT, column=column, color=color))
        return [*lines, ""]


def _gpu_fact(phase: Phase) -> str:
    """Name a phase's GPU policy with the device list the config sets, if any.

    :param Phase phase: The phase.
    :return str: For example ``gpu none`` or ``gpu single_per_trial ids 0,1``.
    """
    if phase.gpu_ids is not None:
        return f"gpu {phase.gpu_policy} ids {','.join(str(index) for index in phase.gpu_ids)}"
    if phase.gpu_devices is not None:
        return f"gpu {phase.gpu_policy} devices {','.join(phase.gpu_devices)}"
    return f"gpu {phase.gpu_policy}"


def _trackers(experiment: Experiment) -> str:
    """Name the services a run reads results from, MLflow and W&B, or ``none``.

    Only the target is named, never a credential or an environment value. W&B is named from
    each phase's compiled query, the one its trials read, so a phase whose only W&B reader is
    an evidence gate names it too.

    :param Experiment experiment: The experiment.
    :return str: The services, comma-separated, or ``none``.
    """
    names = []
    if experiment.mlflow is not None:
        names.append(f"mlflow {experiment.mlflow.tracking_uri}")
    for phase in experiment.phases:
        query = _wandb_query(experiment, phase.gates)
        if query is not None:
            name = f"wandb {query.source.entity}/{query.source.project}"
            if name not in names:
                names.append(name)
    return ", ".join(names) or "none"


def banner(
    experiment: Experiment,
    *,
    config_path: str,
    workdir: str,
    log_path: str,
    from_phase: str | None,
) -> Banner:
    """Build the banner a live run opens with.

    :param Experiment experiment: The experiment about to run.
    :param str config_path: The config file, as the console shows it.
    :param str workdir: The directory the run writes its artifacts under, as shown.
    :param str log_path: Absolute path of ``run.log``.
    :param str | None from_phase: The phase ``--from-phase`` starts at, if given.
    :return Banner: The block to log.
    """
    phases = tuple(
        (
            phase.name,
            (
                plural(phase.n_trials, "trial"),
                phase.sampler.type if phase_draws(phase) else "fixed",
                f"{phase.n_jobs} at a time",
                _gpu_fact(phase),
            ),
        )
        for phase in experiment.phases
    )
    rows = [
        BannerRow("config", config_path, is_path=True),
        *([BannerRow("from", from_phase)] if from_phase is not None else []),
        BannerRow(
            "storage", "none (in memory)" if experiment.storage is None else experiment.storage
        ),
        BannerRow("tracker", _trackers(experiment)),
        BannerRow("workdir", workdir, is_path=True),
        BannerRow("log", log_path, is_path=True),
    ]
    return Banner(experiment.experiment, phases, tuple(rows))


def duration_text(seconds: float) -> str:
    """Format an elapsed time: tenths of a second under a minute, then minutes and hours.

    :param float seconds: Elapsed wall-clock seconds.
    :return str: For example ``3.1s``, ``2m05s`` or ``1h02m05s``.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{rest:02d}s"
    return f"{minutes}m{rest:02d}s"


@dataclass(frozen=True)
class SummaryPhase:
    """One phase of the closing summary: how its trials ended and what won."""

    name: str
    counts: tuple[str, ...]
    winner: tuple[str, ...]
    #: Directory of each trial the winner stands on, as the console shows it.
    winner_dirs: tuple[str, ...] = ()
    #: Confound checks the winner's selection flagged, in report order.
    flagged: tuple[str, ...] = ()
    #: :func:`interrupted_clause` of the phase's results, ``None`` when no result reran.
    interrupted: str | None = None


#: The label of the line that says how many of a phase's results reran an interrupted trial.
INTERRUPTED_LABEL = "interrupted:"


def interrupted_clause(reruns: InterruptedReruns) -> str | None:
    """Say how many of a phase's results reran an interrupted trial, as every report words it.

    It is a fact, not a warning: a rerun continues its source's work by design.

    :param InterruptedReruns reruns: The phase's counts (:func:`_interrupted_reruns`).
    :return str | None: Such as ``2 of 13 results came from a rerun, the winner among them; 1
        scored from an earlier attempt's result``, or ``None`` when no result reran.
    """
    if not reruns.reruns:
        return None
    text = f"{reruns.reruns} of {plural(reruns.results, 'result')} came from a rerun"
    if reruns.winner:
        text += ", the winner among them"
    if reruns.earlier_attempt:
        text += f"; {reruns.earlier_attempt} scored from an earlier attempt's result"
    return text


@dataclass(frozen=True)
class Summary:
    """What a finished run did and where it went: counts, winners, files and the next command."""

    headline: str
    next_command: str
    phases: tuple[SummaryPhase, ...] = ()
    written_root: str = ""
    written: tuple[str, ...] = ()
    #: The ``show-winners`` command, as typed, that a flagged winner's line points to.
    show_winners_command: str = ""

    def render(self, width: int, *, color: bool) -> list[str]:
        """Draw the summary in sections separated by blank lines; commands stay on one line.

        :param int width: Columns available to each line.
        :param bool color: Whether to style the labels, the winner mark and the paths.
        :return list[str]: The lines, starting with a blank line that separates the progress.
        """
        headline = wrap(self.headline, width)
        headline[0] = paint_word(headline[0], self.headline.split(":")[0], "label", color=color)
        sections = [headline, self._phase_lines(width, color=color)]
        if self.written:
            head = f"Written under {self.written_root}"
            drawn = (
                [head]
                if len(head) <= width
                else ["Written under", *break_path(self.written_root, width, indent=INDENT)]
            )
            drawn[0] = paint_word(drawn[0], "Written under", "label", color=color)
            sections.append(
                [*drawn, *(INDENT + paint(p, "path", color=color) for p in self.written)]
            )
        sections.append([f"{paint('Next:', 'label', color=color)} {self.next_command}"])
        return [line for section in sections if section for line in ["", *section]]

    def _phase_lines(self, width: int, *, color: bool) -> list[str]:
        """Draw each phase's counts and, under them, its winner and the notes on it.

        :param int width: Columns available to each line.
        :param bool color: Whether to style the labels, the winner mark and the paths.
        :return list[str]: The lines, empty when the summary names no phase.
        """
        name_width = max((len(phase.name) for phase in self.phases), default=0)
        pad = INDENT + " " * (name_width + len(GAP))
        notes = pad + " " * len(f"{_WINNER_WORD}{GAP}")

        def note(label: str, text: str, style: Style) -> list[str]:
            """Draw a labelled note under the winner's facts.

            :param str label: The note's label.
            :param str text: The note.
            :param Style style: How the console styles the label.
            :return list[str]: The note's lines.
            """
            drawn = wrap_labeled(label, text, width - len(notes))
            drawn[0] = paint_word(drawn[0], label, style, color=color)
            return [notes + line for line in drawn]

        lines: list[str] = []
        for phase in self.phases:
            counts = _lay_out(
                phase.name, name_width, phase.counts, (), width - len(INDENT), separator=", "
            )
            lines.extend(INDENT + line for line in counts)
            if not phase.winner:
                continue
            winner = _lay_out(_WINNER_WORD, len(_WINNER_WORD), phase.winner, (), width - len(pad))
            winner[0] = paint_word(winner[0], _WINNER_WORD, "winner", color=color)
            lines.extend(pad + line for line in winner)
            if phase.flagged:
                lines.extend(note("flagged:", ", ".join(phase.flagged), "warning"))
                details = paint("details:", "label", color=color)
                lines.append(f"{notes}{details} {self.show_winners_command}")
            if phase.interrupted is not None:
                lines.extend(note(INTERRUPTED_LABEL, phase.interrupted, "label"))
            dirs = directory_lines(phase.winner_dirs, width=width - len(pad), color=color)
            lines.extend(pad + line for line in dirs)
        return lines


@dataclass(frozen=True)
class LogLine:
    """The last line of a run: where ``run.log`` is, its path broken at slashes to fit."""

    path: str

    def render(self, width: int, *, color: bool) -> list[str]:
        """Draw the label and the path, any later line indented under the path.

        :param int width: Columns available to each line.
        :param bool color: Whether to style the label and the path.
        :return list[str]: The lines of the log line.
        """
        column = len("log: ")
        row = BannerRow("log:", self.path, is_path=True)
        lines = _value_lines(row, max(width - column, MIN_TEXT_WIDTH), color=color)
        return _labelled(row.label, lines, indent="", column=column, color=color)


def summary(
    experiment: Experiment,
    *,
    elapsed: float,
    counts: Mapping[str, PhaseCounts],
    winners: Mapping[str, Winner],
    from_phase: str | None,
    written_root: str,
    written: Sequence[str],
    next_command: str,
    show_winners_command: str,
    launch_free_generation_id: str | None = None,
) -> Summary:
    """Build the summary a successful run closes with.

    :param Experiment experiment: The experiment that ran.
    :param float elapsed: Wall-clock seconds the engine took.
    :param Mapping[str, PhaseCounts] counts: Trial counts of each phase the run executed.
    :param Mapping[str, Winner] winners: Every phase's winner.
    :param str | None from_phase: The phase ``--from-phase`` started at; earlier phases are
        reported as skipped.
    :param str written_root: The directory the written files are under, as shown.
    :param Sequence[str] written: The files this run wrote, relative to ``written_root``.
    :param str next_command: The command that reads the result.
    :param str show_winners_command: The ``show-winners`` command a flagged winner points to.
    :param str | None launch_free_generation_id: The generation a run that launched no trial
        wrote only to publish its winners, which the headline names, defaults to None.
    :return Summary: The block to log.
    """
    reached = {phase.name for _index, phase in experiment.phases_from(from_phase)}
    phases = []
    for phase in experiment.phases:
        counted = counts.get(phase.name) if phase.name in reached else None
        if phase.name not in reached:
            clauses = ["skipped"]
        elif counted is None:
            clauses = ["trial counts unavailable"]
        else:
            named = [
                (counted.complete, "complete"),
                (counted.failed, "failed"),
                (counted.infeasible, "infeasible"),
            ]
            clauses = [f"{count} {name}" for count, name in named if count] or ["no trials"]
            if counted.interrupted:
                clauses[-1] += f" ({counted.interrupted} interrupted)"
        winner = winners.get(phase.name)
        head, tail = ([], []) if winner is None else winner_facts(winner, experiment.metric.name)
        directories = () if winner is None or counted is None else counted.winner_dirs
        phases.append(
            SummaryPhase(
                phase.name,
                tuple(clauses),
                (*head, *tail),
                tuple(display_path(path) for path in directories),
                ()
                if winner is None or winner.confound is None
                else tuple(_flagged_checks(winner.confound)),
                None if counted is None else interrupted_clause(counted.reruns),
            )
        )
    headline = f"Finished in {duration_text(elapsed)}: {run_totals(counts)}"
    if launch_free_generation_id is not None:
        headline += (
            f". No trial launched; generation {launch_free_generation_id} publishes these "
            "winners under the current config."
        )
    return Summary(
        headline, next_command, tuple(phases), written_root, tuple(written), show_winners_command
    )


def run_totals(counts: Mapping[str, PhaseCounts]) -> str:
    """Count the phases and trials a run covered, as the summary headline and ``run.log`` say it.

    The trials are those that count toward each phase's ``n_trials``, as the ``status --trials``
    headings count them, and the previous run's share is the part of them it recorded.

    :param Mapping[str, PhaseCounts] counts: Trial counts of each phase the run executed.
    :return str: For example ``2 phases, 6 trials, 4 from a previous run``.
    """
    trials = sum(item.counted for item in counts.values())
    earlier = sum(item.earlier for item in counts.values())
    return (
        f"{plural(len(counts), 'phase')}, {plural(trials, 'trial')}, {earlier} from a previous run"
    )


def nothing_to_run(
    *, elapsed: float, counts: Mapping[str, PhaseCounts], generation_id: str, next_command: str
) -> Summary:
    """Build the closing block of a run that replayed a published result unchanged.

    :param float elapsed: Wall-clock seconds the engine took.
    :param Mapping[str, PhaseCounts] counts: Trial counts of each phase the run replayed.
    :param str generation_id: The generation that already publishes the winners.
    :param str next_command: The command that reads the result.
    :return Summary: The block to print: the sentence and the command, no phases.
    """
    trials = sum(item.counted for item in counts.values())
    return Summary(
        f"Finished in {duration_text(elapsed)}: nothing to run, {plural(trials, 'trial')} "
        f"already finished, and generation {generation_id} already publishes these winners.",
        next_command,
    )
