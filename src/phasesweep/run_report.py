"""The report of a ``phasesweep run``: the facts a person reads on the console, as blocks.

Progress lines are logged on ``phasesweep.report``: ``str()`` is the one-line text ``run.log``
carries and the progress renderer draws the same facts for a terminal. The banner, summary and
log path are drawn only for stderr.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import phase_draws
from phasesweep.engine.confound import _flagged_checks
from phasesweep.engine.state import PhaseCounts, Winner
from phasesweep.evidence.models import compile_wandb_query
from phasesweep.runtime.files import journal_file_path
from phasesweep.runtime.terminal import (
    GAP,
    INDENT,
    INPUT_DIGITS,
    MIN_TEXT_WIDTH,
    REPORT_LOGGER,
    ReportBlock,
    Style,
    and_list,
    display_path,
    fit_lines,
    hang,
    objective_text,
    pack,
    paint,
    paint_word,
    param_facts,
    path_lines,
    plural,
    significant,
    wrap,
)

report = logging.getLogger(REPORT_LOGGER)

#: The word that marks a winner's line, and so the width of the column its facts hang under.
_WINNER_WORD = "winner"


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
    """Say how many of a phase's trials rerun an interrupted trial or retry a failed one.

    :param int reruns: Reruns among the trials to run, at least one.
    :return str: ``1 of them a rerun``, or ``3 of them reruns``.
    """
    return f"{reruns:,} of them {'a rerun' if reruns == 1 else 'reruns'}"


def taken_clause(taken: Mapping[str, int]) -> str:
    """Say how many trials other phases trained, and which.

    :param Mapping[str, int] taken: Positive counts by the phase that trained the measurement.
    :return str: For example ``1 taken from depth``, or ``3 taken from depth and width``.
    """
    return f"{sum(taken.values()):,} taken from {and_list(sorted(taken))}"


def nothing_to_run_clauses(
    finished: int, taken: Mapping[str, int] | None, condition: str = ""
) -> list[str]:
    """Say that a phase needs no trial, and which trials meet its target.

    :param int finished: Finished trials the phase trained itself.
    :param Mapping[str, int] | None taken: Trials it took, by the phase that trained them.
    :param str condition: What that rests on, defaults to nothing.
    :return list[str]: The clauses, with the finished trials left out when it only took some.
    """
    clauses = [f"nothing to run{condition}"]
    if finished or not taken:
        clauses.append(f"{plural(finished, 'trial')} already finished")
    if taken:
        clauses.append(taken_clause(taken))
    return clauses


@dataclass(frozen=True)
class ProgressLine(ReportBlock):
    """A progress line: facts beside a phase name, and a labelled note such as a trial's cause."""

    phase: str
    label_width: int
    head: tuple[str, ...]
    tail: tuple[str, ...] = ()
    #: A labelled note under the facts, or on the name's line when there are none.
    note: str | None = None
    note_label: str = "reason:"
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
        if not self.head and self.note:
            return hang(lead, fit_lines(self.note, width - len(lead), label=self.note_label))
        lines = _lay_out(
            self.phase, self.label_width, self.head, self.tail, width, separator=self.separator
        )
        if self.marked is not None:
            word, style = self.marked
            lines[0] = paint_word(lines[0], word, style, start=len(lead), color=color)
        if self.note:
            lines.extend(fit_lines(self.note, width, label=self.note_label, indent=" " * len(lead)))
        return lines

    def __str__(self) -> str:
        """Return the block on one line, the note last.

        :return str: The one-line text.
        """
        facts = self.separator.join([*self.head, *self.tail])
        note = [f"{self.note_label} {self.note}".lstrip()] if self.note else []
        return GAP.join([self.phase, *([facts] if facts else []), *note])


def phase_column(experiment: Experiment) -> int:
    """Return the width of the phase-name column of the run's progress lines and warnings.

    :param Experiment experiment: The experiment whose phases the lines name.
    :return int: The longest phase name.
    """
    return max(len(item.name) for item in experiment.phases)


def progress_line(
    experiment: Experiment,
    phase: Phase,
    head: Sequence[str],
    tail: Sequence[str] = (),
    *,
    note: str | None = None,
    note_label: str = "reason:",
    marked: tuple[str, Style] | None = None,
    separator: str = GAP,
) -> ProgressLine:
    """Build a progress line whose phase-name column fits every phase of the experiment.

    :param Experiment experiment: The experiment, for the width of the phase-name column.
    :param Phase phase: The phase the line names.
    :param Sequence[str] head: Facts packed first.
    :param Sequence[str] tail: Facts that may start a line of their own.
    :param str | None note: A note such as the first line of a recorded cause, if any.
    :param str note_label: The note's label, defaults to ``reason:``; empty for a sentence that
        stands alone.
    :param tuple[str, Style] | None marked: Word to style and its style, if any.
    :param str separator: Text between two facts, defaults to two spaces.
    :return ProgressLine: The block to log.
    """
    width = phase_column(experiment)
    return ProgressLine(
        phase.name, width, tuple(head), tuple(tail), note, note_label, marked, separator
    )


def winner_facts(winner: Winner, metric_name: str) -> tuple[list[str], list[str]]:
    """Split a phase winner into the facts that stay with its line and those that may move below.

    :param Winner winner: The phase's selected winner.
    :param str metric_name: Name the objective is shown under.
    :return tuple[list[str], list[str]]: The head (trial, objective, an accepted partial result)
        and the tail (configuration and, for a repeats phase, reducer, spread and members).
    """
    head = [f"trial {winner.trial_number}", f"{metric_name} {objective_text(winner.metric)}"]
    completion = winner.completion
    if completion.get("incomplete"):
        head.append(
            f"INCOMPLETE {completion['finished_trials']}/{completion['requested_trials']} "
            f"finished ({completion['timeout_scope']} timeout)"
        )
    tail = param_facts(winner.params, INPUT_DIGITS)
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
    experiment: Experiment,
    phase: Phase,
    *,
    finished: int,
    remaining: int,
    reruns: int,
    taken: Mapping[str, int] | None = None,
) -> ProgressLine:
    """Build the line that opens a phase: what it will run, or that it has nothing to run.

    :param Experiment experiment: The experiment, for the width of the phase-name column.
    :param Phase phase: The phase the run reached.
    :param int finished: Trials the phase trained that count toward its target already, none of
        them taken.
    :param int remaining: Trials still needed to reach ``phase.n_trials``, none of them taken.
    :param int reruns: Reruns among those, for interrupted trials and retried failures.
    :param Mapping[str, int] | None taken: Trials taken from other phases, by the phase that
        trained them, defaults to none.
    :return ProgressLine: The block to log.
    """
    if remaining == 0:
        clauses = nothing_to_run_clauses(finished, taken)
    else:
        clauses = [f"{plural(remaining, 'trial')} to run"]
        if reruns:
            clauses.append(rerun_clause(reruns))
        clauses.append(f"{phase.n_jobs} at a time")
        if taken:
            clauses.append(taken_clause(taken))
        if finished:
            clauses.append(f"{finished} already finished")
    return progress_line(experiment, phase, clauses, separator=", ")


def winner_line(experiment: Experiment, phase: Phase, winner: Winner) -> ProgressLine:
    """Build the line that closes a phase with its winner.

    :param Experiment experiment: The experiment, for the objective's name and the label width.
    :param Phase phase: The phase the winner belongs to.
    :param Winner winner: The selected winner.
    :return ProgressLine: The block to log.
    """
    head, tail = winner_facts(winner, experiment.metric.name)
    head = [f"{_WINNER_WORD}: {head[0]}", *head[1:]]
    return progress_line(experiment, phase, head, tail, marked=(_WINNER_WORD, "winner"))


#: Width of the label column in the banner, after its two-column indent.
_BANNER_LABEL_WIDTH = 10


def _labelled(
    label: str,
    value: str | list[str],
    *,
    is_path: bool = False,
    indent: str,
    column: int,
    width: int,
    color: bool,
) -> list[str]:
    """Hang a value beside a styled label padded to ``column``.

    :param str label: The label text.
    :param str | list[str] value: Text to fit, or lines already drawn.
    :param bool is_path: Whether the text is a path, dim and never split: on its own line under
        the label when it does not fit after it.
    :param str indent: Prefix before the label.
    :param int column: Columns the indent and padded label take.
    :param int width: Columns available to each line.
    :param bool color: Whether to style the label and a path.
    :return list[str]: The lines, the label on the first only.
    """
    lead = indent + paint(label, "label", color=color) + " " * (column - len(indent) - len(label))
    if isinstance(value, list):
        return hang(lead, value, visible=column)
    if is_path:
        return path_lines(lead, value, width, visible=column, under=indent, color=color)
    room = max(width - column, MIN_TEXT_WIDTH)
    return hang(lead, wrap(value, room) if len(value) > room else [value], visible=column)


def storage_text(experiment: Experiment) -> str:
    """Name where a run records its trials: the journal file, or that nothing outlives the run.

    :param Experiment experiment: The experiment; ``auto`` storage resolves under its artifact root.
    :return str: The journal file as :func:`display_path` spells it, or that none is kept.
    """
    url = experiment.resolved_storage
    if url is None:
        return "none (storage: null keeps no trials between runs)"
    return display_path(journal_file_path(url))


def trackers_text(experiment: Experiment) -> str:
    """Name the services a run reads results from, MLflow and W&B, never a credential.

    :param Experiment experiment: The experiment; W&B is named from each phase's compiled query,
        so a phase whose only W&B reader is a gate names it too.
    :return str: The services, comma-separated, or ``none``.
    """
    names = []
    if experiment.mlflow is not None:
        names.append(f"mlflow {experiment.mlflow.tracking_uri}")
    for phase in experiment.phases:
        query = compile_wandb_query(experiment, phase.gates)
        if query is not None:
            name = f"wandb {query.source.entity}/{query.source.project}"
            if name not in names:
                names.append(name)
    return ", ".join(names) or "none"


def gpu_text(phase: Phase) -> str:
    """Name a phase's GPU policy with the device list the config sets, if any.

    :param Phase phase: The phase.
    :return str: For example ``none`` or ``whole_node ids 0,1``.
    """
    if phase.gpu_ids is not None:
        return f"{phase.gpu_policy} ids {','.join(str(index) for index in phase.gpu_ids)}"
    return phase.gpu_policy


def _phase_plans(experiment: Experiment, room: int) -> list[str]:
    """Draw one line per phase, its columns sized from the displayed data.

    The trial and job counts are right-aligned. When the GPU policy would overrun ``room`` on any
    phase's line, every phase puts it on a line of its own under the counts; when even the counts
    overrun, each phase packs its facts under its name instead.

    :param Experiment experiment: The experiment about to run.
    :param int room: Columns available to each line.
    :return list[str]: The lines, a phase's continuation lines after its first.
    """
    phases = experiment.phases
    name_width = max(len(phase.name) for phase in phases)
    trials_width = max(len(f"{phase.n_trials:,}") for phase in phases)
    jobs_width = max(len(f"{phase.n_jobs:,}") for phase in phases)
    sampling = [phase.sampler.type if phase_draws(phase) else "fixed" for phase in phases]
    gpus = [f"gpu {gpu_text(phase)}" for phase in phases]
    trials = [
        f"{phase.n_trials:>{trials_width},} {'trial' if phase.n_trials == 1 else 'trials'}"
        for phase in phases
    ]
    jobs = [f"{phase.n_jobs:>{jobs_width},} at a time" for phase in phases]
    sizes = [max(len(cell) for cell in column) for column in (trials, sampling, jobs)]
    heads = [
        f"{phase.name:<{name_width}}{GAP}"
        + GAP.join([trial.ljust(sizes[0]), draws.ljust(sizes[1]), job.ljust(sizes[2])])
        for phase, trial, draws, job in zip(phases, trials, sampling, jobs, strict=True)
    ]
    if all(len(head) + len(GAP) + len(gpu) <= room for head, gpu in zip(heads, gpus, strict=True)):
        return [head + GAP + gpu for head, gpu in zip(heads, gpus, strict=True)]
    if all(len(head) <= room for head in heads):
        under = " " * (name_width + len(GAP))
        return [line for head, gpu in zip(heads, gpus, strict=True) for line in (head, under + gpu)]
    return [
        line
        for phase, draws, gpu in zip(phases, sampling, gpus, strict=True)
        for line in _lay_out(
            phase.name,
            name_width,
            [plural(phase.n_trials, "trial")],
            [draws, f"{phase.n_jobs} at a time", gpu],
            room,
        )
    ]


def banner(
    experiment: Experiment,
    *,
    config_path: str,
    workdir: str,
    log_path: str,
    from_phase: str | None,
    width: int,
    color: bool,
) -> list[str]:
    """Draw the banner a live run opens with.

    :param Experiment experiment: The experiment about to run.
    :param str config_path: The config file, as the console shows it.
    :param str workdir: The directory the run writes its artifacts under, as shown.
    :param str log_path: Absolute path of ``run.log``.
    :param str | None from_phase: The phase ``--from-phase`` starts at, if given.
    :param int width: Columns available to each line.
    :param bool color: Whether to style the labels and paths.
    :return list[str]: Banner lines followed by the blank line before progress.
    """
    column = len(INDENT) + _BANNER_LABEL_WIDTH
    room = max(width - column, MIN_TEXT_WIDTH)
    rows: list[tuple[str, str | list[str], bool]] = [
        ("config", config_path, True),
        ("phases", _phase_plans(experiment, room), False),
    ]
    if from_phase is not None:
        rows.append(("from", from_phase, False))
    rows.extend(
        [
            ("storage", storage_text(experiment), experiment.persistent),
            ("tracker", trackers_text(experiment), False),
            ("workdir", workdir, True),
            ("log", log_path, True),
        ]
    )
    lines = [f"{paint('phasesweep run', 'label', color=color)}{GAP}{experiment.experiment}", ""]
    for label, value, is_path in rows:
        lines.extend(
            _labelled(
                label,
                value,
                is_path=is_path,
                indent=INDENT,
                column=column,
                width=width,
                color=color,
            )
        )
    return [*lines, ""]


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


def log_path_lines(path: str, width: int, *, color: bool) -> list[str]:
    """Draw the run log's path whole, on its own line under ``log:`` when it does not fit after it.

    :param str path: Absolute path to the run log.
    :param int width: Columns available to each line.
    :param bool color: Whether to style the label and path.
    :return list[str]: The label and the path.
    """
    return _labelled(
        "log:", path, is_path=True, indent="", column=len("log: "), width=width, color=color
    )


def summary(
    experiment: Experiment,
    *,
    elapsed: float,
    counts: Mapping[str, PhaseCounts],
    winners: Mapping[str, Winner],
    from_phase: str | None,
    written: Sequence[str],
    next_command: str,
    show_winners_command: str,
    width: int,
    color: bool,
    launch_free_generation_id: str | None = None,
    replayed_generation_id: str | None = None,
) -> list[str]:
    """Draw a successful run's result or its replay notice.

    :param Experiment experiment: The experiment that ran.
    :param float elapsed: Wall-clock seconds the engine took.
    :param Mapping[str, PhaseCounts] counts: Trial counts of each phase the run executed.
    :param Mapping[str, Winner] winners: Every phase's winner; the advisories its selection
        logged (:attr:`Winner.advisory_facts`) are repeated as notes under it.
    :param str | None from_phase: The phase ``--from-phase`` started at; earlier phases are
        reported as skipped.
    :param Sequence[str] written: The files this run wrote, each as :func:`display_path` spells it.
    :param str next_command: The command that reads the result.
    :param str show_winners_command: The ``show-winners`` command a flagged winner points to.
    :param str | None launch_free_generation_id: The generation a run that launched no trial
        wrote only to publish its winners, which the headline names, defaults to None.
    :param int width: Columns available to each line.
    :param bool color: Whether to style labels, winner marks and paths.
    :param str | None replayed_generation_id: Existing publication when the run only replayed.
    :return list[str]: Summary lines beginning with the blank line after progress.
    """
    finish = f"Finished in {duration_text(elapsed)}"
    if replayed_generation_id is not None:
        headline = (
            f"{finish}: nothing to run; generation {replayed_generation_id} already publishes "
            "these winners."
        )
    else:
        headline = f"{finish}: {run_totals(counts)}"
        if launch_free_generation_id is not None:
            headline += (
                f". No trial launched; generation {launch_free_generation_id} publishes these "
                "winners under the current config."
            )
    lines = ["", *wrap(headline, width)]
    lines[1] = paint_word(lines[1], finish, "label", color=color)
    next_line = f"{paint('Next:', 'label', color=color)} {next_command}"
    if replayed_generation_id is not None:
        return [*lines, "", next_line]

    name_width = max((len(phase.name) for phase in experiment.phases), default=0)
    pad = INDENT + " " * (name_width + len(GAP))
    notes = pad + " " * len(f"{_WINNER_WORD}{GAP}")

    def note(label: str, text: str) -> list[str]:
        """Draw a labelled warning under the winner's facts.

        :param str label: The warning's label.
        :param str text: The warning.
        :return list[str]: The warning's lines.
        """
        drawn = fit_lines(text, width - len(notes), label=label)
        drawn[0] = paint_word(drawn[0], label, "warning", color=color)
        return [notes + line for line in drawn]

    reached = {phase.name for _index, phase in experiment.phases_from(from_phase)}
    if experiment.phases:
        lines.append("")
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
            if counted.taken:
                # A later gate can reject a taken row, so beside several counts the clause names
                # their total instead of seeming to belong to one of them.
                whole = "them" if len(clauses) == 1 else f"the {counted.counted}"
                count, source = taken_clause(counted.taken).split(" ", 1)
                clauses.append(f"{count} of {whole} {source}")
        counts_lines = _lay_out(
            phase.name, name_width, clauses, (), width - len(INDENT), separator=", "
        )
        lines.extend(INDENT + line for line in counts_lines)
        winner = winners.get(phase.name)
        if winner is None:
            continue
        head, tail = winner_facts(winner, experiment.metric.name)
        drawn = _lay_out(_WINNER_WORD, len(_WINNER_WORD), [*head, *tail], (), width - len(pad))
        drawn[0] = paint_word(drawn[0], _WINNER_WORD, "winner", color=color)
        lines.extend(pad + line for line in drawn)
        if winner.confound is not None and (flagged := _flagged_checks(winner.confound)):
            lines.extend(note("flagged:", ", ".join(flagged)))
            details = paint("details:", "label", color=color)
            lines.append(f"{notes}{details} {show_winners_command}")
        for fact in winner.advisory_facts:
            lines.extend(note("note:", fact))
        if counted is not None:
            lines.extend(
                pad
                + paint(display_path(path), "path", color=color)
                + ("" if path.exists() else f"{GAP}(pruned or removed)")
                for path in counted.winner_dirs
            )
    if written:
        # Each path is a line of its own, never wrapped, so a person or agent can copy it.
        lines.extend(["", paint("Written", "label", color=color)])
        lines.extend(INDENT + paint(path, "path", color=color) for path in written)
    return [*lines, "", next_line]


def run_totals(counts: Mapping[str, PhaseCounts]) -> str:
    """Count the phases and trials a run covered, as the summary headline and ``run.log`` say it.

    The trials one phase took from another are named beside their count.

    :param Mapping[str, PhaseCounts] counts: Trial counts toward each executed phase's
        ``n_trials``, as ``status --trials`` counts them, with the previous run's share.
    :return str: For example ``2 phases, 6 trials (1 taken from depth), 4 from a previous run``.
    """
    trials = plural(sum(item.counted for item in counts.values()), "trial")
    if taken := sum((Counter(item.taken) for item in counts.values()), Counter()):
        trials += f" ({taken_clause(taken)})"
    earlier = sum(item.earlier for item in counts.values())
    return f"{plural(len(counts), 'phase')}, {trials}, {earlier} from a previous run"
