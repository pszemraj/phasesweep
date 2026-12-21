"""Plain-text trial tables for ``phasesweep status --trials``.

Tables print at their natural width; only prose (headings, notes, reasons) wraps to the terminal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, sampler_search_space
from phasesweep.engine.code_state import CodeStateGroup, patch_path
from phasesweep.engine.evidence import pruned_trials_note
from phasesweep.engine.paths import TRIALS_CSV_FILENAME
from phasesweep.engine.read import (
    _REPEAT_GROUP_COLUMN,
    _RERUN_OF_COLUMN,
    _TAKEN_FROM_COLUMN,
    RepeatGroupView,
    TrialTable,
    TrialTables,
)
from phasesweep.engine.state import OBSERVED_PREFIX
from phasesweep.next_steps import refusal_lines
from phasesweep.run_report import (
    INTERRUPTED_LABEL,
    duration_text,
    interrupted_clause,
    taken_clause,
)
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    json_object,
    json_required,
    number_or_none,
)
from phasesweep.runtime.terminal import (
    GAP,
    INDENT,
    display_path,
    fit_lines,
    objective_text,
    paint,
    param_text,
    path_lines,
    plural,
    wrap,
)

#: The word that marks a winning row, and so the width of the leading marker column.
_WINNER_WORD = "winner"


@dataclass(frozen=True)
class _Column:
    """One table column: its header, one text per row, and whether it aligns as a number."""

    header: str
    cells: tuple[str, ...]
    numeric: bool


def _number_text(value: JsonValue) -> str:
    """Format a measured value to six significant digits, ``-`` when there is none.

    :param JsonValue value: The row's value, ``None`` when no number was recorded.
    :return str: Terminal text for the cell.
    """
    number = number_or_none(value)
    return "-" if number is None else objective_text(number)


def _optional_text(value: JsonValue) -> str:
    """Format an identifier cell, ``-`` when the row has none.

    :param JsonValue value: A trial or group number, or ``None``.
    :return str: Terminal text for the cell.
    """
    return "-" if value is None else str(value)


def _by_params(
    phase: Phase,
    params: Sequence[JsonObject],
    numbers: Sequence[int],
    *,
    leave_out: str | None = None,
) -> tuple[list[int], list[_Column]]:
    """Order rows by their parameter values, ties by number, and build a column per parameter.

    :param Phase phase: The configured phase; its search space sets the column order and a
        categorical's choice order, with unlisted then missing values sorting last.
    :param Sequence[JsonObject] params: Each row's sampled params.
    :param Sequence[int] numbers: Each row's trial or group number.
    :param str | None leave_out: A key that gets no column, the repeat key of a group table.
    :return tuple[list[int], list[_Column]]: Row indices in display order, and the columns in
        that order, ``-`` where a row lacks the key.
    """
    space = sampler_search_space(phase.search_space, phase.repeats)
    names = [*space, *(key for row in params for key in row)]
    keys = list(dict.fromkeys(key for key in names if key != leave_out))

    def sort_key(index: int) -> tuple[list[tuple[int, float, str]], int]:
        """Order one row by its parameter values, left to right, then by number.

        :param int index: The row.
        :return tuple[list[tuple[int, float, str]], int]: Per column the value's kind (listed,
            unlisted, missing) and its order within that kind, then the row's number.
        """
        ordered: list[tuple[int, float, str]] = []
        for key in keys:
            value = params[index].get(key)
            param = space.get(key)
            if key not in params[index]:
                ordered.append((2, 0.0, ""))
            elif isinstance(param, CategoricalParam):
                choice = next((i for i, item in enumerate(param.choices) if item == value), None)
                ordered.append((1, 0.0, "") if choice is None else (0, float(choice), ""))
            elif (number := number_or_none(value)) is not None:
                ordered.append((0, number, ""))
            else:
                ordered.append((0, 0.0, str(value)))
        return ordered, numbers[index]

    order = sorted(range(len(params)), key=sort_key)
    columns = []
    for key in keys:
        present = [params[index][key] for index in order if key in params[index]]
        cells = (param_text(params[i][key]) if key in params[i] else "-" for i in order)
        numeric = bool(present) and all(number_or_none(value) is not None for value in present)
        columns.append(_Column(key, tuple(cells), numeric))
    return order, columns


def _table_lines(
    columns: Sequence[_Column],
    winners: Sequence[bool],
    *,
    width: int,
    color: bool,
    reasons: Sequence[str | None] = (),
) -> list[str]:
    """Render columns as an aligned table with a leading winner column, each reason under its row.

    :param Sequence[_Column] columns: Columns after the winner column.
    :param Sequence[bool] winners: Whether each row is a winner.
    :param int width: Terminal width the reason lines wrap to.
    :param bool color: Whether to style the winner rows.
    :param Sequence[str | None] reasons: Each row's recorded cause, ``None`` for none; may be empty.
    :return list[str]: The header line, then each row followed by its reason lines.
    """
    sizes = [max([len(column.header), *map(len, column.cells)]) for column in columns]

    def join(texts: Sequence[str]) -> str:
        """Join one row's padded cells, numbers right-aligned and text left-aligned.

        :param Sequence[str] texts: One text per column.
        :return str: The cells separated by two spaces.
        """
        return GAP.join(
            text.rjust(size) if column.numeric else text.ljust(size)
            for column, text, size in zip(columns, texts, sizes, strict=True)
        )

    # Cells are padded as plain text before styling, so escapes never count toward a column.
    blank = " " * len(_WINNER_WORD)
    lines = [f"{INDENT}{blank}{GAP}{join([column.header for column in columns])}".rstrip()]
    reason_indent = " " * (len(INDENT) + len(_WINNER_WORD) + len(GAP))
    for index, winner in enumerate(winners):
        body = f"{GAP}{join([column.cells[index] for column in columns])}".rstrip()
        if winner:
            lines.append(
                INDENT
                + paint(_WINNER_WORD, "winner", color=color)
                + paint(body, "label", color=color)
            )
        else:
            lines.append(f"{INDENT}{blank}{body}")
        reason = reasons[index] if reasons else None
        if reason:
            lines.extend(fit_lines(reason, width, label="reason:", indent=reason_indent))
    return lines


def _trial_lines(
    table: TrialTable, phase: Phase, experiment: Experiment, *, width: int, color: bool
) -> list[str]:
    """Render one phase's trials sorted by their parameter values.

    A phase whose trials ran under more than one code state gets a ``code`` column, labelling
    each state, and the labels' commits and patches under the table.

    :param TrialTable table: The phase's rows and the optional columns they carry.
    :param Phase phase: The configured phase, for its search space.
    :param Experiment experiment: The experiment, for the metric's name and the patch directory.
    :param int width: Terminal width the reason lines wrap to.
    :param bool color: Whether to style the winner rows.
    :return list[str]: The table, with a trial's reason under its row.
    """
    metric_name = experiment.metric.name
    params = [json_object(row["params"]) for row in table.rows]
    numbers = [json_required(row["trial"], int, label="trial") for row in table.rows]
    order, param_columns = _by_params(phase, params, numbers)
    rows = [table.rows[index] for index in order]
    columns = [
        _Column("trial", tuple(str(row["trial"]) for row in rows), numeric=True),
        _Column(metric_name, tuple(_number_text(row["value"]) for row in rows), numeric=True),
        *param_columns,
    ]
    if _REPEAT_GROUP_COLUMN in table.columns:
        cells = tuple(_optional_text(row[_REPEAT_GROUP_COLUMN]) for row in rows)
        columns.append(_Column("group", cells, numeric=True))
    columns.extend(
        _Column(name, tuple(_number_text(row[name]) for row in rows), numeric=True)
        for name in table.columns
        if name.startswith(OBSERVED_PREFIX)
    )
    columns.append(_Column("state", tuple(str(row["state"]) for row in rows), numeric=False))
    times = [number_or_none(row["duration_s"]) for row in rows]
    cells = tuple("-" if time is None else duration_text(time) for time in times)
    columns.append(_Column("time", cells, numeric=True))
    if _RERUN_OF_COLUMN in table.columns:
        cells = tuple(_optional_text(row[_RERUN_OF_COLUMN]) for row in rows)
        columns.append(_Column("rerun of", cells, numeric=True))
    if _TAKEN_FROM_COLUMN in table.columns:
        cells = tuple(_optional_text(row[_TAKEN_FROM_COLUMN]) for row in rows)
        columns.append(_Column("taken from", cells, numeric=False))
    labels = {
        number: _code_label(index)
        for index, group in enumerate(table.code_states)
        for number in group["trials"]
    }
    if labels:
        cells = tuple(
            labels.get(json_required(row["trial"], int, label="trial"), "-") for row in rows
        )
        columns.append(_Column("code", cells, numeric=False))
    return [
        *_table_lines(
            columns,
            [row["winner"] == "*" for row in rows],
            width=width,
            color=color,
            reasons=[
                reason if isinstance(reason := row.get("reason"), str) else None for row in rows
            ],
        ),
        *_code_legend_lines(table.code_states, experiment, color=color),
        *_winner_dir_lines(rows, width=width, color=color),
    ]


def _code_label(index: int) -> str:
    """Name the code state at ``index`` for the ``code`` column and its legend.

    :param int index: The state's position, ordered by its first trial.
    :return str: ``c1`` for the first state, ``c2`` for the second, and so on.
    """
    return f"c{index + 1}"


def _code_legend_lines(
    groups: Sequence[CodeStateGroup], experiment: Experiment, *, color: bool
) -> list[str]:
    """Name each labelled code state under the table, a patch path whole on its own line.

    :param Sequence[CodeStateGroup] groups: The phase's distinct code states, empty for none.
    :param Experiment experiment: The experiment whose patch directory holds the diffs.
    :param bool color: Whether to style the paths.
    :return list[str]: One line per state, plus its patch's line when it had uncommitted changes.
    """
    lines: list[str] = []
    for index, group in enumerate(groups):
        commit = f"{INDENT}code {_code_label(index)}: commit {group['commit'][:12]}"
        if group["diff"] is None:
            lines.append(commit)
            continue
        patch = display_path(patch_path(experiment, group["diff"]))
        lines.append(f"{commit} with uncommitted changes, saved in")
        lines.append(INDENT * 2 + paint(patch, "path", color=color))
    return lines


def _winner_dir_lines(rows: Sequence[JsonObject], *, width: int, color: bool) -> list[str]:
    """Name each winning trial's recorded directory under the table, whole like the table.

    :param Sequence[JsonObject] rows: The phase's trial rows.
    :param int width: Terminal width a label and its path must fit to share a line.
    :param bool color: Whether to style the paths.
    :return list[str]: One line per winning trial with a recorded directory, two when it is wide.
    """
    lines: list[str] = []
    for row in sorted(rows, key=lambda row: json_required(row["trial"], int, label="trial")):
        directory = row["trial_dir"]
        if row["winner"] != "*" or not isinstance(directory, str):
            continue
        label = f"{INDENT}winner trial {row['trial']} directory:"
        lines.extend(
            path_lines(
                f"{label} ",
                display_path(Path(directory)),
                width,
                visible=len(label) + 1,
                under=INDENT * 2,
                color=color,
            )
        )
    return lines


def _group_lines(
    groups: Sequence[RepeatGroupView], phase: Phase, *, width: int, color: bool
) -> list[str]:
    """Render a repeats phase's groups with the trial table's marker, params and sort.

    :param Sequence[RepeatGroupView] groups: The phase's repeat groups.
    :param Phase phase: The configured phase, for its search space and repeat key.
    :param int width: Terminal width the explanatory lines wrap to.
    :param bool color: Whether to style the winner rows.
    :return list[str]: Two explanatory lines, then the table.
    """
    order, param_columns = _by_params(
        phase,
        [group.params for group in groups],
        [group.group for group in groups],
        leave_out=None if phase.repeats is None else phase.repeats.key,
    )
    ordered = [groups[index] for index in order]
    columns = [
        _Column("group", tuple(str(group.group) for group in ordered), numeric=True),
        *param_columns,
        _Column(
            "n/expected",
            tuple(f"{group.n}/{group.expected}" for group in ordered),
            numeric=True,
        ),
        _Column("reduce", tuple(group.reduce for group in ordered), numeric=False),
    ]
    for name, values in (
        ("aggregate", [group.aggregate for group in ordered]),
        ("mean", [group.mean for group in ordered]),
        ("sd", [group.sd for group in ordered]),
        ("min", [group.min for group in ordered]),
        ("max", [group.max for group in ordered]),
    ):
        cells = tuple(_number_text(value) for value in values)
        columns.append(_Column(name, cells, numeric=True))
    eligible = tuple("yes" if group.eligible else "no" for group in ordered)
    columns.append(_Column("eligible", eligible, numeric=False))
    for name in sorted({name for group in groups for name in group.observed}):
        means = tuple(_number_text(group.observed.get(name)) for group in ordered)
        counts = tuple(str(group.observed_n.get(name, 0)) for group in ordered)
        columns.append(_Column(f"{OBSERVED_PREFIX}{name}", means, numeric=True))
        columns.append(_Column(f"observed_n:{name}", counts, numeric=True))
    return [
        "",
        *wrap("Repeat groups (statistics include infeasible measured members):", width),
        *wrap("Group numbers can change as members arrive.", width),
        *_table_lines(columns, [group.winner for group in ordered], width=width, color=color),
    ]


def _generation_text(tables: TrialTables, generation: str, published: bool) -> str:
    """Name a generation the winner marks come from, its publication state and config match.

    :param TrialTables tables: The tables, for which generations are historical.
    :param str generation: The generation id.
    :param bool published: Whether it is the validated publication.
    :return str: Such as ``published generation g1 (does not match the current config)``.
    """
    text = f"{'published' if published else 'unpublished'} generation {generation}"
    if generation in tables.historical_generations:
        text += " (does not match the current config)"
    return text


def _phase_lines(
    table: TrialTable,
    phase: Phase,
    experiment: Experiment,
    *,
    winner_generation: str | None,
    csv_root: Path | None,
    width: int,
    color: bool,
    rerun_command: str | None,
) -> list[str]:
    """Render one phase: its heading, its refusal and other notes, its trials and repeat groups.

    :param TrialTable table: The phase's trials.
    :param Phase phase: The configured phase.
    :param Experiment experiment: The experiment, for the configured metric's name and goal.
    :param str | None winner_generation: A winner's source label when phases have different sources.
    :param Path | None csv_root: Artifact directory of an experiment that keeps no ledger.
    :param int width: Terminal width the prose wraps to.
    :param bool color: Whether to style the winner rows.
    :param str | None rerun_command: Shell-quoted run command for a phase waiting to re-read.
    :return list[str]: The phase's lines, without a leading blank line.
    """
    notes: list[str] = []
    if not table.available:
        count = "trial data unavailable"
    elif csv_root is not None:
        count = "no trial ledger (storage: null)"
        snapshot = csv_root / table.phase / TRIALS_CSV_FILENAME
        if snapshot.is_file():
            notes.append(f"the trials of this phase's last run are in {display_path(snapshot)}")
    elif not table.rows:
        count = "no trials yet"
    else:
        count = f"{table.finished} of {plural(table.target, 'trial')}"
        facts = [
            *([taken_clause(dict(table.taken))] if table.taken else []),
            *(f"{rows} {state.lower()}" for state, rows in table.uncounted),
        ]
        if facts:
            count = f"{count} ({', '.join(facts)})"
        if (interrupted := interrupted_clause(table.reruns)) is not None:
            notes.append(f"{INTERRUPTED_LABEL} {interrupted}")
    better = "lower" if experiment.metric.goal == "minimize" else "higher"
    lines = wrap(
        f"{table.phase}: {count}, {experiment.metric.name} ({better} is better)",
        width,
        subsequent_indent=INDENT,
    )
    if table.refusal is not None:
        lines.extend(refusal_lines(table.refusal, width, indent=INDENT, rerun=rerun_command))
    for position, gains in table.growth:
        lines.extend(
            wrap(
                f"search_space grew at draw position {position}: {gains}",
                width,
                indent=INDENT,
                subsequent_indent=INDENT * 2,
            )
        )
    if table.pruned:
        notes.append(pruned_trials_note(table.pruned))
    notes.extend(table.checkpoint_warnings)
    if winner_generation is not None:
        notes.append(f"winner from {winner_generation}")
    for note in notes:
        lines.extend(wrap(note, width, indent=INDENT, subsequent_indent=INDENT))
    if table.rows:
        lines.extend(_trial_lines(table, phase, experiment, width=width, color=color))
    if table.groups:
        lines.extend(_group_lines(table.groups, phase, width=width, color=color))
    return lines


def render_trial_tables(
    tables: TrialTables,
    experiment: Experiment,
    *,
    csv_root: Path | None,
    width: int,
    color: bool,
    rerun_command: str | None = None,
) -> str:
    """Render every phase's trial table under a header that names where the winner marks come from.

    :param TrialTables tables: The tables one publication resolution produced.
    :param Experiment experiment: The config the tables were read with, for each phase's search
        space and the metric's name and direction.
    :param Path | None csv_root: The artifact directory of an experiment that keeps no ledger,
        where each phase's ``trials.csv`` is the only record of its trials; ``None`` when a
        ledger holds them.
    :param int width: Terminal width that prose wraps to; tables keep their natural width.
    :param bool color: Whether to style the winner rows, from ``use_color`` on the output stream.
    :param str | None rerun_command: Shell-quoted run command for a phase waiting to re-read.
    :return str: The experiment name, the generation line, then each phase's heading and table.
    """
    sources = set(tables.winner_generations.values())
    represented = tables.represented_generation_id or tables.published_generation_id
    mixed_sources = len(sources) > 1
    if mixed_sources:
        generation = "winners come from different generations; each phase names its own"
    elif sources:
        generation = _generation_text(tables, *next(iter(sources)))
    elif represented is not None:
        published = represented == tables.published_generation_id
        generation = _generation_text(tables, represented, published)
    else:
        generation = "no generation is published, so no winner is marked"
    phases = {phase.name: phase for phase in experiment.phases}
    lines = [tables.experiment, *wrap(generation, width)]
    for table in tables.phases:
        source = tables.winner_generations.get(table.phase) if mixed_sources else None
        lines.append("")
        lines.extend(
            _phase_lines(
                table,
                phases[table.phase],
                experiment,
                winner_generation=None if source is None else _generation_text(tables, *source),
                csv_root=csv_root,
                width=width,
                color=color,
                rerun_command=rerun_command,
            )
        )
    return "\n".join(lines)


def unsettled_running_comment(running: int, command: str, width: int | None = None) -> str:
    """Say that trials recorded RUNNING belong to no live run and that a rerun settles them.

    :param int running: How many trials the ledger records as RUNNING while no run holds the locks.
    :param str command: The shell-quoted ``phasesweep run`` command that repeats the invocation.
    :param int | None width: Terminal width to wrap to, ``# ``-prefixing each line; ``None`` keeps
        the sentence on one line.
    :return str: The ``#`` comment, its last line the command.
    """
    verb, pronoun = ("is", "it") if running == 1 else ("are", "them")
    text = (
        f"No run is active; {plural(running, 'trial')} {verb} recorded RUNNING. Rerun the same "
        f"config to settle {pronoun}. A trainer still running is stopped, so let it exit first "
        "to keep its result."
    )
    lines = (
        [f"# {text}"] if width is None else wrap(text, width, indent="# ", subsequent_indent="# ")
    )
    return "\n".join([*lines, f"# {command}"])
