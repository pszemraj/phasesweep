"""The plan report of ``phasesweep validate`` and ``phasesweep run --dry-run``.

One renderer draws both in the style of the run banner. ``validate`` prints the part the config alone decides; a dry run adds what the recorded studies make of it, as a :class:`DryRunOutlook`. A dry run logs the report as one block on ``phasesweep.report`` and writes no ``run.log``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from phasesweep.config.models import (
    Experiment,
    Phase,
    experiment_facts,
    phase_notes,
    plan_warnings,
)
from phasesweep.config.search import (
    CategoricalParam,
    lattice_steps,
    phase_capability,
    phase_draws,
)
from phasesweep.engine.code_state import code_state_facts
from phasesweep.run_report import gpu_text, storage_text, trackers_text
from phasesweep.runtime.files import LOCK_DIR_OVERRIDE_HIDES, lock_dir_override
from phasesweep.runtime.terminal import (
    GAP,
    INDENT,
    MIN_TEXT_WIDTH,
    Fact,
    ReportBlock,
    ReportFields,
    fit_lines,
    hang,
    pack,
    paint,
    paint_word,
    param_text,
    path_lines,
    plural,
    wrap,
)

#: Width the one-line text of the block is drawn at, wide enough that no sentence breaks.
_PLAIN_WIDTH = 10_000

#: Indent of the lines under a section's heading.
_BODY = INDENT * 2

_PHASE_HEADS = ("phase", "trials", "sampler", "at a time", "gpu", "inherits")

#: Column of the phase table that holds the trial count, which aligns right.
_TRIALS_COLUMN = 1

_MLFLOW_UNCHECKED = (
    "MLflow target: unchecked by validate and dry-run; credentials and experiment access are "
    "checked before the phase's first trial."
)


@dataclass
class PhaseOutlook:
    """What a dry run found for one phase: its verdict and what hangs under it."""

    name: str
    #: What the phase would do, such as ``would launch 4 trials``.
    verdict: str = ""
    study: str | None = None
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    #: The example trial command, and the stand-ins it holds until a parent publishes a winner.
    command: str | None = None
    placeholders: str | None = None


@dataclass(frozen=True)
class DryRunOutlook:
    """What a dry run adds to the config's plan."""

    phases: Sequence[PhaseOutlook]
    #: Config warnings and preview warnings that name no phase.
    warnings: Sequence[str]
    total: str


def _sampler_text(phase: Phase) -> str:
    """Name a phase's sampler with its seed, or ``fixed`` when nothing is drawn.

    :param Phase phase: The phase.
    :return str: For example ``grid``, ``tpe seed 0`` or ``fixed``.
    """
    if not phase_draws(phase):
        return "fixed"
    seed = phase.sampler.seed
    return phase.sampler.type if seed is None else f"{phase.sampler.type} seed {seed}"


#: The most choices a phase lists in full; a longer list is counted, and ranged when numeric.
_LISTED_CHOICES = 8


def _search_notes(phase: Phase) -> list[str]:
    """Say what each searched key ranges over, one line per key.

    A sampler draws from a range, so the plan can name only its bounds, scale and step. Choices
    are the values themselves, listed until the list grows long.

    :param Phase phase: The phase.
    :return list[str]: One line per key of ``search_space``, in configured order.
    """
    notes: list[str] = []
    for key, param in phase.search_space.items():
        if isinstance(param, CategoricalParam):
            choices = param.choices
            numbers = [
                choice
                for choice in choices
                if isinstance(choice, int | float) and not isinstance(choice, bool)
            ]
            if len(choices) <= _LISTED_CHOICES:
                text = ", ".join(param_text(choice) for choice in choices)
            elif len(numbers) == len(choices):
                text = (
                    f"{len(choices)} values from {param_text(min(numbers))} "
                    f"to {param_text(max(numbers))}"
                )
            else:
                listed = ", ".join(param_text(choice) for choice in choices[:3])
                text = f"{len(choices)} choices: {listed}, …"
        else:
            text = f"{param.type} from {param_text(param.low)} to {param_text(param.high)}"
            if param.log:
                text += ", log scale"
            steps = None if param.step is None else lattice_steps(param.high, param.low, param.step)
            if steps is not None:
                text += f", {plural(steps + 1, 'value')}"
                if param.step != 1:
                    text += f" in steps of {param_text(param.step)}"
        notes.append(f"searches {key}: {text}")
    return notes


def _fact_lines(facts: Sequence[Fact], width: int, *, color: bool) -> list[str]:
    """Draw labelled facts, the label column sized from the labels, a path never split.

    :param Sequence[Fact] facts: The facts; an empty label continues the fact above it.
    :param int width: Columns available to each line.
    :param bool color: Whether to style the labels and paths.
    :return list[str]: The lines.
    """
    label_width = max(len(fact.label) for fact in facts)
    column = len(INDENT) + label_width + len(GAP)
    room = max(width - column, MIN_TEXT_WIDTH)
    lines: list[str] = []
    for fact in facts:
        label = paint(fact.label, "label", color=color) + " " * (label_width - len(fact.label))
        lead = INDENT + label + GAP
        if isinstance(fact.text, ReportFields):
            lines.extend(hang(lead, fact.text.render(room, color=color), visible=column))
        elif fact.is_path:
            lines.extend(
                path_lines(lead, fact.text, width, visible=column, under=INDENT, color=color)
            )
        else:
            lines.extend(hang(lead, wrap(fact.text, room), visible=column))
    return lines


def _indented(texts: Sequence[str], width: int, indent: str) -> list[str]:
    """Wrap each text under ``indent``, later lines of one text hanging beneath its first.

    :param Sequence[str] texts: The texts.
    :param int width: Columns available to each line, the indent included.
    :param str indent: Prefix of every line.
    :return list[str]: The lines.
    """
    return [line for text in texts for line in fit_lines(text, width, indent=indent)]


def _warning_lines(
    warnings: Sequence[str], width: int, *, indent: str = "", color: bool
) -> list[str]:
    """Draw each warning once under the console's ``warning:`` label.

    :param Sequence[str] warnings: The warnings.
    :param int width: Columns available to each line, the indent included.
    :param str indent: Prefix of every line, defaults to none.
    :param bool color: Whether to style the label.
    :return list[str]: The lines, a long warning's later lines hanging under its text.
    """
    lines: list[str] = []
    for warning in warnings:
        drawn = fit_lines(warning, width, label="warning:", indent=indent)
        drawn[0] = paint_word(drawn[0], "warning:", "warning", color=color)
        lines.extend(drawn)
    return lines


def _phase_lines(
    experiment: Experiment, width: int, *, color: bool, found: Sequence[PhaseOutlook] = ()
) -> list[str]:
    """Draw the phases: one table, and under a phase only what the table does not say.

    :param Experiment experiment: The experiment.
    :param int width: Columns available to each line.
    :param bool color: Whether to style the header.
    :param Sequence[PhaseOutlook] found: What the checks of ``validate`` found per phase, whose notes
        and warnings hang under the phase's row, defaults to none.
    :return list[str]: The lines, headed by the section's label.
    """
    phases = experiment.phases
    found_by_phase = {item.name: item for item in found}
    cells = [
        [
            phase.name,
            f"{phase.n_trials:,}",
            _sampler_text(phase),
            str(phase.n_jobs),
            gpu_text(phase),
            ", ".join(phase.inherits),
        ]
        for phase in phases
    ]
    used = [i for i in range(len(_PHASE_HEADS)) if any(row[i] for row in cells)]
    sizes = {i: max(len(_PHASE_HEADS[i]), *(len(row[i]) for row in cells)) for i in used}

    def draw(row: Sequence[str]) -> str:
        """Pad one table row to the column sizes.

        :param Sequence[str] row: The row's cells.
        :return str: The row without trailing blanks.
        """
        return GAP.join(
            row[i].rjust(sizes[i]) if i == _TRIALS_COLUMN else row[i].ljust(sizes[i]) for i in used
        ).rstrip()

    tabular = all(len(_BODY + draw(row)) <= width for row in (_PHASE_HEADS, *cells))
    name_width = max(len(phase.name) for phase in phases)
    lines = [INDENT + paint("phases", "label", color=color)]
    if tabular:
        lines.append(paint(_BODY + draw(_PHASE_HEADS), "label", color=color))
    capabilities = [phase_capability(phase, persistent=experiment.persistent) for phase in phases]
    shared = len(set(capabilities)) == 1
    for phase, row, capability in zip(phases, cells, capabilities, strict=True):
        if tabular:
            lines.append(_BODY + draw(row))
        else:
            lead = _BODY + phase.name.ljust(name_width) + GAP
            facts = [
                plural(phase.n_trials, "trial"),
                row[2],
                f"{phase.n_jobs} at a time",
                f"gpu {row[4]}",
                *([f"inherits {row[5]}"] if row[5] else []),
            ]
            room = max(width - len(lead), MIN_TEXT_WIDTH)
            lines.extend(hang(lead, pack(facts, room)))
        under = _BODY + INDENT
        lines.extend(
            _indented(
                [*([] if shared else [capability]), *_search_notes(phase), *phase_notes(phase)],
                width,
                under,
            )
        )
        if (item := found_by_phase.get(phase.name)) is not None:
            lines.extend(_indented(item.notes, width, under))
            lines.extend(_warning_lines(item.warnings, width, indent=under, color=color))
        # The config's own line breaks are the editor's; each paragraph reflows to the terminal.
        paragraphs = [" ".join(text.split()) for text in re.split(r"\n\s*\n", phase.comment or "")]
        if comment := "\n\n".join(filter(None, paragraphs)):
            lines.extend(fit_lines(comment, width, label="comment:", indent=under))
    footers = [f"every phase is {capabilities[0]}"] if shared else []
    unisolated = [phase.name for phase in phases if phase.gpu_policy == "none"]
    if unisolated:
        where = "" if len(unisolated) == len(phases) else f" in {', '.join(unisolated)}"
        footers.append(f"GPU isolation disabled by gpu_policy='none'{where}.")
    return [*lines, *(["", *_indented(footers, width, _BODY)] if footers else [])]


def _outlook_lines(outlook: DryRunOutlook, width: int, *, color: bool) -> list[str]:
    """Draw what a dry run would do per phase, the example commands and the total.

    :param DryRunOutlook outlook: What the dry run found.
    :param int width: Columns available to each line.
    :param bool color: Whether to style labels and warnings.
    :return list[str]: The lines.
    """
    name_width = max((len(item.name) for item in outlook.phases), default=0)
    lead = _BODY + " " * (name_width + len(GAP))
    room = max(width - len(lead), MIN_TEXT_WIDTH)
    lines = [INDENT + paint("plan", "label", color=color)]
    for item in outlook.phases:
        body = fit_lines(item.verdict, room)
        if item.study is not None:
            body.extend(fit_lines(f"study: {item.study}", room))
        body.extend(_indented(item.notes, room, ""))
        body.extend(_warning_lines(item.warnings, room, color=color))
        lines.extend(hang(_BODY + item.name.ljust(name_width) + GAP, body, visible=len(lead)))
    commands = [(item, item.command) for item in outlook.phases if item.command is not None]
    if commands:
        lines.extend(["", INDENT + paint("example commands", "label", color=color)])
    for item, command in commands:
        stand_in = "" if item.placeholders is None else f"  (placeholders {item.placeholders})"
        lines.extend(fit_lines(item.name + stand_in, width, indent=_BODY, hanging="  "))
        lines.append(_BODY + INDENT + command)
    total = INDENT + paint("total", "label", color=color) + GAP
    return [
        *lines,
        "",
        *hang(
            total,
            wrap(outlook.total, max(width - len(INDENT + "total" + GAP), MIN_TEXT_WIDTH)),
            visible=len(INDENT + "total" + GAP),
        ),
    ]


@dataclass(frozen=True)
class PlanReport(ReportBlock):
    """The plan of ``validate`` or ``run --dry-run`` for one config, as a block that draws itself."""

    is_output = True

    experiment: Experiment
    #: ``validate`` or ``run --dry-run``.
    command: str
    outlook: DryRunOutlook | None = None
    #: What ``validate``'s checks found for each phase; a dry run's outlook holds these instead.
    checked: Sequence[PhaseOutlook] = ()
    #: What ``validate``'s checks found that names no phase.
    checked_warnings: Sequence[str] = ()

    def render(self, width: int, *, color: bool) -> list[str]:
        """Draw the plan.

        :param int width: Columns available to each line.
        :param bool color: Whether to style labels, paths and warnings.
        :return list[str]: The lines, without a trailing blank line.
        """
        experiment = self.experiment
        override = lock_dir_override()
        facts = [
            *experiment_facts(experiment),
            *code_state_facts(experiment),
            Fact("storage", storage_text(experiment), is_path=experiment.persistent),
            Fact("tracker", trackers_text(experiment)),
            *([Fact("", _MLFLOW_UNCHECKED)] if experiment.mlflow is not None else []),
            *(
                [Fact("lock dir", override, is_path=True), Fact("", LOCK_DIR_OVERRIDE_HIDES)]
                if override is not None
                else []
            ),
        ]
        warnings = (
            [*plan_warnings(experiment), *self.checked_warnings]
            if self.outlook is None
            else self.outlook.warnings
        )
        if self.outlook is None:
            opening = wrap("OK: the config is valid and nothing was launched.", width)
            opening[0] = paint_word(opening[0], "OK:", "winner", color=color)
        else:
            opening = wrap("Dry run: no trial launches and no summary is written.", width)
        sections = [
            _fact_lines(facts, width, color=color),
            _phase_lines(experiment, width, color=color, found=self.checked),
            _warning_lines(warnings, width, indent=INDENT, color=color),
            [] if self.outlook is None else _outlook_lines(self.outlook, width, color=color),
        ]
        lines = [
            f"{paint(f'phasesweep {self.command}', 'label', color=color)}{GAP}{experiment.experiment}"
        ]
        lines.extend(["", *opening])
        for section in sections:
            if section:
                lines.extend(["", *section])
        return lines

    def __str__(self) -> str:
        """Return the plan as plain text without wrapping.

        :return str: The lines joined by line breaks.
        """
        return "\n".join(self.render(_PLAIN_WIDTH, color=False))
