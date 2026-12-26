"""Read the plan report a dry run logs, as data and as the plain text a console prints."""

from __future__ import annotations

import re

import pytest

from phasesweep.plan_report import PlanReport
from phasesweep.runtime.terminal import REPORT_LOGGER


def logged_plan(caplog: pytest.LogCaptureFixture) -> PlanReport:
    """Return the one dry-run plan the engine logged."""
    (plan,) = [
        record.msg
        for record in caplog.records
        if record.name == REPORT_LOGGER and isinstance(record.msg, PlanReport)
    ]
    assert plan.outlook is not None
    return plan


def plan_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Flatten each phase's verdict, study, notes and warnings into ``name  text`` lines."""
    outlook = logged_plan(caplog).outlook
    assert outlook is not None
    lines: list[str] = []
    for item in outlook.phases:
        lines.append(f"{item.name}  {item.verdict}")
        if item.study is not None:
            lines.append(f"{item.name}  study: {item.study}")
        lines.extend(f"{item.name}  {note}" for note in item.notes)
        lines.extend(f"{item.name}  warning: {warning}" for warning in item.warnings)
    return lines


def most_launches(caplog: pytest.LogCaptureFixture, phase: str) -> int | None:
    """Return the most launches the dry run says a phase can make, or ``None`` when it gives no bound."""
    lines = [line for line in plan_lines(caplog) if line.startswith(f"{phase}  ")]
    if found := re.search(r"would launch \d+ to (\d+) trial", lines[0]):
        return int(found[1])
    if "unresolved" in lines[0]:
        return None
    certain = re.search(r"would launch (\d+) trial", lines[0])
    retries = re.search(r"budget allows up to (\d+) additional rerun", "\n".join(lines))
    return sum(int(found[1]) for found in (certain, retries) if found)


def plan_total(caplog: pytest.LogCaptureFixture) -> str:
    """Return the dry run's total as printed, such as ``would launch 2 trials across 1 phase``."""
    outlook = logged_plan(caplog).outlook
    assert outlook is not None
    return outlook.total


def plan_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the dry run's warnings that name no phase."""
    outlook = logged_plan(caplog).outlook
    assert outlook is not None
    return list(outlook.warnings)


def example_commands(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str | None, str]]:
    """Return each phase's name, the note on the stand-ins its example command holds, and the command."""
    outlook = logged_plan(caplog).outlook
    assert outlook is not None
    return [
        (item.name, item.placeholders, item.command)
        for item in outlook.phases
        if item.command is not None
    ]


def plan_text(caplog: pytest.LogCaptureFixture) -> str:
    """Return the dry run's whole report as plain text, unwrapped."""
    return str(logged_plan(caplog))
