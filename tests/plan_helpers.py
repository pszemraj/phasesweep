"""Read the plan report a dry run logs, as data and as the plain text a console prints."""

from __future__ import annotations

import re

import pytest

from phasesweep.plan_report import PlanReport
from phasesweep.runtime.terminal import REPORT_LOGGER


def logged_plan(caplog: pytest.LogCaptureFixture) -> PlanReport:
    """Return the one dry-run plan the engine logged.

    :param pytest.LogCaptureFixture caplog: The capture the dry run logged into.
    :return PlanReport: The block, which holds the dry run's outlook.
    """
    (plan,) = [
        record.msg
        for record in caplog.records
        if record.name == REPORT_LOGGER and isinstance(record.msg, PlanReport)
    ]
    assert plan.outlook is not None
    return plan


def plan_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Flatten what the dry run says of each phase into ``name  text`` lines.

    :param pytest.LogCaptureFixture caplog: The capture the dry run logged into.
    :return list[str]: Per phase its verdict, its study, its notes and its warnings, in order.
    """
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
    """Return the most launches the dry run says a phase can make.

    :param pytest.LogCaptureFixture caplog: The capture the dry run logged into.
    :param str phase: The phase's name.
    :return int | None: The bound, or ``None`` when the plan leaves the count open without one.
    """
    lines = [line for line in plan_lines(caplog) if line.startswith(f"{phase}  ")]
    if found := re.search(r"may need to launch up to (\d+) trial", "\n".join(lines)):
        return int(found[1])
    if "unresolved" in lines[0] or "at least" in lines[0]:
        return None
    certain = re.search(r"would launch (\d+) trial", lines[0])
    retries = re.search(r"budget allows up to (\d+) additional rerun", "\n".join(lines))
    return sum(int(found[1]) for found in (certain, retries) if found)


def plan_total(caplog: pytest.LogCaptureFixture) -> str:
    """Return the dry run's total as the plan prints it.

    :param pytest.LogCaptureFixture caplog: The capture the dry run logged into.
    :return str: For example ``would launch 2 trials across 1 phase``.
    """
    outlook = logged_plan(caplog).outlook
    assert outlook is not None
    return outlook.total


def plan_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the dry run's warnings that name no phase.

    :param pytest.LogCaptureFixture caplog: The capture the dry run logged into.
    :return list[str]: The warnings, in order.
    """
    outlook = logged_plan(caplog).outlook
    assert outlook is not None
    return list(outlook.warnings)


def example_commands(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str | None, str]]:
    """Return each phase's example command with the stand-ins it holds.

    :param pytest.LogCaptureFixture caplog: The capture the dry run logged into.
    :return list[tuple[str, str | None, str]]: The phase, its placeholder note or ``None``, and the command.
    """
    outlook = logged_plan(caplog).outlook
    assert outlook is not None
    return [
        (item.name, item.placeholders, item.command)
        for item in outlook.phases
        if item.command is not None
    ]


def plan_text(caplog: pytest.LogCaptureFixture) -> str:
    """Return the dry run's whole report as plain text, unwrapped.

    :param pytest.LogCaptureFixture caplog: The capture the dry run logged into.
    :return str: The lines joined by line breaks.
    """
    return str(logged_plan(caplog))
