"""Choose which kept attempt fills a draw of a phase's study, and which stay when more fit than its target holds."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    configuration_id,
    drawn_cells,
    draws_whole_groups,
    retries_failures,
)
from phasesweep.engine.attempts import GateMeasurement
from phasesweep.engine.optuna import DrawHistory
from phasesweep.engine.repeats import group_key, reduce_values, repeat_axis
from phasesweep.engine.selection import _ranked_value
from phasesweep.engine.state import _trainer_seconds
from phasesweep.engine.trial_dirs import ProducingAttempt
from phasesweep.runtime.json import JsonObject, json_object

_COMPLETE = optuna.trial.TrialState.COMPLETE


class _Candidate(NamedTuple):
    """A kept attempt another study holds, under the params with which this study draws its input."""

    owner: ProducingAttempt
    #: Whether it finished with a success or failure; otherwise it was interrupted.
    terminal: bool
    #: The digest of its params (:func:`phasesweep.config.search.configuration_id`), which its reruns share.
    draw: str
    #: The study and row recording its result under the current extraction, or ``None``.
    recorded: tuple[optuna.Study, optuna.trial.FrozenTrial] | None
    #: Gate verdicts from the studies that measured this physical attempt.
    measurements: Sequence[GateMeasurement]
    #: The draw position at which this study's sampler repeats it: that of a seeded random draw from an endless search space. An attempt without one is never drawn again.
    position: int | None = None
    #: Whether another phase trained it.
    lent: bool = False
    #: What its row records as :data:`phasesweep.engine.state.TRIED_UNDER_ATTR`, the same for all of a draw's attempts.
    tried_under: int = 0
    #: Whether a study of this very search already spent one of its trials on it.
    paid: bool = False
    #: Whether it fills the next draw as part of the phase's search so far. Another attempt waits until the sampler draws its params, since the search may never go there.
    unasked: bool = True
    #: Reading settings of the studies that read its result: of those with the current extraction,
    #: else of all, the launching study's among them.
    readings: Sequence[JsonObject] = ()

    @property
    def content(self) -> optuna.trial.FrozenTrial:
        """Return the row whose result a slot takes when the attempt is not read again."""
        return self.owner.trial if self.recorded is None else self.recorded[1]

    @property
    def measured(self) -> bool:
        """Say whether the attempt holds a finished trainer's result."""
        return self.terminal and _trainer_seconds(self.owner.trial) is not None

    @property
    def rereads(self) -> bool:
        """Say whether taking the attempt reads its evidence again under the current settings."""
        return self.measured and self.recorded is None


#: Gives the row content an attempt reads as under the current settings.
Reader = Callable[[_Candidate], optuna.trial.FrozenTrial]


def _started(trial: optuna.trial.FrozenTrial) -> datetime:
    """Return when an attempt started, for ordering.

    :param optuna.trial.FrozenTrial trial: The attempt's row.
    :return datetime: The start, or the earliest time for a row without one.
    """
    return trial.datetime_start or datetime.min


def _by_fit(candidates: list[_Candidate], *, by_result: bool) -> list[_Candidate]:
    """Order the attempts that trained one draw, the first to read first.

    Finished ones go first: those with a score on record under the current reading, which a later
    edit then leaves standing, and then the others, for :func:`_read_one` to find what they score.
    Within either, the phase's own go before lent ones, and the newest of its own before those it
    replaced. Keep the lender's order and the allocation order of attempts that never finished.

    :param list[_Candidate] candidates: Lent attempts followed by the phase's own in allocation order.
    :param bool by_result: Whether an attempt whose trainer finished goes first.
    :return list[_Candidate]: The attempts.
    """
    if not by_result:
        return sorted(candidates, key=lambda candidate: candidate.lent)
    own = [kept for kept in reversed(candidates) if kept.measured and not kept.lent]
    lent = [kept for kept in candidates if kept.measured and kept.lent]
    finished = sorted(
        [*own, *lent], key=lambda kept: kept.recorded is None or kept.recorded[1].state != _COMPLETE
    )
    return finished + [kept for kept in candidates if not kept.measured]


def _still_fitting(
    phase: Phase, pool: Sequence[_Candidate], history: DrawHistory
) -> list[_Candidate]:
    """Leave out the old failures of draws that a raised ``n_trials`` tries again: it launches the trials that the text of a stopped phase names. A failure on which this very search spent a trial toward this target, under another reading, has used the raise up and stays.

    :param Phase phase: The phase.
    :param Sequence[_Candidate] pool: The kept attempts.
    :param DrawHistory history: The study's rows.
    :return list[_Candidate]: The others, with each finished trainer's result that the current settings have yet to read or whose draw holds none, and an interrupted retry for its next one to continue. An attempt older than one its draw holds was passed over when that one was taken, so a raise is not spent on it.
    """
    reopened = history.reopened(phase)
    rows = [row for row in history.finished if history.positions[row.number] in reopened]
    draws = {row.number: configuration_id(phase.search_space, row.params) for row in rows}
    read = {draws[row.number] for row in rows if _trainer_seconds(row) is not None}
    newest = {
        configuration_id(phase.search_space, row.params): row.datetime_start
        for row in sorted(history.finished, key=_started)
    }

    def later(kept: _Candidate) -> bool:
        """Say whether an attempt started after every finished one its draw holds."""
        held = newest.get(kept.draw)
        started = kept.owner.trial.datetime_start
        return held is None or (started is not None and started > held)

    return [
        kept
        for kept in pool
        if kept.content.state == _COMPLETE
        or ((kept.rereads or not kept.terminal) and later(kept))
        or (kept.paid and not kept.lent and kept.tried_under >= phase.n_trials)
        or kept.draw not in (read if kept.measured else draws.values())
    ]


def _leave_out(
    experiment: Experiment,
    phase: Phase,
    rows: Sequence[optuna.trial.FrozenTrial],
    pool: list[_Candidate],
    read: Reader,
) -> None:
    """Drop what an edited search has no trial for when more of its search so far fits than its target holds, so that it keeps the best.

    A draw is judged by the attempt that would fill it, read under the current settings. A result that ranks goes before one outside the bounds, the best first within either, since a corrected bound judges both again. Then come a finished trainer without a score, which other settings may read, and a crash. An interrupted trial or a missing repeat goes last, since only those train.

    :param Experiment experiment: Current config, whose goal and bounds rank the attempts.
    :param Phase phase: The phase.
    :param Sequence[optuna.trial.FrozenTrial] rows: The rows the study holds.
    :param list[_Candidate] pool: The kept attempts, reduced in place.
    :param Reader read: Gives an attempt's content under the current settings.
    """
    axis = repeat_axis(phase.repeats, phase.search_space)
    size = 1 if axis is None else len(axis.values)

    def group_of(params: Mapping[str, object]) -> str:
        if axis is not None:
            return group_key(params, axis)
        return configuration_id(phase.search_space, json_object(params))

    held = {configuration_id(phase.search_space, row.params) for row in rows}
    fits: dict[str, list[_Candidate]] = {}
    for kept in pool:
        fits.setdefault(kept.draw, []).append(kept)
    groups: dict[str, list[str]] = {}
    for draw, each in fits.items():
        if draw not in held and any(kept.unasked for kept in each):
            groups.setdefault(group_of(each[0].owner.trial.params), []).append(draw)
    opened = {group_of(row.params) for row in rows}
    history = DrawHistory(rows)
    whole = draws_whole_groups(phase)
    if whole:
        room = (drawn_cells(phase, retried=history.retried) or 0) - size * len(opened)
    else:
        room = phase.n_trials - len(history.finished) - history.owed
    costs = {
        group: len(draws) if not whole else 0 if group in opened else size
        for group, draws in groups.items()
    }
    if sum(costs.values()) <= room:
        return
    sign = 1.0 if experiment.metric.goal == "minimize" else -1.0
    by_result = retries_failures(phase)

    def rank(group: str) -> tuple[bool, list[int], float]:
        needs, values = [4] * (size - len(groups[group])), []
        for draw in groups[group]:
            # A stopped trial counts with the result of the rerun that finished it.
            ended = [kept for kept in fits[draw] if kept.terminal] or fits[draw]
            match, content = _read_one(_by_fit(ended, by_result=by_result), read)
            if content.value is not None:
                values.append(content.value)
                needs.append(0 if _ranked_value(content, experiment) is not None else 1)
            else:
                needs.append(2 if match.measured else 3 if match.terminal else 4)
        score = reduce_values(values, "mean" if axis is None else axis.reduce) if values else 0.0
        return group not in opened, sorted(needs, reverse=True), sign * score

    places = held.union(*(draws for group, draws in groups.items() if not costs[group]))
    # A full study reads nothing. Whole groups fit exactly, since the target holds a multiple of them.
    for group in sorted(filter(costs.get, groups), key=rank) if room > 0 else ():
        places.update(groups[group][: max(0, room)])
        room -= costs[group]
    # The kept ones fill the target, so no later draw needs one of them at the position that drew it.
    pool[:] = [
        kept._replace(position=None) for kept in pool if not kept.unasked or kept.draw in places
    ]


def _next_kept(
    phase: Phase,
    candidates: Sequence[_Candidate],
    history: DrawHistory,
    held: Collection[str],
    at: int,
) -> list[_Candidate]:
    """Find the attempts that fill the next draw before its sampler is asked: the phase's search so far, oldest first.

    A seeded random draw from an endless search space goes to its own position, so that the draws after it come out as they did. Under seeded random with ``repeats`` they open no more groups than the target holds.

    :param Phase phase: The phase.
    :param Sequence[_Candidate] candidates: The kept attempts.
    :param DrawHistory history: The study's rows.
    :param Collection[str] held: The draws the study holds.
    :param int at: The draw's position.
    :return list[_Candidate]: The attempts of one draw, empty when the sampler has to be asked.
    """
    fresh = [
        kept
        for kept in candidates
        if kept.unasked and kept.draw not in held and (kept.position is None or kept.position <= at)
    ]
    axis = repeat_axis(phase.repeats, phase.search_space)
    if fresh and axis is not None and draws_whole_groups(phase):
        opened = {group_key(row.params, axis) for row in history.trials if axis.key in row.params}
        cells = drawn_cells(phase, retried=history.retried) or 0
        if len(opened) * len(axis.values) >= cells:
            fresh = [kept for kept in fresh if group_key(kept.owner.trial.params, axis) in opened]
    if not fresh:
        return []
    first = next((kept for kept in fresh if kept.position == at), fresh[0])
    # A loan may fill a draw the phase made even when it cannot choose the next draw.
    return [kept for kept in candidates if kept.draw == first.draw]


def _read_one(
    fits: Sequence[_Candidate], read: Reader
) -> tuple[_Candidate, optuna.trial.FrozenTrial]:
    """Read the attempt that takes a slot: the first finished one that scores now, else the newest finished one, else the best fit.

    One attempt speaks for the draw whatever the others read as, so no reading can change how many
    trials the study holds or launches.

    :param Sequence[_Candidate] fits: The attempts that can fill the slot, in order.
    :param Reader read: Gives an attempt's content under the current settings.
    :return tuple[_Candidate, optuna.trial.FrozenTrial]: The attempt and its content.
    """
    if not fits[0].measured:
        return fits[0], read(fits[0])
    failed = []
    for kept in filter(lambda kept: kept.measured, fits):
        content = read(kept)
        if content.state == _COMPLETE:
            return kept, content
        failed.append((kept, content))
    # The newest stands for them all, so that no later raise reads one of them again.
    return max(failed, key=lambda pair: _started(pair[0].owner.trial))
