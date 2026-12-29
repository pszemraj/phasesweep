"""Place what a phase already trained in its study: the phase's own trials in the order they ran, then results of other phases in the slots that stay open."""

from __future__ import annotations

import copy
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from operator import itemgetter
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    configuration_id,
    draws_whole_groups,
    retries_failures,
)
from phasesweep.engine.attempts import GateMeasurement
from phasesweep.engine.optuna import DrawHistory
from phasesweep.engine.repeats import group_key, reduce_values, repeat_axis
from phasesweep.engine.selection import _ranked_value
from phasesweep.engine.state import (
    CONSTRAINT_PREFIX,
    FAILURE_REASON_ATTR,
    GATES_ATTR,
    LEFT_NOTHING_TO_SCORE_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    OBSERVED_PREFIX,
    SPENT_ONLY_ATTR,
    TRIAL_OUTCOME_ATTR,
    _parsed_trial_outcome,
    _trainer_ended,
    _trainer_seconds,
    _trial_outcome_payload,
)
from phasesweep.engine.trainings import _launched_at
from phasesweep.engine.trial_dirs import ProducingAttempt
from phasesweep.runtime.json import JsonObject

_COMPLETE = optuna.trial.TrialState.COMPLETE


class _Candidate(NamedTuple):
    """A kept attempt another study holds, under the params with which this study draws its input."""

    owner: ProducingAttempt
    #: The digest of its params (:func:`phasesweep.config.search.configuration_id`), which its reruns share.
    draw: str
    #: The study and row recording its result under the current extraction, or ``None``.
    recorded: tuple[optuna.Study, optuna.trial.FrozenTrial] | None
    #: Gate verdicts from the studies that measured this physical attempt.
    measurements: Sequence[GateMeasurement]
    #: Whether another phase trained it, or this one under a former name.
    lent: bool = False
    #: The highest ``n_trials`` at which a study that holds it ran to its end.
    left_under: int = 0
    #: First position in this phase, including interruptions that spent no trial.
    allocation: int | None = None
    #: Whether a finished row of the phase spent a trial on this attempt.
    counted: bool = False
    #: Whether seeded random with ``repeats`` had queued a retry of it that never started.
    queued: bool = False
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
    def terminal(self) -> bool:
        """Say whether its trainer ended on its own, also when it is recorded as interrupted for leaving nothing to score."""
        return _trainer_ended(self.owner.trial)

    @property
    def measured(self) -> bool:
        """Say whether the attempt holds a finished trainer's result."""
        return _trainer_seconds(self.owner.trial) is not None

    @property
    def rereads(self) -> bool:
        """Say whether taking the attempt reads its evidence again under the current settings."""
        return self.measured and self.recorded is None


#: Gives the row content an attempt reads as under the current settings.
Reader = Callable[[_Candidate], optuna.trial.FrozenTrial]


def _by_fit(candidates: list[_Candidate], *, by_result: bool) -> list[_Candidate]:
    """Order the attempts that trained one draw, the first to read first.

    Finished ones go first, the phase's own before lent ones. Of its own, one with a score on
    record under the current reading stands, so an unrelated edit keeps it. The others go newest
    first, whatever each scored under earlier settings: :func:`_read_one` finds what it scores
    now. Keep the lender's order and the allocation order of attempts that never finished.

    :param list[_Candidate] candidates: Lent attempts followed by the phase's own in allocation order.
    :param bool by_result: Whether an attempt whose trainer finished goes first.
    :return list[_Candidate]: The attempts.
    """
    if not by_result:
        return sorted(candidates, key=lambda candidate: candidate.lent)
    own = sorted(
        (kept for kept in reversed(candidates) if kept.measured and not kept.lent),
        key=lambda kept: kept.recorded is None or kept.recorded[1].state != _COMPLETE,
    )
    lent = [kept for kept in candidates if kept.measured and kept.lent]
    return [*own, *lent, *(kept for kept in candidates if not kept.measured)]


class Place(NamedTuple):
    """The next row of a phase's history that its study is missing."""

    kept: _Candidate
    #: Whether the row only holds the trial its attempt spent, since another attempt counts.
    spent: bool
    #: The attempts of its draw that get no row, if this one is the last.
    passed: Sequence[_Candidate]


def phase_history(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: Sequence[_Candidate],
    read: Reader,
) -> Iterator[Place]:
    """Give each trial that the phase spent on a value it still searches the row that the study lacks, in the phase's draw order.

    So a study that an edit opened goes on where the phase was: its budget, its retries, its failure limit and the texts about them read the same rows as before the edit. ``n_trials`` drops none of them, also when it is lower than their number.

    An attempt that spent no trial gets a row where it scores now, or as the newest of a draw without a score, whose rerun goes on from it. A draw's score comes last, since a retry follows the last row.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: In-memory copy of the study, to which the caller adds each row before it asks for the next.
    :param Sequence[_Candidate] pool: The kept attempts, in allocation order.
    :param Reader read: Gives an attempt's content under the current settings.
    :return Iterator[Place]: The rows.
    """
    rows = mirror.get_trials(deepcopy=False)
    measured = {configuration_id(row.params) for row in rows if row.state == _COMPLETE}
    at_draw: dict[str, list[_Candidate]] = {}
    for kept in pool:
        at_draw.setdefault(kept.draw, []).append(kept)
    tries = {
        draw: sorted(own, key=lambda kept: _launched_at(kept.owner.trial))
        for draw, each in at_draw.items()
        if draw not in measured
        and (own := [kept for kept in each if kept.counted or not kept.lent])
    }
    # A later measurement can settle a draw that used its slot without scoring.
    # Resolve those draws before deciding which groups still need training.
    history = DrawHistory(rows)
    attempted = {configuration_id(row.params) for row in history.finished}
    axis = repeat_axis(phase.repeats) if draws_whole_groups(phase) else None
    opened = history.begun(phase) if axis is not None else set()
    groups = opened.copy()
    if axis is not None:
        groups.update(group_key(each[0].owner.trial.params, axis) for each in tries.values())
    for draw, each in at_draw.items():
        if draw in measured or any(kept.terminal for kept in tries.get(draw, ())):
            continue
        if draw in attempted or (
            axis is not None and group_key(each[0].owner.trial.params, axis) in groups
        ):
            for kept in each:
                if kept.measured and read(kept).state == _COMPLETE:
                    tries.setdefault(draw, []).append(kept)
                    break
    for draw in _without_room(experiment, phase, opened, tries, read):
        del tries[draw]
    # An interrupted first attempt reserves the draw's place even when only
    # its retry gets a row. A score from another phase can take one extra row.
    order = [
        ((kept.allocation is None, kept.allocation, _launched_at(kept.owner.trial)), draw)
        for draw, own in tries.items()
        for kept in (*own, own[-1])
    ]
    by_result = retries_failures(phase)
    filling: dict[str, Iterator[Place]] = {}
    for _, draw in sorted(order, key=itemgetter(0)):
        if draw not in filling:
            own, newest = tries[draw], tries[draw][-1]
            scorer = None
            # A result that another phase trained counts where the phase's own do not score.
            if ended := [kept for kept in at_draw[draw] if kept.terminal]:
                match, content = _read_one(_by_fit(ended, by_result=by_result), read)
                scorer = match if content.state == _COMPLETE else None
            fill = [kept for kept in own if kept.counted and kept is not scorer]
            if scorer is not None:
                fill.append(scorer)
            elif not newest.counted:
                fill.append(newest)
            named = {id(kept) for kept in fill}
            passed = [kept for kept in at_draw[draw] if id(kept) not in named]
            places = [
                Place(
                    kept,
                    spent=scorer is not None and kept is not scorer and kept.measured,
                    passed=passed if kept is fill[-1] else (),
                )
                for kept in fill
            ]
            filling[draw] = iter(places)
        place = next(filling[draw], None)
        if place is not None:
            yield place


def _without_room(
    experiment: Experiment,
    phase: Phase,
    opened: set[str],
    tries: Mapping[str, Sequence[_Candidate]],
    read: Reader,
) -> list[str]:
    """Find the draws of unfinished repeat groups that seeded random with ``repeats`` has no trials for, so that it finishes the best ones: ``n_trials`` pays for its number of whole groups, whatever their retries cost (:meth:`phasesweep.engine.optuna.DrawHistory.cells`).

    Only a group that still has to train a member can lack room, as after an edit that adds a repeat value. A result that ranks goes before one outside the bounds, the best first within either, since a corrected bound judges both again. Then come a finished trainer without a score, which other settings may read, and a crash. A missing repeat goes last, since only it trains.

    :param Experiment experiment: Current config, whose goal and bounds rank the attempts.
    :param Phase phase: The phase.
    :param set[str] opened: The groups the study already holds.
    :param Mapping[str, Sequence[_Candidate]] tries: The attempts that the study is missing, by draw.
    :param Reader read: Gives an attempt's content under the current settings.
    :return list[str]: The draws.
    """
    axis = repeat_axis(phase.repeats)
    if axis is None or not draws_whole_groups(phase):
        return []
    size = len(axis.values)
    groups: dict[str, list[str]] = {}
    for draw, each in tries.items():
        groups.setdefault(group_key(each[0].owner.trial.params, axis), []).append(draw)
    unfinished = [
        group
        for group, draws in groups.items()
        if group not in opened
        and sum(any(kept.terminal for kept in tries[draw]) for draw in draws) < size
    ]
    begun = len(opened | groups.keys()) - len(unfinished)
    room = max(0, phase.n_trials // size - begun)
    if len(unfinished) <= room:
        return []
    sign = 1.0 if experiment.metric.goal == "minimize" else -1.0

    def rank(group: str) -> tuple[list[int], float]:
        needs, values = [4] * (size - len(groups[group])), []
        for draw in groups[group]:
            ended = [kept for kept in tries[draw] if kept.terminal] or tries[draw]
            match, content = _read_one(_by_fit(list(ended), by_result=True), read)
            if content.value is not None:
                values.append(content.value)
                needs.append(0 if _ranked_value(content, experiment) is not None else 1)
            else:
                needs.append(2 if match.measured else 3 if match.terminal else 4)
        score = reduce_values(values, axis.reduce) if values else 0.0
        return sorted(needs, reverse=True), sign * score

    # A phase without room reads nothing.
    kept = sorted(unfinished, key=rank)[:room] if room else []
    return [draw for group in unfinished if group not in kept for draw in groups[group]]


def still_fitting(
    phase: Phase, offers: Sequence[_Candidate], history: DrawHistory
) -> list[_Candidate]:
    """Leave out the results of other phases that cannot score, at the draws that a raised ``n_trials`` tries again, since the raise asks for another training there.

    :param Phase phase: The phase.
    :param Sequence[_Candidate] offers: What other phases trained and this one has not taken yet.
    :param DrawHistory history: The study's rows.
    :return list[_Candidate]: The others.
    """
    reopened = history.reopened(phase)
    rows = [row for row in history.finished if history.positions[row.number] in reopened]
    draws = {row.number: configuration_id(row.params) for row in rows}
    read = {draws[row.number] for row in rows if _trainer_seconds(row) is not None}
    return [
        kept
        for kept in offers
        if kept.content.state == _COMPLETE
        or kept.rereads
        or kept.draw not in (read if kept.measured else draws.values())
    ]


def _next_kept(
    phase: Phase, offers: Sequence[_Candidate], history: DrawHistory, held: Collection[str]
) -> list[_Candidate]:
    """Find the results of other phases that fill the next draw before its sampler is asked. Under seeded random with ``repeats`` they open no more groups than the target holds.

    :param Phase phase: The phase.
    :param Sequence[_Candidate] offers: The results.
    :param DrawHistory history: The study's rows.
    :param Collection[str] held: The draws the study holds.
    :return list[_Candidate]: Those of one draw, empty when the sampler has to be asked.
    """
    fresh = [kept for kept in offers if kept.unasked and kept.draw not in held]
    axis = repeat_axis(phase.repeats)
    if fresh and axis is not None and draws_whole_groups(phase):
        opened = history.begun(phase)
        if len(opened) * len(axis.values) >= (history.cells(phase) or 0):
            fresh = [kept for kept in fresh if group_key(kept.owner.trial.params, axis) in opened]
    # An offer may fill a draw the phase made even when it cannot choose the next draw.
    return [kept for kept in offers if kept.draw == fresh[0].draw] if fresh else []


def _spent_only(kept: _Candidate) -> optuna.trial.FrozenTrial:
    """Give the row of a finished attempt whose trial the search spent, but for which another attempt at its input counts. It fails unread, as it did before the search retried it.

    :param _Candidate kept: The attempt.
    :return optuna.trial.FrozenTrial: The row content.
    """
    row = copy.copy(kept.owner.trial)
    outcome = _parsed_trial_outcome(row.user_attrs.get(TRIAL_OUTCOME_ATTR))
    assert outcome is not None  # Every kept attempt has one.
    reason = "another attempt with these values counts"
    row.state, row.value = optuna.trial.TrialState.FAIL, None
    row.user_attrs = {
        key: value
        for key, value in row.user_attrs.items()
        if key not in {GATES_ATTR, OBJECTIVE_PROVENANCE_ATTR, LEFT_NOTHING_TO_SCORE_ATTR}
        and not key.startswith((CONSTRAINT_PREFIX, OBSERVED_PREFIX))
    }
    row.user_attrs[FAILURE_REASON_ATTR] = reason
    row.user_attrs[SPENT_ONLY_ATTR] = True
    row.user_attrs[TRIAL_OUTCOME_ATTR] = _trial_outcome_payload(
        outcome.sequence, "failure", metric=None, cause=reason
    )
    return row


def _read_one(
    fits: Sequence[_Candidate], read: Reader
) -> tuple[_Candidate, optuna.trial.FrozenTrial]:
    """Read the attempt that takes a slot: the first finished one that scores now, else the best fit.

    One attempt speaks for the draw whatever the others read as, so no reading can change how many
    trials the study holds or launches.

    :param Sequence[_Candidate] fits: The attempts that can fill the slot, in order.
    :param Reader read: Gives an attempt's content under the current settings.
    :return tuple[_Candidate, optuna.trial.FrozenTrial]: The attempt and its content.
    """
    best = (fits[0], read(fits[0]))
    if fits[0].measured and best[1].state != _COMPLETE:
        others = ((other, read(other)) for other in fits[1:] if other.measured)
        return next((pair for pair in others if pair[1].state == _COMPLETE), best)
    return best
