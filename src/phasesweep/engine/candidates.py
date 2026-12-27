"""Choose which kept attempt fills a draw of a phase's study, and which stay when more fit than its target holds."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from operator import itemgetter
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    configuration_id,
    distinct_trials,
    drawn_cells,
    draws_whole_groups,
    retries_failures,
)
from phasesweep.engine.attempts import GateMeasurement
from phasesweep.engine.optuna import DrawHistory
from phasesweep.engine.repeats import group_key, recorded_draws, reduce_values, repeat_axis
from phasesweep.engine.selection import _ranked_value
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CONSTRAINT_PREFIX,
    FAILURE_REASON_ATTR,
    GATES_ATTR,
    LEFT_NOTHING_TO_SCORE_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    OBSERVED_PREFIX,
    PASSED_OVER_ATTR,
    RERUN_OF_ATTR,
    TRIAL_OUTCOME_ATTR,
    _finished_trials,
    _parsed_trial_outcome,
    _trainer_seconds,
    _trial_outcome_payload,
)
from phasesweep.engine.trainings import _launched_at
from phasesweep.engine.trial_dirs import ProducingAttempt
from phasesweep.runtime.json import JsonObject, json_object

_COMPLETE = optuna.trial.TrialState.COMPLETE


class _Candidate(NamedTuple):
    """A kept attempt another study holds, under the params with which this study draws its input."""

    owner: ProducingAttempt
    #: Whether its trainer ended on its own, also when it is recorded as interrupted for leaving nothing to score.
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
    #: Whether the phase had spent a trial on it before this study, one it took from another phase included, whatever search drew it.
    counted: bool = False
    #: The draws of the largest search that spent a trial on it.
    among: float = math.inf
    #: Whether its trial is gone for good if the target leaves it out: an added draw takes it, or the
    #: search has changed since, and the new one counts from its own trials.
    forfeits: bool = False
    #: Whether seeded random with ``repeats`` had queued a retry of it that never started, which its trial of the target is kept for.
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
    def measured(self) -> bool:
        """Say whether the attempt holds a finished trainer's result."""
        return self.terminal and _trainer_seconds(self.owner.trial) is not None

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


def _last_launches(
    phase: Phase, rows: Sequence[optuna.trial.FrozenTrial]
) -> dict[str, tuple[datetime, int]]:
    """Find when a study last launched each draw.

    :param Phase phase: The phase.
    :param Sequence[optuna.trial.FrozenTrial] rows: The rows the study holds.
    :return dict[str, tuple[datetime, int]]: The latest launch by draw.
    """
    launches = [
        (configuration_id(phase.search_space, row.params), _launched_at(row)) for row in rows
    ]
    return dict(sorted(launches, key=itemgetter(1)))


def _drop_continued(
    phase: Phase, rows: Sequence[optuna.trial.FrozenTrial], pool: list[_Candidate]
) -> None:
    """Drop each attempt without a result that a later one followed, so that the next launch goes on from the newest. The later one continued it, or started where it left nothing to continue.

    A crash stays while only another kept attempt followed it, since it spent a trial.

    :param Phase phase: The phase.
    :param Sequence[optuna.trial.FrozenTrial] rows: The rows the study holds.
    :param list[_Candidate] pool: The kept attempts, reduced in place.
    """
    in_study = _last_launches(phase, rows)
    own = [(kept.draw, _launched_at(kept.owner.trial)) for kept in pool if not kept.lent]
    anywhere = dict(sorted([*in_study.items(), *own], key=itemgetter(1)))
    pool[:] = [
        kept
        for kept in pool
        if kept.measured
        or (at := _launched_at(kept.owner.trial))
        >= (in_study if kept.terminal else anywhere).get(kept.draw, at)
    ]


def _newest_tries(pool: Sequence[_Candidate]) -> dict[str, _Candidate]:
    """Find the attempt with which the phase left each draw. Another phase's result that it has not taken yet says nothing about what it owes there.

    :param Sequence[_Candidate] pool: The kept attempts.
    :return dict[str, _Candidate]: The phase's newest attempt of each draw, a taken one included.
    """
    own = (kept for kept in pool if kept.counted or not kept.lent)
    return {
        kept.draw: kept for kept in sorted(own, key=lambda kept: _launched_at(kept.owner.trial))
    }


class _Account(NamedTuple):
    """What one study of a phase says about the kept attempts of a draw."""

    #: Those it holds or passed over.
    known: set[object]
    #: Those its trials went to.
    counted: set[object]
    #: Those of which it queued a retry that never started.
    queued: set[object]
    #: Whether this search still draws every trial it finished.
    whole: bool
    #: Whether it had this search.
    same: bool

    @property
    def size(self) -> int:
        """Count what the study knows about the draw, a queued retry included."""
        return len(self.known) + len(self.queued)


def _charged(
    pool: Sequence[_Candidate],
    studies: Sequence[optuna.Study],
    *,
    given_back: Collection[object],
    narrowed: Collection[str],
    same_search: Mapping[str, bool],
) -> list[_Candidate]:
    """Settle which kept attempts the phase spent a trial on, and which of them had a retry queued.

    At each draw, the study that knows the most of the attempts says so, the newest of several. What else it searched does not matter, since the draw trains the same input in all of them. A study that finished a draw which this search lacks may have given trials back to it, so after it every attempt counts that any study spent a trial on.

    :param Sequence[_Candidate] pool: The kept attempts.
    :param Sequence[optuna.Study] studies: The phase's other studies, oldest first.
    :param Collection[object] given_back: The IDs of the attempts whose trials the adopting study gave to added draws.
    :param Collection[str] narrowed: The names of the studies that finished a draw which this search lacks.
    :param Mapping[str, bool] same_search: Whether each study had this search, by name.
    :return list[_Candidate]: The attempts, in the same order.
    """
    draws = {kept.owner.trial.user_attrs[ATTEMPT_ID_ATTR]: kept.draw for kept in pool}
    accounts: dict[str, _Account] = {}
    among: dict[object, float] = {}
    for study in studies:
        trials = study.get_trials(deepcopy=False)
        known: dict[str, set[object]] = {}
        for row in trials:
            named = row.user_attrs.get(PASSED_OVER_ATTR, ())
            for attempt_id in (row.user_attrs.get(ATTEMPT_ID_ATTR), *named):
                if attempt_id in draws:
                    known.setdefault(draws[attempt_id], set()).add(attempt_id)
        if not known:
            continue
        spent = {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in _finished_trials(trials)}
        queued = {
            trials[number].user_attrs.get(ATTEMPT_ID_ATTR)
            for row in trials
            if row.state == optuna.trial.TrialState.WAITING
            and isinstance(number := row.user_attrs.get(RERUN_OF_ATTR), int)
        }
        searched = recorded_draws(study)
        among |= {each: max(searched, among.get(each, 0)) for each in spent & draws.keys()}
        for draw, ids in known.items():
            whole, same = study.study_name not in narrowed, same_search[study.study_name]
            said = _Account(ids, ids & spent, ids & queued, whole, same)
            if draw not in accounts or said.size >= accounts[draw].size:
                accounts[draw] = said
    charged = []
    for kept in pool:
        attempt_id, account = kept.owner.trial.user_attrs[ATTEMPT_ID_ATTR], accounts.get(kept.draw)
        if account is not None and attempt_id not in given_back:
            counted = account.counted if account.whole else among
            kept = kept._replace(
                counted=kept.counted or attempt_id in counted,
                forfeits=not account.same,
                queued=kept.terminal and attempt_id in account.queued,
                among=among.get(attempt_id, math.inf),
            )
        charged.append(kept)
    newest = _newest_tries(charged)
    return [kept._replace(queued=kept.queued and newest.get(kept.draw) is kept) for kept in charged]


def _owed_retries(
    phase: Phase, rows: Sequence[optuna.trial.FrozenTrial], pool: Sequence[_Candidate]
) -> dict[str, _Candidate]:
    """Find the attempts whose trial the phase owes a rerun: interrupted ones, and those that left nothing to score and spent no trial for it.

    :param Phase phase: The phase.
    :param Sequence[optuna.trial.FrozenTrial] rows: The rows the study holds.
    :param Sequence[_Candidate] pool: The kept attempts.
    :return dict[str, _Candidate]: The newest attempt of each draw where that one is such and the study launched none after it.
    """
    in_study = _last_launches(phase, rows)
    return {
        draw: kept
        for draw, kept in _newest_tries(pool).items()
        if (
            not kept.terminal
            or (
                not kept.counted
                and kept.owner.trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True
            )
        )
        and (at := _launched_at(kept.owner.trial)) >= in_study.get(draw, at)
    }


def _retries_ahead(
    phase: Phase,
    history: DrawHistory,
    pool: Sequence[_Candidate],
    owed: Mapping[str, _Candidate],
) -> int:
    """Count the retries among the trials that the phase spent and the study does not hold yet, and those it still owes. A draw that has its score in the study takes none.

    :param Phase phase: The phase.
    :param DrawHistory history: The study's rows, whose own retries :attr:`DrawHistory.retried` counts.
    :param Sequence[_Candidate] pool: The kept attempts.
    :param Mapping[str, _Candidate] owed: Those that own a retry (:func:`_owed_retries`).
    :return int: Those attempts beyond the first of each draw.
    """
    ahead = Counter(kept.draw for kept in pool if kept.counted or kept is owed.get(kept.draw))
    ahead.update(kept.draw for kept in pool if kept.queued)
    at = _positions_held(phase, history)
    # One of them is the draw's first trial, or the rerun that an interrupted row waits for.
    return sum(
        count - (draw not in at or at[draw] in history.pending)
        for draw, count in ahead.items()
        if at.get(draw) not in history.measured
    )


def _positions_held(phase: Phase, history: DrawHistory) -> dict[str, int]:
    """Map each draw a study holds to its position.

    :param Phase phase: The phase.
    :param DrawHistory history: The study's rows.
    :return dict[str, int]: The positions.
    """
    return {
        configuration_id(phase.search_space, row.params): history.positions[row.number]
        for row in history.trials
    }


def _hold_spent(phase: Phase, history: DrawHistory, pool: list[_Candidate]) -> bool:
    """Say whether the target holds what the phase spent, each retry it owes and one trial for each other draw, so that the study goes on exactly where the phase was.

    The other draws are all those of a finite search, or the rest of the repeat groups begun, with those that a changed finite search has added. Where the target has room for the draws but not for every retry, those that are too many go without, a retry that never started first. Only a draw that the phase has yet to try takes the trial of a retry that ended. A target that is too low for another reason was lowered: a retry that never ended waits for a raise, as it does without an edit, and the other trials count again after one. Another phase's results open only the repeat groups that the target has room for.

    :param Phase phase: The phase.
    :param DrawHistory history: The study's rows.
    :param list[_Candidate] pool: The kept attempts, reduced in place to those that hold.
    :return bool: Whether it does.
    """
    cells = distinct_trials(phase)
    owed = _owed_retries(phase, history.trials, pool)
    retried = history.retried + _retries_ahead(phase, history, pool, owed)
    axis = repeat_axis(phase.repeats, phase.search_space) if draws_whole_groups(phase) else None
    begun: set[str | None] = set()
    # The repeat group of each attempt that the phase would draw next.
    groups: list[str | None] = [None] * len(pool)
    if axis is not None:
        groups = [
            group_key(kept.owner.trial.params, axis) if kept.unasked else None for kept in pool
        ]
        begun = {group_key(row.params, axis) for row in history.trials if axis.key in row.params}
        begun |= {
            group
            for kept, group in zip(pool, groups, strict=True)
            if group is not None and (kept.counted or not kept.lent)
        }
        draws = len(axis.values) * len(begun)
        # Beside its retries the target covers all of the search that spent them, and values were
        # added since, which are drawn before those retries count.
        covered = drawn_cells(phase, retried=retried) or 0
        if cells is not None and any(
            kept.counted and kept.among < cells and kept.among <= covered for kept in pool
        ):
            draws = max(draws, drawn_cells(phase, retried=0) or 0)
    elif cells is None or cells > phase.n_trials:
        return False
    else:
        draws = cells
    at = _positions_held(phase, history)
    excess = max(0, draws + retried - phase.n_trials)
    queued = sorted(
        (kept for kept in pool if kept.queued), key=lambda kept: _launched_at(kept.owner.trial)
    )[:excess]
    cut = excess - len(queued)
    counted = {kept.draw for kept in pool if kept.counted}
    tried = at.keys() | {
        kept.draw
        for kept, group in zip(pool, groups, strict=True)
        if (kept.counted or not kept.lent) and (axis is None or group in begun)
    }
    # A draw takes the trial only of an attempt that was spent before an edit added it.
    before = sum(kept.counted and (cells is None or kept.among < cells) for kept in pool)
    added = min(max(0, draws - len(tried)), before)
    unfinished = sorted(
        (kept for draw, kept in owed.items() if draw in at or draw in counted),
        key=lambda kept: _launched_at(kept.owner.trial),
        reverse=True,
    )[: max(0, cut - added)]
    cut -= len(unfinished)
    waiting = {id(kept) for kept in unfinished}
    spent: dict[str, list[_Candidate]] = {}
    for kept in sorted(pool, key=lambda kept: _launched_at(kept.owner.trial)):
        if kept.counted or (kept is owed.get(kept.draw) and id(kept) not in waiting):
            spent.setdefault(kept.draw, []).append(kept)
    # A result or an interrupted retry stands for the attempts before it. Of crashes alone the first
    # stands, in the study or here, so that a raise can take the later ones after it.
    replaced = [
        (place, _launched_at(kept.owner.trial), kept)
        for draw, each in spent.items()
        if at.get(draw) not in history.measured
        for place, kept in enumerate(
            each[:-1]
            if each[-1].measured or not each[-1].terminal
            else each[::-1]
            if draw in at
            else each[:0:-1]
        )
    ]
    if cut > len(replaced):
        return False
    taken = [kept for *_, kept in sorted(replaced, key=itemgetter(0, 1))[:cut]]
    without = {id(kept): place < added for place, kept in enumerate(taken)}
    never_started = {id(kept) for kept in queued}
    kept_groups = [
        (
            kept._replace(
                counted=kept.counted and id(kept) not in without,
                forfeits=kept.forfeits or without.get(id(kept), False),
                queued=kept.queued and id(kept) not in never_started,
            ),
            group,
        )
        for kept, group in zip(pool, groups, strict=True)
        if id(kept) not in waiting
    ]
    pool[:] = [kept for kept, _ in kept_groups]
    if axis is not None:
        room = (drawn_cells(phase, retried=retried - excess) or 0) // len(axis.values) - len(begun)
        begun.add(None)
        begun |= set([*dict.fromkeys(group for group in groups if group not in begun)][:room])
        pool[:] = [kept for kept, group in kept_groups if group in begun]
    return True


def _charge_score(
    pool: list[_Candidate],
    fits: Sequence[_Candidate],
    scorer: _Candidate,
    owed: dict[str, _Candidate],
    *,
    spare: int,
) -> list[_Candidate]:
    """Give a score that spent no trial of the phase one, at a draw where other attempts did.

    It takes the trial of the interrupted or queued retry, whose result it has, else a spare one, else that of the newest attempt.

    :param list[_Candidate] pool: The kept attempts, updated in place.
    :param Sequence[_Candidate] fits: Those of them at the draw.
    :param _Candidate scorer: The one of these with the score.
    :param dict[str, _Candidate] owed: The attempts that own a retry, updated in place.
    :param int spare: The trials of the target that nothing else needs.
    :return list[_Candidate]: ``fits`` as updated.
    """
    charged = {id(scorer): scorer._replace(counted=True)}
    waiting = {id(kept): kept._replace(queued=False) for kept in fits if kept.queued}
    charged |= waiting
    if owed.pop(scorer.draw, None) is None and not waiting and spare <= 0:
        last = max(
            (kept for kept in fits if kept.counted),
            key=lambda kept: _launched_at(kept.owner.trial),
        )
        charged[id(last)] = last._replace(counted=False)
    pool[:] = [charged.get(id(kept), kept) for kept in pool]
    return [charged.get(id(kept), kept) for kept in fits]


def _still_fitting(
    phase: Phase,
    pool: Sequence[_Candidate],
    history: DrawHistory,
    retrying: Mapping[str, _Candidate],
    *,
    new: bool,
    replayed: bool,
) -> list[_Candidate]:
    """Leave out the old failures of draws that a raised ``n_trials`` tries again: it launches the trials that the text of a stopped phase names. A new study goes on from the trials that the phase spent before the edit, so those failures stay in it, and so does one that returns to earlier settings, with those spent since. In any study a failure stays if the phase spent a trial on it toward this target, which used the raise up. While the target holds what the phase spent, a failure that gave its trial back stays out of the draw whose owed retry stands for it.

    :param Phase phase: The phase.
    :param Sequence[_Candidate] pool: The kept attempts.
    :param DrawHistory history: The study's rows.
    :param Mapping[str, _Candidate] retrying: The attempts that own a retry, by draw (:func:`_owed_retries`).
    :param bool new: Whether the study held no trial before this pass.
    :param bool replayed: Whether the target holds what the phase spent (:func:`_hold_spent`).
    :return list[_Candidate]: The others: interrupted attempts, scores, and each finished trainer's result that the current settings have yet to read or whose draw holds none among them.
    """
    reopened = history.reopened(phase)
    rows = [row for row in history.finished if history.positions[row.number] in reopened]
    draws = {row.number: configuration_id(phase.search_space, row.params) for row in rows}
    read = {draws[row.number] for row in rows if _trainer_seconds(row) is not None}
    return [
        kept
        for kept in pool
        if not kept.terminal
        or kept.content.state == _COMPLETE
        or kept.rereads
        or (kept.counted and (new or replayed or kept.tried_under >= phase.n_trials))
        or (
            kept.draw not in (read if kept.measured else draws.values())
            and not (replayed and retrying.get(kept.draw, kept) is not kept)
        )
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
