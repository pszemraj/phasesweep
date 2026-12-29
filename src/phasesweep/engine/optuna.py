"""Optuna samplers, trial classification and counts, and study names; ledger I/O is in ``ledger``."""

from __future__ import annotations

import copy
import functools
import hashlib
import itertools
import json
import threading
import warnings
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from random import getrandbits
from typing import TYPE_CHECKING, NamedTuple, assert_never

import optuna
from optuna._transform import _SearchSpaceTransform
from optuna.exceptions import ExperimentalWarning
from optuna.samplers._base import _CONSTRAINTS_KEY
from optuna.samplers._lazy_random_state import LazyRandomState

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    IntParam,
    Repeats,
    Sampler,
    SearchParam,
    configuration_id,
    distinct_trials,
    draws_whole_groups,
    draws_whole_space,
    grid_search_space,
    nearest_untried,
    phase_draws,
    sampler_search_space,
    space_contains,
    space_size,
)
from phasesweep.engine.bounds import bound_violations, recorded_constraints, trial_bound_violations
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    LEFT_NOTHING_TO_SCORE_ATTR,
    LEFT_UNDER_ATTR,
    RERUN_OF_ATTR,
    SPENT_ONLY_ATTR,
    TAKEN_FROM_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_STATE_NAMES,
    TRIAL_TARGET_ATTR,
    InterruptedReruns,
    RecoveredTrialState,
    TrialStateName,
    _finished_trials,
    _parsed_trial_outcome,
    _recorded_identity,
    _released_trials,
    _stands_under_winner,
    _trainer_seconds,
    _trial_interrupted,
)
from phasesweep.runtime.json import JsonObject, JsonValue, json_value

if TYPE_CHECKING:
    from optuna.samplers._cmaes import CmaClass


@dataclass(frozen=True)
class _TrialRef:
    """A trial's number, generation and attempt; only those three compare.

    Identity values are ``None`` for an allocation interrupted before they were written. A
    published reference also carries its study and count boundary, and a RUNNING row the state
    stale recovery will record.
    """

    trial_number: int
    generation_id: str | None
    attempt_id: str | None
    finished_trials: int | None = field(default=None, compare=False)
    measured_trials: int | None = field(default=None, compare=False)
    recovers_as: RecoveredTrialState | None = field(default=None, compare=False)
    study_name: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class _PhaseTrialStats:
    """A phase's counts and trials, all read from one storage snapshot.

    ``running_attempts`` is ``None`` exactly when ``available`` is false. ``generation_counts``
    counts producing rows of every study, not their copies. ``published_trial_available`` is true
    when the snapshot holds the published trial with its study's count boundary met.
    """

    counts: dict[str, int]
    available: bool
    generation_counts: dict[str, dict[str, int]]
    running_attempts: list[_TrialRef] | None
    published_trial_available: bool = False
    #: The addressed study's results that reran an interrupted trial.
    reruns: InterruptedReruns = InterruptedReruns()
    #: The addressed study's finished rows that other phases trained.
    taken: int = 0


def _trial_run_state(trial: optuna.trial.FrozenTrial) -> TrialStateName:
    """Return the state a run left a trial in, before any bound is applied.

    :param optuna.trial.FrozenTrial trial: Trial to classify.
    :return TrialStateName: ``INTERRUPTED`` for an interrupted trial, otherwise the Optuna
        state name; never ``INFEASIBLE``.
    """
    if _trial_interrupted(trial):
        return "INTERRUPTED"
    name = trial.state.name
    for state in TRIAL_STATE_NAMES:
        if state == name:
            return state
    raise ValueError(f"Trial {trial.number} has a damaged record.")


def _trial_count_state(
    trial: optuna.trial.FrozenTrial, experiment: Experiment, *, released: Collection[int] = ()
) -> TrialStateName:
    """Return a trial's state under the current bounds and released slots.

    :param optuna.trial.FrozenTrial trial: Trial to classify.
    :param Experiment experiment: Config supplying the current metric and constraint bounds.
    :param Collection[int] released: Trial numbers that spend no slot and can rerun.
    :return TrialStateName: ``INTERRUPTED`` for a released slot, ``INFEASIBLE`` for a measured trial outside the bounds,
        otherwise :func:`_trial_run_state`.
    """
    if trial.number in released:
        return "INTERRUPTED"
    state = _trial_run_state(trial)
    if state == "COMPLETE" and trial_bound_violations(trial, experiment):
        return "INFEASIBLE"
    return state


def _count_states(
    trials: Iterable[optuna.trial.FrozenTrial], experiment: Experiment
) -> dict[int, TrialStateName]:
    """Return the state every count reports each trial of a study under.

    A failure that a measurement released reruns as an interrupted trial does and counts as one,
    so the trials in a state of ``FINISHED_TRIAL_STATES`` are those of :func:`_finished_trials`.

    :param Iterable[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :param Experiment experiment: Config supplying the current metric and constraint bounds.
    :return dict[int, TrialStateName]: ``INTERRUPTED`` for each of the
        :func:`phasesweep.engine.state._released_trials`, otherwise :func:`_trial_count_state`,
        by trial number.
    """
    trials = list(trials)
    released = _released_trials(trials)
    return {
        trial.number: _trial_count_state(trial, experiment, released=released) for trial in trials
    }


def _counted_outcome(
    outcome: str,
    metric: float | None,
    trial: optuna.trial.FrozenTrial,
    experiment: Experiment,
    *,
    measured: bool = False,
) -> str:
    """Return the outcome the failure streak counts for a recorded one.

    :param str outcome: The recorded outcome.
    :param float | None metric: The metric a ``success`` recorded.
    :param optuna.trial.FrozenTrial trial: The trial, whose constraint values are read.
    :param Experiment experiment: Config supplying the current bounds.
    :param bool measured: Whether the study has a measurement that releases empty reruns.
    :return str: ``"failure"`` outside the bounds, ``"interrupted"`` for a released attempt or spent slot, otherwise ``outcome``.
    """
    if trial.user_attrs.get(SPENT_ONLY_ATTR) is True or (
        measured
        and outcome == "failure"
        and trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True
    ):
        return "interrupted"
    if outcome != "success" or metric is None:
        return outcome
    violations = bound_violations(metric, recorded_constraints(trial, experiment), experiment)
    return "failure" if violations else "success"


def _feasibility_constraint(
    experiment: Experiment, trial: optuna.trial.FrozenTrial
) -> tuple[float]:
    """Return the one constraint value TPE keeps for a measured trial: 0.0 inside every bound.

    The verdict is the recorded outcome as the failure streak counts it, read from the outcome
    attr because Optuna calls ``after_trial`` before it sets ``trial.value``. TPE keeps the value
    as of measurement, so it steers sampling only; selection re-judges bounds on every read.

    :param Experiment experiment: Config whose bounds judge the measurement.
    :param optuna.trial.FrozenTrial trial: A trial whose outcome is recorded.
    :return tuple[float]: ``(0.0,)`` for a success inside every bound, otherwise ``(1.0,)``.
    """
    outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    counted = (
        None
        if outcome is None
        else _counted_outcome(outcome.outcome, outcome.metric, trial, experiment)
    )
    return (0.0 if counted == "success" else 1.0,)


def tpe_feasibility(
    phase: Phase, experiment: Experiment, trial: optuna.trial.FrozenTrial
) -> dict[str, tuple[float]]:
    """Return the system attr a TPE phase's sampler stores for a measured trial it is told.

    Rows appended with ``add_trial`` and trials recovery tells through a plain sampler skip that
    ``after_trial``, so they store it themselves; TPE would otherwise rank them infeasible.

    :param Phase phase: Phase whose sampler decides whether the attr exists.
    :param Experiment experiment: Config whose bounds judge the measurement.
    :param optuna.trial.FrozenTrial trial: A measured trial whose outcome is recorded.
    :return dict[str, tuple[float]]: The attr for a phase that builds TPE, otherwise empty.
    """
    if phase.sampler.type != "tpe" or not phase_draws(phase):
        return {}
    return {_CONSTRAINTS_KEY: _feasibility_constraint(experiment, trial)}


def _measured_trial_count(trials: Iterable[optuna.trial.FrozenTrial]) -> int:
    """Return the bound-independent COMPLETE count recorded as ``measured_trials``.

    :param Iterable[optuna.trial.FrozenTrial] trials: Trials whose states should be counted.
    :return int: Number of trials in :attr:`optuna.trial.TrialState.COMPLETE`.
    """
    return sum(1 for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE)


def _launch_target(phase: Phase, trial: optuna.trial.FrozenTrial) -> int:
    """Return the ``n_trials`` a trial was launched under, or another phase's was first taken at.

    :param Phase phase: The trial's phase.
    :param optuna.trial.FrozenTrial trial: Its row. That of a launch to come records none yet.
    :return int: The recorded target, else the present one.
    """
    target = trial.user_attrs.get(TRIAL_TARGET_ATTR)
    return target if isinstance(target, int) else phase.n_trials


def left_target(phase: Phase, trial: optuna.trial.FrozenTrial) -> int:
    """Return the highest ``n_trials`` that a trial has stood under: its own, or a later one that left it alone before an edit.

    :param Phase phase: The trial's phase.
    :param optuna.trial.FrozenTrial trial: Its row.
    :return int: The target, which a raise has to pass to try the trial's draw again.
    """
    left = trial.user_attrs.get(LEFT_UNDER_ATTR)
    return max(_launch_target(phase, trial), left if isinstance(left, int) else 0)


class TrialBudget(NamedTuple):
    """Target and unspent slots for the same set of draws."""

    target: int
    remaining: int


class DrawHistory:
    """Draws and retries in one study snapshot. Rebuild after a trial changes."""

    def __init__(self, trials: Sequence[optuna.trial.FrozenTrial]) -> None:
        """Group each trial with the draw it continues.

        :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
        """
        self.trials = trials
        self.positions = _draw_positions(trials)
        self.finished = _finished_trials(trials)
        self.tries = Counter(self.positions[row.number] for row in self.finished)
        self.measured = {
            self.positions[row.number]
            for row in trials
            if row.state == optuna.trial.TrialState.COMPLETE
        }
        # A queued, running or still owed retry spends a slot too. Leaving it free
        # would start a repeat group that the target cannot finish.
        named = {row.user_attrs.get(RERUN_OF_ATTR) for row in trials}
        released = _released_trials(trials)
        self.pending = [
            self.positions[row.number]
            for row in trials
            if not row.state.is_finished()
            or (
                row.number in released
                and row.number not in named
                and self.positions[row.number] not in self.measured
            )
        ]
        # Attempts beyond the first at their draw, finished or still owed.
        self.retried = (
            len(self.finished) + len(self.pending) - len(self.tries.keys() | set(self.pending))
        )

    @functools.cached_property
    def _inputs(self) -> dict[int, str]:
        """Map each draw position in this snapshot to the input it covers."""
        return {
            self.positions[row.number]: configuration_id(row.params)
            for row in self.trials
            if row.params
        }

    def cell(self, position: int) -> str | int:
        """Identify the finite-search input covered by a draw.

        :param int position: Draw position in this study.
        :return str | int: Input identity or the reserved position until the sampler fills it.
        """
        return self._inputs.get(position, position)

    def covered(self, positions: Iterable[int]) -> int:
        """Count distinct cells covered by the given draws of a finite search.

        :param Iterable[int] positions: Draw positions, including those kept from a continuous search.
        :return int: Number of distinct inputs, regardless of how many independent scores each has.
        """
        return len({self.cell(position) for position in positions})

    def draw_keys(self, *, repeated_only: bool = False) -> dict[int, str]:
        """Distinguish independent draws of equal parameters while keeping retries together.

        A continuous sampler can converge to a single float. The first draw still
        matches other studies by input. Subsequent draws keep their own positions.

        :param bool repeated_only: Return only the extra draws that cannot be identified by input alone.
        :return dict[int, str]: Draw key by trial number in allocation order.
        """
        counts: Counter[str] = Counter()
        positions: dict[int, tuple[str, int]] = {}
        keys: dict[int, str] = {}
        for row in self.trials:
            position = self.positions[row.number]
            if position not in positions:
                key = self._inputs.get(position) or configuration_id(row.params)
                positions[position] = (key, counts[key])
                counts[key] += 1
            key, occurrence = positions[position]
            if occurrence or not repeated_only:
                keys[row.number] = f"{key}:{occurrence}" if occurrence else key
        return keys

    def begun(self, phase: Phase) -> set[str]:
        """Find the repeat groups that hold a trial, each configuration one.

        :param Phase phase: The phase.
        :return set[str]: Their keys (:func:`phasesweep.engine.repeats.group_key`).
        """
        space = phase.search_space
        return {
            configuration_id({name: row.params[name] for name in space})
            for row in self.trials
            if space.keys() <= row.params.keys()  # A trial that starts right now may lack some.
        }

    def cells(self, phase: Phase) -> int | None:
        """Return the draws that the target makes before the rest of it only retries failed ones.

        A phase draws its :func:`phasesweep.config.search.distinct_trials`. Seeded random with ``repeats`` whose ``n_trials`` leaves some of them undrawn draws only whole repeat groups: as many as ``n_trials`` buys beyond the retries already spent, so a remainder never starts a partial group, and the ones it has begun, up to the number that ``n_trials`` buys whatever the retries cost.

        :param Phase phase: Phase whose ``n_trials`` is judged.
        :return int | None: The draws, or ``None`` when every slot of the target draws.
        """
        if phase.repeats is None or not draws_whole_groups(phase):
            return distinct_trials(phase)
        size = len(phase.repeats.values)
        begun = min(len(self.begun(phase)), phase.n_trials // size)
        return size * max(begun, (phase.n_trials - self.retried) // size)

    def undrawn(self, phase: Phase) -> int:
        """Count the draws the target owes that hold no position yet.

        :param Phase phase: Current phase, whose search space or target may have grown.
        :return int: Unallocated draws, or zero when every slot draws.
        """
        cells = self.cells(phase)
        return 0 if cells is None else max(0, cells - self.covered(self.positions.values()))

    def reopened(self, phase: Phase) -> set[int]:
        """Find draws a raised target can retry after paying for new values first.

        A raise counts from any target the phase stood at since the draw's last attempt. So a slot that lapsed under a lower one takes nothing from a later raise.

        :param Phase phase: Phase whose ``n_trials`` is judged.
        :return set[int]: Positions last tried under a lower target, measured ones among them.
        """
        raised = phase.n_trials - self.undrawn(phase)
        drawn_under: dict[int, int] = {}
        for trial in self.trials:
            drawn_under.setdefault(self.positions[trial.number], _launch_target(phase, trial))
        last_under: dict[int, int] = {}
        for trial in self.finished:
            position = self.positions[trial.number]
            last_under[position] = max(left_target(phase, trial), last_under.get(position, 0))
        first_targets = sorted(drawn_under.values())
        stood_at = {_launch_target(phase, trial) for trial in self.trials} | {*last_under.values()}
        # The highest target from which the raise leaves a slot after the draws first tried above it.
        passed = max(
            (
                target
                for target in stood_at
                if raised - (len(first_targets) - bisect_right(first_targets, target)) > target
            ),
            default=0,
        )
        return {position for position, last in last_under.items() if last <= passed}

    def settled(self, phase: Phase) -> set[int]:
        """Return draws that need no retry under this target.

        A finished trainer's result can be read again from disk. A crashed trainer gets
        one more try to distinguish a passing cause from a lasting one. A retry already queued,
        running or owed keeps its draw open.

        :param Phase phase: Phase whose ``n_trials`` is judged.
        :return set[int]: Measured positions and failures the target leaves alone.
        """
        failed = {
            self.positions[row.number]
            for row in self.finished
            if self.positions[row.number] not in {*self.measured, *self.pending}
            and (self.tries[self.positions[row.number]] > 1 or _trainer_seconds(row) is not None)
        }
        if not failed:
            return self.measured
        return self.measured | (failed - self.reopened(phase))

    def untried(self, phase: Phase) -> int:
        """Count the draws that the phase's ``n_trials`` still pays for and no finished attempt tried.

        :param Phase phase: Phase whose ``n_trials`` is judged.
        :return int: The draws whose trainer never ran to an end, failed or not.
        """
        cells = self.cells(phase)
        if cells is None or cells > phase.n_trials:
            return max(0, phase.n_trials - len(self.finished))
        return max(0, cells - self.covered(self.tries))

    def target(self, phase: Phase) -> int:
        """Return the finished trials that meet the phase's target: the one completion rule.

        A finite search space, a fixed configuration and seeded random with ``repeats`` hold a
        bounded number of draws, so ``n_trials`` beyond them counts while a failed draw owes a retry
        and lapses once every draw is settled (:meth:`DrawHistory.settled`). Every other target
        is ``n_trials``.

        :param Phase phase: Phase whose ``n_trials`` is judged.
        :return int: Finished trials at which the phase is complete.
        """
        cells = self.cells(phase)
        if cells is None:
            return phase.n_trials
        finished = len(self.finished)
        ceiling = finished + max(0, cells - self.covered(self.settled(phase)))
        if phase.repeats is not None and draws_whole_groups(phase):
            # A target that reaches the next whole group draws it instead of retrying.
            ceiling = min(ceiling, self.retried + cells + len(phase.repeats.values) - 1)
        wanted, untried = phase.n_trials, self.untried(phase)
        if untried or draws_whole_space(phase):
            # Retries never take the first trial of a value or a repeat, such as one that an edit added.
            # A covered search keeps this target once all are tried, so the run that trained the last one
            # does not read as one that found its target met.
            wanted = max(wanted, finished + untried)
        return min(wanted, ceiling)

    def budget(self, phase: Phase) -> TrialBudget:
        """Compute the draw target and the trials still needed to meet it.

        :param Phase phase: Phase whose target is judged.
        :return TrialBudget: The target and unspent slots, zero once the target is met.
        """
        target = self.target(phase)
        return TrialBudget(target, max(0, target - len(self.finished)))

    def requested(self, phase: Phase) -> int:
        """Return the finished trials that a text about a phase stopped short counts toward.

        :param Phase phase: Phase whose ``n_trials`` is judged.
        :return int: ``n_trials``, or more when retries used it up before every value or repeat was tried.
        """
        return max(phase.n_trials, self.target(phase))


def holds_published_history(studies: Sequence[optuna.Study], expected: _TrialRef | None) -> bool:
    """Check the published winner and completion counts in the study that selected it.

    :param Sequence[optuna.Study] studies: Captured studies of the published phase.
    :param _TrialRef | None expected: Published trial identity and count boundary.
    :return bool: Whether that study holds the published trial and at least its trial counts.
    """
    study = None if expected is None else study_named(studies, expected.study_name)
    if expected is None or study is None:
        return False
    trials = study.get_trials(deepcopy=False)
    return (
        any(
            trial.state == optuna.trial.TrialState.COMPLETE
            and trial.number == expected.trial_number
            and trial.user_attrs.get(GENERATION_ID_ATTR) == expected.generation_id
            and trial.user_attrs.get(ATTEMPT_ID_ATTR) == expected.attempt_id
            for trial in trials
        )
        and len(_finished_trials(trials)) >= (expected.finished_trials or 0)
        and _measured_trial_count(trials) >= (expected.measured_trials or 0)
    )


def _draw_positions(trials: Iterable[optuna.trial.FrozenTrial]) -> dict[int, int]:
    """Map each trial number to its draw position: the next one, or a rerun's source's.

    :param Iterable[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :raises ValueError: A rerun names a source that is not an earlier trial.
    :return dict[int, int]: Draw position by trial number.
    """
    positions: dict[int, int] = {}
    next_position = 0
    for trial in sorted(trials, key=lambda candidate: candidate.number):
        source = trial.user_attrs.get(RERUN_OF_ATTR)
        if source is None:
            positions[trial.number] = next_position
            next_position += 1
        elif type(source) is int and source in positions:
            positions[trial.number] = positions[source]
        else:
            raise ValueError(f"Trial {trial.number} has a damaged record.")
    return positions


def _draw_position(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> int:
    """Return one trial's draw position, read from the study's storage.

    :param optuna.Study study: Study holding ``trial``.
    :param optuna.trial.FrozenTrial trial: Trial whose position is wanted.
    :return int: The trial's draw position (:func:`_draw_positions`).
    """
    trials = study._storage.get_all_trials(study._study_id, deepcopy=False)
    return _draw_positions(trials)[trial.number]


def _distribution(param: SearchParam) -> optuna.distributions.BaseDistribution:
    """Return the Optuna distribution ``_suggest`` registers for a search parameter.

    :param SearchParam param: A search parameter.
    :return optuna.distributions.BaseDistribution: Its distribution.
    """
    if isinstance(param, FloatParam):
        return optuna.distributions.FloatDistribution(
            param.low, param.high, log=param.log, step=param.step
        )
    if isinstance(param, IntParam):
        return optuna.distributions.IntDistribution(
            param.low, param.high, log=param.log, step=param.step
        )
    return optuna.distributions.CategoricalDistribution(param.choices)


def _derived_seed(*material: int | str | None) -> int:
    """Derive a 32-bit seed from its inputs, the same in every process.

    :param int | str | None material: The inputs, such as a phase seed and a draw position.
    :return int: The seed.
    """
    encoded = json.dumps(list(material), separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


#: Which proposal for its draw a sampler is asked for: 0 for the first, higher when each one
#: before it was a configuration an earlier draw holds.
_PROPOSAL: ContextVar[int] = ContextVar("proposal", default=0)


def _draw_seed(seed: int, study: optuna.Study, position: int, label: str) -> int:
    """Derive the seed of one random choice from the draw position, and from the proposal past the first.

    :param int seed: Base seed from the phase's sampler config.
    :param optuna.Study study: The active study; its name is part of the seed.
    :param int position: The draw position.
    :param str label: What the choice draws.
    :return int: The seed.
    """
    proposal = _PROPOSAL.get()
    again = [proposal] if proposal else []
    return _derived_seed(seed, _study_namespace(study.study_name), position, label, *again)


class _PositionRandomSampler(optuna.samplers.RandomSampler):
    """Seeded random sampler whose every draw is a function of the trial's draw position."""

    def __init__(self, *, seed: int) -> None:
        """Keep the seed for per-position draws; the base sampler's own stream is never used.

        :param int seed: Base seed from the phase's sampler config.
        """
        super().__init__(seed=None)
        self._base_seed = seed

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: optuna.distributions.BaseDistribution,
    ) -> object:
        """Draw one parameter from the stream its draw position owns.

        :param optuna.Study study: The active study; its name is part of the seed.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param str param_name: Name of the parameter being sampled.
        :param optuna.distributions.BaseDistribution param_distribution: Its distribution.
        :return object: The seeded draw.
        """
        position = _draw_position(study, trial)
        sampler = optuna.samplers.RandomSampler(
            seed=_draw_seed(self._base_seed, study, position, param_name)
        )
        return sampler.sample_independent(study, trial, param_name, param_distribution)


class _PositionTPESampler(optuna.samplers.TPESampler):
    """Seeded TPE whose every random choice is a function of the trial's draw position."""

    def __init__(
        self,
        *,
        seed: int,
        n_startup_trials: int,
        constant_liar: bool,
        constraints_func: Callable[[optuna.trial.FrozenTrial], Sequence[float]] | None,
    ) -> None:
        """Build the stock sampler, then key its two random sources by draw position.

        :param int seed: Base seed supplied by the phase's sampler config.
        :param int n_startup_trials: Random trials before TPE fits its model.
        :param bool constant_liar: Whether running trials count as pessimistic observations.
        :param Callable[[optuna.trial.FrozenTrial], Sequence[float]] | None constraints_func:
            Feasibility TPE stores after each measured trial, or ``None`` for none.
        """
        super().__init__(
            seed=seed,
            n_startup_trials=n_startup_trials,
            constant_liar=constant_liar,
            constraints_func=constraints_func,
        )
        self._base_seed = seed
        self._random_sampler = _PositionRandomSampler(seed=seed)

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: optuna.distributions.BaseDistribution,
    ) -> object:
        """Seed this thread's candidate stream from the draw position, then sample as TPE does.

        :param optuna.Study study: The active study; its name is part of the seed.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param str param_name: Name of the parameter being sampled.
        :param optuna.distributions.BaseDistribution param_distribution: The
            parameter's distribution.
        :return object: The sampled value.
        """
        position = _draw_position(study, trial)
        self._rng.rng.seed(_draw_seed(self._base_seed, study, position, f"tpe:{param_name}"))
        return super().sample_independent(study, trial, param_name, param_distribution)


class _PositionCmaEsSampler(optuna.samplers.CmaEsSampler):
    """Seeded CMA-ES whose every random choice is a function of the trial's draw position."""

    def __init__(self, *, seed: int) -> None:
        """Build the stock sampler with a position-keyed independent sampler and ask stream.

        :param int seed: Base seed supplied by the phase's sampler config.
        """
        self._draw_space: (
            tuple[dict[str, optuna.distributions.BaseDistribution], optuna.study.StudyDirection]
            | None
        ) = None
        super().__init__(seed=seed, independent_sampler=_PositionRandomSampler(seed=seed))
        self._base_seed = seed

    def sample_relative(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        search_space: dict[str, optuna.distributions.BaseDistribution],
    ) -> dict[str, object]:
        """Sample as CMA-ES does, with the ask seeded by the draw position instead of the trial number.

        :param optuna.Study study: The active study; its name is part of the seed.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param dict[str, optuna.distributions.BaseDistribution] search_space: The
            relative search space.
        :return dict[str, object]: The sampled parameters, empty when CMA-ES defers
            to the independent sampler.
        """
        position = _draw_position(study, trial)
        self._cma_rng.rng.seed(_draw_seed(self._base_seed, study, position, "cmaes"))
        positioned = copy.copy(trial)
        positioned.number = position
        self._draw_space = search_space, study.direction
        try:
            return super().sample_relative(study, positioned, search_space)
        finally:
            self._draw_space = None

    def _restore_optimizer(
        self, completed_trials: list[optuna.trial.FrozenTrial]
    ) -> CmaClass | None:
        """Restore the optimizer from the newest generation's snapshot, then replay later batches.

        A rerun copies an older snapshot under a higher trial number, so the newest generation
        wins rather than the highest number. Adopted rows carry no snapshot, so every complete
        batch after it but the last, which Optuna tells itself, is told here.

        :param list[optuna.trial.FrozenTrial] completed_trials: The study's completed trials.
        :return CmaClass | None: Optimizer immediately before Optuna's next ask, or None
            outside a draw, when no snapshot is restored.
        """
        carriers = [
            completed
            for completed in completed_trials
            if any(key.startswith(self._attr_key_optimizer) for key in completed.system_attrs)
        ]
        optimizer = None
        if carriers:
            newest = max(
                carriers,
                key=lambda carrier: (
                    carrier.system_attrs[self._attr_key_generation],
                    carrier.number,
                ),
            )
            optimizer = super()._restore_optimizer([newest])
        if self._draw_space is None:
            return optimizer

        search_space, direction = self._draw_space
        transform = _SearchSpaceTransform(search_space, transform_step=True, transform_0_1=True)
        if optimizer is None:
            optimizer = self._init_optimizer(transform, direction)
        population = optimizer.population_size
        sign = 1 if direction == optuna.study.StudyDirection.MINIMIZE else -1
        batch = self._get_solution_trials(completed_trials, optimizer.generation)
        while len(batch) >= population:
            following = self._get_solution_trials(completed_trials, optimizer.generation + 1)
            if len(following) < population:
                break
            solutions = []
            for trial in batch[:population]:
                assert trial.value is not None
                solutions.append((transform.transform(trial.params), sign * trial.value))
            optimizer.tell(solutions)
            batch = following
        return optimizer


#: How often a sampler proposes a configuration for one draw before :func:`nearest_untried` picks it.
_PROPOSALS = 10


class _DistinctSampler(optuna.samplers.BaseSampler):
    """Sampler of every phase that draws, whose draws do not repeat a trial.

    A draw first completes the repeat values of the configurations drawn so far, kept trials
    included. A new configuration is the one a finite search inherits, else the first proposal of
    the phase's own sampler unless another draw holds it, as a kept trial does that an earlier
    search drew at this position. Then the sampler proposes again from another seed, and when it
    keeps to drawn configurations of a finite search space, as TPE does around its best value or
    any sampler when few are left, the draw takes the nearest one no draw holds.
    """

    def __init__(
        self,
        sampler: optuna.samplers.BaseSampler,
        search_space: Mapping[str, SearchParam],
        repeats: Repeats | None,
    ) -> None:
        """Wrap a phase's sampler.

        :param optuna.samplers.BaseSampler sampler: The sampler that proposes.
        :param Mapping[str, SearchParam] search_space: The phase's search space, excluding the repeat axis.
        :param Repeats | None repeats: The phase's repeat axis.
        """
        self.sampler = sampler
        self._search_space = dict(search_space)
        self._repeats = repeats
        self._lock = threading.Lock()
        # Each draw's params by its position, for the time before its trial records them.
        self._given: dict[int, JsonObject] = {}

    def settle(self, position: int, params: JsonObject) -> None:
        """Fix a draw to come, so that parallel workers launch the params a mirror of the study drew for it.

        A worker draws while the trials beside it have yet to record their params, which TPE then cannot see. CMA-ES must draw for itself: it looks only at finished trials and records its generation as it draws.

        :param int position: The draw's position.
        :param JsonObject params: Its params.
        """
        with self._lock:
            self._given[position] = dict(params)

    def infer_relative_search_space(
        self, study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> dict[str, optuna.distributions.BaseDistribution]:
        """Draw every key together, since only a whole trial can repeat another.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :return dict[str, optuna.distributions.BaseDistribution]: The search space, with the repeat key.
        """
        space = sampler_search_space(self._search_space, self._repeats)
        return {name: _distribution(param) for name, param in space.items()}

    def sample_relative(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        search_space: dict[str, optuna.distributions.BaseDistribution],
    ) -> dict[str, object]:
        """Give the trial's draw params no other draw holds.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param dict[str, optuna.distributions.BaseDistribution] search_space: The search space, with the repeat key.
        :return dict[str, object]: The params, empty for a rerun that carries its own.
        """
        if search_space.keys() <= trial.params.keys():
            return {}
        with self._lock:
            trials = study._storage.get_all_trials(study._study_id, deepcopy=False)
            positions = _draw_positions(trials)
            drawn = dict(self._given)
            for row in trials:
                if search_space.keys() <= row.params.keys():
                    drawn[positions[row.number]] = {name: row.params[name] for name in search_space}
            # Another worker's earlier trial that has yet to draw goes first, so parallel workers
            # draw in the order one worker would.
            for row in trials:
                position = positions[row.number]
                if (
                    row.number <= trial.number
                    and row.state == optuna.trial.TrialState.RUNNING
                    and position not in drawn
                ):
                    drawn[position] = self._given[position] = self._draw(study, row, drawn)
            return dict(drawn[positions[trial.number]])

    def _draw(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        drawn: Mapping[int, JsonObject],
    ) -> JsonObject:
        """Choose the params of one draw.

        :param optuna.Study study: The active study, whose identity names the configuration to start from.
        :param optuna.trial.FrozenTrial trial: The trial that makes the draw.
        :param Mapping[int, JsonObject] drawn: The other draws' params by position.
        :return JsonObject: The params.
        """
        space, repeats = self._search_space, self._repeats
        tried: dict[str, JsonObject] = {}
        for _, params in sorted(drawn.items(), key=lambda draw: draw[0]):
            configuration = {name: params[name] for name in space}
            tried.setdefault(configuration_id(configuration), configuration)
        if repeats is not None:
            held = {configuration_id(params) for params in drawn.values()}
            for configuration in tried.values():
                for value in repeats.values:
                    member: JsonObject = {**configuration, repeats.key: value}
                    if configuration_id(member) not in held:
                        return member
        record = _recorded_identity(study)
        start = None if record is None else record["start"]
        if start is None or configuration_id(start) in tried:
            start = self._untried(study, trial, tried)
        return start if repeats is None else {**start, repeats.key: repeats.values[0]}

    def _untried(
        self, study: optuna.Study, trial: optuna.trial.FrozenTrial, tried: Collection[str]
    ) -> JsonObject:
        """Choose a configuration that no draw holds.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial that makes the draw.
        :param Collection[str] tried: The :func:`configuration_id` of every drawn one.
        :return JsonObject: The configuration.
        """
        params: JsonObject = {}
        for proposal in range(_PROPOSALS):
            token = _PROPOSAL.set(proposal)
            try:
                params = self._propose(study, trial)
            finally:
                _PROPOSAL.reset(token)
            if configuration_id(params) not in tried:
                return params
        if space_size(self._search_space) is None:
            # After hundreds of trials CMA-ES can converge until every proposal is the same float.
            return params
        return nearest_untried(self._search_space, params, tried)

    def _propose(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> JsonObject:
        """Ask the phase's sampler for a configuration, as an Optuna trial that suggests each key does.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :return JsonObject: The proposal.
        """
        together = self.sampler.sample_relative(
            study, trial, self.sampler.infer_relative_search_space(study, trial)
        )

        def sampled_value(param: SearchParam, value: object) -> JsonValue:
            """Normalize generated float steps before Optuna stores the draw."""
            scalar = json_value(value)
            if isinstance(param, FloatParam) and isinstance(scalar, float):
                point = param.sampled_point(scalar)
                if point is not None:
                    return point
            return scalar

        params: JsonObject = {}
        for name, param in self._search_space.items():
            if param.size() == 1:
                params[name] = param.value_at(0)
                continue
            proposal = sampled_value(param, together.get(name))
            # CMA-ES can miss a log range's bound by a rounding error. Optuna then draws the key alone.
            params[name] = (
                proposal
                if name in together and space_contains(param, proposal)
                else sampled_value(
                    param, self.sampler.sample_independent(study, trial, name, _distribution(param))
                )
            )
        return params

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: optuna.distributions.BaseDistribution,
    ) -> object:
        """Refuse to draw one key, since :meth:`sample_relative` draws them all.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param str param_name: Name of the parameter being sampled.
        :param optuna.distributions.BaseDistribution param_distribution: Its distribution.
        :raises RuntimeError: Always.
        """
        raise RuntimeError(f"{param_name!r} is not in the search space of {study.study_name!r}.")

    def after_trial(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        state: optuna.trial.TrialState,
        values: Sequence[float] | None,
    ) -> None:
        """Let the phase's sampler record what it keeps of a finished trial, such as TPE's feasibility.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The finished trial.
        :param optuna.trial.TrialState state: The state it finishes in.
        :param Sequence[float] | None values: Its objective values, if any.
        """
        self.sampler.after_trial(study, trial, state, values)


class _GridSampler(_DistinctSampler):
    """Sampler that draws a grid's configurations in a seeded order and never stops a study."""

    def __init__(
        self,
        search_space: Mapping[str, SearchParam],
        repeats: Repeats | None,
        *,
        seed: int | None,
    ) -> None:
        """Shuffle the configurations as Optuna's grid sampler shuffles its grid for the same seed.

        :param Mapping[str, SearchParam] search_space: The phase's search space, excluding the repeat axis.
        :param Repeats | None repeats: The phase's repeat axis.
        :param int | None seed: The phase's ``sampler.seed``; ``None`` shuffles as 0 does.
        """
        super().__init__(optuna.samplers.RandomSampler(), search_space, repeats)
        axes = grid_search_space(search_space)
        names = sorted(axes)
        cells: list[JsonObject] = [
            dict(zip(names, cell, strict=True))
            for cell in itertools.product(*(axes[name] for name in names))
        ]
        shuffled = LazyRandomState(seed or 0).rng.permutation(len(cells))
        self._order: dict[str, JsonObject] = {
            configuration_id(cell): cell for cell in (cells[int(index)] for index in shuffled)
        }

    def _untried(
        self, study: optuna.Study, trial: optuna.trial.FrozenTrial, tried: Collection[str]
    ) -> JsonObject:
        """Choose the first configuration in the seeded order that no draw holds.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial that makes the draw.
        :param Collection[str] tried: The :func:`configuration_id` of every drawn one.
        :raises RuntimeError: Every configuration was drawn.
        :return JsonObject: The configuration.
        """
        for identity, cell in self._order.items():
            if identity not in tried:
                return cell
        raise RuntimeError(f"All {len(self._order)} configurations of the grid were drawn.")


def _sampling_trial_for_reread(
    trial: optuna.trial.FrozenTrial, sampler: optuna.samplers.BaseSampler
) -> optuna.trial.FrozenTrial:
    """Copy a trial into a reading study without its CMA-ES optimizer snapshot.

    The snapshot was fitted on the old study's scores; the reading study refits from its own.

    :param optuna.trial.FrozenTrial trial: The trial the new reading study will add.
    :param optuna.samplers.BaseSampler sampler: The new reading study's sampler.
    :return optuna.trial.FrozenTrial: A trial carrying only reusable sampling state.
    """
    if isinstance(sampler, _DistinctSampler):
        sampler = sampler.sampler
    if not isinstance(sampler, _PositionCmaEsSampler):
        return trial
    retained = copy.copy(trial)
    retained.system_attrs = {
        key: value
        for key, value in trial.system_attrs.items()
        if not key.startswith(sampler._attr_key_optimizer)
    }
    return retained


def _build_sampler(
    cfg: Sampler,
    search_space: dict[str, SearchParam],
    n_jobs: int = 1,
    *,
    repeats: Repeats | None = None,
    experiment: Experiment | None = None,
) -> _DistinctSampler:
    """Construct the Optuna sampler for a phase that draws, from its YAML ``sampler`` block.

    :param Sampler cfg: Parsed sampler config (type, seed, startup-trials, etc.).
    :param dict[str, SearchParam] search_space: The phase's own search space, excluding the repeat axis.
    :param int n_jobs: Phase parallelism; enables TPE's ``constant_liar`` heuristic when
        ``n_jobs > 1``.
    :param Repeats | None repeats: The phase's repeats block.
    :param Experiment | None experiment: Config whose bounds TPE's feasibility judges, so TPE
        ranks a trial outside them behind every one inside; ``None`` leaves TPE unconstrained.
    :return _DistinctSampler: The sampler.
    """
    if cfg.type == "grid":
        return _GridSampler(search_space, repeats, seed=cfg.seed)
    if cfg.seed is None:
        # Every draw derives from a seed. A finite search can also borrow a result at a projected
        # draw, for which its mirror and live study need the same one.
        cfg = cfg.model_copy(update={"seed": getrandbits(32)})
    sampler = _proposing_sampler(cfg, n_jobs, experiment=experiment)
    return _DistinctSampler(sampler, search_space, repeats)


def _sampler_seed(sampler: optuna.samplers.BaseSampler) -> int | None:
    """Read the position seed a mirror shares with the study it projects.

    :param optuna.samplers.BaseSampler sampler: The study's sampler.
    :return int | None: Its effective seed, or ``None`` when it needs no shared seed.
    """
    if isinstance(sampler, _DistinctSampler):
        sampler = sampler.sampler
    if isinstance(sampler, _PositionRandomSampler | _PositionTPESampler | _PositionCmaEsSampler):
        return sampler._base_seed
    return None


def _proposing_sampler(
    cfg: Sampler, n_jobs: int, *, experiment: Experiment | None
) -> optuna.samplers.BaseSampler:
    """Construct the sampler that proposes configurations, which can repeat one.

    :param Sampler cfg: Sampler config with a seed, other than a grid's.
    :param int n_jobs: Phase parallelism.
    :param Experiment | None experiment: Config whose bounds TPE's feasibility judges, if any.
    :return optuna.samplers.BaseSampler: The position-seeded sampler.
    """
    assert cfg.seed is not None  # _build_sampler fills in one.
    if cfg.type == "tpe":
        constraints_func = (
            None if experiment is None else functools.partial(_feasibility_constraint, experiment)
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=ExperimentalWarning,
                message=r"Argument ``(constant_liar|constraints_func)`` is an experimental feature",
            )
            return _PositionTPESampler(
                seed=cfg.seed,
                n_startup_trials=cfg.n_startup_trials,
                constant_liar=(n_jobs > 1),
                constraints_func=constraints_func,
            )
    if cfg.type == "random":
        return _PositionRandomSampler(seed=cfg.seed)
    assert cfg.type == "cmaes"  # A grid orders its cells and proposes nothing.
    return _PositionCmaEsSampler(seed=cfg.seed)


def _suggest(trial: optuna.Trial, name: str, p: SearchParam) -> float | int | str | bool | None:
    """Dispatch to the right Optuna ``trial.suggest_*`` based on param type.

    :param optuna.Trial trial: The active Optuna trial.
    :param str name: Parameter name (used as the Optuna key).
    :param SearchParam p: The concrete search parameter from the phase's ``search_space``.
    :return float | int | str | bool | None: The sampled value. Type matches ``p``
        (``float``/``int``/categorical scalar).
    """
    if isinstance(p, FloatParam):
        return trial.suggest_float(name, p.low, p.high, step=p.step, log=p.log)
    if isinstance(p, IntParam):
        return trial.suggest_int(name, p.low, p.high, step=p.step, log=p.log)
    if isinstance(p, CategoricalParam):
        return trial.suggest_categorical(name, p.choices)
    assert_never(p)


def _suggest_all(trial: optuna.Trial, phase: Phase) -> JsonObject:
    """Suggest every sampler axis of a phase, which returns the value a rerun already holds.

    :param optuna.Trial trial: The active Optuna trial.
    :param Phase phase: Phase whose ``search_space`` and repeat axis are drawn.
    :return JsonObject: The drawn value of every axis, by name.
    """
    return {
        name: _suggest(trial, name, param)
        for name, param in sampler_search_space(phase.search_space, phase.repeats).items()
    }


def study_named(studies: Sequence[optuna.Study], study_name: str | None) -> optuna.Study | None:
    """Find a named study in an already loaded collection.

    :param Sequence[optuna.Study] studies: Studies available to the caller.
    :param str | None study_name: Exact study name, or None when no study is addressed.
    :return optuna.Study | None: The matching study if present.
    """
    return next((study for study in studies if study.study_name == study_name), None)


def winning_trial(
    trials: Iterable[optuna.trial.FrozenTrial],
    trial_number: int,
    attempt_id: str | None,
) -> optuna.trial.FrozenTrial | None:
    """Find the trial a winner names among its study's trials, to read what it recorded.

    :param Iterable[optuna.trial.FrozenTrial] trials: Trials of the study that selected the
        winner, empty when no study holds them.
    :param int trial_number: The winning trial's number.
    :param str | None attempt_id: The attempt the trial must carry, or ``None`` where only the
        number is known.
    :return optuna.trial.FrozenTrial | None: The trial, or ``None`` when ``trials`` holds none.
    """
    standing = {trial_number: attempt_id}
    return next((trial for trial in trials if _stands_under_winner(trial, standing)), None)


def _phase_namespace(experiment_name: str, phase_name: str) -> str:
    """Return the name every study of one phase starts with, which alone seeds its draws.

    :param str experiment_name: The experiment's name.
    :param str phase_name: The phase's name, configured or historical.
    :return str: ``<experiment>::<phase>``.
    """
    return f"{experiment_name}::{phase_name}"


def _study_phase(study_name: str) -> tuple[str, str] | None:
    """Read the experiment and phase a phase study's name addresses.

    :param str study_name: A study name read from storage.
    :return tuple[str, str] | None: ``(experiment, phase)``, or ``None`` when the name carries
        no address digest after its phase, so it names no phase study.
    """
    experiment_name, _, addressed = study_name.partition("::")
    phase_name, separator, _ = addressed.partition("::")
    return (experiment_name, phase_name) if separator else None


class TakenFrom(NamedTuple):
    """The trial that ran an attempt a phase took from another phase name."""

    phase: str
    #: Its number in the study that launched it, which its directory and MLflow run carry. :func:`phasesweep.engine.read.source_labels` gives the one to show.
    trial: int
    #: Whether the phase ran it itself, under a name it had before, or was interrupted at the input that another phase then finished.
    former: bool = False


def taken_from(trial: optuna.trial.FrozenTrial) -> TakenFrom | None:
    """Read which trial of another phase trained a row.

    :param optuna.trial.FrozenTrial trial: A study row.
    :return TakenFrom | None: The trial, or ``None`` for a row the phase trained.
    """
    match trial.user_attrs.get(TAKEN_FROM_ATTR):
        case {"phase": str(phase), "trial": int(number), "former": bool(former)}:
            return TakenFrom(phase, number, former)
    return None


def taken_rows(study: optuna.Study) -> dict[int, TakenFrom]:
    """Find the rows of a phase's study that other phases trained.

    :param optuna.Study study: A phase study.
    :return dict[int, TakenFrom]: The trial that trained each such row, by the row's trial number.
    """
    return {
        trial.number: source
        for trial in study.get_trials(deepcopy=False)
        if (source := taken_from(trial)) is not None
    }


def borrowed_rows(study: optuna.Study) -> set[int]:
    """Find the rows of a phase's study that show nothing about its own trainings: those another phase ran, not the phase itself (:attr:`TakenFrom.former`).

    :param optuna.Study study: A phase study.
    :return set[int]: The rows' trial numbers.
    """
    return {number for number, source in taken_rows(study).items() if not source.former}


def _study_namespace(study_name: str) -> str:
    """Return the phase namespace a study name starts with, without its address digest.

    :param str study_name: A phase study's name.
    :return str: Its ``<experiment>::<phase>`` part.
    """
    return "::".join(study_name.split("::")[:2])
