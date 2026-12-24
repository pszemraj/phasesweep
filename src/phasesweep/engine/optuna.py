"""Optuna samplers, trial classification and counts, and study names; ledger I/O is in ``ledger``."""

from __future__ import annotations

import copy
import functools
import json
import threading
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple, assert_never

import optuna
from optuna._transform import _SearchSpaceTransform
from optuna.exceptions import ExperimentalWarning
from optuna.samplers._base import _CONSTRAINTS_KEY
from optuna.samplers._lazy_random_state import LazyRandomState

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    _OPTUNA_EXACT_INT_LIMIT,
    CategoricalParam,
    FloatParam,
    IntParam,
    Repeats,
    Sampler,
    SearchParam,
    configuration_id,
    distinct_trials,
    drawn_cells,
    nearest_untried,
    phase_draws,
    retry_target_ceiling,
    sampler_search_space,
    space_size,
)
from phasesweep.engine.bounds import bound_violations, recorded_constraints, trial_bound_violations
from phasesweep.engine.grid_order import (
    GridCell,
    _derived_seed,
    grid_axis_names,
    grid_cell_order,
    recorded_search_space,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TAKEN_FROM_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_STATE_NAMES,
    TRIAL_TARGET_ATTR,
    InterruptedReruns,
    RecoveredTrialState,
    SearchSpaceEntry,
    TrialStateName,
    _finished_trials,
    _parsed_trial_outcome,
    _recorded_identity,
    _stands_under_winner,
    _trainer_seconds,
    _trial_interrupted,
)
from phasesweep.runtime.json import JsonObject, dump_json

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
    #: The addressed study's finished rows a parent's winner filled without training.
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


def _trial_count_state(trial: optuna.trial.FrozenTrial, experiment: Experiment) -> TrialStateName:
    """Return the state every count, run log line and trial table reports a trial under.

    :param optuna.trial.FrozenTrial trial: Trial to classify.
    :param Experiment experiment: Config supplying the current metric and constraint bounds.
    :return TrialStateName: ``INFEASIBLE`` for a measured trial outside the bounds,
        otherwise :func:`_trial_run_state`.
    """
    state = _trial_run_state(trial)
    if state == "COMPLETE" and trial_bound_violations(trial, experiment):
        return "INFEASIBLE"
    return state


def _counted_outcome(
    outcome: str, metric: float | None, trial: optuna.trial.FrozenTrial, experiment: Experiment
) -> str:
    """Return the outcome the failure streak counts for a recorded one.

    :param str outcome: The recorded outcome.
    :param float | None metric: The metric a ``success`` recorded.
    :param optuna.trial.FrozenTrial trial: The trial, whose constraint values are read.
    :param Experiment experiment: Config supplying the current bounds.
    :return str: ``"failure"`` for a success outside the bounds, otherwise ``outcome``.
    """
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


def _measured_draw_positions(trials: Sequence[optuna.trial.FrozenTrial]) -> set[int]:
    """Return the draw positions already measured, even if a reread recovered several attempts.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :return set[int]: Draw positions that have a COMPLETE trial, feasible or not.
    """
    positions = _draw_positions(trials)
    return {
        positions[trial.number]
        for trial in trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    }


def _settled_draw_positions(phase: Phase, trials: Sequence[optuna.trial.FrozenTrial]) -> set[int]:
    """Return the draw positions that spare trials leave alone.

    A trainer that finished gives the same result again, such as a NaN, and corrected settings read
    a result that is on disk. One that failed is tried once more, which tells a passing cause from
    a lasting one. ``n_trials`` raised since is how the user asks for another try of either, such as
    after a fix in the trainer.

    :param Phase phase: Phase whose ``n_trials`` is judged.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of its study.
    :return set[int]: The measured positions, and those a failure settled under this ``n_trials``.
    """
    positions = _draw_positions(trials)
    settled = _measured_draw_positions(trials)
    tries: Counter[int] = Counter()
    for trial in _finished_trials(trials):
        position = positions[trial.number]
        tries[position] += 1
        target = trial.user_attrs.get(TRIAL_TARGET_ATTR)
        if (
            isinstance(target, int)
            and phase.n_trials <= target
            and (tries[position] > 1 or _trainer_seconds(trial) is not None)
        ):
            settled.add(position)
    return settled


def _held_retries(trials: Sequence[optuna.trial.FrozenTrial], phase: Phase) -> set[int]:
    """Return the queued and interrupted retries of a finite search space while it has a cell no trial drew.

    Every value is tried before one is retried, so a retry left over from a stopped run
    cannot reach the failure limit before a value added since was tried.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :param Phase phase: The phase, whose search space may have grown.
    :return set[int]: Their trial numbers, none once every cell is drawn.
    """
    if distinct_trials(phase) is None or not _undrawn_cells(phase, trials):
        return set()
    positions = _draw_positions(trials)
    tried = {positions[trial.number] for trial in _finished_trials(trials)}
    return {
        trial.number
        for trial in trials
        if positions[trial.number] in tried
        and (trial.state == optuna.trial.TrialState.WAITING or _trial_interrupted(trial))
    }


def _retried_attempts(trials: Sequence[optuna.trial.FrozenTrial]) -> int:
    """Count the attempts beyond the first at their draw position that finished or will: retries spent.

    A retry spends its slot of ``n_trials`` once it exists, so a queued or running one, and an
    interrupted one its draw still owes a rerun, count with the finished ones. Counting only
    finished retries leaves a pending retry's slot looking free, and a raised seeded random
    target then sizes a whole group into it that the retry later takes back.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :return int: Attempts that retry a draw an earlier attempt holds, finished or still owed.
    """
    positions = _draw_positions(trials)
    measured = _measured_draw_positions(trials)
    named = {trial.user_attrs.get(RERUN_OF_ATTR) for trial in trials}
    holding = [positions[trial.number] for trial in _finished_trials(trials)]
    holding += [
        positions[trial.number]
        for trial in trials
        if not trial.state.is_finished()
        or (
            _trial_interrupted(trial)
            and trial.number not in named
            and positions[trial.number] not in measured
        )
    ]
    return len(holding) - len(set(holding))


def _undrawn_cells(phase: Phase, trials: Sequence[optuna.trial.FrozenTrial]) -> int:
    """Count the draws a phase's target owes that hold no position yet.

    :param Phase phase: Current phase, whose search space or target may have grown.
    :param Sequence[optuna.trial.FrozenTrial] trials: Existing attempts, including reruns.
    :return int: Unallocated draws, or zero for a phase whose every slot draws.
    """
    cells = drawn_cells(phase, retried=_retried_attempts(trials))
    if cells is None:
        return 0
    return max(0, cells - len(set(_draw_positions(trials).values())))


def _untried_draws(phase: Phase, trials: Sequence[optuna.trial.FrozenTrial]) -> int:
    """Count the draws the phase's ``n_trials`` still pays for that no finished attempt tried.

    :param Phase phase: Phase whose ``n_trials`` is judged.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of its study.
    :return int: The draws whose trainer never ran to an end, failed or not.
    """
    finished = _finished_trials(trials)
    left = phase.n_trials - len(finished)
    cells = drawn_cells(phase, retried=_retried_attempts(trials))
    if cells is not None:
        positions = _draw_positions(trials)
        left = min(left, cells - len({positions[trial.number] for trial in finished}))
    return max(0, left)


def _trial_target(phase: Phase, trials: Sequence[optuna.trial.FrozenTrial]) -> int:
    """Return the finished trials that meet the phase's target: the one completion rule.

    A finite search space, a fixed configuration and seeded random with ``repeats`` hold a
    bounded number of draws, so ``n_trials`` beyond them counts while a failed draw owes a retry
    and lapses once every draw is settled (:func:`_settled_draw_positions`). Every other target
    is ``n_trials``.

    :param Phase phase: Phase whose ``n_trials`` is judged.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of its study.
    :return int: Finished trials at which the phase is complete.
    """
    ceiling = retry_target_ceiling(
        phase,
        finished=len(_finished_trials(trials)),
        settled=len(_settled_draw_positions(phase, trials)),
        retried=_retried_attempts(trials),
    )
    return phase.n_trials if ceiling is None else min(phase.n_trials, ceiling)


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


def _space_at(study: optuna.Study, position: int) -> SearchSpaceEntry | None:
    """Return the recorded search space in effect at a configuration's first draw position.

    :param optuna.Study study: The active study, whose identity record holds its search spaces.
    :param int position: The configuration's first draw position.
    :return SearchSpaceEntry | None: The entry, or ``None`` for a study with no recorded identity, such as a dry run's sample.
    """
    record = _recorded_identity(study)
    if record is None:
        return None
    return [entry for entry in record["search_spaces"] if entry["first_position"] <= position][-1]


#: Which proposal for its draw a sampler is asked for: 0 for the first, higher when each one
#: before it was a configuration an earlier draw holds.
_PROPOSAL: ContextVar[int] = ContextVar("proposal", default=0)


def _draw_seed(seed: int, study: optuna.Study, position: int, label: str) -> int:
    """Derive the seed of one random choice from the draw position, and from the proposal past the first.

    :param int seed: Base seed from the phase's sampler config.
    :param optuna.Study study: The active study; its name is part of the seed.
    :param int position: The draw position, or the repeat group's place among them.
    :param str label: What the choice draws.
    :return int: The seed.
    """
    proposal = _PROPOSAL.get()
    again = [proposal] if proposal else []
    return _derived_seed(seed, _study_namespace(study.study_name), position, label, *again)


class _PositionRandomSampler(optuna.samplers.RandomSampler):
    """Seeded random sampler whose every draw is a function of the trial's draw position."""

    def __init__(self, *, seed: int, repeats: Repeats | None = None) -> None:
        """Keep the seed for per-position draws; the base sampler's own stream is never used.

        :param int seed: Base seed from the phase's sampler config.
        :param Repeats | None repeats: The phase's repeat axis.
        """
        super().__init__(seed=None)
        self._base_seed = seed
        self._repeats = repeats

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: optuna.distributions.BaseDistribution,
    ) -> object:
        """Draw one parameter from the stream its draw position, or repeats slot, owns.

        :param optuna.Study study: The active study; its name is part of the seed.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param str param_name: Name of the parameter being sampled.
        :param optuna.distributions.BaseDistribution param_distribution: Its distribution.
        :return object: The repeat value for the repeat key, otherwise the seeded draw.
        """
        position = _draw_position(study, trial)
        first = position
        if self._repeats is not None:
            count = len(self._repeats.values)
            if param_name == self._repeats.key:
                return self._repeats.values[position % count]
            position //= count
            first = position * count
        sampler = optuna.samplers.RandomSampler(
            seed=_draw_seed(self._base_seed, study, position, param_name)
        )
        entry = _space_at(study, first)
        if entry is not None and (recorded := entry["search_space"].get(param_name)) is not None:
            param_distribution = _distribution(
                recorded_search_space({param_name: recorded})[param_name]
            )
        return sampler.sample_independent(study, trial, param_name, param_distribution)


class _PositionGridSampler(optuna.samplers.BaseSampler):
    """Grid sampler that gives each trial the cell at its draw position and never stops a study.

    A study with no recorded identity, such as a dry run's sample, orders the sampler's own space.
    """

    def __init__(
        self,
        search_space: Mapping[str, SearchParam],
        *,
        seed: int | None,
        repeats: Repeats | None = None,
    ) -> None:
        """Keep configurations shuffled and their repeat values consecutive.

        :param Mapping[str, SearchParam] search_space: The phase's search space, excluding the repeat axis.
        :param int | None seed: Seed for the configuration shuffle; None uses zero.
        :param Repeats | None repeats: The separate repeat axis, grouped in its configured value order.
        """
        self._seed = seed
        self._repeats = repeats
        self._own_history: list[SearchSpaceEntry] = [
            {
                "search_space": {name: dump_json(param) for name, param in search_space.items()},
                "first_position": 0,
                "start": None,
            }
        ]
        self._names = grid_axis_names(list(search_space), repeats)
        self._orders: dict[str, list[GridCell]] = {}

    def cell_order(self, study: optuna.Study) -> list[GridCell]:
        """Return the cell at each draw position of a study, computed once per recorded history.

        :param optuna.Study study: The active study or an in-memory projection.
        :return list[GridCell]: Cells by draw position.
        """
        record = _recorded_identity(study)
        history = self._own_history if record is None else record["search_spaces"]
        key = json.dumps(history, sort_keys=True, separators=(",", ":"))
        if key not in self._orders:
            self._orders[key] = grid_cell_order(
                history, seed=self._seed, repeats=self._repeats, phase_name=study.study_name
            )
        return self._orders[key]

    def before_trial(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        """Set ``grid_id`` to the trial's draw position, unless a rerun copied its source's.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial about to run.
        :raises RuntimeError: The position lies past the grid.
        """
        if "grid_id" in trial.system_attrs:
            return
        position = _draw_position(study, trial)
        cells = len(self.cell_order(study))
        if position >= cells:
            raise RuntimeError(
                f"Trial {trial.number} of study {study.study_name!r} has draw position "
                f"{position}, past the {cells}-point grid."
            )
        study._storage.set_trial_system_attr(trial._trial_id, "grid_id", position)

    def infer_relative_search_space(
        self, study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> dict[str, optuna.distributions.BaseDistribution]:
        """Use the assigned cell for every axis through :meth:`sample_independent`.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial assigned a cell.
        :return dict[str, optuna.distributions.BaseDistribution]: Empty relative search space.
        """
        return {}

    def sample_relative(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        search_space: dict[str, optuna.distributions.BaseDistribution],
    ) -> dict[str, object]:
        """Sample no relative parameters because the trial already has a cell.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial assigned a cell.
        :param dict[str, optuna.distributions.BaseDistribution] search_space: Empty relative space.
        :return dict[str, object]: No relative samples.
        """
        return {}

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: optuna.distributions.BaseDistribution,
    ) -> object:
        """Return the value of ``param_name`` in the cell at the trial's ``grid_id``.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param str param_name: Name of the axis being sampled.
        :param optuna.distributions.BaseDistribution param_distribution: The axis's distribution.
        :raises RuntimeError: The trial has no ``grid_id``.
        :return object: The cell's value for the axis.
        """
        grid_id = trial.system_attrs.get("grid_id")
        if type(grid_id) is not int:
            raise RuntimeError(f"Trial {trial.number} has no grid_id to sample from.")
        return self.cell_order(study)[grid_id][self._names.index(param_name)]


class _ThreadRandomState(LazyRandomState, threading.local):
    """Keep each Optuna worker's random stream independent."""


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
        self._rng = _ThreadRandomState(seed)
        self._base_seed = seed
        self._random_sampler = _PositionRandomSampler(seed=seed)

    def reseed_rng(self) -> None:
        """Do nothing: every draw seeds its own stream from its draw position."""
        return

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
        self._draw_space: ContextVar[
            tuple[dict[str, optuna.distributions.BaseDistribution], optuna.study.StudyDirection]
            | None
        ] = ContextVar("cmaes_draw_space", default=None)
        super().__init__(seed=seed, independent_sampler=_PositionRandomSampler(seed=seed))
        self._cma_rng = _ThreadRandomState(seed)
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
        token = self._draw_space.set((search_space, study.direction))
        try:
            return super().sample_relative(study, positioned, search_space)
        finally:
            self._draw_space.reset(token)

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
        replay = self._draw_space.get()
        if replay is None:
            return optimizer

        search_space, direction = replay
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
    """Sampler of a finite search space whose draws never repeat a configuration.

    A draw keeps the first proposal of the phase's own sampler unless another draw holds it. Then
    the sampler proposes again from another seed, and when it keeps to drawn configurations, as
    TPE does around its best value or any sampler when few are left, the draw takes the nearest
    one no draw holds. The configuration the phase inherits is drawn first. The members of one
    repeat group are one draw.
    """

    def __init__(
        self,
        sampler: optuna.samplers.BaseSampler,
        search_space: Mapping[str, SearchParam],
        repeats: Repeats | None,
    ) -> None:
        """Wrap a phase's sampler.

        :param optuna.samplers.BaseSampler sampler: The sampler that proposes.
        :param Mapping[str, SearchParam] search_space: The phase's finite search space, excluding the repeat axis.
        :param Repeats | None repeats: The phase's repeat axis, which ``sampler`` draws.
        """
        self.sampler = sampler
        self._search_space = dict(search_space)
        self._members = 1 if repeats is None else len(repeats.values)
        self._lock = threading.Lock()
        # Each draw's configuration by its place among the draws, for the time before its trial records it.
        self._given: dict[int, JsonObject] = {}

    def infer_relative_search_space(
        self, study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> dict[str, optuna.distributions.BaseDistribution]:
        """Draw every searched key together, since only a whole configuration can repeat another.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :return dict[str, optuna.distributions.BaseDistribution]: The search space.
        """
        return {name: _distribution(param) for name, param in self._search_space.items()}

    def sample_relative(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        search_space: dict[str, optuna.distributions.BaseDistribution],
    ) -> dict[str, object]:
        """Give the trial's draw a configuration no other draw holds.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param dict[str, optuna.distributions.BaseDistribution] search_space: The search space.
        :return dict[str, object]: The configuration, empty for a rerun that carries its own.
        """
        searched = self._search_space.keys()
        if searched <= trial.params.keys():
            return {}
        with self._lock:
            trials = study._storage.get_all_trials(study._study_id, deepcopy=False)
            places = {
                number: position // self._members
                for number, position in _draw_positions(trials).items()
            }
            drawn = dict(self._given)
            for row in trials:
                if searched <= row.params.keys():
                    drawn[places[row.number]] = {name: row.params[name] for name in searched}
            # Another worker's earlier trial that has yet to draw goes first, so parallel workers
            # draw in the order one worker would.
            for row in trials:
                place = places[row.number]
                if (
                    row.number <= trial.number
                    and row.state == optuna.trial.TrialState.RUNNING
                    and place not in drawn
                ):
                    drawn[place] = self._given[place] = self._draw(study, row, place, drawn)
            return dict(drawn[places[trial.number]])

    def _draw(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        place: int,
        drawn: Mapping[int, JsonObject],
    ) -> JsonObject:
        """Choose the configuration of one draw.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial that makes the draw.
        :param int place: The draw's place among the draws.
        :param Mapping[int, JsonObject] drawn: The other draws' configurations by place.
        :return JsonObject: The configuration.
        """
        tried = {configuration_id(self._search_space, params) for params in drawn.values()}
        space, start = self._search_space, None
        if (entry := _space_at(study, place * self._members)) is not None:
            space, start = recorded_search_space(entry["search_space"]), entry["start"]
        if start is not None and configuration_id(space, start) not in tried:
            return start
        params: JsonObject = {}
        for proposal in range(_PROPOSALS):
            token = _PROPOSAL.set(proposal)
            try:
                params = self._propose(study, trial, space)
            finally:
                _PROPOSAL.reset(token)
            if configuration_id(space, params) not in tried:
                return params
        return nearest_untried(space, params, tried)

    def _propose(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        space: Mapping[str, SearchParam],
    ) -> JsonObject:
        """Ask the phase's sampler for a configuration, as an Optuna trial that suggests each key does.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param Mapping[str, SearchParam] space: The search space the draw belongs to.
        :return JsonObject: The proposal.
        """
        together = self.sampler.sample_relative(
            study, trial, self.sampler.infer_relative_search_space(study, trial)
        )
        params: JsonObject = {}
        for name, param in space.items():
            if param.size() == 1:
                params[name] = param.value_at(0)
            elif name in together:
                params[name] = together[name]
            else:
                params[name] = self.sampler.sample_independent(
                    study, trial, name, _distribution(param)
                )
        return params

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: optuna.distributions.BaseDistribution,
    ) -> object:
        """Let the phase's sampler draw a key outside the search space: the repeat key.

        :param optuna.Study study: The active study.
        :param optuna.trial.FrozenTrial trial: The trial being sampled for.
        :param str param_name: Name of the parameter being sampled.
        :param optuna.distributions.BaseDistribution param_distribution: Its distribution.
        :return object: The sampled value.
        """
        return self.sampler.sample_independent(study, trial, param_name, param_distribution)

    def reseed_rng(self) -> None:
        """Reseed the phase's sampler, as Optuna asks in each worker thread."""
        self.sampler.reseed_rng()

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
) -> optuna.samplers.BaseSampler:
    """Construct the Optuna sampler for a phase that draws, from its YAML ``sampler`` block.

    :param Sampler cfg: Parsed sampler config (type, seed, startup-trials, etc.).
    :param dict[str, SearchParam] search_space: The phase's own search space, excluding the repeat axis.
    :param int n_jobs: Phase parallelism; enables TPE's ``constant_liar`` heuristic when
        ``n_jobs > 1``.
    :param Repeats | None repeats: The phase's repeats block.
    :param Experiment | None experiment: Config whose bounds TPE's feasibility judges, so TPE
        ranks a trial outside them behind every one inside; ``None`` leaves TPE unconstrained.
    :return optuna.samplers.BaseSampler: The sampler, which repeats no configuration of a finite
        search space.
    """
    if cfg.type == "grid":
        return _PositionGridSampler(search_space, seed=cfg.seed, repeats=repeats)
    sampler = _proposing_sampler(cfg, n_jobs, repeats=repeats, experiment=experiment)
    if not search_space or space_size(search_space) is None:
        return sampler
    return _DistinctSampler(sampler, search_space, repeats)


def _proposing_sampler(
    cfg: Sampler, n_jobs: int, *, repeats: Repeats | None, experiment: Experiment | None
) -> optuna.samplers.BaseSampler:
    """Construct the sampler that proposes configurations, which can repeat one.

    :param Sampler cfg: Parsed sampler config other than a grid's.
    :param int n_jobs: Phase parallelism.
    :param Repeats | None repeats: The phase's repeats block.
    :param Experiment | None experiment: Config whose bounds TPE's feasibility judges, if any.
    :return optuna.samplers.BaseSampler: A position-seeded sampler when seeded, Optuna's own
        when not.
    """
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
            if cfg.seed is None:
                return optuna.samplers.TPESampler(
                    n_startup_trials=cfg.n_startup_trials,
                    constant_liar=(n_jobs > 1),
                    constraints_func=constraints_func,
                )
            return _PositionTPESampler(
                seed=cfg.seed,
                n_startup_trials=cfg.n_startup_trials,
                constant_liar=(n_jobs > 1),
                constraints_func=constraints_func,
            )
    if cfg.type == "random":
        if cfg.seed is None:
            return optuna.samplers.RandomSampler()
        return _PositionRandomSampler(seed=cfg.seed, repeats=repeats)
    assert cfg.type == "cmaes"  # A grid orders its cells and proposes nothing.
    if cfg.seed is None:
        return optuna.samplers.CmaEsSampler()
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


GridAxisKind = Literal["int", "float", "categorical"]
"""How a grid axis of choices is registered with Optuna."""


def _grid_axis_kind(param: SearchParam) -> GridAxisKind:
    """Say how a grid axis registers with Optuna: as an int or float range, which can grow, or as choices.

    :param SearchParam param: A grid axis.
    :return GridAxisKind: An int or float range's own type; for choices, ``int`` when every
        choice is an int within +-2^53, ``float`` when every choice is a float, otherwise
        ``categorical``.
    """
    if not isinstance(param, CategoricalParam):
        return param.type
    values = param.choices
    if all(type(value) is int and abs(value) <= _OPTUNA_EXACT_INT_LIMIT for value in values):
        return "int"
    if all(type(value) is float for value in values):
        return "float"
    return "categorical"


def _suggest_all(trial: optuna.Trial, phase: Phase) -> JsonObject:
    """Suggest every sampler axis of a phase, keeping a param the trial already holds.

    :param optuna.Trial trial: The active Optuna trial.
    :param Phase phase: Phase whose ``search_space`` and repeat axis are drawn.
    :return JsonObject: The drawn value of every axis, by name.
    """
    grid = phase.sampler.type == "grid"
    recorded = trial.params
    sampled: JsonObject = {}
    for name, param in sampler_search_space(phase.search_space, phase.repeats).items():
        if name in recorded:
            # A rerun carries its source's value under its source's distribution, which a grown
            # space widened; suggesting it again would return the same value and only warn.
            sampled[name] = recorded[name]
            continue
        if grid and isinstance(param, CategoricalParam):
            kind = _grid_axis_kind(param)
            # The kind says every choice has that exact type, so each list holds them all.
            if kind == "int":
                ints = [choice for choice in param.choices if type(choice) is int]
                sampled[name] = trial.suggest_int(name, min(ints), max(ints))
                continue
            if kind == "float":
                floats = [choice for choice in param.choices if type(choice) is float]
                sampled[name] = trial.suggest_float(name, min(floats), max(floats))
                continue
        sampled[name] = _suggest(trial, name, param)
    return sampled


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
    """The trial that trained a result another phase took."""

    phase: str
    #: Its number in the study that phase read when the result was taken.
    trial: int

    @property
    def label(self) -> str:
        """Name the trial as ``<phase> trial <n>``."""
        return f"{self.phase} trial {self.trial}"


def taken_from(trial: optuna.trial.FrozenTrial) -> TakenFrom | None:
    """Read which trial trained a row that a parent's winner filled.

    :param optuna.trial.FrozenTrial trial: A study row.
    :return TakenFrom | None: The trial, or ``None`` for a row the phase trained.
    """
    match trial.user_attrs.get(TAKEN_FROM_ATTR):
        case {"phase": str(phase), "trial": int(number)}:
            return TakenFrom(phase, number)
    return None


def taken_rows(study: optuna.Study) -> dict[int, TakenFrom]:
    """Find the rows of a phase's study that a parent's winner filled without training.

    :param optuna.Study study: A phase study.
    :return dict[int, TakenFrom]: The trial that trained each such row, by the row's trial number.
    """
    return {
        trial.number: source
        for trial in study.get_trials(deepcopy=False)
        if (source := taken_from(trial)) is not None
    }


def _study_namespace(study_name: str) -> str:
    """Return the phase namespace a study name starts with, without its address digest.

    :param str study_name: A phase study's name.
    :return str: Its ``<experiment>::<phase>`` part.
    """
    return "::".join(study_name.split("::")[:2])
