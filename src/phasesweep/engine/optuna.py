"""Optuna samplers, trial classification and counts, and study names; ledger I/O is in ``ledger``."""

from __future__ import annotations

import copy
import json
import threading
import warnings
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, assert_never

import optuna
from optuna._transform import _SearchSpaceTransform
from optuna.exceptions import ExperimentalWarning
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
    grid_search_space,
    sampler_search_space,
)
from phasesweep.engine.bounds import trial_bound_violations
from phasesweep.engine.grid_order import (
    GridCell,
    _derived_seed,
    grid_axis_names,
    grid_cell_order,
    recorded_search_space,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FINISHED_TRIAL_STATES,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TRIAL_STATE_NAMES,
    InterruptedReruns,
    RecoveredTrialState,
    SearchSpaceEntry,
    TrialStateName,
    _recorded_identity,
    _trial_interrupted,
)
from phasesweep.runtime.json import JsonObject, dump_json, json_object

if TYPE_CHECKING:
    from optuna.samplers._cmaes import CmaClass

    from phasesweep.engine.publication_validation import ValidatedWinner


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
    when the snapshot holds the published trial with its study's count boundary met. ``studies``
    lists the phase's studies, oldest first.
    """

    counts: dict[str, int]
    available: bool
    generation_counts: dict[str, dict[str, int]]
    running_attempts: list[_TrialRef] | None
    published_trial_available: bool = False
    studies: tuple[optuna.Study, ...] = ()
    #: The addressed study's results that reran an interrupted trial.
    reruns: InterruptedReruns = InterruptedReruns()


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
    raise ValueError(f"Trial {trial.number} has an unknown Optuna state {name!r}.")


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


def _finished_trial_count(trials: Iterable[optuna.trial.FrozenTrial]) -> int:
    """Return the number of finished trials, which count toward ``n_trials`` whatever the bounds.

    :param Iterable[optuna.trial.FrozenTrial] trials: Trials whose states should be counted.
    :return int: Number of trials in a state of :data:`~phasesweep.engine.state.FINISHED_TRIAL_STATES`.
    """
    return sum(1 for trial in trials if _trial_run_state(trial) in FINISHED_TRIAL_STATES)


def _measured_trial_count(trials: Iterable[optuna.trial.FrozenTrial]) -> int:
    """Return the bound-independent COMPLETE count recorded as ``measured_trials``.

    :param Iterable[optuna.trial.FrozenTrial] trials: Trials whose states should be counted.
    :return int: Number of trials in :attr:`optuna.trial.TrialState.COMPLETE`.
    """
    return sum(1 for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE)


def _measured_draw_positions(
    trials: Sequence[optuna.trial.FrozenTrial], *, assumed_complete: Collection[int] = ()
) -> set[int]:
    """Return the draw positions already measured, even if a reread recovered several attempts.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :param Collection[int] assumed_complete: Unread trial numbers counted as COMPLETE, because
        re-reading their evidence may measure their draws.
    :return set[int]: Draw positions that have a COMPLETE trial, feasible or not.
    """
    positions = _draw_positions(trials)
    return {
        positions[trial.number]
        for trial in trials
        if trial.state == optuna.trial.TrialState.COMPLETE or trial.number in assumed_complete
    }


def _published_phase_trial_refs(
    summary: Mapping[str, object] | None,
    *,
    winners: Mapping[str, ValidatedWinner] | None = None,
) -> dict[str, _TrialRef | None]:
    """Return each published phase's local winning-trial identity.

    :param Mapping[str, object] | None summary: Already-resolved publication summary.
    :param Mapping[str, ValidatedWinner] | None winners: Validated winner artifacts that
        name their selecting studies, for callers checking the ledger.
    :return dict[str, _TrialRef | None]: Local trial identities by phase, with
        their known finished and measured count boundary; None when a published
        phase does not record a complete identity.
    """
    refs: dict[str, _TrialRef | None] = {}
    phases = (summary or {}).get("phases", ())
    if not isinstance(phases, Iterable):
        raise TypeError("the summary's phases are not iterable")
    for item in phases:
        if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
            continue
        name = item["name"]
        number = item.get("trial_number")
        generation = item.get("generation_id")
        attempt = item.get("attempt_id")
        completion = item.get("completion")
        finished, measured = (
            count
            if isinstance(completion, Mapping)
            and type(count := completion.get(key)) is int
            and count >= 0
            else None
            for key in ("finished_trials", "measured_trials")
        )
        winner = None if winners is None else winners.get(name)
        refs[name] = (
            _TrialRef(
                number,
                generation,
                attempt,
                finished,
                measured,
                study_name=None if winner is None else winner.study_name,
            )
            if isinstance(number, int)
            and not isinstance(number, bool)
            and isinstance(generation, str)
            and generation
            and isinstance(attempt, str)
            and attempt
            else None
        )
    return refs


def published_history_issue(
    studies: Sequence[optuna.Study], expected: _TrialRef | None
) -> str | None:
    """Check the published winner and completion counts in the study that selected it.

    :param Sequence[optuna.Study] studies: Captured studies of the published phase.
    :param _TrialRef | None expected: Published trial identity and count boundary.
    :return str | None: How the selecting study falls short, or ``None`` if it retains the history.
    """
    if expected is None:
        return "is missing"
    study = study_named(studies, expected.study_name)
    if study is None:
        return "is missing"
    trials = study.get_trials(deepcopy=False)
    if not trials:
        return "contains no trials"
    if not any(
        trial.state == optuna.trial.TrialState.COMPLETE
        and trial.number == expected.trial_number
        and trial.user_attrs.get(GENERATION_ID_ATTR) == expected.generation_id
        and trial.user_attrs.get(ATTEMPT_ID_ATTR) == expected.attempt_id
        for trial in trials
    ):
        return (
            "does not contain the published trial identity "
            f"(trial {expected.trial_number}, generation {expected.generation_id!r}, "
            f"attempt {expected.attempt_id!r})"
        )
    finished = _finished_trial_count(trials)
    measured = _measured_trial_count(trials)
    if (expected.finished_trials is None or finished >= expected.finished_trials) and (
        expected.measured_trials is None or measured >= expected.measured_trials
    ):
        return None
    boundary = ", ".join(
        f"{count} {label}"
        for count, label in (
            (expected.finished_trials, "finished"),
            (expected.measured_trials, "measured"),
        )
        if count is not None
    )
    return (
        f"has only {finished} finished and {measured} measured trials, "
        f"below the published completion boundary ({boundary})"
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
            raise ValueError(
                f"Trial {trial.number} names {source!r} under {RERUN_OF_ATTR!r}, "
                "which is not an earlier trial of its study."
            )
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


def _distribution_at(
    study: optuna.Study,
    position: int,
    param_name: str,
    current: optuna.distributions.BaseDistribution,
) -> optuna.distributions.BaseDistribution:
    """Return the distribution in effect at a configuration's first draw position.

    :param optuna.Study study: The active study, whose identity record holds its search spaces.
    :param int position: The configuration's first draw position.
    :param str param_name: The parameter being drawn.
    :param optuna.distributions.BaseDistribution current: The configured distribution.
    :return optuna.distributions.BaseDistribution: The distribution to draw from.
    """
    record = _recorded_identity(study)
    if record is None:
        return current
    entries = [entry for entry in record["search_spaces"] if entry["first_position"] <= position]
    if not entries or entries[-1] is record["search_spaces"][-1]:
        return current
    recorded = entries[-1]["search_space"].get(param_name)
    if recorded is None:
        return current
    return _distribution(recorded_search_space({param_name: recorded})[param_name])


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
        seed = _derived_seed(
            self._base_seed, _study_namespace(study.study_name), position, param_name
        )
        sampler = optuna.samplers.RandomSampler(seed=seed)
        distribution = _distribution_at(study, first, param_name, param_distribution)
        return sampler.sample_independent(study, trial, param_name, distribution)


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

        :param Mapping[str, SearchParam] search_space: The phase's sampler search space,
            repeat axis included.
        :param int | None seed: Seed for the configuration shuffle; None uses zero.
        :param Repeats | None repeats: Repeat axis to group in its configured value order.
        :raises ValueError: A parameter cannot be represented as a grid or the grid is too large.
        """
        grid_search_space(search_space)
        self._seed = seed
        self._repeats = repeats
        own = {
            name: dump_json(param)
            for name, param in search_space.items()
            if repeats is None or name != repeats.key
        }
        self._own_history: list[SearchSpaceEntry] = [
            {"search_space": json_object(own), "first_position": 0}
        ]
        self._names = grid_axis_names(list(own), repeats)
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


class _ThreadRandomState(threading.local):
    """The random state the calling thread's draw in progress seeded."""

    state: LazyRandomState | None = None

    def current(self) -> LazyRandomState:
        """Return the calling thread's random state.

        :raises RuntimeError: No draw on this thread seeded one.
        :return LazyRandomState: The state the draw in progress seeded.
        """
        if self.state is None:
            raise RuntimeError("A position-seeded sampler drew before it seeded its random state.")
        return self.state


class _PositionTPESampler(optuna.samplers.TPESampler):
    """Seeded TPE whose every random choice is a function of the trial's draw position."""

    def __init__(self, *, seed: int, n_startup_trials: int, constant_liar: bool) -> None:
        """Build the stock sampler, then key its two random sources by draw position.

        :param int seed: Base seed supplied by the phase's sampler config.
        :param int n_startup_trials: Random trials before TPE fits its model.
        :param bool constant_liar: Whether running trials count as pessimistic observations.
        """
        self._thread_rng = _ThreadRandomState()
        super().__init__(seed=seed, n_startup_trials=n_startup_trials, constant_liar=constant_liar)
        self._base_seed = seed
        self._random_sampler = _PositionRandomSampler(seed=seed)

    @property
    def _rng(self) -> LazyRandomState:
        """Return the stream the calling thread's candidate draw seeded.

        :return LazyRandomState: That thread's position-seeded state.
        """
        return self._thread_rng.current()

    @_rng.setter
    def _rng(self, value: LazyRandomState) -> None:
        """Set the calling thread's candidate stream.

        :param LazyRandomState value: The state its next candidate draw uses.
        """
        self._thread_rng.state = value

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
        label = f"tpe:{param_name}"
        self._rng = LazyRandomState(
            _derived_seed(self._base_seed, _study_namespace(study.study_name), position, label)
        )
        return super().sample_independent(study, trial, param_name, param_distribution)


class _PositionCmaEsSampler(optuna.samplers.CmaEsSampler):
    """Seeded CMA-ES whose every random choice is a function of the trial's draw position."""

    def __init__(self, *, seed: int) -> None:
        """Build the stock sampler with a position-keyed independent sampler and ask stream.

        :param int seed: Base seed supplied by the phase's sampler config.
        """
        self._thread_rng = _ThreadRandomState()
        self._draw_space: ContextVar[
            tuple[dict[str, optuna.distributions.BaseDistribution], optuna.study.StudyDirection]
            | None
        ] = ContextVar("cmaes_draw_space", default=None)
        super().__init__(seed=seed, independent_sampler=_PositionRandomSampler(seed=seed))
        self._base_seed = seed

    @property
    def _cma_rng(self) -> LazyRandomState:
        """Return the stream the calling thread's relative draw seeded.

        :return LazyRandomState: That thread's position-seeded state.
        """
        return self._thread_rng.current()

    @_cma_rng.setter
    def _cma_rng(self, value: LazyRandomState) -> None:
        """Set the calling thread's relative-draw stream.

        :param LazyRandomState value: The state its next relative draw uses.
        """
        self._thread_rng.state = value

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
        self._cma_rng = LazyRandomState(
            _derived_seed(self._base_seed, _study_namespace(study.study_name), position, "cmaes")
        )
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


def _sampling_trial_for_reread(
    trial: optuna.trial.FrozenTrial, sampler: optuna.samplers.BaseSampler
) -> optuna.trial.FrozenTrial:
    """Copy a trial into a reading study without its CMA-ES optimizer snapshot.

    The snapshot was fitted on the old study's scores; the reading study refits from its own.

    :param optuna.trial.FrozenTrial trial: The trial the new reading study will add.
    :param optuna.samplers.BaseSampler sampler: The new reading study's sampler.
    :return optuna.trial.FrozenTrial: A trial carrying only reusable sampling state.
    """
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
) -> optuna.samplers.BaseSampler:
    """Construct the Optuna sampler for a phase from its YAML ``sampler`` block.

    :param Sampler cfg: Parsed sampler config (type, seed, startup-trials, etc.).
    :param dict[str, SearchParam] search_space: The sampler axes, including repeats
        (:func:`phasesweep.config.search.sampler_search_space`).
    :param int n_jobs: Phase parallelism; enables TPE's ``constant_liar`` heuristic when
        ``n_jobs > 1``.
    :param Repeats | None repeats: The phase's repeats block.
    :raises ValueError: The validated grid search space cannot be enumerated.
    :return optuna.samplers.BaseSampler: A position-seeded sampler when seeded, Optuna's own
        when not, and a never-consulted random sampler for an empty search space.
    """
    if not search_space:
        return optuna.samplers.RandomSampler(seed=cfg.seed)
    if cfg.type == "tpe":
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=ExperimentalWarning,
                message=r"Argument ``constant_liar`` is an experimental feature.*",
            )
            if cfg.seed is None:
                return optuna.samplers.TPESampler(
                    n_startup_trials=cfg.n_startup_trials, constant_liar=(n_jobs > 1)
                )
            return _PositionTPESampler(
                seed=cfg.seed,
                n_startup_trials=cfg.n_startup_trials,
                constant_liar=(n_jobs > 1),
            )
    if cfg.type == "random":
        if cfg.seed is None:
            return optuna.samplers.RandomSampler()
        return _PositionRandomSampler(seed=cfg.seed, repeats=repeats)
    if cfg.type == "grid":
        return _PositionGridSampler(search_space, seed=cfg.seed, repeats=repeats)
    if cfg.type == "cmaes":
        if cfg.seed is None:
            return optuna.samplers.CmaEsSampler()
        return _PositionCmaEsSampler(seed=cfg.seed)
    assert_never(cfg.type)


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
    for name, param in sampler_search_space(phase).items():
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


def _study_namespace(study_name: str) -> str:
    """Return the phase namespace a study name starts with, without its address digest.

    :param str study_name: A phase study's name.
    :return str: Its ``<experiment>::<phase>`` part.
    """
    return "::".join(study_name.split("::")[:2])
