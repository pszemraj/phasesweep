"""Draw positions: a rerun takes its source's position, so every seeded sampler draws the same configurations however often a phase is interrupted or enlarged."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import optuna
import pytest
from pydantic import ValidationError

from phasesweep import run_experiment
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    IntParam,
    Repeats,
    Sampler,
    SearchParam,
    space_draws,
)
from phasesweep.engine.attempts import _record_stale_trial_outcome
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.optuna import (
    _build_sampler,
    _DistinctSampler,
    _draw_positions,
    _PositionRandomSampler,
    _proposing_sampler,
    _suggest,
)
from phasesweep.engine.state import RERUN_OF_ATTR, TRIAL_OUTCOME_ATTR
from phasesweep.engine.study_policy import _record_reruns
from tests.conftest import (
    addressed_phase_study,
    json_key_metric,
    make_experiment,
    phase_trials,
    trial_outcome,
    write_counting_trainer,
    write_launching_trainer,
)

_GRID_SPACE: dict[str, SearchParam] = {
    "x": CategoricalParam(type="categorical", choices=[1, 2, 3]),
    "y": CategoricalParam(type="categorical", choices=["a", "b"]),
}
_RANDOM_SPACE: dict[str, SearchParam] = {
    "lr": FloatParam(type="float", low=1e-4, high=1e-1, log=True),
    "width": IntParam(type="int", low=8, high=64),
}
_FINITE_SPACE: dict[str, SearchParam] = {
    "k": IntParam(type="int", low=0, high=3),
    "d": FloatParam(type="float", low=0.0, high=0.2, step=0.1),
}


class _Interrupt(BaseException):
    """Stops ``optimize`` and leaves the trial RUNNING, as a killed orchestrator does."""


def _study(sampler: optuna.samplers.BaseSampler) -> optuna.Study:
    """Create an in-memory study under ``sampler`` with PhaseSweep's study name shape.

    :param optuna.samplers.BaseSampler sampler: Sampler to attach.
    :return optuna.Study: The study.
    """
    return optuna.create_study(study_name="t::p", sampler=sampler)


def _run(
    study: optuna.Study,
    space: dict[str, SearchParam],
    n_trials: int,
    *,
    interrupt_at: frozenset[int] = frozenset(),
    n_jobs: int = 1,
) -> None:
    """Run ``n_trials`` trials, stopping when a new draw reaches a trial number in ``interrupt_at``.

    :param optuna.Study study: Study to optimize.
    :param dict[str, SearchParam] space: Search space the objective suggests.
    :param int n_trials: Trials to ask for.
    :param frozenset[int] interrupt_at: Trial numbers whose first attempt is interrupted.
    :param int n_jobs: Optuna worker threads.
    """

    finished = sum(t.state.is_finished() for t in study.get_trials(deepcopy=False))
    sequences = itertools.count(finished + 1)

    def objective(trial: optuna.Trial) -> float:
        for name, param in space.items():
            _suggest(trial, name, param)
        if trial.number in interrupt_at and RERUN_OF_ATTR not in trial.user_attrs:
            raise _Interrupt
        metric = sum(
            (value - 0.3) ** 2
            for value in trial.params.values()
            if isinstance(value, int | float) and not isinstance(value, bool)
        )
        trial.set_user_attr(
            TRIAL_OUTCOME_ATTR, trial_outcome(next(sequences), "success", metric=metric)
        )
        return metric

    with contextlib.suppress(_Interrupt):
        study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)


def _interrupt_and_rerun(study: optuna.Study) -> int:
    """Recover every RUNNING trial as stale recovery does, then schedule reruns as a run does.

    :param optuna.Study study: Study left with RUNNING trials by an interruption.
    :return int: Number of reruns production scheduled.
    """
    for trial in [t for t in study.get_trials(deepcopy=False) if t.state.name == "RUNNING"]:
        _record_stale_trial_outcome(study, trial)
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    reruns = _record_reruns(study, None)
    trials = study.get_trials(deepcopy=False)
    # A rerun reuses its source's configuration; it never redraws one.
    for number in reruns:
        rerun = trials[number]
        assert rerun.params == trials[rerun.user_attrs[RERUN_OF_ATTR]].params
    return len(reruns)


def _finished_draws(study: optuna.Study) -> list[tuple[int, tuple[object, ...]]]:
    """Return the completed configurations by draw position.

    :param optuna.Study study: Study to read.
    :return list[tuple[int, tuple[object, ...]]]: ``(position, sorted params)`` of COMPLETE trials.
    """
    trials = study.get_trials(deepcopy=False)
    positions = _draw_positions(trials)
    return sorted(
        (positions[t.number], tuple(sorted(t.params.items())))
        for t in trials
        if t.state == optuna.trial.TrialState.COMPLETE
    )


def _resume(
    study: optuna.Study,
    space: dict[str, SearchParam],
    target: int,
    *,
    interrupt_at: frozenset[int] = frozenset(),
    n_jobs: int = 1,
) -> None:
    """Schedule reruns for the interrupted trials, then run what the target still needs.

    :param optuna.Study study: Study to resume.
    :param dict[str, SearchParam] space: Search space the objective suggests.
    :param int target: Trial target.
    :param frozenset[int] interrupt_at: Trial numbers whose first attempt is interrupted.
    :param int n_jobs: Optuna worker threads.
    """
    _interrupt_and_rerun(study)
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.get_trials())
    _run(study, space, target - done, interrupt_at=interrupt_at, n_jobs=n_jobs)


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize(
    "repeat_key", [None, "seed", "z"], ids=["plain", "repeat-first", "repeat-last"]
)
def test_grid_covers_every_point_once_across_interruptions(
    n_jobs: int, repeat_key: str | None
) -> None:
    """Grid configurations stay shuffled, repeats stay consecutive, and interrupted points rerun after reopening."""
    repeats = None if repeat_key is None else Repeats(key=repeat_key, values=[2, 0, 1])
    space = dict(_GRID_SPACE)
    if repeats is not None:
        space[repeats.key] = CategoricalParam(type="categorical", choices=repeats.values)
    count = 6 if repeats is None else 18
    cfg = Sampler(type="grid", seed=3)
    sampler = _build_sampler(cfg, _GRID_SPACE, repeats=repeats)
    control = _study(_build_sampler(cfg, _GRID_SPACE, repeats=repeats))
    _run(control, space, count)
    if repeats is not None:
        trials = control.get_trials()
        for start in range(0, count, len(repeats.values)):
            group = trials[start : start + len(repeats.values)]
            assert [trial.params[repeats.key] for trial in group] == repeats.values
            assert len({(trial.params["x"], trial.params["y"]) for trial in group}) == 1
        configurations = [
            (trial.params["x"], trial.params["y"]) for trial in trials[:: len(repeats.values)]
        ]
        assert configurations != [(x, y) for x in (1, 2, 3) for y in ("a", "b")]

    study = _study(sampler)
    _run(study, space, count, interrupt_at=frozenset({1}))
    study = _reopen(study, cfg, _GRID_SPACE, n_jobs, repeats=repeats)
    _resume(study, space, count, n_jobs=n_jobs)

    assert _finished_draws(study) == _finished_draws(control)
    assert len({params for _, params in _finished_draws(study)}) == count


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize(
    "repeats",
    [None, Repeats(key="seed", values=[0, 1])],
    ids=["no-repeats", "repeats"],
)
@pytest.mark.parametrize("searched", [_RANDOM_SPACE, _FINITE_SPACE], ids=["endless", "finite"])
def test_seeded_random_draws_the_same_set_however_it_is_interrupted(
    searched: dict[str, SearchParam], n_jobs: int, repeats: Repeats | None
) -> None:
    """Seeded random keys every draw by position, so interruptions never change what is drawn."""
    space = dict(searched)
    if repeats is not None:
        space["seed"] = CategoricalParam(type="categorical", choices=[0, 1])
    cfg = Sampler(type="random", seed=11)
    control = _study(_build_sampler(cfg, searched, repeats=repeats))
    _run(control, space, 8)

    study = _study(_build_sampler(cfg, searched, repeats=repeats))
    _run(study, space, 8, interrupt_at=frozenset({2}))
    _resume(study, space, 8, interrupt_at=frozenset({6}), n_jobs=1)
    _resume(study, space, 8, n_jobs=n_jobs)

    assert _finished_draws(study) == _finished_draws(control)


_MODEL_SPACE: dict[str, SearchParam] = {
    "a": FloatParam(type="float", low=-1.0, high=1.0),
    "b": FloatParam(type="float", low=-1.0, high=1.0),
    "k": IntParam(type="int", low=0, high=4),
}
_CMA_SPACE: dict[str, SearchParam] = {name: _MODEL_SPACE[name] for name in ("a", "b")}
_TPE = Sampler(type="tpe", seed=5, n_startup_trials=4)
_CMAES = Sampler(type="cmaes", seed=5)


def _reopen(
    study: optuna.Study,
    cfg: Sampler,
    space: dict[str, SearchParam],
    n_jobs: int = 1,
    *,
    repeats: Repeats | None = None,
) -> optuna.Study:
    """Open ``study`` again under a new sampler object, as a new process would.

    :param optuna.Study study: Study whose storage is reopened.
    :param Sampler cfg: Sampler config to build the new sampler from.
    :param dict[str, SearchParam] space: The phase's search space.
    :param int n_jobs: Optuna worker threads the sampler is built for.
    :param Repeats | None repeats: Repeat axis to preserve across the new sampler.
    :return optuna.Study: The same study under a fresh sampler.
    """
    return optuna.load_study(
        study_name=study.study_name,
        storage=study._storage,
        sampler=_build_sampler(cfg, space, n_jobs, repeats=repeats),
    )


@pytest.mark.parametrize(
    ("cfg", "space", "target", "interrupts"),
    [
        # Trial 2 is position 2, inside the four startup draws; trial 7 is position 6, after them.
        pytest.param(_TPE, _MODEL_SPACE, 12, (2, 7), id="tpe"),
        # Two floats give popsize 6: position 0 draws independently, positions 1-6 are generation 0,
        # trial 3 is mid-generation, and trial 8 is position 7, the trial that tells generation 0.
        pytest.param(_CMAES, _CMA_SPACE, 14, (3, 8), id="cmaes"),
        # Most of the later draws replace a proposal an earlier draw holds.
        pytest.param(_TPE, _FINITE_SPACE, 11, (2, 7), id="finite-tpe"),
        pytest.param(_CMAES, _FINITE_SPACE, 11, (3, 8), id="finite-cmaes"),
    ],
)
def test_model_samplers_resume_exactly_as_an_uninterrupted_run(
    cfg: Sampler, space: dict[str, SearchParam], target: int, interrupts: tuple[int, int]
) -> None:
    """TPE and CMA-ES interrupted twice, each resume in a fresh sampler, draw what an uninterrupted run draws."""
    control = _study(_build_sampler(cfg, space))
    _run(control, space, target)

    study = _study(_build_sampler(cfg, space))
    _run(study, space, target, interrupt_at=frozenset({interrupts[0]}))
    _resume(_reopen(study, cfg, space), space, target, interrupt_at=frozenset({interrupts[1]}))
    _resume(_reopen(study, cfg, space), space, target)

    assert len(study.get_trials()) == target + 2
    assert _finished_draws(study) == _finished_draws(control)


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("target", [7, 12], ids=["some", "all"])
@pytest.mark.parametrize("kind", ["random", "tpe", "cmaes"])
def test_a_finite_search_never_draws_a_configuration_twice(
    kind: Literal["random", "tpe", "cmaes"], target: int, n_jobs: int
) -> None:
    """Twelve configurations drawn by any sampler stay distinct across an interruption, a new process and two workers, and twelve trials try them all."""
    cfg = Sampler(type=kind, seed=5)
    study = _study(_build_sampler(cfg, _FINITE_SPACE, n_jobs))
    _run(study, _FINITE_SPACE, target, interrupt_at=frozenset({2}), n_jobs=n_jobs)
    _resume(_reopen(study, cfg, _FINITE_SPACE, n_jobs), _FINITE_SPACE, target, n_jobs=n_jobs)

    drawn = [params for _, params in _finished_draws(study)]
    assert len(drawn) == len(set(drawn)) == target


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["random", "grid"])
@pytest.mark.parametrize(
    ("low", "high", "step", "points"),
    [
        (0.9, 0.90000002, 1e-8, [0.9, 0.90000001, 0.90000002]),
        # Optuna accepts the float sum at the upper bound but rejects the decimal endpoint.
        (0.99899999, 0.998999995, 5e-9, [0.99899999, 0.9989999949999999]),
    ],
)
def test_rereading_fine_steps_keeps_each_draw(
    tmp_path: Path,
    sampler: Literal["random", "grid"],
    low: float,
    high: float,
    step: float,
    points: list[float],
) -> None:
    """A metric edit reuses every sampled step even when one float ulp exceeds the step tolerance."""
    trainer, launches = write_counting_trainer(tmp_path)
    axis = FloatParam(type="float", low=low, high=high, step=step)
    original = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        gpu_policy="none",
        n_trials=len(points),
        metric=json_key_metric("loss"),
        sampler=Sampler(type=sampler),
        search_space={"y": axis},
    )
    run_experiment(original)
    assert sorted(row.params["y"] for row in phase_trials(original)) == points
    assert all(space_draws(axis, point) for point in points)
    assert space_draws(axis, high) == (high == points[-1])

    edited = original.model_copy(update={"metric": json_key_metric("loss2")})
    run_experiment(edited)
    assert len(launches.read_text().splitlines()) == len(points)


@pytest.mark.parametrize(
    ("low", "high", "step", "interior"),
    [
        pytest.param(1e16, 1.000000000001e16, 1.0, 1, id="collapsed-float"),
        pytest.param(0.9, 0.900045, 5e-9, 2, id="loss-near-offset"),
        pytest.param(0.0, 1e7, 0.1, 84_183_336, id="loss-at-large-index"),
    ],
)
def test_large_float_axes_refuse_unrepresentable_interior_draws(
    low: float, high: float, step: float, interior: int
) -> None:
    """An accepted endpoint cannot hide interior values Optuna is unable to draw."""
    axis = FloatParam(type="float", low=low, high=high, step=step)
    count = axis.size()
    assert count is not None and count > 4_096
    assert axis.value_at(count - 1) == high
    with pytest.raises(ValueError, match="cannot represent step point"):
        axis.value_at(interior)
    with pytest.raises(ValidationError, match=r"phases\[p\]\.search_space\.y: Optuna's precision"):
        make_experiment(sampler=Sampler(type="random"), search_space={"y": axis})


@pytest.mark.parametrize(
    ("low", "high", "step", "count"),
    [
        pytest.param(0.9, 0.90005, 1e-8, 5_001, id="fine-step"),
        pytest.param(-1.0, 124_999_999.0, 0.125, 1_000_000_001, id="exact-binary-steps"),
    ],
)
def test_large_float_axes_keep_drawable_steps(
    low: float, high: float, step: float, count: int
) -> None:
    """Validation keeps large axes whose floating-point draws round-trip to their steps."""
    axis = FloatParam(type="float", low=low, high=high, step=step)
    make_experiment(sampler=Sampler(type="random"), search_space={"y": axis})
    assert axis.size() == count
    for index in (0, count // 2, count - 1):
        value = axis.value_at(index)
        assert axis.sampled_point(low + index * step) == value
        assert space_draws(axis, value)


def test_a_finite_search_replaces_only_a_repeated_draw() -> None:
    """Every draw is the one its position gives unless an earlier trial has it, and repeat members share one configuration."""
    repeats = Repeats(key="seed", values=[0, 1])
    space = {**_FINITE_SPACE, "seed": CategoricalParam(type="categorical", choices=[0, 1])}

    def configurations(sampler: optuna.samplers.BaseSampler) -> list[tuple[object, object]]:
        study = _study(sampler)
        _run(study, space, 24)
        return [(trial.params["k"], trial.params["d"]) for trial in study.trials]

    proposed = configurations(_PositionRandomSampler(seed=5))[::2]
    members = configurations(
        _build_sampler(Sampler(type="random", seed=5), _FINITE_SPACE, repeats=repeats)
    )

    drawn = members[::2]
    assert drawn == members[1::2]
    assert len(set(drawn)) == 12
    kept = [place for place in range(12) if proposed[place] not in drawn[:place]]
    assert 0 < len(kept) < 12
    assert all(drawn[place] == proposed[place] for place in kept)


@pytest.mark.parametrize(
    ("cfg", "space", "count"),
    [
        pytest.param(Sampler(type="random", seed=5), _MODEL_SPACE, 12, id="random"),
        pytest.param(_TPE, _MODEL_SPACE, 12, id="tpe"),
        # Trial 146 reaches the lower bound of ``a``, where exp(log(5)) is just below 5.
        pytest.param(
            Sampler(type="cmaes", seed=13),
            {name: FloatParam(type="float", low=5.0, high=50.0, log=True) for name in ("a", "b")},
            150,
            id="cmaes",
        ),
    ],
)
def test_an_endless_search_draws_what_its_sampler_proposes(
    cfg: Sampler, space: dict[str, SearchParam], count: int
) -> None:
    """While no draw repeats, every one is what the phase's sampler gives an Optuna study by itself."""
    alone = _study(_proposing_sampler(cfg, 1, experiment=None))
    study = _study(_build_sampler(cfg, space))
    for each in (alone, study):
        _run(each, space, count)

    assert [trial.params for trial in study.trials] == [trial.params for trial in alone.trials]


@pytest.mark.parametrize("kind", ["random", "tpe", "cmaes"])
def test_an_endless_search_draws_no_kept_trial_again(
    kind: Literal["random", "tpe", "cmaes"],
) -> None:
    """Trials kept from before an edit fill the first positions, and no later position draws the value it drew before the edit again."""
    cfg = Sampler(type=kind, seed=5)
    before, after = (_study(_build_sampler(cfg, _CMA_SPACE)) for _ in range(2))
    _run(before, _CMA_SPACE, 6)
    after.add_trials(before.trials[2:])
    _run(after, _CMA_SPACE, 4)
    assert len({tuple(trial.params.values()) for trial in after.trials}) == 8


class _Converged(optuna.samplers.RandomSampler):
    """Proposes one value, as CMA-ES does once its steps are smaller than a float can hold."""

    def sample_independent(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        param_name: str,
        param_distribution: optuna.distributions.BaseDistribution,
    ) -> float:
        return 0.5


def test_an_endless_search_goes_on_after_its_sampler_converged() -> None:
    """A sampler with nothing new to propose repeats its value instead of stopping the phase."""
    space: dict[str, SearchParam] = {"a": _MODEL_SPACE["a"]}
    study = _study(_DistinctSampler(_Converged(), space, None))
    _run(study, space, 3)
    assert [trial.params["a"] for trial in study.trials] == [0.5] * 3


@pytest.mark.integration
@pytest.mark.parametrize("crashes", [False, True])
def test_rereading_converged_draws_keeps_each_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crashes: bool
) -> None:
    """Equal proposals at independent positions keep their scores and checkpoints."""
    monkeypatch.setattr(
        "phasesweep.engine.optuna._proposing_sampler", lambda *a, **kw: _Converged()
    )
    trainer, launches = write_launching_trainer(
        tmp_path,
        ("if launch in (1, 4): raise SystemExit(1)\n" if crashes else "")
        + 'out.write_text(json.dumps({"loss": launch % 5, "val": launch}))',
    )
    original = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=3,
        metric=json_key_metric("loss"),
        search_space={"x": FloatParam(type="float", low=0.0, high=1.0)},
    )
    winner = run_experiment(original)["p"]
    assert [row.params for row in phase_trials(original)] == [{"x": 0.5}] * 3
    edited = original.model_copy(update={"metric": json_key_metric("val")})
    for config in (edited, original):
        assert run_experiment(config)["p"].attempt_id == winner.attempt_id
        rows = addressed_phase_study(config).trials
        assert [row.value for row in rows] == [None if crashes else 1, 2, 3]
        assert list(_draw_positions(rows).values()) == [0, 1, 2]
    assert len(launches.read_text().splitlines()) == 3

    # All three draws cover one cell of the new grid. The other still needs a launch.
    axis = FloatParam(type="float", low=0.0, high=0.5, step=0.5)
    grid = original.phases[0].model_copy(
        update={"sampler": Sampler(type="grid"), "search_space": {"x": axis}, "n_trials": 2}
    )
    narrowed = original.model_copy(update={"phases": [grid]})
    if crashes:
        # The first crash has two measurements at its input. Only x=0 needs retrying.
        narrowed = narrowed.model_copy(
            update={"metric": original.metric.model_copy(update={"max": 0.1})}
        )
        with pytest.raises(NoFeasibleTrialError, match="n_trials=5"):
            run_experiment(narrowed)
        raised = narrowed.model_copy(update={"phases": [grid.model_copy(update={"n_trials": 5})]})
        assert run_experiment(raised)["p"].params == {"x": 0.0}
        assert len(launches.read_text().splitlines()) == 5
        return
    assert run_experiment(narrowed)["p"].attempt_id == winner.attempt_id
    assert [row.value for row in addressed_phase_study(narrowed).trials] == [1, 2, 3, 4]
    assert len(launches.read_text().splitlines()) == 4


def test_a_huge_int_range_is_searched_without_listing_it() -> None:
    """A range of 2^54 values is finite, and counting or drawing from it lists none of them."""
    space: dict[str, SearchParam] = {"k": IntParam(type="int", low=-(2**53), high=2**53)}
    study = _study(_build_sampler(_TPE, space))
    _run(study, space, 6)
    assert len({trial.params["k"] for trial in study.trials}) == 6


# A categorical CMA-ES cannot model, so every trial draws it from the independent sampler.
_CMA_WITH_CHOICE: dict[str, SearchParam] = {
    **_CMA_SPACE,
    "c": CategoricalParam(type="categorical", choices=list(range(1000))),
}


@pytest.mark.parametrize(
    ("cfg", "space", "independent"),
    [
        # A worker can finish four instant trials before the other draws once, so TPE models none.
        pytest.param(
            _TPE.model_copy(update={"n_startup_trials": 12}),
            _MODEL_SPACE,
            lambda _position, _name: True,
            id="tpe",
        ),
        # Position 0 draws every parameter independently, and every position draws ``c``.
        pytest.param(
            _CMAES,
            _CMA_WITH_CHOICE,
            lambda position, name: position == 0 or name == "c",
            id="cmaes",
        ),
    ],
)
def test_model_samplers_resume_under_two_workers_drawing_by_position(
    cfg: Sampler,
    space: dict[str, SearchParam],
    independent: Callable[[int, str], bool],
) -> None:
    """Under ``n_jobs: 2`` every independent draw is the one its position gives, and each rerun keeps its source's configuration.

    Stock seeded samplers reseed per worker thread, so their independent draws would
    differ from an uninterrupted ``n_jobs: 1`` run's.
    """
    control = _study(_build_sampler(cfg, space))
    _run(control, space, 12)
    study = _study(_build_sampler(cfg, space, 2))
    _run(study, space, 12, interrupt_at=frozenset({5}), n_jobs=2)
    _resume(_reopen(study, cfg, space, 2), space, 12, n_jobs=2)

    trials = study.get_trials()
    positions = _draw_positions(trials)
    # The control has no reruns, so each of its trials sits at the position of its number.
    expected = {t.number: t.params for t in control.get_trials()}
    complete = [t for t in trials if t.state.name == "COMPLETE"]
    assert len(complete) == len({tuple(sorted(t.params.items())) for t in complete}) == 12
    drawn = [
        (positions[t.number], name, value)
        for t in complete
        for name, value in t.params.items()
        if independent(positions[t.number], name)
    ]
    assert drawn
    assert all(expected[position][name] == value for position, name, value in drawn)
    reruns = [t for t in trials if RERUN_OF_ATTR in t.user_attrs]
    assert [t.user_attrs[RERUN_OF_ATTR] for t in reruns] == [5]
    assert all(t.params == trials[t.user_attrs[RERUN_OF_ATTR]].params for t in reruns)
