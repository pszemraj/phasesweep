"""A child phase's study is addressed by the values it inherits."""

from __future__ import annotations

import logging
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.composition import effective_inherited
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    _phase_fingerprint,
    phase_study_name,
)
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.state import TRIAL_DIR_ATTR, Winner
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import make_experiment, write_trainer
from tests.ledger_fixtures import published_generation_id
from tests.recovery_helpers import fabricate_stale_trial


def _trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Write a trainer that reports ``x`` and logs each call's ``x`` and ``y``.

    :param Path tmp_path: Directory holding the trainer and its call log.
    :return tuple[Path, Path]: The trainer and its call log.
    """
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out")
        ap.add_argument("--x", type=int, default=0)
        ap.add_argument("--y", type=int, default=0)
        args, _ = ap.parse_known_args()
        with Path({str(calls)!r}).open("a") as log:
            log.write(f"{{args.x}},{{args.y}}\\n")
        print(f"x={{args.x + args.y}}")
        """,
    )
    return trainer, calls


def _plan(tmp_path: Path, trainer: Path, choices: list[int], parent: str = "parent") -> Experiment:
    """Build a parent grid over ``x`` and a child that inherits its winner and searches ``y``.

    :param Path tmp_path: Directory holding the ledger and workdir.
    :param Path trainer: The trainer script.
    :param list[int] choices: The parent's ``x`` choices; the lowest one wins.
    :param str parent: The parent phase's name, defaults to ``parent``.
    :return Experiment: The experiment.
    """
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[
            Phase(
                name=parent,
                n_trials=len(choices),
                gpu_policy="none",
                sampler=Sampler(type="grid", seed=0),
                search_space={"x": CategoricalParam(type="categorical", choices=choices)},
            ),
            Phase(
                name="child",
                n_trials=2,
                gpu_policy="none",
                inherits=[parent],
                sampler=Sampler(type="grid", seed=0),
                search_space={"y": IntParam(type="int", low=0, high=1)},
            ),
        ],
    )


def _child_studies(
    experiment: Experiment, phase: str = "child"
) -> dict[str, list[optuna.trial.FrozenTrial]]:
    """Read every study of one phase with its trials.

    :param Experiment experiment: The experiment.
    :param str phase: The phase's name, defaults to ``child``.
    :return dict[str, list[optuna.trial.FrozenTrial]]: Trials by study name.
    """
    storage = _resolve_storage(experiment.resolved_storage)
    return {
        summary.study_name: optuna.load_study(
            study_name=summary.study_name, storage=storage
        ).get_trials(deepcopy=False)
        for summary in optuna.get_all_study_summaries(storage)
        if summary.study_name.startswith(f"{experiment.experiment}::{phase}::")
    }


def _calls(calls: Path) -> list[str]:
    """Read every trainer call so far as ``x,y``.

    :param Path calls: The trainer's call log.
    :return list[str]: One entry per call, in call order.
    """
    return calls.read_text().split() if calls.exists() else []


@pytest.mark.parametrize(
    ("fmt", "command", "base"),
    [
        ("yaml_file", "train {config_path}", {}),
        ("json_file", "train {overrides_path}", {}),
        ("argparse", "train {overrides}", {}),
        ("hydra", "train {overrides}", {}),
    ],
)
def test_inheritance_order_reuses_studies_with_equivalent_trainer_inputs(
    fmt: str, command: str, base: dict[str, float | dict[str, float]]
) -> None:
    """Each input format uses only the effective inherited values to address the study."""
    phase = Phase(name="p", n_trials=1, gpu_policy="none")
    experiment = make_experiment(
        phases=[phase], override_format=fmt, trial_command=command, trainer_config=base
    )
    forward = {"trainer.lr": 0.1, "learning-rate": 0.2}
    reverse = dict(reversed(forward.items()))
    assert phase_study_name(experiment, phase, forward) == phase_study_name(
        experiment, phase, reverse
    )


def test_a_parent_change_to_a_key_the_child_replaces_keeps_the_child_study() -> None:
    """A parent winner that differs only in a key the child fixes leaves the child's effective inherited values, study name and fingerprint as they were."""
    space = {"type": "categorical", "choices": [1, 2, 3, 5]}
    parent = Phase(name="parent", n_trials=1, search_space={"x": space, "y": space})
    child = Phase(name="child", n_trials=1, inherits=["parent"], fixed_overrides={"y": 0})
    experiment = make_experiment(phases=[parent, child])
    child = experiment.phase("child")

    def address(x: int, y: int) -> tuple[JsonObject, str, str]:
        params: JsonObject = {"x": x, "y": y}
        winners = {
            "parent": Winner(trial_number=0, params=params, effective_overrides=params, metric=0.0)
        }
        layer = _inherited_override_payload(child, winners)
        return (
            effective_inherited(child, layer),
            phase_study_name(experiment, child, layer),
            _phase_fingerprint(experiment, child, winners),
        )

    assert address(3, 1) == address(3, 2)
    assert address(3, 1)[0] == {"x": 3}
    assert address(5, 1)[1:] != address(3, 1)[1:]


@pytest.mark.integration
def test_a_changed_parent_winner_runs_the_child_in_a_new_study_and_a_reverted_one_reuses_the_old(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A grown parent with a new winner runs the child again in a second study without refusing, keeps the first study's trials, and a renamed parent whose winner is the first one again launches nothing for the child."""
    trainer, calls = _trainer(tmp_path)
    run_experiment(_plan(tmp_path, trainer, [3, 5]))
    ((first_name, first),) = _child_studies(_plan(tmp_path, trainer, [3, 5])).items()
    assert len(first) == 2

    grown = _plan(tmp_path, trainer, [3, 5, 1])
    before = len(_calls(calls))
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        winners = run_experiment(grown)

    assert winners["child"].effective_overrides["x"] == 1
    assert sorted(_calls(calls)[before:]) == ["1,0", "1,0", "1,1"]
    assert (
        "child  inherits x: 3 -> 1, so it starts a new study; "
        "the earlier study keeps its 2 trials." in caplog.text
    )
    studies = _child_studies(grown)
    assert len(studies) == 2
    assert [(t.state, t.params) for t in studies[first_name]] == [
        (t.state, t.params) for t in first
    ]
    assert sorted(len(trials) for trials in studies.values()) == [2, 2]

    reverted = _plan(tmp_path, trainer, [3, 5], parent="narrow")
    before = len(_calls(calls))
    assert run_experiment(reverted)["child"].effective_overrides["x"] == 3
    assert sorted(_calls(calls)[before:]) == ["3,0", "5,0"]
    assert sorted(len(trials) for trials in _child_studies(reverted).values()) == [2, 2]


def _retune(
    tmp_path: Path, trainer: Path, choices: list[int], retune: tuple[int, ...] = (2, 3)
) -> Experiment:
    """Build ``lr`` over ``x``, ``wd`` over ``y`` inheriting it, ``lr2`` searching ``x`` again below ``wd``, and ``leaf`` inheriting ``lr2``.

    :param Path tmp_path: Directory holding the ledger and workdir.
    :param Path trainer: The trainer script.
    :param list[int] choices: The ``lr`` phase's ``x`` choices; the lowest one wins.
    :param tuple[int, ...] retune: The ``lr2`` phase's ``x`` choices, defaults to two that
        include ``lr``'s winner 3.
    :return Experiment: The experiment.
    """

    def grid(name: str, inherits: list[str], key: str, values: list[int]) -> Phase:
        space = {key: CategoricalParam(type="categorical", choices=values)}
        return Phase(
            name=name,
            n_trials=len(values),
            gpu_policy="none",
            inherits=inherits,
            sampler=Sampler(type="grid", seed=0),
            search_space=space,
        )

    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[
            grid("lr", [], "x", choices),
            grid("wd", ["lr"], "y", [0, 1]),
            grid("lr2", ["wd"], "x", list(retune)),
            Phase(name="leaf", n_trials=1, gpu_policy="none", inherits=["lr2"]),
        ],
    )


def test_the_dry_run_of_a_retune_names_the_replaced_key_and_only_real_placeholders(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Before any trial ran, the dry run of a phase that searches a key an inherited phase sampled says its search replaces that key and treats only the keys it inherits as placeholders."""
    trainer, calls = _trainer(tmp_path)
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(_retune(tmp_path, trainer, [3, 5]), dry_run=True)

    assert not _calls(calls)
    assert (
        "phase 'lr2': sampler=grid seed=0 (resumable, reproducible); "
        "its search replaces the inherited x (from 'lr')" in caplog.text
    )
    assert "(placeholders until 'wd' publishes a winner: y)" in caplog.text
    assert "DRY RUN total: would launch 7 trials across 4 phases" in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize(("retune", "best"), [((2, 3), 2), ((3, 4), 3)])
def test_a_phase_that_searches_an_inherited_sampled_key_runs_its_own_value_and_hands_it_on(
    tmp_path: Path, retune: tuple[int, int], best: int
) -> None:
    """``lr2`` takes ``wd``'s measured cell ``x=3, y=0`` and trains only its other cell, whichever wins; ``leaf`` takes the winner's trial and trains nothing; a rerun launches nothing and publishes nothing new; a new ``lr`` winner reruns ``wd`` in a new study and leaves ``lr2``'s study, whose inherited ``y`` is unchanged."""
    trainer, calls = _trainer(tmp_path)
    winners = run_experiment(_retune(tmp_path, trainer, [3, 5], retune))

    trained = next(value for value in retune if value != 3)
    assert _calls(calls)[4:] == [f"{trained},0"]
    assert winners["lr2"].params == {"x": best}
    assert winners["lr2"].effective_overrides == {"x": best, "y": 0}
    assert winners["leaf"].effective_overrides == {"x": best, "y": 0}
    plan = _retune(tmp_path, trainer, [3, 5], retune)
    ((lr2_rows),) = _child_studies(plan, "lr2").values()
    ((wd_rows),) = _child_studies(plan, "wd").values()
    lr2 = {t.params["x"]: t for t in lr2_rows}
    measured = next(t for t in wd_rows if t.params == {"y": 0})
    assert lr2[3].value == measured.value
    assert lr2[3].user_attrs[TRIAL_DIR_ATTR] == measured.user_attrs[TRIAL_DIR_ATTR]

    published = published_generation_id(plan)
    assert published is not None
    run_experiment(plan)
    assert len(_calls(calls)) == 5
    assert published_generation_id(plan) == published

    lr2_studies = set(_child_studies(plan, "lr2"))
    grown = _retune(tmp_path, trainer, [3, 5, 1], retune)
    winners = run_experiment(grown)
    assert sorted(_calls(calls)[5:]) == ["1,0", "1,0", "1,1"]
    assert winners["wd"].effective_overrides == {"x": 1, "y": 0}
    assert winners["lr2"].effective_overrides == {"x": best, "y": 0}
    assert len(_child_studies(grown, "wd")) == 2
    assert set(_child_studies(grown, "lr2")) == lr2_studies


@pytest.mark.integration
def test_a_running_trial_in_a_study_the_config_no_longer_addresses_is_settled(
    tmp_path: Path,
) -> None:
    """A trial a crashed run left RUNNING in the child's earlier study is marked FAIL by the next run's recovery, even though that run's parent winner addresses a different child study."""
    trainer, _calls_log = _trainer(tmp_path)
    original = _plan(tmp_path, trainer, [3, 5])
    run_experiment(original)
    (study_name,) = _child_studies(original)
    study = optuna.load_study(
        study_name=study_name, storage=_resolve_storage(original.resolved_storage)
    )
    stale = fabricate_stale_trial(original, "child", attempt_id="abandoned", study=study)
    write_attempt_lifecycle(stale.attempt_dir, attempt_id="abandoned", state="allocated")

    grown = _plan(tmp_path, trainer, [3, 5, 1])
    run_experiment(grown)

    old = _child_studies(grown)[study_name]
    assert old[stale.number].state is optuna.trial.TrialState.FAIL
    assert [t.state for t in old if t.number != stale.number] == [
        optuna.trial.TrialState.COMPLETE
    ] * 2
