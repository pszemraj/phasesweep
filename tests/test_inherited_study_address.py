"""A child phase's study is addressed by the values it inherits."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import optuna
import pytest
from optuna.trial import TrialState

from phasesweep import run_experiment
from phasesweep.config.composition import effective_inherited
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.adoption_plan import PendingRereadNotice
from phasesweep.engine.errors import PhaseTimeoutError, StudyFingerprintMismatchError
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    _phase_fingerprint,
    phase_study_name,
)
from phasesweep.engine.ledger import _resolve_storage, validate_ledger
from phasesweep.engine.prune import PruneReadingChangedError, plan_prune
from phasesweep.engine.read import inspect_status
from phasesweep.engine.reread import _as_trained
from phasesweep.engine.state import TRAINER_ENV_ATTR, Winner
from phasesweep.errors import PhaseSweepError, operator_step
from phasesweep.evidence.models import RequiredFileGate
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import make_experiment, write_trainer
from tests.plan_helpers import plan_lines, plan_total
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
    """Read every study of a child phase with its trials.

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


def _chain(
    tmp_path: Path,
    trainer: Path,
    *,
    middle: bool,
    sampler: str,
    ys: tuple[int, ...] = (0, 1),
    zs: tuple[int, ...] = (0, 1),
) -> Experiment:
    """Build a sweep of ``x`` then ``y``, optionally with a sweep of ``z`` between them. The base ``z`` is 0.

    :param Path tmp_path: Directory holding the ledger and workdir.
    :param Path trainer: A trainer that adds up ``x``, ``y`` and ``z``.
    :param bool middle: Whether the middle phase is there.
    :param str sampler: The last phase's sampler.
    :param tuple[int, ...] ys: The last phase's choices.
    :param tuple[int, ...] zs: The middle phase's choices; the lowest one wins.
    :return Experiment: The experiment.
    """

    def phase(name: str, key: str, choices: tuple[int, ...], after: str | None, kind: str) -> Phase:
        return Phase(
            name=name,
            n_trials=len(choices),
            gpu_policy="none",
            inherits=[after] if after else [],
            sampler=Sampler.model_validate({"type": kind, "seed": 0}),
            search_space={key: CategoricalParam(type="categorical", choices=list(choices))},
        )

    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"x": 5, "y": 7, "z": 0},
        phases=[
            phase("first", "x", (3, 4), None, "grid"),
            *([phase("middle", "z", zs, "first", "grid")] if middle else []),
            phase("last", "y", ys, "middle" if middle else "first", sampler),
        ],
    )


def _sum_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Write a trainer that reports ``x + y + z`` and logs each call's phase.

    In ``last`` it fails while a file ``broken`` beside it is empty or lists its ``y``, and hangs
    while a file ``slow`` lists it.

    :param Path tmp_path: Directory holding the trainer and its call log.
    :return tuple[Path, Path]: The trainer and its call log.
    """
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, os, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out")
        for key in "xyz":
            ap.add_argument(f"--{{key}}", type=int, required=True)
        args = ap.parse_args()
        with Path({str(calls)!r}).open("a") as log:
            log.write(f"{{os.environ['PHASESWEEP_PHASE']}}\\n")
        listed = {{
            name: (Path({str(tmp_path)!r}) / name).read_text().split()
            for name in ("broken", "slow")
            if os.environ["PHASESWEEP_PHASE"] == "last" and (Path({str(tmp_path)!r}) / name).exists()
        }}
        if str(args.y) in listed.get("slow", []):
            time.sleep(60)
        if "broken" in listed and (not listed["broken"] or str(args.y) in listed["broken"]):
            raise SystemExit(3)
        print(f"x={{args.x + args.y + args.z}}")
        """,
    )
    return trainer, calls


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["grid", "random", "tpe"])
def test_a_phase_inserted_or_removed_at_the_base_value_retrains_nothing_after_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: str
) -> None:
    """The trainer cannot tell an inherited value from the same value in ``trainer_config``, so the dry run, ``status`` and ``prune`` expect the last phase's trials to be reused, and the run launches none, in both directions."""
    trainer, calls = _sum_trainer(tmp_path)
    short = _chain(tmp_path, trainer, middle=False, sampler=sampler)
    long = _chain(tmp_path, trainer, middle=True, sampler=sampler)
    before = run_experiment(short)["last"]
    trained = len(_calls(calls))

    with pytest.raises(PruneReadingChangedError, match="first, and that decides"):
        plan_prune(long)
    run_experiment(long.model_copy(update={"phases": long.phases[:2]}))
    assert _calls(calls)[trained:] == ["middle"]

    notice = inspect_status(long, validate_ledger(long)).refusals["last"]
    assert str(notice) == "Phase 'last' has not run since the phases before it changed."
    with pytest.raises(
        PruneReadingChangedError, match="can move . finished trials? of phase 'last'"
    ):
        plan_prune(long)
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(long, dry_run=True)
    (verdict, *_) = [line for line in plan_lines(caplog) if line.startswith("last  ")]
    assert "launch none" in verdict or "target met" in verdict

    after = run_experiment(long)["last"]
    assert _calls(calls)[trained:] == ["middle"]
    assert (after.params, after.metric) == (before.params, before.metric)
    assert after.effective_overrides == {**before.effective_overrides, "z": 0}
    (kept,) = [
        entry.kept
        for phase in plan_prune(long).phases
        if phase.phase.name == "last"
        for entry in phase.entries
        if entry.kept
    ]
    assert kept == "current winner"

    run_experiment(short)
    assert _calls(calls)[trained:] == ["middle"]


@pytest.mark.integration
def test_an_inserted_phase_beside_a_replaced_search_space_trains_only_the_new_values(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Values dropped from the space the last phase had are no reason to refuse its new study, which still reuses the values both spaces hold. ``prune`` waits for that run, and nothing announces a study without earlier trials."""
    trainer, calls = _sum_trainer(tmp_path)
    run_experiment(_chain(tmp_path, trainer, middle=False, ys=(0, 1), sampler="grid"))
    trained = len(_calls(calls))

    edited = _chain(tmp_path, trainer, middle=True, ys=(1, 2), sampler="grid")
    run_experiment(edited.model_copy(update={"phases": edited.phases[:2]}))

    with pytest.raises(PruneReadingChangedError, match="can move 1 finished trial of phase 'last'"):
        plan_prune(edited)
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        winner = run_experiment(edited)

    assert _calls(calls)[trained:] == ["middle", "last"]
    assert winner["last"].params == {"y": 1}
    assert "starts a new study" not in caplog.text


@pytest.mark.integration
def test_a_winner_copied_into_fixed_overrides_retrains_nothing_after_its_phase(
    tmp_path: Path,
) -> None:
    """Dropping a finished phase and fixing its winner's value instead gives the last phase the input it already trained."""
    trainer, calls = _sum_trainer(tmp_path)
    swept = _chain(tmp_path, trainer, middle=True, sampler="grid", zs=(1, 2))
    before = run_experiment(swept)["last"]
    trained = len(_calls(calls))
    pinned = _chain(tmp_path, trainer, middle=False, sampler="grid")
    last = pinned.phases[1].model_copy(update={"fixed_overrides": {"z": 1}})

    after = run_experiment(pinned.model_copy(update={"phases": [pinned.phases[0], last]}))["last"]

    assert _calls(calls)[trained:] == []
    assert (after.params, after.metric) == (before.params, before.metric)
    assert after.effective_overrides == before.effective_overrides


@pytest.mark.integration
@pytest.mark.parametrize("inserted", [True, False])
def test_a_changed_tracked_variable_trains_the_phase_again_instead_of_stopping_the_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    inserted: bool,
) -> None:
    """Trials another chain trained only save work, so ones from another environment are left alone, and the dry run names the variable that would reuse them. Until a run placed them prune refuses, because the next run may start from either shell."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, ys: tuple[int, ...]) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=ys, sampler="grid")
        return spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(not inserted, (0, 1)))
    monkeypatch.setenv("DATA_TAG", "b")
    edited = chain(inserted, (0, 1, 2))
    if inserted:
        run_experiment(edited.model_copy(update={"phases": edited.phases[:2]}))
    before = len(_calls(calls))
    assert "last" not in inspect_status(edited, validate_ledger(edited)).refusals
    if inserted:
        with pytest.raises(PruneReadingChangedError, match="can move 2 finished trials"):
            plan_prune(edited)
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(edited, dry_run=True)
    assert 'DATA_TAG "a" -> "b"' in caplog.text
    assert "to reuse them (prefix the command with `env DATA_TAG=a`)" in caplog.text

    run_experiment(edited)

    assert _calls(calls)[before:] == ["last"] * 3


@pytest.mark.integration
def test_a_refused_shell_leaves_the_study_as_the_shell_it_names_can_finish_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last phase finished a cell under one ``DATA_TAG``, and after a phase was inserted another cell crashed under a second one. A run over both cells from the first shell is refused without touching any study, and the shell its message names trains what is missing and publishes that environment's results only."""
    trainer, _ = _sum_trainer(tmp_path)

    def chain(middle: bool, ys: tuple[int, ...], n_trials: int) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=ys, sampler="grid")
        tracked = spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})
        return _last(tracked, n_trials=n_trials)

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(False, (0,), 1))
    monkeypatch.setenv("DATA_TAG", "b")
    (tmp_path / "broken").write_text("1")
    with pytest.raises(PhaseSweepError, match="No completed trials"):
        run_experiment(chain(True, (1,), 1))
    (tmp_path / "broken").unlink()
    grown = chain(True, (0, 1), 3)
    before = _child_studies(grown, "last")
    monkeypatch.setenv("DATA_TAG", "a")

    with pytest.raises(StudyFingerprintMismatchError, match='DATA_TAG "b" -> "a"') as refused:
        run_experiment(grown)

    assert _child_studies(grown, "last") == before
    named = re.search(r"`env DATA_TAG=(\w+)`", str(refused.value.remediation))
    assert named is not None
    monkeypatch.setenv("DATA_TAG", named[1])
    assert run_experiment(grown)["last"].metric == 3
    finished = _newest_last_study(grown).get_trials(states=[TrialState.COMPLETE])
    assert sorted(trial.params["y"] for trial in finished) == [0, 1]
    assert {trial.user_attrs[TRAINER_ENV_ATTR]["DATA_TAG"] for trial in finished} == {named[1]}


@pytest.mark.integration
@pytest.mark.parametrize("inserted", [True, False])
def test_trials_left_alone_under_another_environment_do_not_make_the_new_study_look_mixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inserted: bool
) -> None:
    """``status``, ``prune`` and the run judge a study with trials left to launch by its own trials, so only the environment those ran in is asked for."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, ys: tuple[int, ...]) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=ys, sampler="grid")
        return spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(not inserted, (0, 1, 2)))
    monkeypatch.setenv("DATA_TAG", "b")
    run_experiment(chain(inserted, (0,)))
    before = len(_calls(calls))
    grown = chain(inserted, (0, 1, 2))

    for shell in ("b", "a"):
        monkeypatch.setenv("DATA_TAG", shell)
        assert inspect_status(grown, validate_ledger(grown)).refusals == {}
        plan_prune(grown)
    with pytest.raises(StudyFingerprintMismatchError, match='DATA_TAG "b" -> "a"'):
        run_experiment(grown)
    monkeypatch.setenv("DATA_TAG", "b")
    run_experiment(grown)

    assert _calls(calls)[before:] == ["last"] * 2


@pytest.mark.integration
def test_a_studys_own_trials_say_which_others_it_adopts_from_whatever_the_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The dry run and the run count the same kept trials, so values added to a study that another one trained in its environment launch nothing."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, ys: tuple[int, ...]) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=ys, sampler="grid")
        return spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(False, (0, 1, 2)))
    run_experiment(chain(True, (0,)))
    before = _calls(calls)
    monkeypatch.setenv("DATA_TAG", "b")
    grown = chain(True, (0, 1, 2))
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(grown, dry_run=True)
    assert any("target met (3 of 3" in line for line in plan_lines(caplog))

    run_experiment(grown)

    assert _calls(calls) == before


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sampler", "edit"), [("grid", "target"), ("random", "target"), ("grid", "values")]
)
def test_an_abort_retired_in_the_edit_that_inserts_a_phase_does_not_come_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: str, edit: str
) -> None:
    """The kept failures ran toward the earlier ``n_trials`` and grid, so the new study trains what raising or growing them buys, as the old one would."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, n_trials: int, ys: tuple[int, ...]) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=ys, sampler=sampler)
        last = spec.phases[-1].model_copy(
            update={"n_trials": n_trials, "max_consecutive_failures": 3}
        )
        return spec.model_copy(update={"phases": [*spec.phases[:-1], last]})

    spare = 9 if edit == "values" else 3
    (tmp_path / "broken").touch()
    with pytest.raises(PhaseSweepError, match="3 consecutive failed/infeasible trials"):
        run_experiment(chain(False, spare, (1, 2, 3)))
    (tmp_path / "broken").unlink()
    before = len(_calls(calls))
    edited = chain(True, 9, (1, 2, 3) if edit == "target" else (1, 2, 3, 4))
    run_experiment(edited.model_copy(update={"phases": edited.phases[:2]}))
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(edited, dry_run=True)
    (verdict, *_) = [line for line in plan_lines(caplog) if line.startswith("last  ")]
    assert "would launch" in verdict

    winner = run_experiment(edited)["last"]

    assert winner.metric == 3 + min(edited.phases[-1].search_space["y"].choices)
    assert set(_calls(calls)[before:]) == {"middle", "last"}


def _last(experiment: Experiment, **fields: object) -> Experiment:
    """Return the experiment with fields of its last phase replaced."""
    last = experiment.phases[-1].model_copy(update=fields)
    return experiment.model_copy(update={"phases": [*experiment.phases[:-1], last]})


def _newest_last_study(experiment: Experiment) -> optuna.Study:
    """Load the study of ``last`` that started latest."""
    storage = _resolve_storage(experiment.resolved_storage)
    studies = [
        optuna.load_study(study_name=name, storage=storage)
        for name in optuna.get_all_study_names(storage)
        if "::last::" in name
    ]
    return max(studies, key=lambda study: study.trials[0].datetime_start.timestamp())


@pytest.mark.integration
@pytest.mark.parametrize("earlier", ["measured", "failed"])
@pytest.mark.parametrize("slow", ["1 2 3", "2"], ids=["first-trial", "later-trial"])
def test_an_interrupted_study_still_leaves_another_environments_trials_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, earlier: str, slow: str
) -> None:
    """The run that starts the new study and the one that continues it judge the old trials alike, failures and all, and a shell with the old value is refused instead of mixing them in."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, **fields: object) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=(1, 2, 3), sampler="grid")
        tracked = spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})
        return _last(tracked, n_trials=6, **fields)

    monkeypatch.setenv("DATA_TAG", "a")
    if earlier == "failed":
        (tmp_path / "broken").touch()
        with pytest.raises(PhaseSweepError):
            run_experiment(chain(False))
        (tmp_path / "broken").unlink()
    else:
        run_experiment(chain(False))
    monkeypatch.setenv("DATA_TAG", "b")
    (tmp_path / "slow").write_text(slow)
    with pytest.raises(PhaseTimeoutError):
        run_experiment(chain(True, timeout_seconds_per_phase=1.5))
    (tmp_path / "slow").unlink()
    monkeypatch.setenv("DATA_TAG", "a")
    with pytest.raises(StudyFingerprintMismatchError, match='DATA_TAG "b" -> "a"'):
        run_experiment(chain(True))
    monkeypatch.setenv("DATA_TAG", "b")
    before = len(_calls(calls))

    winner = run_experiment(chain(True))["last"]

    finished = _newest_last_study(chain(True)).get_trials(states=[TrialState.COMPLETE])
    assert {trial.user_attrs[TRAINER_ENV_ATTR]["DATA_TAG"] for trial in finished} == {"b"}
    assert (winner.metric, len(finished)) == (4, 3)
    assert 1 <= len(_calls(calls)) - before <= 3


@pytest.mark.integration
@pytest.mark.parametrize("broken", ["1", "2", "3"])
def test_failures_adopted_between_launches_leave_the_whole_limit_to_the_retries(
    tmp_path: Path, broken: str
) -> None:
    """The raise retired their abort, so a retry that fails again does not end the others before they run."""
    trainer, _ = _sum_trainer(tmp_path)

    def tune(n_trials: int, *gates: RequiredFileGate) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=False, ys=(7, 1, 2, 3), sampler="grid")
        return _last(spec, n_trials=n_trials, gates=list(gates), max_consecutive_failures=3)

    (tmp_path / "broken").touch()
    with pytest.raises(PhaseSweepError, match="3 consecutive failed/infeasible trials"):
        run_experiment(tune(4))
    (tmp_path / "broken").write_text(broken)

    winner = run_experiment(tune(9, RequiredFileGate(type="required_file", path="stdout.log")))

    assert winner["last"].params == {"y": 2 if broken == "1" else 1}


@pytest.mark.integration
def test_failures_their_study_went_on_past_do_not_stop_the_one_that_adopts_them(
    tmp_path: Path,
) -> None:
    """The first study was raised past its abort and then interrupted, so inserting a phase asks for no further raise."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, n_trials: int, **fields: object) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=(1, 2, 3), sampler="grid")
        return _last(spec, n_trials=n_trials, max_consecutive_failures=3, **fields)

    (tmp_path / "broken").touch()
    with pytest.raises(PhaseSweepError, match="3 consecutive failed/infeasible trials"):
        run_experiment(chain(False, 3))
    third = _newest_last_study(chain(False, 3)).trials[2]
    (tmp_path / "slow").write_text(str(third.params["y"]))
    with pytest.raises(PhaseTimeoutError):
        run_experiment(chain(False, 9, timeout_seconds_per_phase=1.5))
    (tmp_path / "slow").unlink()
    (tmp_path / "broken").unlink()
    before = len(_calls(calls))

    assert run_experiment(chain(True, 9))["last"].metric == 4

    assert _calls(calls)[before:] == ["middle", *["last"] * 3]


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["insert", "gate"])
def test_a_kept_retry_that_measured_goes_before_the_crash_it_replaced(
    tmp_path: Path, edit: str
) -> None:
    """The target alone would leave the retry out, and the phase would publish a worse winner than it has."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, n_trials: int, *gates: RequiredFileGate) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=(1, 2, 3), sampler="grid")
        return _last(spec, n_trials=n_trials, gates=list(gates))

    (tmp_path / "broken").write_text("1")
    run_experiment(chain(False, 3))
    (tmp_path / "broken").unlink()
    assert run_experiment(chain(False, 4))["last"].metric == 4
    before = _calls(calls)

    gate = RequiredFileGate(type="required_file", path="stdout.log")
    edited = chain(True, 3) if edit == "insert" else chain(False, 3, gate)

    assert run_experiment(edited)["last"].metric == 4
    assert _calls(calls)[len(before) :] == (["middle"] if edit == "insert" else [])


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["insert", "gate"])
@pytest.mark.parametrize(
    "sampler",
    [Sampler(), Sampler(type="grid"), Sampler(type="random", seed=0)],
    ids=["default", "grid", "random"],
)
def test_a_fixed_phases_retry_that_measured_goes_before_the_crash_it_replaced(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: Sampler, edit: str
) -> None:
    """A fixed phase draws nothing, so its sampler changes nothing: back at the ``n_trials`` its first attempt used up, the phase publishes the retry's measurement and launches nothing, as the dry run says."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, n_trials: int, *gates: RequiredFileGate) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, sampler="grid")
        fixed = {"search_space": {}, "fixed_overrides": {"y": 1}, "sampler": sampler}
        return _last(spec, n_trials=n_trials, gates=list(gates), **fixed)

    (tmp_path / "broken").touch()
    with pytest.raises(PhaseSweepError, match="No completed trials in phase"):
        run_experiment(chain(False, 1))
    (tmp_path / "broken").unlink()
    assert run_experiment(chain(False, 2))["last"].metric == 4
    gate = RequiredFileGate(type="required_file", path="stdout.log")
    edited = chain(True, 1) if edit == "insert" else chain(False, 1, gate)
    run_experiment(edited.model_copy(update={"phases": edited.phases[:-1]}))
    before = _calls(calls)

    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(edited, dry_run=True)

    assert plan_total(caplog).startswith("would launch 0 trials")
    assert run_experiment(edited)["last"].metric == 4
    assert _calls(calls) == before


@pytest.mark.integration
def test_an_accepted_timeout_past_a_retired_abort_is_replayed_where_the_phase_returns(
    tmp_path: Path,
) -> None:
    """The first study aborted before the raise, the second was cut short and accepted, so going back trains nothing and the dry run says so."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, n_trials: int, seconds: float = 1.5) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=(1, 2, 3, 4), sampler="grid")
        limits = {"timeout_seconds_per_phase": seconds, "allow_incomplete_on_timeout": True}
        return _last(spec, n_trials=n_trials, max_consecutive_failures=2, **limits)

    (tmp_path / "broken").touch()
    with pytest.raises(PhaseSweepError, match="2 consecutive failed/infeasible trials"):
        run_experiment(chain(False, 4, seconds=60))
    (tmp_path / "broken").unlink()
    tried = [trial.params["y"] for trial in _newest_last_study(chain(False, 4)).trials]
    (tmp_path / "slow").write_text(str(max(tried)))
    accepted = run_experiment(chain(True, 6))["last"]
    assert accepted.completion["incomplete"]
    before = _calls(calls)

    run_experiment(chain(False, 6), dry_run=True)
    returned = run_experiment(chain(False, 6))["last"]

    assert (returned.metric, returned.completion["incomplete"]) == (accepted.metric, True)
    assert _calls(calls) == before


@pytest.mark.integration
def test_the_dry_run_counts_kept_failures_from_the_raise_that_retired_an_abort(
    tmp_path: Path,
) -> None:
    """Both refuse a study whose other failures reach the limit again, and the dry run promises no launch."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, n_trials: int) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=tuple(range(10, 20)), sampler="grid")
        return _last(spec, n_trials=n_trials, max_consecutive_failures=3)

    (tmp_path / "broken").touch()
    for middle, n_trials in ((False, 10), (True, 13)):
        with pytest.raises(PhaseSweepError, match="3 consecutive failed/infeasible trials"):
            run_experiment(chain(middle, n_trials))
    before = _calls(calls)

    for dry_run in (True, False):
        with pytest.raises(PhaseSweepError) as refused:
            run_experiment(chain(False, 13), dry_run=dry_run)
        assert "raise phases[last].n_trials from 13 to 16" in operator_step(refused.value)
    assert _calls(calls) == before


@pytest.mark.integration
def test_a_changed_reading_reuses_the_phases_own_trials_from_any_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase's trials under its own inherited values say which environment it has, so an older chain's trials from this shell never look mixed in."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, *gates: RequiredFileGate) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=(0, 1, 2), sampler="grid")
        last = spec.phases[-1].model_copy(update={"gates": list(gates)})
        return spec.model_copy(
            update={
                "execution": ExecutionContext(inherit_env=["DATA_TAG"]),
                "phases": [*spec.phases[:-1], last],
            }
        )

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(False))
    monkeypatch.setenv("DATA_TAG", "b")
    run_experiment(chain(True))
    before = _calls(calls)
    gated = chain(True, RequiredFileGate(type="required_file", path="stdout.log"))

    monkeypatch.setenv("DATA_TAG", "a")
    notice = inspect_status(gated, validate_ledger(gated)).refusals["last"]
    assert isinstance(notice, PendingRereadNotice) and notice.finished_trials == 3
    run_experiment(gated, dry_run=True)
    run_experiment(gated)

    assert _calls(calls) == before


@pytest.mark.integration
def test_the_note_on_a_changed_variable_offers_only_trials_the_run_can_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The dry run names the variable before the inserted phase has a winner. Once the run has taken that winner, its study belongs to this environment and going back is no longer advised."""
    trainer, _ = _sum_trainer(tmp_path)

    def chain(middle: bool) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=(0, 1, 7), sampler="grid")
        return spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(False))
    monkeypatch.setenv("DATA_TAG", "b")
    # The taken y=7 is no trial another study can adopt.
    fact = "ts 2 finished trials ran under another trainer environment. Compared with trial"
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(chain(True), dry_run=True)
        assert fact in caplog.text and "to reuse them" in caplog.text
        assert "kept if those values stay the same" not in caplog.text
        caplog.clear()
        run_experiment(chain(True))

    assert f"starts a new study, since i{fact}" in caplog.text
    assert "to reuse them" not in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize("changed", ["env", "trainer_config"])
def test_no_trial_is_said_to_be_kept_when_the_config_changed_what_it_trains(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, changed: str
) -> None:
    """Whatever a phase inserted before it selects, a changed ``env`` or ``trainer_config`` value trains the old first phase again, and no shell variable changes that."""
    trainer, _ = _sum_trainer(tmp_path)
    tagged = {"env": {"DATA_TAG": "a"}}
    before = _chain(tmp_path, trainer, middle=False, sampler="grid", ys=(1, 2))
    run_experiment(before.model_copy(update=tagged))
    first, middle, last = _chain(tmp_path, trainer, middle=True, sampler="grid", ys=(1, 2)).phases
    phases = [
        middle.model_copy(update={"inherits": []}),
        first.model_copy(update={"inherits": ["middle"]}),
        last.model_copy(update={"inherits": ["first"]}),
    ]
    inserted = before.model_copy(update={**tagged, "phases": phases})
    edits = {"env": {"DATA_TAG": "b"}, "trainer_config": {"x": 5, "y": 8, "z": 0}}

    def said(experiment: Experiment) -> str:
        """Return the dry run's line on the study of the phase that was first.

        :param Experiment experiment: The experiment to preview.
        :return str: The line.
        """
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="phasesweep"):
            run_experiment(experiment, dry_run=True)
        (line, *_) = [w for w in plan_lines(caplog) if w.startswith("first  warning: ")]
        return line

    assert said(inserted).endswith("Its finished trials are kept if those values stay the same")
    assert said(inserted.model_copy(update={changed: edits[changed]})).endswith("'middle' (z)")


@pytest.mark.parametrize(
    ("base", "inherited", "alike"),
    [
        ({"optimizer": {"lr": 0.0, "name": "sgd"}}, {}, True),
        ({"optimizer": {"name": "sgd"}}, {"optimizer.lr": 0.0}, True),
        ({"optimizer": {"name": "sgd"}, "optimizer.lr": 0.0}, {}, False),
        ({"optimizer": {"lr": 0, "name": "sgd"}}, {}, False),
        ({"optimizer": {"name": "sgd"}}, {"optimizer.lr": 0}, False),
        ({"optimizer": "sgd"}, {"optimizer.lr": 0.0}, False),
    ],
)
def test_only_the_same_composed_input_counts_as_trained_alike(
    base: JsonObject, inherited: JsonObject, alike: bool
) -> None:
    """A literal dotted key, another number type or an override that cannot be applied is another input."""
    reference: JsonObject = {
        "override_format": "yaml_file",
        "trainer_config": {"optimizer": {"name": "sgd", "lr": 0.0}},
        "inherited_effective_overrides": {},
        "phase": {"name": "p", "fixed_overrides": {}},
    }
    payload = {**reference, "trainer_config": base, "inherited_effective_overrides": inherited}
    assert (_as_trained(payload) == _as_trained(reference)) is alike
    fixed: JsonObject = {"name": "p", "fixed_overrides": inherited}
    pinned = {**reference, "trainer_config": base, "phase": fixed}
    assert (_as_trained(pinned) == _as_trained(reference)) is alike


@pytest.mark.parametrize("name", ["{trial_dir}", "{trial_id}", "{run_name}", "{phase}"])
def test_a_placeholder_that_only_the_base_config_expands_is_another_input(name: str) -> None:
    """A placeholder in ``trainer_config`` becomes a value and in an override stays text, so correcting one into the other retrains."""
    payload: JsonObject = {
        "override_format": "json_file",
        "trainer_config": {"tag": f"run-{name}"},
        "inherited_effective_overrides": {},
        "phase": {"name": "p", "fixed_overrides": {}},
    }
    literal = {
        **payload,
        "trainer_config": {},
        "inherited_effective_overrides": {"tag": f"run-{name}"},
    }
    assert _as_trained(payload) != _as_trained(literal)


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
