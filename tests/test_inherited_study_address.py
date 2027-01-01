"""A child phase's study is addressed by the values it inherits."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import optuna
import pytest
from optuna.trial import TrialState

from phasesweep import run_experiment
from phasesweep.config.composition import effective_inherited
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.adoption_plan import PendingRereadNotice
from phasesweep.engine.errors import StudyFingerprintMismatchError
from phasesweep.engine.fingerprints import (
    _identity_payload,
    _inherited_override_payload,
    _phase_fingerprint,
    study_address,
)
from phasesweep.engine.ledger import _resolve_storage, validate_ledger
from phasesweep.engine.prune import PruneRefusedError, plan_prune
from phasesweep.engine.read import inspect_status
from phasesweep.engine.state import TRAINER_ENV_ATTR, Winner
from phasesweep.engine.trainings import trained_input
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.models import RequiredFileGate
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import (
    announce_start,
    make_experiment,
    write_launching_trainer,
    write_trainer,
)
from tests.plan_helpers import most_launches, plan_total
from tests.recovery_helpers import fabricate_stale_trial

_LOGGED_SUM = {
    "body": 'print(f"x={args.x + args.y}")',
    "log": ("calls.log", "{args.x},{args.y}"),
    "arguments": ('"--out"', '"--x", type=int, default=0', '"--y", type=int, default=0'),
}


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
            study_address(experiment, child, layer),
            _phase_fingerprint(experiment, child, winners),
        )

    assert address(3, 1) == address(3, 2)
    assert address(3, 1)[0] == {"x": 3}
    assert address(5, 1)[1:] != address(3, 1)[1:]


@pytest.mark.integration
def test_reverted_parent_winner_trains_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A grown parent with a new winner runs the child again in a second study and says so, keeps the first study's trials, and a renamed parent whose winner is the first one again gives it a third study from the trials of the first, which launches nothing."""
    trainer, calls = write_launching_trainer(tmp_path, **_LOGGED_SUM)
    run_experiment(_plan(tmp_path, trainer, [3, 5]))
    ((first_name, first),) = _child_studies(_plan(tmp_path, trainer, [3, 5])).items()
    assert len(first) == 2

    grown = _plan(tmp_path, trainer, [3, 5, 1])
    before = len(_calls(calls))
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        winners = run_experiment(grown)

    assert winners["child"].effective_overrides["x"] == 1
    assert sorted(_calls(calls)[before:]) == ["1,0", "1,0", "1,1"]
    assert "child  inherits x: 3 -> 1, so it starts a new study" in caplog.text
    studies = _child_studies(grown)
    assert sorted(len(trials) for trials in studies.values()) == [2, 2]
    assert studies[first_name] == first

    reverted = _plan(tmp_path, trainer, [3, 5], parent="narrow")
    before = len(_calls(calls))
    assert run_experiment(reverted)["child"].effective_overrides["x"] == 3
    assert _calls(calls)[before:] == []
    assert sorted(len(trials) for trials in _child_studies(reverted).values()) == [2, 2, 2]


@pytest.mark.integration
def test_a_new_parent_winner_lets_the_child_change_gpu_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Removing the winning parent value reuses its other measurements and trains only the child on both GPUs."""
    monkeypatch.setattr("phasesweep.runtime.gpu.sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: ["0", "1"])
    trainer, calls = write_launching_trainer(tmp_path, **_LOGGED_SUM)
    initial = _last(
        _plan(tmp_path, trainer, [1, 3, 5]),
        n_trials=3,
        search_space={"y": IntParam(type="int", low=0, high=2)},
        gpu_policy="single_per_trial",
        gpu_ids=[0],
    )
    assert run_experiment(initial)["parent"].params == {"x": 1}
    before = _calls(calls)

    trimmed = _plan(tmp_path, trainer, [3, 5]).phase("parent")
    child = initial.phase("child").model_copy(
        update={"gpu_policy": "whole_node", "gpu_ids": [0, 1]}
    )
    edited = initial.model_copy(update={"phases": [trimmed, child]})
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(edited, dry_run=True)
    assert most_launches(caplog, "parent") == 0
    assert plan_total(caplog) == "would launch 3 trials across 1 phase"
    assert _calls(calls) == before

    winners = run_experiment(edited)

    assert winners["parent"].params == {"x": 3}
    assert winners["child"].effective_overrides == {"x": 3, "y": 0}
    assert winners["child"].metric == 3
    trained = _calls(calls)
    assert sorted(trained[len(before) :]) == ["3,0", "3,1", "3,2"]
    assert run_experiment(edited)["child"].attempt_id == winners["child"].attempt_id
    assert _calls(calls) == trained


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

    In ``last`` it fails while a file ``broken`` beside it is empty or lists its ``y``, and creates
    ``started`` and hangs while a file ``slow`` lists it.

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
            {announce_start(tmp_path / "started")}
            time.sleep(60)
        if "broken" in listed and (not listed["broken"] or str(args.y) in listed["broken"]):
            raise SystemExit(3)
        print(f"x={{args.x + args.y + args.z}}")
        """,
    )
    return trainer, calls


@pytest.mark.integration
def test_a_changed_base_refuses_before_training_a_renamed_parent(tmp_path: Path) -> None:
    """A changed z reaches the child regardless of which x its renamed parent selects."""
    trainer, calls = _sum_trainer(tmp_path)
    initial = _chain(tmp_path, trainer, middle=False, sampler="grid")
    run_experiment(initial)
    trained = _calls(calls)
    first, last = initial.phases
    renamed = initial.model_copy(
        update={
            "trainer_config": {**initial.trainer_config, "z": 1},
            "phases": [
                first.model_copy(update={"name": "renamed"}),
                last.model_copy(update={"inherits": ["renamed"]}),
            ],
        }
    )
    for dry in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match="trainer_config.z"):
            run_experiment(renamed, dry_run=dry)
        assert _calls(calls) == trained


@pytest.mark.integration
def test_pinning_an_inserted_parents_winner_keeps_the_matching_search(tmp_path: Path) -> None:
    """An earlier standalone study cannot hide the trials trained under the inserted parent."""
    trainer, calls = _sum_trainer(tmp_path)
    chain = _chain(tmp_path, trainer, middle=True, sampler="grid", zs=(1, 2))
    _, middle, last = chain.phases
    alone = chain.model_copy(update={"phases": [last.model_copy(update={"inherits": []})]})
    run_experiment(alone)
    inserted = chain.model_copy(
        update={"phases": [middle.model_copy(update={"inherits": []}), last]}
    )
    winner = run_experiment(inserted)["last"]
    assert winner.effective_overrides["z"] == 1
    trained = _calls(calls)
    pinned = alone.model_copy(update={"trainer_config": {**alone.trainer_config, "z": 1}})
    run_experiment(pinned, dry_run=True)
    assert run_experiment(pinned)["last"].attempt_id == winner.attempt_id
    assert _calls(calls) == trained
    with pytest.raises(StudyFingerprintMismatchError, match="trainer_config.z"):
        run_experiment(
            pinned.model_copy(update={"trainer_config": {**alone.trainer_config, "z": 9}})
        )
    assert _calls(calls) == trained


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["grid", "tpe"])
def test_a_phase_inserted_or_removed_at_the_base_value_retrains_nothing_after_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sampler: str
) -> None:
    """The trainer cannot tell an inherited value from the same value in ``trainer_config``, so the run launches none of the last phase's trials in either direction, and the dry run, ``status`` and ``prune`` expect that."""
    trainer, calls = _sum_trainer(tmp_path)
    short = _chain(tmp_path, trainer, middle=False, sampler=sampler)
    long = _chain(tmp_path, trainer, middle=True, sampler=sampler)
    before = run_experiment(short)["last"]
    trained = len(_calls(calls))

    with pytest.raises(PruneRefusedError, match="the winner the next run selects for 'middle'"):
        plan_prune(long)
    run_experiment(long.model_copy(update={"phases": long.phases[:2]}))
    assert _calls(calls)[trained:] == ["middle"]

    notice = inspect_status(long, validate_ledger(long)).refusals["last"]
    assert isinstance(notice, PendingRereadNotice)
    with pytest.raises(PruneRefusedError, match="can move . finished trials? of phase 'last'"):
        plan_prune(long)
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(long, dry_run=True)
    assert most_launches(caplog, "last") == 0

    after = run_experiment(long)["last"]
    assert _calls(calls)[trained:] == ["middle"]
    assert (after.params, after.metric) == (before.params, before.metric)
    assert after.effective_overrides == {**before.effective_overrides, "z": 0}
    plan_prune(long)

    run_experiment(short)
    assert _calls(calls)[trained:] == ["middle"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("insert_middle", "expected_launches"),
    [
        pytest.param(True, ["middle", "last"], id="insert-and-change-search"),
        pytest.param(False, [], id="remove-and-pin-winner"),
    ],
)
def test_an_edited_phase_chain_reuses_matching_training(
    tmp_path: Path, insert_middle: bool, expected_launches: list[str]
) -> None:
    """An edited chain reuses the finished inputs the last phase can still draw."""
    trainer, calls = _sum_trainer(tmp_path)
    initial = _chain(tmp_path, trainer, middle=not insert_middle, sampler="grid", zs=(1, 2))
    before = run_experiment(initial)["last"]
    trained = len(_calls(calls))

    if insert_middle:
        edited = _chain(tmp_path, trainer, middle=True, ys=(1, 2), sampler="grid")
    else:
        pinned = _chain(tmp_path, trainer, middle=False, sampler="grid")
        last = pinned.phases[1].model_copy(update={"fixed_overrides": {"z": 1}})
        edited = pinned.model_copy(update={"phases": [pinned.phases[0], last]})

    after = run_experiment(edited)["last"]

    assert _calls(calls)[trained:] == expected_launches
    if insert_middle:
        assert after.params == {"y": 1}
        assert after.effective_overrides["z"] == 0
    else:
        assert (after.params, after.metric) == (before.params, before.metric)
        assert after.effective_overrides == before.effective_overrides


@pytest.mark.integration
def test_a_changed_tracked_variable_trains_the_phase_again_instead_of_stopping_the_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Trials another chain trained only save work, so ones from another environment are left alone, and the dry run counts the launches and names the variable that differs. Until a run placed them prune refuses, because the next run may start from either shell."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, ys: tuple[int, ...]) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=ys, sampler="grid")
        return spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(False, (0, 1)))
    monkeypatch.setenv("DATA_TAG", "b")
    edited = chain(True, (0, 1, 2))
    run_experiment(edited.model_copy(update={"phases": edited.phases[:2]}))
    before = len(_calls(calls))
    with pytest.raises(PruneRefusedError):
        plan_prune(edited)
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(edited, dry_run=True)
    assert 'DATA_TAG "a" -> "b"' in caplog.text
    assert most_launches(caplog, "last") == 3

    run_experiment(edited)

    assert _calls(calls)[before:] == ["last"] * 3


@pytest.mark.integration
def test_a_refused_shell_leaves_the_study_as_the_shell_it_names_can_finish_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last phase finished a cell under one ``DATA_TAG``, and after a phase was inserted another cell's trainer was killed under a second one, so its retry continues what it trained there. A run over both cells from the first shell is refused without touching any trial, and the shell its message names trains what is missing and publishes that environment's results only."""
    trainer, _ = _sum_trainer(tmp_path)
    trainer.write_text(
        trainer.read_text().replace(
            "raise SystemExit(3)",
            "Path(args.out).with_name('checkpoint').write_text('1'); os.kill(os.getpid(), 9)",
        )
    )

    def chain(middle: bool, ys: tuple[int, ...], n_trials: int) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=ys, sampler="grid")
        tracked = spec.model_copy(update={"execution": ExecutionContext(inherit_env=["DATA_TAG"])})
        return _last(tracked, n_trials=n_trials)

    monkeypatch.setenv("DATA_TAG", "a")
    run_experiment(chain(False, (0,), 1))
    monkeypatch.setenv("DATA_TAG", "b")
    (tmp_path / "broken").write_text("1")
    with pytest.raises(PhaseSweepError, match="has no winner"):
        run_experiment(chain(True, (1,), 1))
    (tmp_path / "broken").unlink()
    grown = chain(True, (0, 1), 3)
    before = _child_studies(grown, "last")
    monkeypatch.setenv("DATA_TAG", "a")

    with pytest.raises(StudyFingerprintMismatchError, match='DATA_TAG "b" -> "a"'):
        run_experiment(grown)

    held = {name: trials for name, trials in _child_studies(grown, "last").items() if trials}
    assert held == before
    monkeypatch.setenv("DATA_TAG", "b")
    assert run_experiment(grown)["last"].metric == 3
    trials = max(_child_studies(grown, "last").values(), key=len)
    finished = [trial for trial in trials if trial.state == TrialState.COMPLETE]
    assert sorted(trial.params["y"] for trial in finished) == [0, 1]
    assert {trial.user_attrs[TRAINER_ENV_ATTR]["DATA_TAG"] for trial in finished} == {"b"}


@pytest.mark.integration
def test_an_abort_retired_in_the_edit_that_inserts_a_phase_does_not_come_back(
    tmp_path: Path,
) -> None:
    """The kept failures ran toward the earlier ``n_trials``, so the new study trains what raising it buys, as the old one would."""
    trainer, calls = _sum_trainer(tmp_path)

    def chain(middle: bool, n_trials: int) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=middle, ys=(1, 2, 3), sampler="grid")
        return _last(spec, n_trials=n_trials, max_consecutive_failures=3)

    (tmp_path / "broken").touch()
    with pytest.raises(PhaseSweepError, match="3 consecutive trials failed"):
        run_experiment(chain(False, 3))
    (tmp_path / "broken").unlink()
    before = len(_calls(calls))

    assert run_experiment(chain(True, 9))["last"].metric == 3 + 1

    assert _calls(calls)[before:] == ["middle", *["last"] * 3]


def _last(experiment: Experiment, **fields: object) -> Experiment:
    """Return the experiment with fields of its last phase replaced."""
    last = experiment.phases[-1].model_copy(update=fields)
    return experiment.model_copy(update={"phases": [*experiment.phases[:-1], last]})


def _record_measured_retry(raised: Experiment, calls: Path) -> list[str]:
    """Clear the trainer failure and capture the calls once the retry measures.

    :param Experiment raised: Experiment with room in its target for the retry.
    :param Path calls: Trainer log beside the file that caused its failure.
    :return list[str]: Calls before the reading or phase changes.
    """
    (calls.parent / "broken").unlink()
    assert run_experiment(raised)["last"].metric == 4
    return _calls(calls)


_STDOUT_GATE = RequiredFileGate(type="required_file", path="stdout.log")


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
    before = _record_measured_retry(chain(False, 4), calls)

    edited = chain(True, 3) if edit == "insert" else chain(False, 3, _STDOUT_GATE)

    assert run_experiment(edited)["last"].metric == 4
    assert _calls(calls)[len(before) :] == (["middle"] if edit == "insert" else [])


@pytest.mark.integration
def test_a_fixed_phases_retry_that_measured_goes_before_the_crash_it_replaced(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Back at the ``n_trials`` its first attempt used up, a fixed phase publishes its retry's measurement under a changed reading and launches nothing, as the dry run says."""
    trainer, calls = _sum_trainer(tmp_path)

    def fixed(n_trials: int, *gates: RequiredFileGate) -> Experiment:
        spec = _chain(tmp_path, trainer, middle=False, sampler="tpe")
        fields = {"search_space": {}, "fixed_overrides": {"y": 1}, "gates": list(gates)}
        return _last(spec, n_trials=n_trials, **fields)

    (tmp_path / "broken").touch()
    with pytest.raises(PhaseSweepError, match="has no winner"):
        run_experiment(fixed(1))
    before = _record_measured_retry(fixed(2), calls)
    gated = fixed(1, _STDOUT_GATE)

    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(gated, dry_run=True)

    assert most_launches(caplog, "last") == 0
    assert run_experiment(gated)["last"].metric == 4
    assert _calls(calls) == before


@pytest.mark.parametrize(
    ("lr", "base", "alike"),
    [
        (0.0, {"optimizer": {"name": "sgd", "lr": 0.0}}, True),
        (0.0, {"optimizer": {"name": "sgd"}, "optimizer.lr": 0.0}, False),
        (0.0, {"optimizer": {"name": "sgd", "lr": 0}}, True),
        (1.0, {"optimizer": {"name": "sgd", "lr": 1}}, False),
        (0.0, {"optimizer": {"name": "sgd", "lr": False}}, False),
        ("{trial_id}", {"optimizer": {"name": "sgd", "lr": "{trial_id}"}}, False),
    ],
    ids=["same", "literal-dotted-key", "zero", "integer", "false", "placeholder"],
)
def test_only_the_same_composed_input_counts_as_trained_alike(
    lr: JsonValue, base: JsonObject, alike: bool
) -> None:
    """An inherited value matches the resolved trainer path and type, with numeric zeros equivalent."""

    def key(config: JsonObject, inherited: JsonObject) -> str:
        phase = Phase(name="p", n_trials=1, gpu_policy="none")
        experiment = make_experiment(
            storage="auto",
            trial_command="echo {config_path}",
            override_format="yaml_file",
            trainer_config=config,
            phases=[phase],
        )
        trained = trained_input(_identity_payload(experiment, phase, inherited), {})
        assert trained is not None
        return trained.key

    inheriting = key({"optimizer": {"name": "sgd"}}, {"optimizer.lr": lr})
    assert (key(base, {}) == inheriting) is alike


@pytest.mark.integration
def test_a_running_trial_in_a_study_the_config_no_longer_addresses_is_settled(
    tmp_path: Path,
) -> None:
    """A trial a crashed run left RUNNING in the child's earlier study is marked FAIL by the next run's recovery, even though that run's parent winner addresses a different child study."""
    trainer, _calls_log = write_launching_trainer(tmp_path, **_LOGGED_SUM)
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
