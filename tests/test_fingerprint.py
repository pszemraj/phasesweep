"""What a study is bound to: its config's semantic fields, its artifact root and its trial target."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from phasesweep import load_experiment, run_experiment
from phasesweep.config.common import TrainerValues
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    NoFeasibleTrialError,
    ResumeSelectionChangedError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.fingerprints import _experiment_semantic_fingerprint
from phasesweep.engine.optuna import _trial_run_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import experiment_status
from phasesweep.engine.state import ARTIFACT_ROOT_ATTR, TRIAL_TARGET_ATTR
from phasesweep.errors import FRESH_STUDY
from phasesweep.runtime.commands import compose_trainer_input
from phasesweep.runtime.json import JsonValue, json_object
from tests.conftest import (
    addressed_phase_study,
    count_launches,
    held_run,
    json_key_metric,
    make_experiment,
    phase_study,
    phase_trials,
    three_cell_grid,
    write_constant_trainer,
    write_experiment_config,
    write_launching_trainer,
    write_param_echo_trainer,
    write_trainer,
    write_yaml,
)
from tests.ledger_fixtures import materialize, tree_snapshot
from tests.plan_helpers import most_launches


def _two_phase_experiment(
    tmp_path: Path,
    *,
    trainer_config: dict[str, JsonValue] | None = None,
    depth_high: int = 4,
    persistent: bool = True,
) -> Experiment:
    """Build an ``arch`` phase that searches ``model.depth`` and an ``lr`` phase that inherits it."""
    phases = [
        Phase(
            name="arch",
            n_trials=1,
            sampler=Sampler(type="random", seed=0),
            search_space={"model.depth": IntParam(type="int", low=1, high=depth_high)},
        ),
        Phase(
            name="lr",
            inherits=["arch"],
            n_trials=1,
            sampler=Sampler(type="random", seed=1),
            search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-3, log=True)},
        ),
    ]
    return make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'studies.journal'}" if persistent else None,
        trainer=write_constant_trainer(tmp_path),
        trainer_config=trainer_config,
        phases=phases,
    )


def _with_trial_target(experiment: Experiment, n_trials: int) -> Experiment:
    """Return the one-phase experiment at another ``n_trials``."""
    phase = experiment.phases[0].model_copy(update={"n_trials": n_trials})
    return experiment.model_copy(update={"phases": [phase]})


@pytest.mark.parametrize(
    "later",
    [[{}], [{}, {"steps": 5}], [{"steps": 5}]],
    ids=["read-by-all", "read-by-two-of-three", "read-by-one"],
)
def test_a_changed_trainer_value_names_what_trains_again(
    tmp_path: Path, later: list[TrainerValues]
) -> None:
    """A local override preserves every phase that still needs the original value."""
    trainer = write_constant_trainer(tmp_path)
    others = [
        Phase(name=f"q{index}", n_trials=1, gpu_policy="none", fixed_overrides=fixed)
        for index, fixed in enumerate(later)
    ]
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, trainer_config={"steps": 1}, n_trials=1
    )
    experiment = experiment.model_copy(update={"phases": [*experiment.phases, *others]})
    run_experiment(experiment)

    with pytest.raises(StudyFingerprintMismatchError) as refused:
        run_experiment(experiment.model_copy(update={"trainer_config": {"steps": 2}}))

    assert "in `fixed_overrides` for the phases that need them" in str(refused.value.remediation)

    with pytest.raises(StudyFingerprintMismatchError, match="1 -> <absent>") as removed:
        run_experiment(experiment.model_copy(update={"trainer_config": {}}))
    assert str(removed.value.remediation).endswith(f"or {FRESH_STUDY}.")


@pytest.mark.integration
def test_a_changed_gpu_count_recommends_renaming_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Renaming after a GPU-count change keeps independent results and can change a child's input."""
    monkeypatch.setattr("phasesweep.runtime.gpu.sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: ["0", "1"])
    trainer = write_trainer(
        tmp_path,
        """
        import os

        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        score = -args.x if devices == "0,1" else args.x
        print(f"x={score}")
        """,
        arguments=('"--x", type=int, default=0',),
        parse_known=True,
    )
    parent = Phase(
        name="parent",
        n_trials=2,
        gpu_policy="whole_node",
        gpu_ids=[0],
        sampler=Sampler(type="grid"),
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )
    child = Phase(
        name="child", n_trials=1, gpu_policy="none", inherits=["parent"], fixed_overrides={"y": 1}
    )
    sibling = Phase(name="sibling", n_trials=1, gpu_policy="none", fixed_overrides={"y": 2})
    original = make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[sibling, parent, child]
    )
    first = run_experiment(original)

    more_gpus = parent.model_copy(update={"gpu_ids": [0, 1]})
    changed = original.model_copy(update={"phases": [sibling, more_gpus, child]})
    with pytest.raises(
        StudyFingerprintMismatchError, match=r"phase\.whole_node_device_count: 1 -> 2"
    ) as refused:
        run_experiment(changed)

    renamed = more_gpus.model_copy(update={"name": "larger"})
    inheriting = child.model_copy(update={"inherits": [renamed.name]})
    resumed = run_experiment(original.model_copy(update={"phases": [sibling, renamed, inheriting]}))

    assert resumed["sibling"].attempt_id == first["sibling"].attempt_id
    assert len(phase_trials(original, "sibling")) == 1
    assert first["parent"].effective_overrides["x"] == 0
    assert resumed["larger"].effective_overrides["x"] == 1
    assert resumed["child"].effective_overrides["x"] == 1
    assert resumed["child"].attempt_id != first["child"].attempt_id
    step = str(refused.value.remediation)
    assert "give the phase a new `name`" in step
    assert "`inherits`" in step
    assert FRESH_STUDY not in step


@pytest.mark.integration
def test_a_target_below_the_finished_trials_keeps_them_and_launches_nothing(tmp_path: Path) -> None:
    """Lowering n_trials below the finished trials trains nothing, drops no result and selects the same winner, and raising it back trains nothing either."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_param_echo_trainer(tmp_path),
        n_trials=3,
        sampler=Sampler(type="random", seed=0),
    )
    best = run_experiment(experiment)["p"]
    # A winner the lower target would leave out if it kept only the first trial.
    assert best.trial_number == 1

    for n_trials in (1, 3):
        winner = run_experiment(_with_trial_target(experiment, n_trials))["p"]
        assert (winner.trial_number, winner.metric) == (best.trial_number, best.metric)
        assert winner.completion["finished_trials"] == len(phase_trials(experiment)) == 3


@pytest.mark.integration
def test_resuming_matches_numeric_zeros_in_the_trainer_config(tmp_path: Path) -> None:
    """Zero spellings preserve a finished phase and its published winner before any replay."""
    trainer, launches = write_launching_trainer(tmp_path, 'out.write_text(json.dumps({"loss": 1}))')

    def config(value: JsonValue) -> Experiment:
        base = make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            trainer_config={"optimizer": {"lr": value, "schedule": [value]}},
            metric=json_key_metric("loss"),
            n_trials=1,
            gpu_policy="none",
        )
        child = Phase(
            name="q", inherits=["p"], gpu_policy="none", n_trials=1, fixed_overrides={"depth": 2}
        )
        return base.model_copy(update={"phases": [*base.phases, child]})

    winners = run_experiment(config(0))
    for value in (-0.0, 0.0, 0):
        edited = config(value)
        status = experiment_status(edited)["phases"]
        assert isinstance(status, list)
        assert [json_object(phase)["winner_config_matches_current"] for phase in status] == [
            True,
            True,
        ]
        run_experiment(edited, dry_run=True, from_phase="q")
        resumed = run_experiment(edited, from_phase="q")
        assert resumed["p"].attempt_id == winners["p"].attempt_id
        assert resumed["q"].attempt_id == winners["q"].attempt_id
        run_experiment(edited, dry_run=True)
        assert run_experiment(edited)["p"].attempt_id == winners["p"].attempt_id
    for other in (False, 1):
        edited = config(other)
        status = experiment_status(edited)["phases"]
        assert isinstance(status, list)
        assert [json_object(phase)["winner_config_matches_current"] for phase in status] == [
            False,
            False,
        ]
        with pytest.raises(StudyFingerprintMismatchError, match="trainer_config.optimizer.lr"):
            run_experiment(edited, from_phase="q")
        with pytest.raises(StudyFingerprintMismatchError, match="trainer_config.optimizer.lr"):
            run_experiment(edited)
    assert count_launches(launches) == 2


@pytest.mark.integration
def test_a_zero_spelling_can_correct_a_trainer_that_always_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A correction that only respells a zero gets a fresh study when every trainer crashed."""
    trainer, calls = write_launching_trainer(
        tmp_path,
        """
        checkpoint = out.parent / "checkpoint"
        assert not checkpoint.exists()
        if args.y != "0.0":
            checkpoint.write_text("wrong input")
            raise SystemExit("y requires a decimal point")
        out.write_text(json.dumps({"loss": 1}))
        """,
        arguments=('"--out", required=True', '"--y", required=True'),
    )
    broken = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"y": 0},
        metric=json_key_metric("loss"),
        phases=three_cell_grid(),
    )
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
        run_experiment(broken)
    failed = phase_study(broken)
    before = failed.trials
    corrected = broken.model_copy(update={"trainer_config": {"y": 0.0}})
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(corrected, dry_run=True)
    assert most_launches(caplog, "p") == 3
    assert count_launches(calls) == 3

    winner = run_experiment(corrected)["p"]
    assert winner.study_name != failed.study_name
    assert failed.trials == before
    assert run_experiment(corrected)["p"].attempt_id == winner.attempt_id
    assert count_launches(calls) == 6


@pytest.mark.integration
@pytest.mark.parametrize("saved", [False, True], ids=["empty", "checkpoint"])
def test_corrected_training_after_a_crash_and_an_interruption(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, saved: bool
) -> None:
    """An interrupted trial with saved work still binds a study after another trainer crashes."""
    started = tmp_path / "started"
    trainer, calls = write_launching_trainer(
        tmp_path,
        f"""
        checkpoint = out.parent / "checkpoint"
        assert not checkpoint.exists()
        if args.y:
            if launch == 1:
                checkpoint.write_text("bad input")
                raise SystemExit(1)
            if {saved!r}:
                checkpoint.write_text("interrupted training")
            Path({str(started)!r}).write_text(str(checkpoint))
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 1}}))
        """,
    )
    broken = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"y": 1},
        metric=json_key_metric("loss"),
        phases=three_cell_grid(),
    )
    with held_run(tmp_path, write_experiment_config(tmp_path / "exp.yaml", broken)):
        assert count_launches(calls) == 2

    old_study = phase_study(broken)
    original = old_study.trials
    assert [_trial_run_state(row) for row in original] == ["FAIL", "INTERRUPTED"]
    corrected = broken.model_copy(update={"trainer_config": {"y": 0}})
    if saved:
        for dry_run in (True, False):
            with pytest.raises(StudyFingerprintMismatchError, match="trainer_config.y"):
                run_experiment(corrected, dry_run=dry_run)
        checkpoint = Path(started.read_text(encoding="utf-8"))
        assert checkpoint.read_text(encoding="utf-8") == "interrupted training"
        assert count_launches(calls) == 2
    else:
        with caplog.at_level(logging.INFO, logger="phasesweep"):
            run_experiment(corrected, dry_run=True)
        assert most_launches(caplog, "p") == 3
        assert count_launches(calls) == 2
        winner = run_experiment(corrected)["p"]
        assert winner.study_name != old_study.study_name
        assert count_launches(calls) == 5
    assert old_study.trials == original


@pytest.mark.integration
def test_a_base_value_every_trial_overrides_is_outside_the_study_identity(tmp_path: Path) -> None:
    """A trainer_config value a phase searches or inherits in every trial reaches none of its trials, so editing it continues every study and keeps the published result current; a base value a trial receives still refuses."""
    original = _two_phase_experiment(
        tmp_path, trainer_config={"model": {"depth": 2, "width": 8}, "lr": 0.01}
    )
    first = run_experiment(original)
    edited = original.model_copy(
        update={"trainer_config": {"model": {"depth": 3, "width": 8}, "lr": 0.01}}
    )

    assert run_experiment(edited) == first
    assert [len(phase_study(edited, name).trials) for name in ("arch", "lr")] == [1, 1]
    assert _experiment_semantic_fingerprint(edited) == _experiment_semantic_fingerprint(original)
    received = original.model_copy(
        update={"trainer_config": {"model": {"depth": 2, "width": 8}, "lr": 0.5}}
    )
    with pytest.raises(StudyFingerprintMismatchError, match=r"trainer_config\.lr: 0\.01 -> 0\.5"):
        run_experiment(received)


@pytest.mark.integration
def test_moving_a_nested_override_does_not_hide_a_dropped_sibling(tmp_path: Path) -> None:
    """Only the moved key leaves the identity when a phase starts supplying it."""
    original = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        n_trials=1,
        trainer_config={"optimizer": {"lr": 0.1, "weight_decay": 0.01}},
    )
    winner = run_experiment(original)["p"]
    phase = original.phases[0].model_copy(update={"fixed_overrides": {"optimizer.lr": 0.1}})
    dropped = original.model_copy(update={"phases": [phase], "trainer_config": {}})
    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match="weight_decay"):
            run_experiment(dropped, dry_run=dry_run)
    retained = dropped.model_copy(update={"trainer_config": {"optimizer": {"weight_decay": 0.01}}})
    assert run_experiment(retained)["p"].attempt_id == winner.attempt_id


def test_a_mapping_at_two_trainer_config_positions_is_held_as_two_copies(tmp_path: Path) -> None:
    """Editing a mapping that a YAML alias places at two keys, one of them searched, changes the study identity, and an override of the searched path leaves the other position at its base value in the trainer input."""

    def aliased(lr: float) -> Experiment:
        return load_experiment(
            write_yaml(
                tmp_path,
                f"""
                experiment: aliased
                trial_command: "train --config {{config_path}}"
                trainer_config:
                  optimizer: &opt {{lr: {lr}, weight_decay: 0.1}}
                  ema_optimizer: *opt
                metric:
                  extractor: {{type: log_regex, pattern: "loss=(?P<value>.*)"}}
                phases:
                  - name: p
                    n_trials: 1
                    search_space:
                      optimizer.lr: {{type: float, low: 0.0001, high: 0.01, log: true}}
                """,
            )
        )

    first, edited = aliased(0.001), aliased(0.002)

    assert _experiment_semantic_fingerprint(edited) != _experiment_semantic_fingerprint(first)
    composed = compose_trainer_input(
        first.trainer_config, {"optimizer.lr": 0.005}, first.override_format
    )
    assert isinstance(composed, str)
    assert yaml.safe_load(composed) == {
        "optimizer": {"lr": 0.005, "weight_decay": 0.1},
        "ema_optimizer": {"lr": 0.001, "weight_decay": 0.1},
    }


@pytest.mark.integration
def test_second_workdir_is_rejected_and_leaves_the_bound_root_untouched(tmp_path: Path) -> None:
    """A changed ``workdir`` over the same journal is refused with both roots, and claims neither the new tree nor the studies."""
    bound = _two_phase_experiment(tmp_path)
    run_experiment(bound)
    bound_root = _experiment_dir(bound)
    before = tree_snapshot(bound_root)
    moved = bound.model_copy(update={"workdir": str(tmp_path / "runs_b")})

    with pytest.raises(ArtifactRootConflictError) as refused:
        run_experiment(moved)

    assert str(bound_root) in str(refused.value)
    assert str(_experiment_dir(moved)) in str(refused.value)
    assert tree_snapshot(bound_root) == before
    for phase in bound.phases:
        assert phase_study(bound, phase.name).user_attrs[ARTIFACT_ROOT_ATTR] == str(bound_root)


def test_persistent_bound_root_rejects_an_in_memory_configuration(tmp_path: Path) -> None:
    """A tree with a journal refuses ``storage: null``, which would train every finished trial again."""
    materialized = materialize("current-journal", tmp_path, mode="tree")

    with pytest.raises(ArtifactRootConflictError, match="created with a different storage ledger"):
        run_experiment(materialized.experiment.model_copy(update={"storage": None}))

    assert materialized.unchanged()


@pytest.mark.integration
def test_from_phase_rejects_stale_parent_winner(tmp_path: Path) -> None:
    """With no ledger to compare, a skipped parent whose search space changed still refuses its published winner."""
    run_experiment(_two_phase_experiment(tmp_path, persistent=False))

    with pytest.raises(ResumeSelectionChangedError, match="different config"):
        run_experiment(
            _two_phase_experiment(tmp_path, persistent=False, depth_high=16), from_phase="lr"
        )


@pytest.mark.integration
def test_from_phase_keeps_a_skipped_winner_whose_passthrough_values_changed(
    tmp_path: Path,
) -> None:
    """``TMPDIR`` and listed pass-through names stay out of the phase fingerprint even when ``env`` sets them, so new values keep the skipped parent's winner."""
    experiment = _two_phase_experiment(tmp_path).model_copy(
        update={
            "env": {"TMPDIR": str(tmp_path), "PS_PROXY": "first", "MODE": "train"},
            "execution": ExecutionContext(passthrough_env=["PS_PROXY"]),
        }
    )
    published = run_experiment(experiment)
    env = {**experiment.env, "TMPDIR": str(tmp_path / "runs"), "PS_PROXY": "second"}

    resumed = run_experiment(experiment.model_copy(update={"env": env}), from_phase="lr")

    assert resumed["arch"] == published["arch"]


@pytest.mark.integration
@pytest.mark.parametrize("setting", ["trial_command", "env", "trainer_config"])
def test_corrected_training_after_every_trainer_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, setting: str
) -> None:
    """Correcting a failed launch trains the grid in fresh directories and leaves replay no work."""
    trainer, calls = write_launching_trainer(
        tmp_path,
        """
        checkpoint = out.parent / "checkpoint"
        assert not checkpoint.exists()
        if args.y or os.environ["MODE"] == "wrong":
            checkpoint.write_text("wrong input")
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": 1}))
        """,
    )
    corrected = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=json_key_metric("loss"),
        phases=three_cell_grid(),
        env={"MODE": "train"},
        trainer_config={"y": 0},
    )
    wrong = {
        "trial_command": corrected.trial_command.replace(str(trainer), str(tmp_path / "trian.py")),
        "env": {"MODE": "wrong"},
        "trainer_config": {"y": 1},
    }
    broken = corrected.model_copy(update={setting: wrong[setting]})
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed") as failure:
        run_experiment(broken)
    assert "fixed_overrides" in str(failure.value)
    assert "run --dry-run before raising n_trials" in str(failure.value)
    assert "A fresh study needs no increase" in str(failure.value)
    failed = phase_study(broken)
    original = failed.trials
    before = count_launches(calls)
    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(corrected, dry_run=True)
    assert most_launches(caplog, "p") == 3
    assert count_launches(calls) == before

    winner = run_experiment(corrected)["p"]
    assert winner.metric == 1
    assert winner.study_name != failed.study_name
    assert failed.trials == original
    assert run_experiment(corrected)["p"].attempt_id == winner.attempt_id
    # A matching failed study cannot authorize leaving the corrected results behind.
    expanded = broken.phases[0].model_copy(
        update={
            "n_trials": 4,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 4, 8])},
        }
    )
    with pytest.raises(StudyFingerprintMismatchError, match=f"Changed: {setting}"):
        run_experiment(broken.model_copy(update={"phases": [expanded]}), dry_run=True)
    assert count_launches(calls) == before + 3


@pytest.mark.integration
@pytest.mark.parametrize("scored", [True, False])
def test_a_finished_trainer_protects_the_study_after_other_launches_fail(
    tmp_path: Path, scored: bool
) -> None:
    """A successful exit binds the command even when the result needs a corrected reading."""
    trainer, calls = write_launching_trainer(
        tmp_path,
        """
        if launch > 1:
            raise SystemExit(1)
        out.write_text('{"loss": 1}')
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=json_key_metric("loss" if scored else "missing"),
        phases=three_cell_grid(),
    )
    if scored:
        run_experiment(experiment)
    else:
        with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
            run_experiment(experiment)
    corrected = experiment.model_copy(update={"trial_command": "echo x=2 {overrides}"})
    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match="Changed: trial_command"):
            run_experiment(corrected, dry_run=dry_run)
    assert count_launches(calls) == len(phase_trials(experiment)) == 3


@pytest.mark.integration
def test_zero_trial_crash_after_target_record_does_not_poison_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that stopped before its first trial, as while waiting for a GPU, binds the study to nothing, so a corrected command continues under the same name."""

    def stop_before_the_first_trial(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("stopped before the first trial")

    experiment = make_experiment(
        persistent=tmp_path, trial_command="false {overrides}", n_trials=1, gpu_policy="none"
    )
    with monkeypatch.context() as patched:
        patched.setattr(
            "phasesweep.engine.phase._record_allocation_context", stop_before_the_first_trial
        )
        with pytest.raises(RuntimeError, match="stopped before the first trial"):
            run_experiment(experiment)
    study = addressed_phase_study(experiment)
    assert (study.user_attrs[TRIAL_TARGET_ATTR], study.trials) == (1, [])

    corrected = experiment.model_copy(update={"trial_command": "echo {overrides} x=1.0"})
    assert run_experiment(corrected)["p"].metric == 1.0
