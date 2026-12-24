"""Phase fingerprinting and --from-phase verification. Run-control fields are excluded so top-ups stay compatible; semantic fields are hashed in so changes invalidate the study."""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import Callable
from pathlib import Path

import optuna
import pytest
import yaml

from phasesweep import load_experiment, run_experiment
from phasesweep.config.common import TrainerValues
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import FloatParam, IntParam, Sampler
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    ResumeSelectionChangedError,
    RunRequestError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    TrialTargetRefusedError,
)
from phasesweep.engine.fingerprints import _experiment_semantic_fingerprint, _phase_fingerprint
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.locking import EXPERIMENT_LOCK_FILENAME
from phasesweep.engine.paths import (
    _artifact_root_binding_path,
    _experiment_dir,
    _generation_path,
    _generation_record_path,
    _generation_summary_path,
    _generation_winner_path,
    _last_successful_generation_path,
)
from phasesweep.engine.state import (
    ARTIFACT_ROOT_ATTR,
    STUDY_SCHEMA_ATTR,
    TRAINER_ENV_ATTR,
    TRIAL_TARGET_ATTR,
    Winner,
)
from phasesweep.errors import (
    FRESH_STUDY,
    NEW_PHASE,
    OperatorAction,
    ProcessCleanupUncertainError,
    changed_variables_step,
    restore_or_new_study,
)
from phasesweep.formats import (
    STUDY_SCHEMA_VERSION,
)
from phasesweep.runtime.commands import compose_trainer_input
from phasesweep.runtime.files import (
    file_url_path,
)
from phasesweep.runtime.json import JsonValue
from tests.conftest import (
    ClockFactory,
    add_synthetic_trial,
    addressed_phase_study,
    drop_artifact_root_binding,
    make_experiment,
    phase_study,
    read_status,
    study_name,
    write_constant_trainer,
    write_trainer,
    write_yaml,
)
from tests.ledger_fixtures import materialize, published_generation_id, tree_snapshot

_JOURNAL_SET_TRIAL_USER_ATTR = 8


def _drop_trial_user_attr_records(storage: str, key: str) -> None:
    """Rewrite a journal ledger, dropping every trial user-attribute record for ``key``.

    The journal equivalent of ``DELETE FROM trial_user_attributes WHERE key = ?``:
    every trial in the ledger loses the attribute, not just one study's.

    :param str storage: ``journal:///`` storage URL for the ledger.
    :param str key: Trial user-attribute key to drop everywhere it is set.
    """
    ledger = Path(file_url_path(storage))
    records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
    kept = [
        record
        for record in records
        if not (
            record.get("op_code") == _JOURNAL_SET_TRIAL_USER_ATTR
            and key in record.get("user_attr", {})
        )
    ]
    if len(kept) == len(records):
        raise RuntimeError(f"no trial user-attribute record found for key {key!r}")
    body = "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in kept)
    ledger.write_text(body, encoding="utf-8")


def _two_phase_experiment(
    *,
    workdir: Path,
    trainer: Path,
    arch_low: int = 1,
    arch_high: int = 4,
    arch_n_trials: int = 1,
    arch_fixed_overrides: dict | None = None,
    storage: str | None = None,
) -> Experiment:
    """Build an arch -> lr two-phase experiment for from-phase tests.

    Each phase has a search space, so trial_command validation needs
    ``{overrides}``. The trainer writes a constant ``r.json`` so trials
    actually complete and the experiment produces a saved winner.
    """
    phases = [
        Phase(
            name="arch",
            n_trials=arch_n_trials,
            # Seeded random keeps this helper valid with persistent storage,
            # which rejects an unseeded stochastic sampler.
            sampler=Sampler(type="random", seed=0),
            search_space={"depth": IntParam(type="int", low=arch_low, high=arch_high)},
            fixed_overrides=arch_fixed_overrides or {},
        ),
        Phase(
            name="lr",
            inherits=["arch"],
            n_trials=1,
            sampler=Sampler(type="random", seed=1),
            search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-3, log=True)},
        ),
    ]
    return make_experiment(workdir=workdir, storage=storage, trainer=trainer, phases=phases)


@pytest.mark.integration
def test_late_child_fingerprint_failure_preserves_last_successful_results(
    tmp_path: Path,
) -> None:
    """A child mismatch after phase one replays cannot publish a mixed result view."""
    trainer = write_constant_trainer(tmp_path)
    experiment = _two_phase_experiment(
        workdir=tmp_path / "runs",
        trainer=trainer,
        storage=f"journal:///{tmp_path / 'studies.journal'}",
    )
    run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    protected_paths = [
        _generation_summary_path(experiment, generation_id),
        _generation_path(experiment),
        _last_successful_generation_path(experiment),
        *(
            _generation_winner_path(experiment, generation_id, phase.name)
            for phase in experiment.phases
        ),
    ]
    before = {path: path.read_bytes() for path in protected_paths}
    generations = _experiment_dir(experiment) / "generations"
    generations_before = set(generations.iterdir())
    changed_child = experiment.phases[1].model_copy(
        update={"search_space": {"lr": IntParam(type="int", low=1, high=5)}}
    )
    changed = experiment.model_copy(update={"phases": [experiment.phases[0], changed_child]})

    with pytest.raises(RuntimeError, match="different config"):
        run_experiment(changed)

    assert {path: path.read_bytes() for path in protected_paths} == before
    assert set(generations.iterdir()) == generations_before


def _with_trial_target(experiment: Experiment, n_trials: int) -> Experiment:
    phase = experiment.phases[0].model_copy(update={"n_trials": n_trials})
    return experiment.model_copy(update={"phases": [phase]})


def _environment_cohort_experiment(
    tmp_path: Path,
    trainer: Path,
    execution: ExecutionContext,
) -> Experiment:
    return make_experiment(persistent=tmp_path, trainer=trainer, execution=execution, n_trials=1)


@pytest.mark.integration
def test_changed_semantic_inherited_value_rejects_topup_before_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = write_constant_trainer(tmp_path)
    experiment = _environment_cohort_experiment(
        tmp_path,
        trainer,
        ExecutionContext(inherit_env=["PHASESWEEP_DATASET_REV"]),
    )
    monkeypatch.setenv("PHASESWEEP_DATASET_REV", "revision-a")
    run_experiment(experiment)

    monkeypatch.setenv("PHASESWEEP_DATASET_REV", "revision-b")
    with pytest.raises(StudyFingerprintMismatchError, match="under another trainer environment"):
        run_experiment(_with_trial_target(experiment, 2))

    study = addressed_phase_study(experiment)
    assert [trial.number for trial in study.get_trials(deepcopy=False)] == [0]


@pytest.mark.integration
def test_replay_under_changed_environment_warns_about_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A no-op replay allocates nothing, so only the drift warning names the change."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    caplog.set_level(logging.WARNING, logger="phasesweep")
    trainer = write_constant_trainer(tmp_path)
    experiment = _environment_cohort_experiment(
        tmp_path, trainer, ExecutionContext(inherit_env=["PHASESWEEP_DATASET_REV"])
    )
    monkeypatch.setenv("PHASESWEEP_DATASET_REV", "revision-a")
    run_experiment(experiment)
    assert not [r for r in caplog.records if "reused winner" in r.getMessage()]

    monkeypatch.setenv("PHASESWEEP_DATASET_REV", "revision-b")
    run_experiment(experiment)

    assert len([r for r in caplog.records if "reused winner" in r.getMessage()]) == 1


@pytest.mark.integration
def test_passthrough_token_rotation_resumes_persistent_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = write_constant_trainer(tmp_path)
    experiment = _environment_cohort_experiment(
        tmp_path,
        trainer,
        ExecutionContext(inherit_env="none", passthrough_env=["WANDB_API_KEY"]),
    )
    monkeypatch.setenv("WANDB_API_KEY", "first-secret")
    run_experiment(experiment)

    monkeypatch.setenv("WANDB_API_KEY", "rotated-secret")
    run_experiment(_with_trial_target(experiment, 2))

    study = addressed_phase_study(experiment)
    assert [trial.number for trial in study.get_trials(deepcopy=False)] == [0, 1]


@pytest.mark.parametrize(
    ("later", "step"),
    [([{}], FRESH_STUDY), ([{}, {"steps": 5}], FRESH_STUDY), ([{"steps": 5}], NEW_PHASE)],
    ids=["read-by-all", "read-by-two-of-three", "read-by-one"],
)
def test_a_changed_trainer_value_names_what_trains_again(
    tmp_path: Path, later: list[TrainerValues], step: str
) -> None:
    """Each phase that reads the value would be refused in turn, so a new experiment trains them in one run. When only the refused phase reads it, renaming that phase keeps the others' trials."""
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

    assert str(refused.value.remediation).endswith(f"or {step}.")


@pytest.mark.integration
def test_a_changed_configured_credential_is_named_without_its_values(tmp_path: Path) -> None:
    """A changed-config refusal names an ``env`` entry that looks like a credential, hiding both values. Following its step continues the study."""
    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, env={"PS_API_KEY": "first-made-up-key"}, n_trials=1
    )
    run_experiment(experiment)
    rotated = experiment.model_copy(update={"env": {"PS_API_KEY": "second-made-up-key"}})

    with pytest.raises(StudyFingerprintMismatchError) as caught:
        run_experiment(_with_trial_target(rotated, 2))

    message = str(caught.value)
    assert "Changed: env.PS_API_KEY: <hidden> -> <hidden>." in message
    assert "made-up-key" not in message
    assert caught.value.remediation == changed_variables_step(FRESH_STUDY)

    listed = ExecutionContext(passthrough_env=["PS_API_KEY"])
    run_experiment(_with_trial_target(rotated.model_copy(update={"execution": listed}), 2))
    assert len(addressed_phase_study(experiment).trials) == 2


@pytest.mark.integration
def test_populated_study_without_environment_identity_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = write_constant_trainer(tmp_path)
    experiment = _environment_cohort_experiment(
        tmp_path,
        trainer,
        ExecutionContext(inherit_env=["PHASESWEEP_DATASET_REV"]),
    )
    monkeypatch.setenv("PHASESWEEP_DATASET_REV", "revision-a")
    run_experiment(experiment)
    assert experiment.storage is not None
    _drop_trial_user_attr_records(experiment.storage, TRAINER_ENV_ATTR)

    with pytest.raises(StudySchemaMismatchError, match="holds records this PhaseSweep cannot use"):
        run_experiment(_with_trial_target(experiment, 2))

    study = addressed_phase_study(experiment)
    assert [trial.number for trial in study.get_trials(deepcopy=False)] == [0]


@pytest.mark.integration
def test_a_target_below_the_finished_trials_is_refused_with_their_count(tmp_path: Path) -> None:
    """A target below the trials already finished is refused, naming how many finished."""
    trainer = write_constant_trainer(tmp_path)
    storage = f"journal:///{tmp_path / 'studies.journal'}"
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, n_trials=3, sampler=Sampler(type="random", seed=0)
    )
    winners = run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    winner_path = _generation_winner_path(experiment, generation_id, "p")
    winner_before = winner_path.read_bytes()

    lowered = _with_trial_target(experiment, 1)
    with pytest.raises(TrialTargetRefusedError) as refused:
        run_experiment(lowered)
    assert (
        str(refused.value)
        == "Phase 'p' already has 3 finished trials; the config requests n_trials=1."
    )
    assert refused.value.remediation is None

    study = optuna.load_study(study_name=study_name(experiment), storage=_resolve_storage(storage))
    assert len(study.trials) == 3
    assert winners["p"].completion["finished_trials"] == 3
    assert winner_path.read_bytes() == winner_before


@pytest.mark.integration
def test_a_target_lowered_after_an_interruption_runs_only_the_rest(tmp_path: Path) -> None:
    """A launch records its n_trials before any trial finishes, so after an interruption a lower target that still covers the finished trials continues the study."""
    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, n_trials=3, sampler=Sampler(type="random", seed=0)
    )
    run_experiment(experiment)
    # A launch toward six trials interrupted after the third leaves this record.
    addressed_phase_study(experiment).set_user_attr(TRIAL_TARGET_ATTR, 6)

    winners = run_experiment(_with_trial_target(experiment, 4))

    assert len(addressed_phase_study(experiment).get_trials(deepcopy=False)) == 4
    assert winners["p"].completion["finished_trials"] == 4


@pytest.mark.integration
def test_a_base_value_every_trial_overrides_is_outside_the_study_identity(tmp_path: Path) -> None:
    """A trainer_config value a phase searches or inherits in every trial reaches none of its trials, so editing it continues every study and keeps the published result current; a base value a trial receives still refuses."""
    trainer = write_constant_trainer(tmp_path)

    def experiment(trainer_config: dict[str, JsonValue]) -> Experiment:
        phases = [
            Phase(
                name="arch",
                n_trials=1,
                sampler=Sampler(type="random", seed=0),
                search_space={"model.depth": IntParam(type="int", low=1, high=4)},
            ),
            Phase(
                name="lr",
                n_trials=1,
                inherits=["arch"],
                sampler=Sampler(type="random", seed=1),
                search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-3, log=True)},
            ),
        ]
        return make_experiment(
            persistent=tmp_path, trainer=trainer, trainer_config=trainer_config, phases=phases
        )

    original = experiment({"model": {"depth": 2, "width": 8}, "lr": 0.01})
    first = run_experiment(original)
    edited = experiment({"model": {"depth": 3, "width": 8}, "lr": 0.01})

    assert run_experiment(edited) == first
    assert [len(phase_study(edited, name).trials) for name in ("arch", "lr")] == [1, 1]
    assert _experiment_semantic_fingerprint(edited) == _experiment_semantic_fingerprint(original)
    with pytest.raises(StudyFingerprintMismatchError) as refused:
        run_experiment(experiment({"model": {"depth": 2, "width": 8}, "lr": 0.5}))
    assert "Changed: trainer_config.lr: 0.01 -> 0.5." in str(refused.value)


_ALIASED_OPTIMIZER = """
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
    """


def _yaml_aliased_optimizer(tmp_path: Path, lr: float) -> Experiment:
    """Load an experiment whose ``ema_optimizer`` is a YAML alias of ``optimizer``.

    :param Path tmp_path: Directory for the config file.
    :param float lr: The anchored learning rate.
    :return Experiment: The loaded experiment.
    """
    return load_experiment(write_yaml(tmp_path, _ALIASED_OPTIMIZER.format(lr=lr)))


def _python_shared_optimizer(tmp_path: Path, lr: float) -> Experiment:
    """Build the same experiment in Python, with one dict at both keys.

    :param Path tmp_path: Unused; the YAML builder's directory.
    :param float lr: The shared dict's learning rate.
    :return Experiment: The constructed experiment.
    """
    optimizer: dict[str, JsonValue] = {"lr": lr, "weight_decay": 0.1}
    return make_experiment(
        trial_command="train --config {config_path}",
        override_format="yaml_file",
        trainer_config={"optimizer": optimizer, "ema_optimizer": optimizer},
        phases=[
            Phase(
                name="p",
                n_trials=1,
                search_space={
                    "optimizer.lr": FloatParam(type="float", low=0.0001, high=0.01, log=True)
                },
            )
        ],
    )


@pytest.mark.parametrize(
    "build", [_yaml_aliased_optimizer, _python_shared_optimizer], ids=["yaml_alias", "python_dict"]
)
def test_a_mapping_at_two_trainer_config_positions_is_held_as_two_copies(
    tmp_path: Path, build: Callable[[Path, float], Experiment]
) -> None:
    """Editing a mapping that a YAML alias or a Python caller places at two keys, one of them searched, changes the study identity, and an override of the searched path leaves the other position at its base value in the trainer input."""
    first, edited = (build(tmp_path, lr) for lr in (0.001, 0.002))

    assert _phase_fingerprint(edited, edited.phases[0], {}) != _phase_fingerprint(
        first, first.phases[0], {}
    )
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
    """One persistent study cannot back two publication roots."""
    trainer = write_constant_trainer(tmp_path)
    storage = f"journal:///{tmp_path / 'studies.journal'}"
    bound = _two_phase_experiment(workdir=tmp_path / "runs_a", trainer=trainer, storage=storage)
    run_experiment(bound)
    bound_root = _experiment_dir(bound)
    before = tree_snapshot(bound_root)
    # More than the root itself, so the byte-identity check below is not vacuous.
    assert set(before) > {"."}

    for phase in bound.phases:
        assert phase_study(bound, phase.name).user_attrs[ARTIFACT_ROOT_ATTR] == str(bound_root)

    moved = bound.model_copy(update={"workdir": str(tmp_path / "runs_b")})
    with pytest.raises(ArtifactRootConflictError) as excinfo:
        run_experiment(moved)

    assert type(excinfo.value) is ArtifactRootConflictError
    assert (
        f"ran in artifact root {str(bound_root)!r}, but this config uses "
        f"{str(_experiment_dir(moved))!r}."
    ) in str(excinfo.value)
    assert excinfo.value.action is OperatorAction.FIX_CONFIG
    assert excinfo.value.remediation == restore_or_new_study("the `workdir`")
    assert tree_snapshot(bound_root) == before
    for phase in bound.phases:
        assert phase_study(bound, phase.name).user_attrs[ARTIFACT_ROOT_ATTR] == str(bound_root)


@pytest.mark.integration
def test_retargeted_experiment_symlink_is_rejected_before_claim(
    tmp_path: Path,
) -> None:
    """A stable configured spelling does not hide a different physical root."""
    trainer = write_constant_trainer(tmp_path)
    original_parent = tmp_path / "original"
    workdir = tmp_path / "runs"
    original_root = original_parent / "t"
    retargeted_root = tmp_path / "physical-b"
    original_parent.mkdir()
    workdir.mkdir()
    retargeted_root.mkdir()
    owner = make_experiment(
        persistent=tmp_path, workdir=original_parent, trainer=trainer, n_trials=1
    )
    run_experiment(owner)
    original_binding = _artifact_root_binding_path(owner).read_bytes()

    experiment_link = workdir / "t"
    experiment_link.symlink_to(original_root, target_is_directory=True)
    experiment_link.unlink()
    experiment_link.symlink_to(retargeted_root, target_is_directory=True)
    retargeted = owner.model_copy(update={"workdir": str(workdir)})
    with pytest.raises(ArtifactRootConflictError, match="ran in artifact root"):
        run_experiment(retargeted)

    # The refused run's lock is all it leaves in the root the link now names.
    assert sorted(path.name for path in retargeted_root.iterdir()) == [EXPERIMENT_LOCK_FILENAME]
    assert (original_root / "artifact_root_binding.json").read_bytes() == original_binding


def test_populated_unbound_study_requires_fresh_state(tmp_path: Path) -> None:
    """A populated but unmarked study is refused without mutation."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    experiment = materialized.experiment
    storage = experiment.storage
    name = study_name(experiment)
    drop_artifact_root_binding(storage, name)

    with pytest.raises(ArtifactRootConflictError) as excinfo:
        run_experiment(experiment)

    message = str(excinfo.value)
    assert "holds records this PhaseSweep cannot use" in message
    assert excinfo.value.action is OperatorAction.FRESH_NAMESPACE
    assert (
        ARTIFACT_ROOT_ATTR
        not in optuna.load_study(study_name=name, storage=_resolve_storage(storage)).user_attrs
    )
    # The refusal is not allowed to cost the tree its existing publication.
    assert published_generation_id(experiment) is not None


def _unbound_two_phase_studies(
    experiment: Experiment,
    storage: str,
    *,
    bound_root: str,
    arch_trials: int,
) -> None:
    """Create the ``arch``/``lr`` studies with a deliberate mixed binding state.

    ``arch`` is left unbound (optionally populated) and ``lr`` is bound to
    ``bound_root``, so an invocation offering a third root finds one claimable
    study before the one that refuses it.

    :param Experiment experiment: Two-phase experiment naming the studies.
    :param str storage: Persistent storage URL both studies live in.
    :param str bound_root: Artifact root recorded on the ``lr`` study.
    :param int arch_trials: COMPLETE trials to seed into the ``arch`` study.
    """
    resolved = _resolve_storage(storage)
    arch = optuna.create_study(
        study_name=study_name(experiment, "arch"), storage=resolved, direction="minimize"
    )
    arch.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    for _ in range(arch_trials):
        add_synthetic_trial(arch, value=0.5, state=optuna.trial.TrialState.COMPLETE)
    lr = optuna.create_study(
        study_name=study_name(experiment, "lr", {"depth": 1}),
        storage=resolved,
        direction="minimize",
    )
    lr.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    lr.set_user_attr(ARTIFACT_ROOT_ATTR, bound_root)


@pytest.mark.parametrize("arch_trials", [0, 1])
def test_refused_multi_phase_binding_claims_nothing(tmp_path: Path, arch_trials: int) -> None:
    """A refused run must not leave an earlier phase bound to the rejected root.

    Claiming inside the check loop would bind every phase examined before the
    conflicting one, leaving a binding pointing at a tree the operator was told
    nothing happened to.
    """
    trainer = write_constant_trainer(tmp_path)
    storage = f"journal:///{tmp_path / 'studies.journal'}"
    bound = _two_phase_experiment(workdir=tmp_path / "runs_a", trainer=trainer, storage=storage)
    offered = _two_phase_experiment(workdir=tmp_path / "runs_b", trainer=trainer, storage=storage)
    _unbound_two_phase_studies(
        bound, storage, bound_root=str(_experiment_dir(bound)), arch_trials=arch_trials
    )

    with pytest.raises(ArtifactRootConflictError):
        run_experiment(offered)

    arch = phase_study(bound, "arch")
    lr = phase_study(bound, "lr")
    assert ARTIFACT_ROOT_ATTR not in arch.user_attrs
    assert lr.user_attrs[ARTIFACT_ROOT_ATTR] == str(_experiment_dir(bound))


@pytest.mark.integration
def test_ledger_loss_during_execution_preserves_cleanup_uncertainty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing study is only a static refusal when execution has not started."""
    import phasesweep.engine.run as engine_run

    trainer = write_constant_trainer(tmp_path)
    ledger = tmp_path / "studies.journal"
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=1)
    run_experiment(experiment)
    published = published_generation_id(experiment)

    def lose_ledger(*_args: object, generation: InvocationGeneration, **_kwargs: object) -> None:
        generation.claim()
        ledger.unlink()
        raise RuntimeError("execution failed after the ledger disappeared")

    monkeypatch.setattr(engine_run, "_run_experiment_inner", lose_ledger)
    reports = []
    with pytest.raises(ProcessCleanupUncertainError) as excinfo:
        run_experiment(experiment, terminal_callback=reports.append)
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert reports[0].cleanup_confirmed is False
    assert published_generation_id(experiment) == published


def test_persistent_bound_root_rejects_an_in_memory_configuration(tmp_path: Path) -> None:
    """A durable publication tree cannot be reused with an ephemeral ledger."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    owner = materialized.experiment
    status_before = read_status(owner)

    offered = owner.model_copy(update={"storage": None})
    with pytest.raises(
        ArtifactRootConflictError, match="created with a different storage ledger"
    ) as excinfo:
        run_experiment(offered)
    assert str(excinfo.value).endswith("than this config names.")
    with pytest.raises(
        ArtifactRootConflictError, match="created with a different storage ledger"
    ) as excinfo:
        read_status(offered)
    assert str(excinfo.value).endswith("than this config names.")

    assert materialized.unchanged()
    assert read_status(owner) == status_before


@pytest.mark.integration
def test_generation_id_reuse_is_rejected_without_overwriting_history(tmp_path: Path) -> None:
    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=1)
    generation_id = "fixed-generation"
    run_experiment(experiment, generation_id=generation_id)
    protected = [
        _generation_record_path(experiment, generation_id),
        _generation_summary_path(experiment, generation_id),
        _generation_winner_path(experiment, generation_id, "p"),
    ]
    before = {path: path.read_bytes() for path in protected}

    with pytest.raises(RunRequestError, match=f"Generation id '{generation_id}' already exists"):
        run_experiment(experiment, generation_id=generation_id)

    assert {path: path.read_bytes() for path in protected} == before
    study = addressed_phase_study(experiment)
    assert len(study.trials) == 1


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            {"arch_low": 1, "arch_high": 4},
            {"arch_low": 12, "arch_high": 16},
            id="search-space",
        ),
        pytest.param(
            {"arch_fixed_overrides": {"width": 64}},
            {"arch_fixed_overrides": {"width": 128}},
            id="fixed-overrides",
        ),
    ],
)
@pytest.mark.integration
def test_from_phase_rejects_stale_parent_winner(
    tmp_path: Path,
    before: dict[str, object],
    after: dict[str, object],
) -> None:
    """Changing a skipped parent's semantics must invalidate its winner."""
    trainer = write_constant_trainer(tmp_path)
    workdir = tmp_path / "runs"
    exp_v1 = _two_phase_experiment(workdir=workdir, trainer=trainer, **before)
    run_experiment(exp_v1)

    exp_v2 = _two_phase_experiment(workdir=workdir, trainer=trainer, **after)
    with pytest.raises(ResumeSelectionChangedError, match="different config") as excinfo:
        run_experiment(exp_v2, from_phase="lr")
    assert excinfo.value.action is OperatorAction.FIX_CONFIG
    assert excinfo.value.remediation == (
        "Run with `--from-phase arch`; with `storage: null` it trains again."
    )


@pytest.mark.integration
def test_from_phase_keeps_a_skipped_winner_whose_passthrough_values_changed(
    tmp_path: Path,
) -> None:
    """``TMPDIR`` and listed pass-through names stay out of the phase fingerprint even when ``env`` sets them, so new values keep the skipped parent's winner."""
    trainer = write_constant_trainer(tmp_path)
    experiment = _two_phase_experiment(
        workdir=tmp_path / "runs",
        trainer=trainer,
        storage=f"journal:///{tmp_path / 'studies.journal'}",
    ).model_copy(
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
def test_from_phase_names_the_run_that_keeps_a_winner_after_an_env_name_moves_to_passthrough(
    tmp_path: Path,
) -> None:
    """Moving an ``env`` name to pass-through changes the hash a skipped phase's winner stored, so the refusal names the run from that phase, which keeps its trial and winner."""
    trainer = write_constant_trainer(tmp_path)
    experiment = _two_phase_experiment(
        workdir=tmp_path / "runs",
        trainer=trainer,
        storage=f"journal:///{tmp_path / 'studies.journal'}",
    ).model_copy(update={"env": {"MODE": "train"}})
    published = run_experiment(experiment)
    moved = experiment.model_copy(update={"execution": ExecutionContext(passthrough_env=["MODE"])})

    with pytest.raises(StudyFingerprintMismatchError, match="different config") as refused:
        run_experiment(moved, from_phase="lr")

    assert refused.value.remediation == "Run with `--from-phase arch`."
    rerun = run_experiment(moved, from_phase="arch")
    assert rerun["arch"].attempt_id == published["arch"].attempt_id


@pytest.mark.integration
def test_from_phase_preflight_consumes_run_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manual_clock: ClockFactory,
) -> None:
    trainer = write_constant_trainer(tmp_path)
    storage = f"journal:///{tmp_path / 'studies.journal'}"
    experiment = _two_phase_experiment(
        workdir=tmp_path / "runs",
        trainer=trainer,
        storage=storage,
    )
    run_experiment(experiment)
    resumed = experiment.model_copy(update={"timeout_seconds_per_run": 1.0})

    run_module = importlib.import_module("phasesweep.engine.run")
    resume_ops = importlib.import_module("phasesweep.engine.resume")
    clock = manual_clock(run_module, resume_ops, now=100.0, sleep="noop")
    original_load_winner = resume_ops._load_winner

    def delayed_load_winner(*args: object, **kwargs: object) -> Winner:
        winner = original_load_winner(*args, **kwargs)
        clock.now += 2.0
        return winner

    monkeypatch.setattr(resume_ops, "_load_winner", delayed_load_winner)

    from phasesweep.engine.errors import PhaseTimeoutError

    with pytest.raises(
        PhaseTimeoutError, match="'lr' reached timeout_seconds_per_run=1 before it finished a trial"
    ):
        run_experiment(resumed, from_phase="lr")


@pytest.mark.integration
def test_zero_trial_crash_after_target_record_does_not_poison_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A target attr without any trial is not evidence that the old config ran."""
    import phasesweep.engine.phase as phase_module

    trainer = write_trainer(tmp_path, "print('x=1.0')")
    db = tmp_path / "fp-target.journal"

    def _exp(command: str) -> Experiment:
        return make_experiment(
            experiment="fp_target_poison",
            workdir=tmp_path / "runs",
            storage=f"journal:///{db}",
            trial_command=command,
            n_trials=1,
            gpu_policy="none",
        )

    def crash_after_target_record(study: optuna.Study, **_: str) -> None:
        raise RuntimeError("simulated crash after target record")

    with monkeypatch.context() as ctx:
        ctx.setattr(phase_module, "_record_allocation_context", crash_after_target_record)
        with pytest.raises(RuntimeError, match="simulated crash"):
            run_experiment(_exp("false {overrides}"))

    study = optuna.load_study(
        study_name=study_name(_exp("false {overrides}")),
        storage=_resolve_storage(f"journal:///{db}"),
    )
    assert study.user_attrs[TRIAL_TARGET_ATTR] == 1
    assert study.trials == []

    winners = run_experiment(_exp(f"python {trainer} {{overrides}}"))
    assert winners["p"].metric == pytest.approx(1.0)
