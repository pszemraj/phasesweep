"""A refused environment cohort shows each variable that differs, with both values.

A resume from cron, ssh or tmux composes a different base environment than the shell that started the
study. Each trial records its tracked environment in plain text, so the refusal compares this
invocation with a recorded trial from the other cohort and prints ``TZ`` or ``PATH`` with the old and
the new value. Pass-through names are in neither mapping.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import optuna
import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.cli import _operational_error_text
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.artifacts import _write_trials_csv
from phasesweep.engine.errors import StudyFingerprintMismatchError, TrialTargetRefusedError
from phasesweep.engine.paths import _generation_winner_path, _phase_dir
from phasesweep.engine.selection import NoFeasibleTrialError
from phasesweep.engine.state import TRAINER_ENV_ATTR, TRAINER_ENV_DIGEST_ATTR
from phasesweep.engine.study_policy import (
    _describe_environment_changes,
    _environment_cohort_remediation,
    _validate_environment_cohort,
)
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    TrialExecutionError,
    _environment_identity,
)
from phasesweep.errors import OperatorAction
from phasesweep.evidence.models import WandbSummaryRequiredGate
from phasesweep.tracking.models import MlflowSettings
from tests.conftest import (
    addressed_phase_study,
    make_experiment,
    phase_study,
    stamped_environment_attrs,
    study_with_stamped_environment,
    write_constant_trainer,
)
from tests.ledger_fixtures import published_generation_id

_AMBIENT = {
    "PATH": "/opt/first/bin:/usr/bin",
    "HOME": "/home/alice",
    "LANG": "en_US.UTF-8",
    "USER": "alice",
    "LOGNAME": "alice",
    "TZ": "Europe/Berlin",
}
_NOT_RECORDED = "No trial from the other cohort recorded its environment"
#: The shell's own ``PATH``, which a case that launches a real trainer needs to find ``python``.
_REAL_PATH = os.environ.get("PATH", "")


@pytest.fixture(autouse=True)
def _base_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin every base variable so each case starts from the same shell."""
    for name in ("LC_ALL", "TMPDIR", "HF_HOME", "API_TOKEN", "SHLVL", "OLDPWD"):
        monkeypatch.delenv(name, raising=False)
    for name, value in _AMBIENT.items():
        monkeypatch.setenv(name, value)


def _identity(experiment: Experiment) -> EnvironmentIdentity:
    """Compose the identity phase ``p`` would stamp from the current process environment."""
    return _environment_identity(experiment, "p")


def _refused(study: optuna.Study, current: EnvironmentIdentity) -> StudyFingerprintMismatchError:
    """Return the refusal for ``current`` against ``study``."""
    with pytest.raises(StudyFingerprintMismatchError) as caught:
        _validate_environment_cohort(study, current)
    assert type(caught.value) is StudyFingerprintMismatchError
    assert caught.value.action is OperatorAction.FIX_CONFIG
    assert str(caught.value).startswith(
        f"Study {study.study_name!r} ran its trials under a different trainer environment"
    )
    assert caught.value.remediation is not None
    assert caught.value.remediation not in str(caught.value)
    return caught.value


def _refusal(study: optuna.Study, current: EnvironmentIdentity) -> str:
    """Return the refusal text for ``current`` against ``study``."""
    return str(_refused(study, current))


@pytest.mark.parametrize(
    "initial,changes,inherit_env,expected",
    [
        pytest.param(
            {},
            {"TZ": "Asia/Tokyo"},
            [],
            'environment. Compared with trial 0: TZ "Europe/Berlin" -> "Asia/Tokyo".',
            id="changed-timezone",
        ),
        pytest.param(
            {},
            {"PATH": "/opt/second/bin:/usr/bin"},
            [],
            "Compared with trial 0: PATH: only recorded: /opt/first/bin; only current: "
            "/opt/second/bin.",
            id="changed-path",
        ),
        pytest.param(
            {},
            {"PATH": "/usr/bin:/opt/first/bin"},
            [],
            "Compared with trial 0: PATH: the same entries in another order "
            '(recorded "/opt/first/bin:/usr/bin").',
            id="reordered-path",
        ),
        pytest.param(
            {},
            {"PATH": "/opt/new/bin:/usr/bin:/opt/first/bin"},
            [],
            "Compared with trial 0: PATH: only current: /opt/new/bin; shared entries in another "
            'order (recorded "/opt/first/bin:/usr/bin").',
            id="reordered-and-added-path",
        ),
        pytest.param(
            {},
            {"TZ": "Asia/Tokyo", "PATH": "/opt/second/bin:/usr/bin"},
            [],
            "Compared with trial 0: PATH: only recorded: /opt/first/bin; only current: "
            '/opt/second/bin; TZ "Europe/Berlin" -> "Asia/Tokyo".',
            id="two-changed-variables",
        ),
        pytest.param(
            {},
            {"HF_HOME": "/data/hf-cache"},
            ["HF_HOME"],
            'Compared with trial 0: added HF_HOME="/data/hf-cache".',
            id="added-inherited-name",
        ),
        pytest.param(
            {"HF_HOME": "/data/hf-cache"},
            {"HF_HOME": None},
            ["HF_HOME"],
            'Compared with trial 0: removed HF_HOME (was "/data/hf-cache").',
            id="removed-inherited-name",
        ),
        pytest.param(
            {"XDG_CACHE_HOME": "/data/cache"},
            {"XDG_CACHE_HOME": None, "HF_HOME": "/data/hf-cache", "TZ": "Asia/Tokyo"},
            ["HF_HOME", "XDG_CACHE_HOME"],
            'Compared with trial 0: TZ "Europe/Berlin" -> "Asia/Tokyo"; added HF_HOME="/data/hf-cache"; '
            'removed XDG_CACHE_HOME (was "/data/cache").',
            id="changed-added-removed",
        ),
    ],
)
def test_environment_mutation_names_each_difference(
    monkeypatch: pytest.MonkeyPatch,
    initial: dict[str, str],
    changes: dict[str, str | None],
    inherit_env: list[str],
    expected: str,
) -> None:
    experiment = (
        make_experiment(execution=ExecutionContext(inherit_env=inherit_env))
        if inherit_env
        else make_experiment()
    )
    for name, value in initial.items():
        monkeypatch.setenv(name, value)
    study = study_with_stamped_environment(_identity(experiment))
    for name, value in changes.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)

    assert expected in _refusal(study, _identity(experiment))


def test_pass_through_names_are_in_neither_the_mapping_nor_the_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pass-through value cannot split a cohort, so it is not recorded and not offered as the cause."""
    experiment = make_experiment(execution=ExecutionContext(passthrough_env=["API_TOKEN"]))
    monkeypatch.setenv("API_TOKEN", "rotating-first")
    monkeypatch.setenv("TMPDIR", "/scratch/first")
    before = _identity(experiment)
    study = study_with_stamped_environment(before)
    assert not {"API_TOKEN", "TMPDIR"} & set(before.tracked)
    assert before.values["API_TOKEN"] == "rotating-first"
    monkeypatch.setenv("API_TOKEN", "rotating-second")
    monkeypatch.setenv("TMPDIR", "/scratch/second")
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    message = _refusal(study, _identity(experiment))

    assert 'TZ "Europe/Berlin" -> "Asia/Tokyo".' in message
    for forbidden in ("API_TOKEN", "TMPDIR", "rotating-", "/scratch/"):
        assert forbidden not in message
    recorded = study.get_trials(deepcopy=False)[0].user_attrs[TRAINER_ENV_ATTR]
    assert "rotating-first" not in str(recorded)


@pytest.mark.parametrize("source", ["env", "inherit_env"])
def test_changed_listed_or_configured_value_is_shown(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A credential held in ``env`` or an ``inherit_env`` list is recorded and shown: pass-through is the home for one."""
    if source == "env":
        first = make_experiment(env={"API_TOKEN": "hunter2-first"})
        second = make_experiment(env={"API_TOKEN": "hunter2-second"})
    else:
        first = second = make_experiment(execution=ExecutionContext(inherit_env=["API_TOKEN"]))
    monkeypatch.setenv("API_TOKEN", "hunter2-first")
    study = study_with_stamped_environment(_identity(first))
    monkeypatch.setenv("API_TOKEN", "hunter2-second")

    message = _refusal(study, _identity(second))

    assert 'API_TOKEN "hunter2-first" -> "hunter2-second".' in message


def test_the_tracked_mapping_holds_what_the_digest_covers(monkeypatch: pytest.MonkeyPatch) -> None:
    """``TMPDIR`` and ``passthrough_env`` names stay out of it, unless ``env`` sets them."""
    monkeypatch.setenv("TMPDIR", "/scratch/sandbox")
    default = _identity(make_experiment())
    assert default.tracked == _AMBIENT
    assert "TMPDIR" not in default.tracked
    assert default.values["TMPDIR"] == "/scratch/sandbox"

    passthrough = _identity(make_experiment(execution=ExecutionContext(passthrough_env=["PATH"])))
    assert "PATH" not in passthrough.tracked
    assert {"HOME", "TZ"} <= set(passthrough.tracked)

    pinned = _identity(make_experiment(env={"TMPDIR": "/pinned", "TZ": "Asia/Tokyo"}))
    assert pinned.tracked["TMPDIR"] == "/pinned"
    assert pinned.tracked["TZ"] == "Asia/Tokyo"


def test_base_value_pinned_under_env_is_shown_like_an_ambient_one() -> None:
    first = make_experiment(env={"TZ": "Europe/Berlin"})
    second = make_experiment(env={"TZ": "Asia/Tokyo"})

    message = _refusal(study_with_stamped_environment(_identity(first)), _identity(second))

    assert 'Compared with trial 0: TZ "Europe/Berlin" -> "Asia/Tokyo".' in message


def test_a_trial_that_recorded_no_mapping_gets_the_generic_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An allocation that died after its digest and before its mapping landed has nothing to compare."""
    experiment = make_experiment()
    study = study_with_stamped_environment(_identity(experiment), mapping=False)
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    refusal = _refused(study, _identity(experiment))

    assert _NOT_RECORDED in str(refusal)
    assert "Compared with" not in str(refusal)
    assert refusal.remediation is not None
    assert refusal.remediation.startswith(
        "Run in the environment that created this study to continue it, or set a new "
        "`experiment` name"
    )
    assert "`TZ`" not in refusal.remediation


def test_a_malformed_mapping_gets_the_generic_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    experiment = make_experiment()
    identity = _identity(experiment)
    study = optuna.create_study(study_name="t::p")
    study.add_trial(
        optuna.trial.create_trial(
            value=1.0,
            user_attrs={TRAINER_ENV_DIGEST_ATTR: identity.digest, TRAINER_ENV_ATTR: ["TZ", "UTC"]},
        )
    )
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    assert _NOT_RECORDED in _refusal(study, _identity(experiment))


def test_the_latest_trial_that_recorded_a_mapping_is_the_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = make_experiment()
    first = _identity(experiment)
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    second = _identity(experiment)
    study = study_with_stamped_environment(first)
    study.add_trial(
        optuna.trial.create_trial(value=1.0, user_attrs=stamped_environment_attrs(second))
    )
    study.add_trial(
        optuna.trial.create_trial(
            value=1.0, user_attrs=stamped_environment_attrs(second, mapping=False)
        )
    )
    monkeypatch.setenv("PATH", "/opt/second/bin:/usr/bin")

    message = _refusal(study, _identity(experiment))

    assert (
        "Compared with trial 1: PATH: only recorded: /opt/first/bin; only current: /opt/second/bin."
    ) in message


def test_a_long_difference_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    names = [f"PS_COHORT_VAR_{index:02d}" for index in range(12)]
    experiment = make_experiment(execution=ExecutionContext(inherit_env=names))
    study = study_with_stamped_environment(_identity(experiment))
    for name in names:
        monkeypatch.setenv(name, "set")

    message = _refusal(study, _identity(experiment))

    assert 'added PS_COHORT_VAR_09="set"; and 2 more.' in message
    assert "PS_COHORT_VAR_10" not in message


def test_a_long_path_shows_only_the_entries_that_differ_in_both_printers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal and the reused-winner warning print the one entry each side lacks, not 32."""
    shared = ":".join(f"/opt/tool-{index:02d}/bin" for index in range(30))
    recorded_path = f"{shared}:/opt/a/bin:/usr/bin"
    current_path = f"{shared}:/opt/b/bin:/usr/bin"
    monkeypatch.setenv("PATH", recorded_path)
    experiment = make_experiment()
    recorded = _identity(experiment)
    study = study_with_stamped_environment(recorded)
    monkeypatch.setenv("PATH", current_path)
    current = _identity(experiment)

    message = _refusal(study, current)

    entries = "PATH: only recorded: /opt/a/bin; only current: /opt/b/bin"
    assert f"Compared with trial 0: {entries}." in message
    assert "/opt/tool-00/bin" not in message
    assert _describe_environment_changes(recorded.tracked, current.tracked) == entries


def test_the_remediation_names_the_variables_that_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    """The way back restores the recorded value of a differing variable and unsets an added one."""
    names = ["PS_COHORT_ADDED"]
    experiment = make_experiment(execution=ExecutionContext(inherit_env=names))
    study = study_with_stamped_environment(_identity(experiment))
    monkeypatch.setenv("PS_COHORT_ADDED", "new")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    monkeypatch.setenv("PATH", "/opt/second/bin:/usr/bin")

    refusal = _refused(study, _identity(experiment))

    assert refusal.remediation == (
        "Run with the recorded `PATH`, `TZ` and without `PS_COHORT_ADDED` to continue this study, "
        "or set a new `experiment` name to start a fresh study."
    )
    assert "passthrough_env" not in str(refusal)
    assert "do not split cohorts" not in str(refusal)


def test_the_remediation_restores_a_changed_variable_and_unsets_an_added_one_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed variable is run with its recorded value, and an added one is run without."""
    experiment = make_experiment(execution=ExecutionContext(inherit_env=["PS_COHORT_ADDED"]))
    study = study_with_stamped_environment(_identity(experiment))
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    changed = _refused(study, _identity(experiment))
    monkeypatch.setenv("TZ", _AMBIENT["TZ"])
    monkeypatch.setenv("PS_COHORT_ADDED", "new")
    added = _refused(study, _identity(experiment))

    assert changed.remediation is not None
    assert changed.remediation.startswith(
        "Run with the recorded `TZ` to continue this study, or set a new `experiment` name"
    )
    assert added.remediation is not None
    assert added.remediation.startswith(
        "Run without `PS_COHORT_ADDED` to continue this study, or set a new `experiment` name"
    )


def test_the_remediation_names_every_variable_though_the_message_counts_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cap on shown values never hides a variable the operator must change."""
    names = [f"PS_COHORT_VAR_{index:02d}" for index in range(12)]
    experiment = make_experiment(execution=ExecutionContext(inherit_env=names))
    study = study_with_stamped_environment(_identity(experiment))
    for name in names:
        monkeypatch.setenv(name, "set")

    refusal = _refused(study, _identity(experiment))

    assert refusal.remediation is not None
    for name in names:
        assert f"`{name}`" in refusal.remediation


def test_matching_environment_is_not_refused() -> None:
    experiment = make_experiment()
    _validate_environment_cohort(
        study_with_stamped_environment(_identity(experiment)), _identity(experiment)
    )


def test_inherit_all_does_not_split_the_cohort_on_an_untracked_ambient_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shell state outside the base names is inherited untracked, so two shells share one cohort."""
    experiment = make_experiment(execution=ExecutionContext(inherit_env="all"))
    monkeypatch.setenv("SHLVL", "1")
    monkeypatch.setenv("OLDPWD", "/home/alice/earlier")
    before = _identity(experiment)
    study = study_with_stamped_environment(before)
    monkeypatch.setenv("SHLVL", "3")
    monkeypatch.setenv("OLDPWD", "/home/alice/later")
    monkeypatch.setenv("PS_COHORT_EXTRA", "only-in-the-second-shell")

    after = _identity(experiment)

    assert after.digest == before.digest
    assert after.tracked == before.tracked
    assert after.values["SHLVL"] == "3"
    assert after.values["PS_COHORT_EXTRA"] == "only-in-the-second-shell"
    assert not {"SHLVL", "OLDPWD", "PS_COHORT_EXTRA"} & set(after.tracked)
    _validate_environment_cohort(study, after)


def test_inherit_all_still_refuses_a_differing_base_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = make_experiment(execution=ExecutionContext(inherit_env="all"))
    study = study_with_stamped_environment(_identity(experiment))
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    monkeypatch.setenv("SHLVL", "9")

    message = _refusal(study, _identity(experiment))

    assert 'Compared with trial 0: TZ "Europe/Berlin" -> "Asia/Tokyo".' in message
    assert "SHLVL" not in message


def test_inherit_all_has_the_cohort_of_inherit_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under ``all`` the tracked mapping and digest are the ``none`` ones, composed keys included."""
    monkeypatch.setenv("HF_HOME", "/data/hf-cache")
    monkeypatch.setenv("SHLVL", "2")
    monkeypatch.setenv("WANDB_MODE", "online")
    base = make_experiment(env={"CONFIGURED": "1"})
    remote = base.phases[0].model_copy(
        update={
            "gates": [
                WandbSummaryRequiredGate(
                    type="wandb_summary_required",
                    entity="entity",
                    project="project",
                    keys=["eval/loss"],
                )
            ]
        }
    )
    narrowed = base.model_copy(
        update={
            "phases": [remote],
            "mlflow": MlflowSettings(tracking_uri="http://mlflow.test:5000", experiment_name="e"),
        }
    )
    everything = narrowed.model_copy(update={"execution": ExecutionContext(inherit_env="all")})

    none_identity = _identity(narrowed)
    all_identity = _identity(everything)

    assert all_identity.digest == none_identity.digest
    assert all_identity.tracked == none_identity.tracked
    assert {"CONFIGURED", "MLFLOW_TRACKING_URI"} <= set(all_identity.tracked)
    assert {"WANDB_ENTITY", "WANDB_PROJECT"} <= set(all_identity.values)
    assert not {"WANDB_ENTITY", "WANDB_PROJECT"} & set(all_identity.tracked)
    assert {"HF_HOME", "SHLVL", "WANDB_MODE"} <= set(all_identity.values)
    assert not {"HF_HOME", "SHLVL", "WANDB_MODE"} & set(all_identity.tracked)


def test_trials_csv_carries_the_digest_but_not_the_mapping(tmp_path: Path) -> None:
    """The mapping is ledger provenance, so ``PATH`` is not a column of the results table."""
    identity = _identity(make_experiment())
    study = study_with_stamped_environment(identity)
    destination = tmp_path / "trials.csv"

    _write_trials_csv(study, destination, make_experiment())

    header, row = destination.read_text(encoding="utf-8").splitlines()
    columns = header.split(",")
    assert f"user_attr:{TRAINER_ENV_DIGEST_ATTR}" in columns
    assert f"user_attr:{TRAINER_ENV_ATTR}" not in columns
    assert identity.digest in row
    for value in identity.tracked.values():
        assert value not in row


@pytest.mark.integration
def test_winner_and_trial_attrs_record_trainer_environment_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every trial records the environment that produced it in plain text; the winner keeps the digest.

    The ledger holds the tracked name-value pairs, pass-through values excluded. No other
    artifact carries the mapping, so ``trials.csv`` and ``winner.yaml`` show only the digest.
    """
    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("PHASESWEEP_TEST_LISTED", "ambient-value")
    monkeypatch.setenv("PHASESWEEP_TEST_PASSED", "rotating-value")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        env={"PHASESWEEP_TEST_CONFIGURED": "config-value"},
        execution=ExecutionContext(
            inherit_env=["PHASESWEEP_TEST_LISTED"], passthrough_env=["PHASESWEEP_TEST_PASSED"]
        ),
        n_trials=1,
    )

    run_experiment(experiment)

    identity = _identity(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    winner_text = _generation_winner_path(experiment, generation_id, "p").read_text()
    winner = yaml.safe_load(winner_text)
    assert winner["trainer_env_digest"] == identity.digest
    assert "trainer_inherit_env" not in winner

    study = addressed_phase_study(experiment)
    attrs = study.get_trials(deepcopy=False)[0].user_attrs
    assert attrs[TRAINER_ENV_DIGEST_ATTR] == identity.digest
    recorded = attrs[TRAINER_ENV_ATTR]
    assert recorded == identity.tracked
    assert recorded["PHASESWEEP_TEST_LISTED"] == "ambient-value"
    assert recorded["PHASESWEEP_TEST_CONFIGURED"] == "config-value"
    assert "PHASESWEEP_TEST_PASSED" not in recorded
    assert "rotating-value" not in json.dumps(attrs, default=str)

    trials_csv = (_phase_dir(experiment, "p") / "trials.csv").read_text()
    columns = trials_csv.splitlines()[0].split(",")
    assert f"user_attr:{TRAINER_ENV_DIGEST_ATTR}" in columns
    assert f"user_attr:{TRAINER_ENV_ATTR}" not in columns
    assert "ambient-value" not in trials_csv
    assert "ambient-value" not in winner_text


def test_a_real_run_records_the_mapping_and_a_changed_tz_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The objective stamps the attribute the refusal reads, so a resume under another ``TZ`` shows it."""

    def failed_launch(**kwargs: object) -> None:
        raise TrialExecutionError("simulated trainer failure; no process launched")

    monkeypatch.setattr("phasesweep.engine.phase.launch_trial", failed_launch)
    experiment = make_experiment(
        persistent=tmp_path,
        n_trials=1,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=5,
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)

    study = addressed_phase_study(experiment)
    attrs = study.get_trials(deepcopy=False)[0].user_attrs
    assert attrs[TRAINER_ENV_ATTR] == _identity(experiment).tracked
    assert attrs[TRAINER_ENV_ATTR]["TZ"] == "Europe/Berlin"

    monkeypatch.setenv("TZ", "Asia/Tokyo")
    topped_up = make_experiment(
        persistent=tmp_path,
        n_trials=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=5,
    )
    with pytest.raises(StudyFingerprintMismatchError) as caught:
        run_experiment(topped_up)
    assert 'Compared with trial 0: TZ "Europe/Berlin" -> "Asia/Tokyo".' in str(caught.value)


def _two_phase_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str = _REAL_PATH
) -> Experiment:
    """Run two phases of two trials each under ``PATH=path``, and return the experiment."""
    monkeypatch.setenv("PATH", path)
    phases = [
        Phase(
            name=name,
            n_trials=2,
            gpu_policy="none",
            sampler=Sampler(type="random", seed=0),
            search_space={f"{name}_x": IntParam(type="int", low=0, high=10)},
        )
        for name in ("a", "b")
    ]
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), phases=phases
    )
    run_experiment(experiment)
    return experiment


def _with_targets(experiment: Experiment, n_trials: int) -> Experiment:
    """Return ``experiment`` with every phase's trial target set to ``n_trials``."""
    phases = [phase.model_copy(update={"n_trials": n_trials}) for phase in experiment.phases]
    return experiment.model_copy(update={"phases": phases})


@pytest.mark.integration
def test_two_phases_refused_for_one_cohort_share_one_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both topped-up phases name the changed ``TZ`` in the message, and the fix line carries the step once."""
    experiment = _two_phase_study(tmp_path, monkeypatch)
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    with pytest.raises(StudyFingerprintMismatchError, match="multiple unsafe studies") as caught:
        run_experiment(_with_targets(experiment, 3))

    refusal = caught.value
    assert str(refusal).count('TZ "Europe/Berlin" -> "Asia/Tokyo"') == 2
    assert refusal.remediation == _environment_cohort_remediation(["TZ"], [])
    assert _operational_error_text(refusal).endswith(f"\nfix: {refusal.remediation}")


@pytest.mark.integration
@pytest.mark.parametrize("dry_run", [False, True])
def test_two_lowered_targets_carry_both_steps_in_a_run_and_a_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    """The dry run collapses refused studies as a run does, so it prints the same fix line."""
    experiment = _two_phase_study(tmp_path, monkeypatch)

    with pytest.raises(TrialTargetRefusedError, match="multiple unsafe studies") as caught:
        run_experiment(_with_targets(experiment, 1), dry_run=dry_run)

    assert caught.value.remediation == (
        "Set phases[a].n_trials to at least 2. Set phases[b].n_trials to at least 2."
    )
    assert _operational_error_text(caught.value).endswith(f"\nfix: {caught.value.remediation}")


@pytest.mark.integration
def test_a_path_that_only_dropped_repeated_entries_continues_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A top-up under the first run's ``PATH`` without its repeated entries runs the new trial."""
    experiment = _two_phase_study(tmp_path, monkeypatch, path=f"{_REAL_PATH}:{_REAL_PATH}")
    monkeypatch.setenv("PATH", _REAL_PATH)

    run_experiment(_with_targets(experiment, 3))

    assert len(phase_study(experiment, "a").get_trials(deepcopy=False)) == 3
    assert len(phase_study(experiment, "b").get_trials(deepcopy=False)) == 3


def test_a_path_in_another_order_is_refused_with_the_recorded_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Order decides which entry a lookup finds first, so it stays a difference, and the message restores it."""
    monkeypatch.setenv("PATH", "/opt/a/bin:/usr/bin:/opt/a/bin:/opt/b/bin")
    experiment = make_experiment()
    study = study_with_stamped_environment(_identity(experiment))
    monkeypatch.setenv("PATH", "/usr/bin:/opt/a/bin:/opt/b/bin")

    message = _refusal(study, _identity(experiment))

    assert (
        "PATH: the same entries in another order "
        '(recorded "/opt/a/bin:/usr/bin:/opt/b/bin").' in message
    )
