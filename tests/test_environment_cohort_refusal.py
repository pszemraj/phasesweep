"""A refused environment cohort shows each variable that differs, with both values unless its name looks like a credential.

Only what the config names is tracked: an ``inherit_env`` list's names, ``env`` values and the
MLflow target. A resume from cron, ssh or tmux composes a different base environment than the shell
that started the study, which continues the study unless the config lists a base name. Each trial
records its tracked environment in plain text, so the refusal compares this invocation with a
recorded trial from the other cohort and prints a listed ``TZ`` or ``PATH`` with the old and the new
value. The names the current config passes through are left out of both mappings, so moving a
listed name to ``passthrough_env`` continues the study.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from pathlib import Path

import optuna
import pytest
import yaml

import phasesweep.engine.phase as phase_ops
from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import (
    LaunchEnvironmentError,
    NoFeasibleTrialError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.launch_environment import (
    _environment_cohort_remediation,
    _EnvironmentChange,
    _validate_environment_cohort,
)
from phasesweep.engine.paths import _generation_winner_path, _phase_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
)
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    _environment_identity,
)
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from phasesweep.runtime.terminal import shell_word, wrap
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    cli_refusal_text,
    count_launches,
    cut_trial_at_phase_deadline,
    json_key_metric,
    killed_while_training,
    make_experiment,
    phase_trials,
    run_log_text,
    study_with_stamped_environment,
    write_constant_trainer,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id
from tests.recovery_helpers import runner_once

_AMBIENT = {
    "PATH": "/opt/first/bin:/usr/bin",
    "HOME": "/home/alice",
    "LANG": "en_US.UTF-8",
    "USER": "alice",
    "LOGNAME": "alice",
    "TZ": "Europe/Berlin",
}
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
        _validate_environment_cohort(study, make_experiment().phases[0], current, root=Path())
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
            ["TZ"],
            'environment. Compared with trial 0: TZ "Europe/Berlin" -> "Asia/Tokyo".',
            id="changed-timezone",
        ),
        pytest.param(
            {},
            {"PATH": "/opt/second/bin:/usr/bin"},
            ["PATH"],
            "Compared with trial 0: PATH: only recorded: /opt/first/bin; only current: "
            "/opt/second/bin.",
            id="changed-path",
        ),
        pytest.param(
            {},
            {"PATH": "/usr/bin:/opt/first/bin"},
            ["PATH"],
            "Compared with trial 0: PATH: the same entries in another order "
            '(recorded "/opt/first/bin:/usr/bin").',
            id="reordered-path",
        ),
        pytest.param(
            {},
            {"PATH": "/opt/new/bin:/usr/bin:/opt/first/bin"},
            ["PATH"],
            "Compared with trial 0: PATH: only current: /opt/new/bin; shared entries in another "
            'order (recorded "/opt/first/bin:/usr/bin").',
            id="reordered-and-added-path",
        ),
        pytest.param(
            {},
            {"TZ": "Asia/Tokyo", "PATH": "/opt/second/bin:/usr/bin"},
            ["PATH", "TZ"],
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
            ["HF_HOME", "XDG_CACHE_HOME", "TZ"],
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
    experiment = make_experiment(execution=ExecutionContext(inherit_env=inherit_env))
    for name, value in initial.items():
        monkeypatch.setenv(name, value)
    study = study_with_stamped_environment(_identity(experiment))
    for name, value in changes.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)

    assert expected in _refusal(study, _identity(experiment))


def test_remediation_prefix_restores_values_and_unsets_added_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pasteable prefix restores whole values and removes newly added variables.

    A search path's difference names only the entries that differ, so the prefix is where the
    recorded value appears whole.
    """
    experiment = make_experiment(
        execution=ExecutionContext(inherit_env=["PS_COHORT_ADDED", "TZ", "PATH"])
    )
    study = study_with_stamped_environment(_identity(experiment))
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    changed = _refused(study, _identity(experiment))
    monkeypatch.setenv("TZ", _AMBIENT["TZ"])
    monkeypatch.setenv("PATH", "/usr/bin")
    path = _refused(study, _identity(experiment))
    monkeypatch.setenv("PATH", _AMBIENT["PATH"])
    monkeypatch.setenv("PS_COHORT_ADDED", "new")
    added = _refused(study, _identity(experiment))
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    mixed = _refused(study, _identity(experiment))

    assert changed.remediation is not None
    assert changed.remediation.startswith(
        "Run with the recorded `TZ` to continue this study (prefix the command with "
        "`env TZ=Europe/Berlin`). If its value cannot change results, move `TZ` to "
        "execution.passthrough_env; otherwise give the phase a new `name`."
    )
    assert "PATH: only recorded: /opt/first/bin." in str(path)
    assert path.remediation is not None
    assert path.remediation.startswith(
        "Run with the recorded `PATH` to continue this study (prefix the command with "
        f"`env PATH={_AMBIENT['PATH']}`). If its value cannot change results, move `PATH` to"
    )
    assert added.remediation is not None
    assert added.remediation.startswith(
        "Run without `PS_COHORT_ADDED` to continue this study (prefix the command with "
        "`env -u PS_COHORT_ADDED`). If its value cannot change results, move `PS_COHORT_ADDED` "
        "to execution.passthrough_env; otherwise give the phase a new `name`."
    )
    assert mixed.remediation is not None
    assert mixed.remediation.startswith(
        "Run with the recorded `TZ` and without `PS_COHORT_ADDED` to continue this study "
        "(prefix the command with `env -u PS_COHORT_ADDED TZ=Europe/Berlin`). If their values "
        "cannot change results, move `TZ`, `PS_COHORT_ADDED` to execution.passthrough_env; "
        "otherwise give the phase a new `name`."
    )


def test_a_listing_change_is_undone_in_the_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorded name the config dropped is listed again; a base name it newly lists is unlisted, since unsetting it would change what the trainer gets."""
    monkeypatch.setenv("HF_HOME", "/data/hf-cache")
    study = study_with_stamped_environment(
        _identity(make_experiment(execution=ExecutionContext(inherit_env=["HF_HOME"])))
    )

    refused = _refused(
        study, _identity(make_experiment(execution=ExecutionContext(inherit_env=["TZ"])))
    )

    assert 'added TZ="Europe/Berlin"; removed HF_HOME (was "/data/hf-cache").' in str(refused)
    assert refused.remediation == (
        "List `HF_HOME` in execution.inherit_env again, stop listing `TZ` in "
        "execution.inherit_env and run with the recorded `HF_HOME` to continue this study "
        "(prefix the command with `env HF_HOME=/data/hf-cache`). If its value cannot change "
        "results, move `HF_HOME` to execution.passthrough_env; otherwise give the phase a new "
        "`name`."
    )


def _change(restore: dict[str, str]) -> _EnvironmentChange:
    """Return a difference whose only step restores ``restore``."""
    return _EnvironmentChange("", restore, (), (), (), ())


def test_recorded_prefix_preserves_non_shell_names_and_literal_backticks() -> None:
    """A recorded assignment stays one argument and one copyable span at narrow widths."""
    step = _environment_cohort_remediation(_change({"TRAIN.MODE": "a`b    c"}))
    for width in (None, 60, 80):
        assert any(r"`env $'TRAIN.MODE=a\x60b    c'`" in line for line in wrap(step, width))


@pytest.mark.parametrize(
    "execution",
    [
        pytest.param(ExecutionContext(), id="default"),
        pytest.param(ExecutionContext(inherit_env="all"), id="all"),
        pytest.param(ExecutionContext(inherit_env=["HF_HOME"]), id="list"),
        pytest.param(ExecutionContext(passthrough_env=["SOME_TOKEN"]), id="written-token"),
        pytest.param(ExecutionContext(passthrough_env=["TMPDIR"]), id="written-tmpdir"),
        pytest.param(
            ExecutionContext(inherit_env=["HF_HOME"], passthrough_env=["SOME_TOKEN"]),
            id="list-and-written-token",
        ),
        pytest.param(
            ExecutionContext(inherit_env="none", passthrough_env=["WANDB_API_KEY"]),
            id="rotating-credential",
        ),
    ],
)
def test_inherit_all_does_not_split_the_cohort_on_an_untracked_ambient_variable(
    monkeypatch: pytest.MonkeyPatch, execution: ExecutionContext
) -> None:
    """Pass-through and untracked ambient changes preserve the cohort under every contract."""
    experiment = make_experiment(execution=execution)
    monkeypatch.setenv("SHLVL", "1")
    monkeypatch.setenv("OLDPWD", "/home/alice/earlier")
    monkeypatch.setenv("TMPDIR", "/sandbox/tmp")
    monkeypatch.setenv("WANDB_API_KEY", "first-secret")
    before = _identity(experiment)
    study = study_with_stamped_environment(before)
    monkeypatch.setenv("SHLVL", "3")
    monkeypatch.setenv("OLDPWD", "/home/alice/later")
    monkeypatch.setenv("PS_COHORT_EXTRA", "only-in-the-second-shell")
    monkeypatch.setenv("TMPDIR", "/tmp")
    monkeypatch.setenv("WANDB_API_KEY", "rotated-secret")

    after = _identity(experiment)

    assert after.digest == before.digest
    assert after.tracked == before.tracked
    assert before.values["TMPDIR"] == "/sandbox/tmp"
    assert after.values["TMPDIR"] == "/tmp"
    assert "TMPDIR" not in before.tracked
    if execution.inherit_env == "all":
        assert after.values["SHLVL"] == "3"
        assert after.values["PS_COHORT_EXTRA"] == "only-in-the-second-shell"
        assert not {"SHLVL", "OLDPWD", "PS_COHORT_EXTRA"} & set(after.tracked)
    if "WANDB_API_KEY" in execution.passthrough_env:
        assert before.values["WANDB_API_KEY"] == "first-secret"
        assert after.values["WANDB_API_KEY"] == "rotated-secret"
    _validate_environment_cohort(study, make_experiment().phases[0], after, root=Path())


@pytest.mark.integration
def test_configured_passthrough_values_can_change_on_replay_and_topup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Built-in and listed pass-through names reach the trainer without pinning a study."""
    monkeypatch.setenv("PATH", _REAL_PATH)
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage="auto",
        trainer=write_constant_trainer(tmp_path),
        env={"TMPDIR": str(tmp_path), "HTTPS_PROXY": "first", "MODE": "train"},
        execution=ExecutionContext(passthrough_env=["HTTPS_PROXY"]),
        n_trials=1,
    )
    run_experiment(experiment)

    env = {**experiment.env, "TMPDIR": str(tmp_path / "runs"), "HTTPS_PROXY": "second"}
    changed = experiment.model_copy(update={"env": env})
    run_experiment(changed)
    assert "different trainer environment" not in run_log_text(changed)
    run_experiment(_with_targets(changed, 2))

    assert _identity(changed).values.items() >= env.items()
    first, second = addressed_phase_study(changed).trials
    assert (
        first.user_attrs[TRAINER_ENV_ATTR]
        == second.user_attrs[TRAINER_ENV_ATTR]
        == {"MODE": "train"}
    )
    assert first.user_attrs[TRAINER_ENV_DIGEST_ATTR] == second.user_attrs[TRAINER_ENV_DIGEST_ATTR]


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
        env={"PHASESWEEP_TEST_CONFIGURED": "config-value", "ALPHA": "1"},
        execution=ExecutionContext(
            inherit_env=["PHASESWEEP_TEST_LISTED"], passthrough_env=["PHASESWEEP_TEST_PASSED"]
        ),
        n_trials=1,
    )

    run_experiment(experiment)

    identity = _identity(experiment)
    reversed_env = experiment.model_copy(update={"env": dict(reversed(experiment.env.items()))})
    assert identity.digest == _identity(reversed_env).digest
    assert len(identity.digest) == 64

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


def _two_phase_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, execution: ExecutionContext
) -> Experiment:
    """Run two phases of two trials each under the shell's own ``PATH``, and return the experiment."""
    monkeypatch.setenv("PATH", _REAL_PATH)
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
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        phases=phases,
        execution=execution,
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
    """Both topped-up phases name the changed listed ``TZ`` in the message, and the fix line carries the step once."""
    experiment = _two_phase_study(tmp_path, monkeypatch, ExecutionContext(inherit_env=["TZ"]))
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    with pytest.raises(StudyFingerprintMismatchError, match="multiple unsafe studies") as caught:
        run_experiment(_with_targets(experiment, 3))

    refusal = caught.value
    assert str(refusal).count('TZ "Europe/Berlin" -> "Asia/Tokyo"') == 2
    assert refusal.remediation == _environment_cohort_remediation(_change({"TZ": "Europe/Berlin"}))
    assert cli_refusal_text(refusal).endswith(f"\nfix: {refusal.remediation}")


def _assert_topped_up(experiment: Experiment) -> None:
    """Assert both phases continued their studies to three completed trials."""
    for phase in ("a", "b"):
        trials = addressed_phase_study(experiment, phase).get_trials(deepcopy=False)
        assert [trial.state for trial in trials] == [optuna.trial.TrialState.COMPLETE] * 3


@pytest.mark.integration
def test_a_rotated_listed_credential_is_named_without_either_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal and run.log name a credential-looking variable and point to pass-through, never printing a value."""
    monkeypatch.setenv("PS_SERVICE_TOKEN", "first-made-up-secret")
    experiment = _two_phase_study(
        tmp_path, monkeypatch, ExecutionContext(inherit_env=["PS_SERVICE_TOKEN"])
    )
    monkeypatch.setenv("PS_SERVICE_TOKEN", "second-made-up-secret")

    with pytest.raises(StudyFingerprintMismatchError, match="multiple unsafe studies") as caught:
        run_experiment(_with_targets(experiment, 3))

    text = cli_refusal_text(caught.value)
    log = run_log_text(experiment)
    assert text.count("Compared with trial 1: PS_SERVICE_TOKEN changed.") == 2
    assert caught.value.remediation == (
        "Move `PS_SERVICE_TOKEN` to execution.passthrough_env to continue this study, or give "
        "the phase a new `name`."
    )
    assert "PS_SERVICE_TOKEN changed" in log
    for secret in ("first-made-up-secret", "second-made-up-secret"):
        assert secret not in text
        assert secret not in log


@pytest.mark.integration
def test_listing_the_variable_every_trial_missed_continues_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Trials that all failed on a variable the config did not list define no cohort, so listing it, as the failure's hint says, and raising the target measures in the same study. A name that is listed and still unset is reported as unset, and a measured trial does hold the study to its value. A later change of another variable is refused by that variable's name, though the failed trials recorded fewer names."""
    trainer = write_trainer(
        tmp_path / "trainer.py", "import os\nprint('x=' + os.environ['MY_DATA_SCALE'])\n"
    )

    def experiment(n_trials: int, *listed: str) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=n_trials,
            max_consecutive_failures=9,
            sampler=Sampler(type="random", seed=1),
            search_space={"width": IntParam(type="int", low=1, high=64)},
        )
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            phases=[phase],
            execution=ExecutionContext(inherit_env=list(listed)),
        )

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    for n_trials, listed in ((2, ()), (3, ("MY_DATA_SCALE",))):
        caplog.clear()
        with pytest.raises(PhaseSweepError):
            run_experiment(experiment(n_trials, "DATASET", *listed))
    assert "execution.inherit_env lists MY_DATA_SCALE, which is not set" in caplog.text

    monkeypatch.setenv("MY_DATA_SCALE", "0.5")
    winners = run_experiment(experiment(4, "DATASET", "MY_DATA_SCALE"))

    assert (winners["p"].trial_number, winners["p"].metric) == (3, 0.5)
    for name, value, change in (
        ("MY_DATA_SCALE", "0.25", 'MY_DATA_SCALE "0.5" -> "0.25"'),
        ("DATASET", "b", 'DATASET "a" -> "b"'),
    ):
        with monkeypatch.context() as shell:
            shell.setenv(name, value)
            with pytest.raises(StudyFingerprintMismatchError, match=f"trial 3: {change}\\.$"):
                run_experiment(experiment(5, "DATASET", "MY_DATA_SCALE"))


@pytest.mark.parametrize("stopped", ["before-its-attempt", "before-its-trainer"])
def test_listing_the_missed_variable_continues_past_a_trial_an_abort_kept_from_launching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped: str
) -> None:
    """Two trials run at once. The first fails on an unlisted variable and aborts the phase before the second one's trainer starts. The second trained nothing under either environment, so listing the variable and raising the target continues the study."""
    trainer = write_trainer(
        tmp_path / "trainer.py", "import os\nprint('x=' + os.environ['MY_DATA_SCALE'])\n"
    )

    def experiment(n_trials: int, *listed: str) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=n_trials,
            n_jobs=2,
            gpu_policy="none",
            allow_no_gpu_isolation=True,
            max_consecutive_failures=1,
            sampler=Sampler(type="random", seed=1),
            search_space={"width": IntParam(type="int", low=1, high=64)},
        )
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            phases=[phase],
            execution=ExecutionContext(inherit_env=list(listed)),
        )

    objective, prepare = phase_ops._objective, phase_ops.prepare_trainer_input
    second = threading.local()

    def wait_for_the_abort() -> None:
        """Hold the second trial's worker until the first trial aborted the phase."""
        deadline = time.monotonic() + 60
        while not second.run.aborted:
            assert time.monotonic() < deadline, "the first trial never aborted the phase"
            time.sleep(0.01)

    def objective_after(run: phase_ops._PhaseExecution, trial: optuna.Trial) -> float:
        """Hold the second trial before it has an attempt, or let it reach its trainer input."""
        if trial.number == 1:
            second.run = run
            if stopped == "before-its-attempt":
                wait_for_the_abort()
        return objective(run, trial)

    def prepare_after(**kwargs: object) -> object:
        """Hold the second trial once it has an attempt."""
        if hasattr(second, "run"):
            wait_for_the_abort()
        return prepare(**kwargs)

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("MY_DATA_SCALE", "0.5")
    with monkeypatch.context() as ordered, pytest.raises(PhaseSweepError, match="aborted"):
        ordered.setattr(phase_ops, "_objective", objective_after)
        ordered.setattr(phase_ops, "prepare_trainer_input", prepare_after)
        run_experiment(experiment(2))
    first, unlaunched = phase_trials(experiment(2), "p")
    assert first.state == unlaunched.state == optuna.trial.TrialState.FAIL
    assert (ATTEMPT_ID_ATTR in unlaunched.user_attrs) is (stopped == "before-its-trainer")

    winners = run_experiment(experiment(3, "MY_DATA_SCALE"))

    assert winners["p"].metric == 0.5


def _one_cell(
    tmp_path: Path, trainer: Path, n_trials: int, key: str = "loss", **phase: object
) -> Experiment:
    """Build a one-configuration phase that tracks ``DATASET``, so every trial past the first retries the one before it, with field updates on the phase."""
    fields: dict[str, object] = {
        "name": "p",
        "n_trials": n_trials,
        "gpu_policy": "none",
        "sampler": {"type": "grid"},
        "search_space": {"x": {"type": "categorical", "choices": [1]}},
    }
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=json_key_metric(key),
        phases=[Phase.model_validate({**fields, **phase})],
        execution=ExecutionContext(inherit_env=["DATASET"]),
    )


@pytest.mark.parametrize("dry_run", [True, False])
def test_kept_trials_behind_a_retry_refuse_a_launch_under_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    """A phase that inherits nothing measured three members of two repeat groups under one value, and its first member failed. A corrected metric addresses a new study whose next launch retries that member, with the measured ones kept for later draws. Under another value the run is refused before it launches, as its dry run is, so no group averages two environments."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if launch == 1:
            raise SystemExit(1)
        loss = 5 if os.environ["DATASET"] == "a" else 0
        out.write_text(json.dumps({"loss": loss, "loss2": loss}))
        """,
    )

    def experiment(n_trials: int, key: str) -> Experiment:
        return _one_cell(
            tmp_path,
            trainer,
            n_trials,
            key=key,
            max_consecutive_failures=9,
            sampler={"type": "random", "seed": 1},
            repeats={"key": "seed", "values": [0, 1]},
            search_space={"width": {"type": "float", "low": 0.0, "high": 1.0}},
        )

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    run_experiment(experiment(4, "loss"))
    assert count_launches(launches) == 4
    monkeypatch.setenv("DATASET", "b")

    with pytest.raises(StudyFingerprintMismatchError, match="different trainer environment"):
        run_experiment(experiment(5, "loss2"), dry_run=dry_run)

    assert count_launches(launches) == 4


def test_a_finished_trainer_whose_result_was_refused_holds_the_study_to_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trainer finished without the key the config names, which a corrected reading can still score. Retrying under another ``DATASET`` is refused, so the two values never end up in one ranking."""
    trainer = write_constant_trainer(tmp_path, key="loss2", value=1)
    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    with pytest.raises(PhaseSweepError, match="No completed trials"):
        run_experiment(_one_cell(tmp_path, trainer, 1))
    monkeypatch.setenv("DATASET", "b")

    with pytest.raises(StudyFingerprintMismatchError, match='DATASET "a" -> "b"'):
        run_experiment(_one_cell(tmp_path, trainer, 2))

    monkeypatch.setenv("DATASET", "a")
    winners = run_experiment(_one_cell(tmp_path, trainer, 1, key="loss2"))
    assert (winners["p"].trial_number, winners["p"].metric) == (0, 1)


@pytest.mark.parametrize("retried", [False, True], ids=["random", "grid"])
def test_a_corrected_value_continues_a_phase_that_never_retries_its_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retried: bool
) -> None:
    """Every trial fails under a wrong ``DATASET``. A seeded random phase only draws new trials after that, each in its own directory, so it goes on under the corrected value. A grid would continue the failed trials' checkpoints and refuses."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if os.environ["DATASET"] == "wrong":
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": 1}))
        """,
    )
    drawn: dict[str, object] = {
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"x": {"type": "float", "low": 0, "high": 1}},
    }

    def experiment(n_trials: int) -> Experiment:
        return _one_cell(tmp_path, trainer, n_trials, **({} if retried else drawn))

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "wrong")
    with pytest.raises(PhaseSweepError, match="No completed trials"):
        run_experiment(experiment(1))
    monkeypatch.setenv("DATASET", "right")

    if retried:
        with pytest.raises(StudyFingerprintMismatchError, match="DATASET"):
            run_experiment(experiment(2))
        assert count_launches(launches) == 1
    else:
        assert run_experiment(experiment(2))["p"].trial_number == 1


def test_a_failed_trial_whose_retry_ran_holds_no_later_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first run fails under a tracked ``DATASET``, the variable moves to passthrough and the retry finishes. The failed trial has no checkpoint left to continue, so the config can drop the name altogether and train another value."""
    fail = tmp_path / "fail"
    fail.touch()
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if Path({str(fail)!r}).exists():
            raise SystemExit(1)
        out.write_text(json.dumps({{"loss": 1}}))
        """,
    )

    def experiment(n_trials: int, choices: list[int], context: ExecutionContext) -> Experiment:
        space = {"x": {"type": "categorical", "choices": choices}}
        return _one_cell(tmp_path, trainer, n_trials, search_space=space).model_copy(
            update={"execution": context}
        )

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    with pytest.raises(PhaseSweepError, match="No completed trials"):
        run_experiment(experiment(1, [1], ExecutionContext(inherit_env=["DATASET"])))
    fail.unlink()
    run_experiment(experiment(2, [1], ExecutionContext(passthrough_env=["DATASET"])))

    run_experiment(experiment(3, [1, 2], ExecutionContext()))

    assert count_launches(launches) == 3


def test_a_failed_trials_checkpoint_never_continues_in_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A trial trains on ``DATASET=a``, saves a checkpoint and dies on a variable the config does not list. From a shell with another ``DATASET`` the retry is refused before it launches and names both ways to continue. Under ``a``, with the missed variable now listed, it launches at step 0 in a directory of its own, since the checkpoint trained without that variable."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import json, os, sys
        from pathlib import Path
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        checkpoint = out.parent / "checkpoint.json"
        trained = [*(json.loads(checkpoint.read_text()) if checkpoint.exists() else []), os.environ["DATASET"]]
        checkpoint.write_text(json.dumps(trained))
        out.write_text(json.dumps({"loss": len(trained) * float(os.environ["LATE_SCALE"])}))
        """,
    )

    def listed(n_trials: int) -> Experiment:
        return _one_cell(tmp_path, trainer, n_trials).model_copy(
            update={"execution": ExecutionContext(inherit_env=["DATASET", "LATE_SCALE"])}
        )

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("LATE_SCALE", "0.5")
    monkeypatch.setenv("DATASET", "a")
    with pytest.raises(PhaseSweepError, match="No completed trials"):
        run_experiment(_one_cell(tmp_path, trainer, 1))
    monkeypatch.setenv("DATASET", "b")

    with pytest.raises(StudyFingerprintMismatchError, match='DATASET "a" -> "b"') as refused:
        run_experiment(listed(2))

    assert "LATE_SCALE" not in str(refused.value)
    assert refused.value.remediation is not None
    assert refused.value.remediation.startswith(
        "Run with the recorded `DATASET` to continue this study (prefix the command with "
        "`env DATASET=a`). If its value cannot change results, move `DATASET` to"
    )
    monkeypatch.setenv("DATASET", "a")
    winner = run_experiment(listed(2))["p"]
    first, retry = phase_trials(listed(2), "p")
    assert (winner.trial_number, winner.metric) == (1, 0.5)
    assert first.user_attrs[TRIAL_DIR_ATTR] != retry.user_attrs[TRIAL_DIR_ATTR]
    assert (
        "reruns trial 0 from step 0" in caplog.text
        and 'under another trainer environment (added LATE_SCALE="0.5")' in caplog.text
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "stopped_by", ["timeout", "kill", pytest.param("ctrl-c", marks=pytest.mark.signals_own_pid)]
)
def test_a_trainer_stopped_while_training_continues_only_in_its_exact_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped_by: str
) -> None:
    """A trainer that runs without the listed ``DATASET`` is stopped by its timeout, by a kill such as the kernel's when memory runs out, or by Ctrl-C, and the shell then sets the variable. Continuing its checkpoint would mix two datasets in one result, so the retry is refused; without the variable again it continues in place."""
    started = tmp_path / "started"
    limit = 3.0 if stopped_by == "timeout" else 60.0
    # Only an interrupted trial spends none of ``n_trials``.
    target = 1 if stopped_by == "ctrl-c" else 2
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        checkpoint = out.parent / "checkpoint.json"
        trained = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
        checkpoint.write_text(json.dumps([*trained, os.environ.get("DATASET", "default")]))
        if launch == 1:
            {announce_start(started)}
            if {stopped_by == "kill"}:
                os.kill(os.getpid(), 9)
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 1 + len(trained)}}))
        """,
    )

    def experiment(n_trials: int) -> Experiment:
        return _one_cell(tmp_path, trainer, n_trials, timeout_seconds_per_trial=limit)

    def press_ctrl_c() -> None:
        """Signal this process once the trainer runs."""
        deadline = time.monotonic() + 30
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.delenv("DATASET", raising=False)
    if stopped_by == "ctrl-c":
        threading.Thread(target=press_ctrl_c, daemon=True).start()
    with pytest.raises((PhaseSweepError, PhaseSweepShutdown)):
        run_experiment(experiment(1))
    monkeypatch.setenv("DATASET", "b")

    with pytest.raises(StudyFingerprintMismatchError, match='added DATASET="b"'):
        run_experiment(experiment(target))

    assert count_launches(launches) == 1
    monkeypatch.delenv("DATASET")
    run_experiment(experiment(target))
    first, retry = phase_trials(experiment(target), "p")
    assert (retry.value, retry.user_attrs[TRIAL_DIR_ATTR]) == (2, first.user_attrs[TRIAL_DIR_ATTR])


def _histories(tmp_path: Path) -> list[list[str]]:
    """Return the ``DATASET`` of every launch behind each result, from the results :data:`_CONTINUE_CHECKPOINT` trainers wrote."""
    return [json.loads(path.read_text())["history"] for path in tmp_path.rglob("r.json")]


#: Trainer statements that continue the trial's checkpoint, whose ``history`` lists the ``DATASET`` of each launch that trained it.
_CONTINUE_CHECKPOINT = """
checkpoint = out.parent / "checkpoint.json"
history = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
history.append(os.environ.get("DATASET", "default"))
checkpoint.write_text(json.dumps(history))
"""


@pytest.mark.integration
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "run"])
def test_a_trainer_killed_after_its_runner_continues_only_in_its_exact_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    """The runner is SIGKILLed while a trainer without the listed ``DATASET`` trains, and then so is the trainer, as when memory runs out. The next command is the first to read how it ended, and with the variable set it refuses the retry as it does when the runner survives. Without the variable the retry continues the checkpoint. A dry run at the target the killed trial used up says that nothing is left to select, as the run would."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""{_CONTINUE_CHECKPOINT}
if launch == 1:
    Path({str(started)!r}).with_suffix(".pid").write_text(str(os.getpid()))
    {announce_start(started)}
    time.sleep(60)
out.write_text(json.dumps({{"loss": 1, "history": history}}))
""",
    )
    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.delenv("DATASET", raising=False)
    first = _one_cell(tmp_path, trainer, 1)
    with runner_once(write_experiment_config(tmp_path / "experiment.yaml", first), started):
        pass
    os.kill(int(started.with_suffix(".pid").read_text()), signal.SIGKILL)
    (record,) = (tmp_path / "runs").rglob("attempt_lifecycle.json")
    deadline = time.monotonic() + 15
    while (ending := json.loads(record.read_text()))["state"] != "exited":
        assert time.monotonic() < deadline, "the trainer's exit was never recorded"
        time.sleep(0.05)
    assert ending["return_code"] in (-signal.SIGKILL, 128 + signal.SIGKILL)
    with pytest.raises(NoFeasibleTrialError, match="already meet n_trials=1"):
        run_experiment(first, dry_run=True)
    monkeypatch.setenv("DATASET", "b")

    with pytest.raises(StudyFingerprintMismatchError, match='added DATASET="b"'):
        run_experiment(_one_cell(tmp_path, trainer, 2), dry_run=dry_run)

    assert count_launches(launches) == 1
    monkeypatch.delenv("DATASET")
    run_experiment(_one_cell(tmp_path, trainer, 2))
    assert _histories(tmp_path) == [["default", "default"]]


@pytest.mark.integration
def test_a_corrected_variable_does_not_continue_a_checkpoint_trained_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer that ran without the listed ``DATASET`` saved a checkpoint and then failed by itself. Setting the variable may be the correction it needs, so the retry runs, but its result comes from training under the new value alone."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""{_CONTINUE_CHECKPOINT}
if launch == 1:
    raise SystemExit(1)
out.write_text(json.dumps({{"loss": 1, "history": history}}))
""",
    )
    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.delenv("DATASET", raising=False)
    with pytest.raises(PhaseSweepError, match="No completed trials"):
        run_experiment(_one_cell(tmp_path, trainer, 1))
    monkeypatch.setenv("DATASET", "b")

    assert run_experiment(_one_cell(tmp_path, trainer, 2))["p"].metric == 1

    assert count_launches(launches) == 2
    assert _histories(tmp_path) == [["b"]]


def test_an_accepted_partial_result_replays_every_time_under_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deadline left one of two cells and its partial result was accepted. After a metric change under another ``DATASET``, the result replays on the second identical run as on the first, since neither launches anything."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 2:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 1, "loss2": 2}}))
        """,
    )

    def experiment(key: str) -> Experiment:
        return _one_cell(
            tmp_path,
            trainer,
            2,
            key=key,
            search_space={"x": {"type": "categorical", "choices": [1, 2]}},
            timeout_seconds_per_phase=60.0,
            allow_incomplete_on_timeout=True,
        )

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    run_experiment(experiment("loss"))
    assert killed_while_training(cut)
    monkeypatch.setenv("DATASET", "b")

    replayed = [run_experiment(experiment("loss2"))["p"] for _ in range(2)]

    assert [(winner.trial_number, winner.metric) for winner in replayed] == [(0, 2), (0, 2)]
    assert count_launches(launches) == 2


def test_moving_a_listed_name_to_passthrough_continues_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass-through declares a value never matters, so the recorded trials stop comparing it too."""
    monkeypatch.setenv("PS_SERVICE_TOKEN", "first-made-up-secret")
    experiment = _two_phase_study(
        tmp_path, monkeypatch, ExecutionContext(inherit_env=["PS_SERVICE_TOKEN"])
    )
    monkeypatch.setenv("PS_SERVICE_TOKEN", "second-made-up-secret")
    moved = ExecutionContext(passthrough_env=["PS_SERVICE_TOKEN"])

    run_experiment(_with_targets(experiment.model_copy(update={"execution": moved}), 3))

    _assert_topped_up(experiment)


@pytest.mark.integration
def test_a_skipped_winner_is_compared_through_its_trial_recorded_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A skipped phase's winner is compared as a replayed one is: a name moved to pass-through draws no warning, and a changed listed value is named."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    caplog.set_level(logging.WARNING, logger="phasesweep")
    monkeypatch.setenv("HF_HOME", "/data/hf-cache")
    experiment = _two_phase_study(tmp_path, monkeypatch, ExecutionContext(inherit_env=["HF_HOME"]))
    moved = ExecutionContext(passthrough_env=["HF_HOME"])

    run_experiment(experiment.model_copy(update={"execution": moved}), from_phase="b")
    assert not [r for r in caplog.records if "reused winner" in r.getMessage()]

    monkeypatch.setenv("HF_HOME", "/data/other-hf")
    run_experiment(experiment, from_phase="b")
    assert sorted(r.getMessage() for r in caplog.records if "reused winner" in r.getMessage()) == [
        f"[{phase}] reused winner ran under a different trainer environment: "
        'HF_HOME "/data/hf-cache" -> "/data/other-hf" (execution.inherit_env=[\'HF_HOME\']).'
        for phase in ("a", "b")
    ]


@pytest.mark.integration
@pytest.mark.parametrize("value", [None, "made-up-hf-secret"], ids=["unset", "set"])
def test_adding_a_passthrough_name_continues_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    """A new pass-through name is a variable whose value never matters going from unset to set."""
    monkeypatch.delenv("PS_HUB_TOKEN", raising=False)
    experiment = _two_phase_study(tmp_path, monkeypatch, ExecutionContext())
    if value is not None:
        monkeypatch.setenv("PS_HUB_TOKEN", value)
    added = ExecutionContext(passthrough_env=["PS_HUB_TOKEN"])

    run_experiment(_with_targets(experiment.model_copy(update={"execution": added}), 3))

    _assert_topped_up(experiment)


@pytest.mark.integration
def test_inherit_env_none_and_an_empty_list_are_one_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``none`` and ``[]`` hand the trainer the same variables and track none, so either continues the other's study."""
    experiment = _two_phase_study(tmp_path, monkeypatch, ExecutionContext(inherit_env="none"))
    listed = ExecutionContext(inherit_env=[])

    run_experiment(_with_targets(experiment.model_copy(update={"execution": listed}), 3))

    _assert_topped_up(experiment)


@pytest.mark.integration
def test_a_changed_shell_continues_a_default_study_and_records_no_base_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default config names no ambient variable, so another ``PATH``, ``HOME`` and ``TZ`` continue the study."""
    experiment = _two_phase_study(tmp_path, monkeypatch, ExecutionContext())
    monkeypatch.setenv("PATH", f"/opt/extra/bin{os.pathsep}{_REAL_PATH}")
    monkeypatch.setenv("HOME", "/home/bob")
    monkeypatch.setenv("TZ", "Asia/Tokyo")

    run_experiment(_with_targets(experiment, 3))

    for phase in ("a", "b"):
        trials = addressed_phase_study(experiment, phase).get_trials(deepcopy=False)
        assert [trial.state for trial in trials] == [optuna.trial.TrialState.COMPLETE] * 3
        for trial in trials:
            assert trial.user_attrs[TRAINER_ENV_ATTR] == {}


def test_a_path_in_another_order_is_refused_with_the_recorded_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Order decides which entry a lookup finds first, so it stays a difference, and the message restores it."""
    monkeypatch.setenv("PATH", "/opt/a/bin:/usr/bin:/opt/a/bin:/opt/b/bin")
    experiment = make_experiment(execution=ExecutionContext(inherit_env=["PATH"]))
    study = study_with_stamped_environment(_identity(experiment))
    monkeypatch.setenv("PATH", "/usr/bin:/opt/a/bin:/opt/b/bin")

    message = _refusal(study, _identity(experiment))

    assert (
        "PATH: the same entries in another order "
        '(recorded "/opt/a/bin:/usr/bin:/opt/b/bin").' in message
    )


@pytest.mark.integration
@pytest.mark.parametrize("path_source", ["shell", "config"])
def test_missing_program_refusal_points_to_the_source_of_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_source: str
) -> None:
    """The shell prefix can restore a missing trainer only when the config lists PATH and leaves its value to the shell."""
    bin_dir = tmp_path / "venv-bin"
    bin_dir.mkdir()
    program = bin_dir / "ps-probe-train"
    program.write_text("#!/bin/sh\necho x=0.25\n", encoding="utf-8")
    program.chmod(0o755)
    phases = [
        Phase(
            name=name,
            n_trials=1,
            gpu_policy="none",
            sampler=Sampler(type="random", seed=0),
            search_space={f"{name}_x": IntParam(type="int", low=0, high=10)},
        )
        for name in ("a", "b")
    ]
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command="ps-probe-train {overrides}",
        phases=phases,
        execution=ExecutionContext(inherit_env=["PATH"]),
    )
    # A fixed base, since the refusal prints the recorded PATH with repeated entries removed
    # and the invoking shell's PATH may repeat one.
    base = os.pathsep.join(("/usr/bin", "/bin"))
    recorded = f"{bin_dir}{os.pathsep}{base}"
    monkeypatch.setenv("PATH", recorded)
    run_experiment(experiment.model_copy(update={"phases": phases[:1]}))
    if path_source == "config":
        experiment = experiment.model_copy(update={"env": {"PATH": base}})
    else:
        monkeypatch.setenv("PATH", base)

    with pytest.raises(LaunchEnvironmentError) as caught:
        run_experiment(experiment)

    if path_source == "config":
        assert "'ps-probe-train' is not on the trainer's PATH" in str(caught.value)
        assert (
            caught.value.remediation == "Put 'ps-probe-train' on the PATH the config's `env` sets."
        )
        return

    assert "'ps-probe-train' is not on the trainer's PATH, but is on the `PATH`" in str(
        caught.value
    )
    assert caught.value.remediation == (
        "Run with the recorded `PATH` to continue this experiment (prefix the command with "
        f"`env {shell_word('PATH=' + recorded)}`), or put 'ps-probe-train' on the PATH PhaseSweep is "
        "launched with."
    )
