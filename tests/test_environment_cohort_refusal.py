"""A study continues only in the environment its trials recorded, which holds nothing the config does not name."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import (
    StudyFingerprintMismatchError,
)
from phasesweep.engine.launch_environment import _validate_environment_cohort
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.engine.state import (
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
)
from phasesweep.engine.trial import _environment_identity
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.runtime import process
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
from tests.plan_helpers import plan_lines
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


@pytest.mark.parametrize(
    "initial,changes,inherit_env,expected",
    [
        pytest.param(
            {},
            {"PATH": "/opt/new/bin:/usr/bin:/opt/first/bin"},
            ["PATH"],
            "Compared with trial 0: PATH: only current: /opt/new/bin; shared entries in another "
            'order (recorded "/opt/first/bin:/usr/bin").',
            id="reordered-and-added-path",
        ),
        pytest.param(
            {"XDG_CACHE_HOME": "/data/cache"},
            {"XDG_CACHE_HOME": None, "HF_HOME": "/data/hf-cache", "TZ": "Asia/Tokyo"},
            ["HF_HOME", "XDG_CACHE_HOME", "TZ"],
            'Compared with trial 0: TZ "Europe/Berlin" -> "Asia/Tokyo"; HF_HOME not recorded -> '
            '"/data/hf-cache"; removed XDG_CACHE_HOME (was "/data/cache").',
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
    """The refusal compares this shell with a recorded trial, variable by variable, and names the config key to change."""
    experiment = make_experiment(execution=ExecutionContext(inherit_env=inherit_env))
    for name, value in initial.items():
        monkeypatch.setenv(name, value)
    study = study_with_stamped_environment(_environment_identity(experiment, "p"))
    for name, value in changes.items():
        if value is None:
            monkeypatch.delenv(name)
        else:
            monkeypatch.setenv(name, value)

    with pytest.raises(StudyFingerprintMismatchError) as caught:
        _validate_environment_cohort(
            study, make_experiment().phases[0], _environment_identity(experiment, "p"), root=Path()
        )
    assert expected in str(caught.value)
    assert caught.value.action is OperatorAction.FIX_CONFIG
    assert "execution.passthrough_env" in str(caught.value.remediation)


@pytest.mark.integration
def test_configured_passthrough_values_can_change_on_replay_and_topup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Built-in and listed pass-through names reach the trainer without pinning a study, and the ledger never holds their values."""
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

    assert _environment_identity(changed, "p").values.items() >= env.items()
    first, second = addressed_phase_study(changed).trials
    assert (
        first.user_attrs[TRAINER_ENV_ATTR]
        == second.user_attrs[TRAINER_ENV_ATTR]
        == {"MODE": "train"}
    )
    assert first.user_attrs[TRAINER_ENV_DIGEST_ATTR] == second.user_attrs[TRAINER_ENV_DIGEST_ATTR]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (ExecutionContext(), ExecutionContext()),
        (ExecutionContext(inherit_env="all"), ExecutionContext(inherit_env="all")),
        (ExecutionContext(inherit_env="none"), ExecutionContext(inherit_env=[])),
        (ExecutionContext(inherit_env=["TZ"]), ExecutionContext(passthrough_env=["TZ"])),
        (ExecutionContext(), ExecutionContext(passthrough_env=["PS_HUB_TOKEN"])),
    ],
    ids=["default", "all", "none-to-empty-list", "listed-to-passthrough", "added-passthrough"],
)
def test_a_shell_that_changes_only_untracked_variables_continues_the_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: ExecutionContext,
    after: ExecutionContext,
) -> None:
    """Another ``PATH``, ``HOME`` and ``TZ`` and a new token continue every study whose config does not list them, and a listed name moved to passthrough no longer counts."""
    experiment = _two_phase_study(tmp_path, monkeypatch, before)
    monkeypatch.setenv("PATH", f"/opt/extra/bin{os.pathsep}{_REAL_PATH}")
    monkeypatch.setenv("HOME", "/home/bob")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    monkeypatch.setenv("PS_HUB_TOKEN", "made-up-secret")

    run_experiment(_with_targets(experiment.model_copy(update={"execution": after}), 3))

    for phase in ("a", "b"):
        assert [trial.state.name for trial in phase_trials(experiment, phase)] == ["COMPLETE"] * 3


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
def test_a_rotated_listed_credential_is_named_without_either_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal and run.log name a credential-looking variable without printing a value."""
    monkeypatch.setenv("PS_SERVICE_TOKEN", "first-made-up-secret")
    experiment = _two_phase_study(
        tmp_path, monkeypatch, ExecutionContext(inherit_env=["PS_SERVICE_TOKEN"])
    )
    monkeypatch.setenv("PS_SERVICE_TOKEN", "second-made-up-secret")

    with pytest.raises(
        StudyFingerprintMismatchError, match="under another trainer environment"
    ) as caught:
        run_experiment(_with_targets(experiment, 3))

    text = cli_refusal_text(caught.value)
    log = run_log_text(experiment)
    assert text.count("Compared with trial 1: PS_SERVICE_TOKEN changed.") == 2
    assert "PS_SERVICE_TOKEN changed" in log
    for secret in ("first-made-up-secret", "second-made-up-secret"):
        assert secret not in text
        assert secret not in log


@pytest.mark.integration
def test_listing_the_variable_every_trial_missed_continues_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Trials that all failed on a variable the config did not list define no cohort, so listing it and raising the target measures in the same study. A name that is listed and still unset is reported as unset, and a measured trial does hold the study to its value."""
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
    assert "execution.inherit_env lists `MY_DATA_SCALE`, which is not set" in caplog.text

    monkeypatch.setenv("MY_DATA_SCALE", "0.5")
    winners = run_experiment(experiment(4, "DATASET", "MY_DATA_SCALE"))

    assert (winners["p"].trial_number, winners["p"].metric) == (3, 0.5)
    monkeypatch.setenv("MY_DATA_SCALE", "0.25")
    with pytest.raises(StudyFingerprintMismatchError, match='MY_DATA_SCALE "0.5" -> "0.25"'):
        run_experiment(experiment(5, "DATASET", "MY_DATA_SCALE"))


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


def test_kept_trials_behind_a_retry_refuse_a_launch_under_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match='DATASET "a" -> "b"'):
            run_experiment(experiment(5, "loss2"), dry_run=dry_run)

    assert count_launches(launches) == 4


def test_a_finished_trainer_whose_result_was_refused_holds_the_study_to_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trainer finished without the key the config names, which a corrected reading can still score. Retrying under another ``DATASET`` is refused, so the two values never end up in one ranking."""
    trainer = write_constant_trainer(tmp_path, key="loss2", value=1)
    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    with pytest.raises(PhaseSweepError, match="has no winner"):
        run_experiment(_one_cell(tmp_path, trainer, 1))
    monkeypatch.setenv("DATASET", "b")

    with pytest.raises(StudyFingerprintMismatchError, match='DATASET "a" -> "b"'):
        run_experiment(_one_cell(tmp_path, trainer, 2))

    monkeypatch.setenv("DATASET", "a")
    winners = run_experiment(_one_cell(tmp_path, trainer, 1, key="loss2"))
    assert (winners["p"].trial_number, winners["p"].metric) == (0, 1)


@pytest.mark.parametrize("sampler", ["tpe", "grid"])
def test_a_corrected_value_continues_a_phase_whose_trainers_failed_under_a_wrong_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sampler: str
) -> None:
    """Two of three values fail under a wrong ``DATASET``. Under the corrected one the third trains, and a target raised past the values then retries the two, although a result now holds the study to the corrected value."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if os.environ["DATASET"] == "wrong":
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": 1}))
        """,
    )

    def experiment(n_trials: int) -> Experiment:
        return _one_cell(
            tmp_path,
            trainer,
            n_trials,
            sampler={"type": sampler, "seed": 0},
            search_space={"x": {"type": "categorical", "choices": [1, 2, 3]}},
            allow_partial_grid=sampler == "grid" and n_trials < 3,
        )

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "wrong")
    with pytest.raises(PhaseSweepError, match="has no winner"):
        run_experiment(experiment(2))
    monkeypatch.setenv("DATASET", "right")

    for n_trials in (3, 5):
        run_experiment(experiment(n_trials))
        assert count_launches(launches) == n_trials

    measured = [trial for trial in phase_trials(experiment(5), "p") if trial.value is not None]
    assert sorted(trial.params["x"] for trial in measured) == [1, 2, 3]


@pytest.mark.parametrize("written", ["", "{}"], ids=["empty-log", "config"])
def test_a_trainer_stopped_while_it_loads_starts_over_under_a_corrected_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, written: str
) -> None:
    """A trainer is killed while it loads a wrong ``DATASET``. If it left no content, the dry run under the corrected value announces a retry in a new directory, and the run trains there. A file with content might be a checkpoint, so both refuse; once the directory that the refusal names is deleted, the retry starts over too."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        (out.parent / "logs").mkdir()
        (out.parent / "logs" / "started").write_text({written!r})
        if os.environ["DATASET"] == "wrong":
            os.kill(os.getpid(), 9)
        out.write_text(json.dumps({{"loss": 1}}))
        """,
    )
    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "wrong")
    with pytest.raises(PhaseSweepError, match="has no winner"):
        run_experiment(_one_cell(tmp_path, trainer, 1))
    monkeypatch.setenv("DATASET", "right")
    raised = _one_cell(tmp_path, trainer, 2)
    if written:
        study = addressed_phase_study(raised)
        current = _environment_identity(raised, "p")
        # Each check must base its refusal and recovery advice on the same observation.
        with patch.object(
            process, "read_attempt_lifecycle", wraps=process.read_attempt_lifecycle
        ) as read:
            for check in (1, 2):
                with pytest.raises(StudyFingerprintMismatchError, match="continue what was saved"):
                    _validate_environment_cohort(
                        study, raised.phases[0], current, root=_experiment_dir(raised)
                    )
                assert read.call_count == check
        for dry_run in (True, False):
            with pytest.raises(StudyFingerprintMismatchError) as refusal:
                run_experiment(raised, dry_run=dry_run)
            text = cli_refusal_text(refusal.value)
            assert "or start trial 0 over by deleting its directory." in text
        named = re.search(r"continue what was saved in (\S+)\.\n", text)
        assert named is not None
        shutil.rmtree(named[1])
    caplog.set_level(logging.INFO)
    caplog.clear()

    run_experiment(raised, dry_run=True)

    announced = "p  would rerun trial 0 in a new directory: trial 0 trained there under another "
    assert any(line.startswith(announced) for line in plan_lines(caplog))
    assert run_experiment(raised)["p"].trial_number == 1
    first, retry = phase_trials(raised, "p")
    assert first.user_attrs[TRIAL_DIR_ATTR] != retry.user_attrs[TRIAL_DIR_ATTR]
    assert count_launches(launches) == 2


@pytest.mark.parametrize("dataset", ["a", "b"])
def test_a_failed_trials_checkpoint_never_continues_in_another_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str
) -> None:
    """A trial trains on ``DATASET=a``, saves a checkpoint and dies on a variable the config does not list. With that variable listed, the retry launches at step 0 in a directory of its own, under the same ``DATASET`` or another, since the checkpoint trained without the variable."""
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
    with pytest.raises(PhaseSweepError, match="has no winner"):
        run_experiment(_one_cell(tmp_path, trainer, 1))
    monkeypatch.setenv("DATASET", dataset)

    winner = run_experiment(listed(2))["p"]
    first, retry = phase_trials(listed(2), "p")
    assert (winner.trial_number, winner.metric) == (1, 0.5)
    assert first.user_attrs[TRIAL_DIR_ATTR] != retry.user_attrs[TRIAL_DIR_ATTR]


def test_a_renamed_phase_never_spends_its_budget_on_another_datasets_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The only failed cell on dataset a can win on b, even at the original target."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if os.environ["DATASET"] == "a" and args.x == 3:
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": (args.x - 3) ** 2}))
        """,
        arguments=('"--out", required=True', '"--x", type=int'),
    )

    def config(name: str) -> Experiment:
        return _one_cell(
            tmp_path,
            trainer,
            4,
            name=name,
            search_space={"x": {"type": "categorical", "choices": [1, 2, 3, 4]}},
        )

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    assert run_experiment(config("p"))["p"].metric == 1
    monkeypatch.setenv("DATASET", "b")
    renamed = config("q")
    run_experiment(renamed, dry_run=True)
    winner = run_experiment(renamed)["q"]
    assert winner.params == {"x": 3}
    assert all(row.value is not None for row in phase_trials(renamed, "q"))
    assert run_experiment(renamed)["q"].attempt_id == winner.attempt_id
    assert count_launches(launches) == 8


def test_a_renamed_retry_resumes_only_its_datasets_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching datasets and back before a rename leaves one retry chain per dataset."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        checkpoint = out.parent / "last.ckpt"
        step = int(checkpoint.read_text()) if checkpoint.exists() else 0
        checkpoint.write_text(str(step + 1))
        if launch < 5:
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": 10 - step}))
        """,
    )

    def config(name: str, dataset: str, target: int) -> Experiment:
        return _one_cell(
            tmp_path, trainer, target, name=name, sampler={"type": "random", "seed": 0}
        ).model_copy(update={"env": {"DATASET": dataset}, "execution": ExecutionContext()})

    monkeypatch.setenv("PATH", _REAL_PATH)
    for index, (name, dataset, target) in enumerate(
        [("p", "a", 1), ("p", "b", 1), ("p", "a", 2), ("q", "b", 3)], 1
    ):
        with pytest.raises(PhaseSweepError, match="has no winner"):
            run_experiment(config(name, dataset, target))
        assert count_launches(launches) == index
    last = config("q", "b", 5)
    assert run_experiment(last)["q"].metric == 8
    assert count_launches(launches) == 5


def test_restoring_the_environment_resumes_its_own_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A retry under another dataset leaves the first dataset's work available when restored."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        checkpoint = out.parent / "last.ckpt"
        start = int(checkpoint.read_text()) if checkpoint.exists() else 0
        if launch <= 2:
            checkpoint.write_text("90" if os.environ["DATASET"] == "a" else "20")
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": 100 - start}))
        """,
    )
    monkeypatch.setenv("PATH", _REAL_PATH)
    for target, dataset in ((1, "a"), (1, "b"), (2, "b")):
        monkeypatch.setenv("DATASET", dataset)
        with pytest.raises(PhaseSweepError, match="has no winner"):
            run_experiment(_one_cell(tmp_path, trainer, target))
        assert count_launches(launches) == target

    prune_trial_directories(
        _one_cell(tmp_path, trainer, 2), planned=lambda _: None, deleted=lambda *_: None
    )
    monkeypatch.setenv("DATASET", "a")
    restored = _one_cell(tmp_path, trainer, 3)
    with caplog.at_level(logging.INFO):
        run_experiment(restored, dry_run=True)
    winner = run_experiment(restored)["p"]
    assert winner.metric == 10
    first, other, retry = phase_trials(restored, "p")
    assert first.user_attrs[TRIAL_DIR_ATTR] != other.user_attrs[TRIAL_DIR_ATTR]
    assert retry.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]
    assert "in a new directory" not in " ".join(plan_lines(caplog))
    assert run_experiment(restored)["p"].attempt_id == winner.attempt_id
    assert count_launches(launches) == 3


def _resume_after_dataset_refusal(
    experiment: Experiment, launches: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse a changed dataset before launch, then resume in the original environment.

    :param Experiment experiment: Retry of a trainer stopped with a checkpoint.
    :param Path launches: Log written by the trainer on each launch.
    :param pytest.MonkeyPatch monkeypatch: Test environment with the dataset initially unset.
    """
    monkeypatch.setenv("DATASET", "b")
    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match='DATASET not recorded -> "b"'):
            run_experiment(experiment, dry_run=dry_run)
    assert count_launches(launches) == 1
    monkeypatch.delenv("DATASET")
    run_experiment(experiment)


@pytest.mark.integration
def test_a_trainer_stopped_while_training_continues_only_in_its_exact_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer that runs without the listed ``DATASET`` is stopped by its timeout, and the shell then sets the variable. Continuing its checkpoint would mix two datasets in one result, so the retry is refused; without the variable again it continues in place."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        checkpoint = out.parent / "checkpoint.json"
        trained = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
        checkpoint.write_text(json.dumps([*trained, os.environ.get("DATASET", "default")]))
        if launch == 1:
            time.sleep(60)
        out.write_text(json.dumps({"loss": 1 + len(trained)}))
        """,
    )

    experiment = _one_cell(tmp_path, trainer, 1, timeout_seconds_per_trial=3.0)

    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.delenv("DATASET", raising=False)
    with pytest.raises(PhaseSweepError):
        run_experiment(experiment)
    raised = _with_targets(experiment, 2)
    _resume_after_dataset_refusal(raised, launches, monkeypatch)
    first, retry = phase_trials(raised, "p")
    assert (retry.value, retry.user_attrs[TRIAL_DIR_ATTR]) == (2, first.user_attrs[TRIAL_DIR_ATTR])


@pytest.mark.integration
def test_a_trainer_killed_after_its_runner_continues_only_in_its_exact_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner is SIGKILLed while a trainer without the listed ``DATASET`` trains, and then so is the trainer, as when memory runs out. With the variable set, the next dry run and run refuse the retry; without it the retry continues the checkpoint."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        checkpoint = out.parent / "checkpoint.json"
        history = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
        history.append(os.environ.get("DATASET", "default"))
        checkpoint.write_text(json.dumps(history))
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
    _resume_after_dataset_refusal(_one_cell(tmp_path, trainer, 2), launches, monkeypatch)
    (result,) = tmp_path.rglob("r.json")
    assert json.loads(result.read_text())["history"] == ["default", "default"]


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


@pytest.mark.integration
def test_restored_tracking_refuses_a_mixed_winner_on_replay_and_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A borrowed score and a local score must still agree once a name is tracked again."""
    monkeypatch.setenv("PATH", _REAL_PATH)
    monkeypatch.setenv("DATASET", "a")
    p, q = [
        Phase(
            name=name,
            n_trials=3 - low,
            gpu_policy="none",
            sampler=Sampler(type="grid"),
            search_space={"x": IntParam(type="int", low=low, high=2)},
        )
        for name, low in (("p", 2), ("q", 1))
    ]
    original = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        phases=[p],
        execution=ExecutionContext(inherit_env=["DATASET"]),
    )
    run_experiment(original)
    monkeypatch.setenv("DATASET", "b")
    shared = original.model_copy(
        update={"phases": [p, q], "execution": ExecutionContext(passthrough_env=["DATASET"])}
    )
    run_experiment(shared)
    assert {
        trial.user_attrs[TRAINER_ENV_ATTR].get("DATASET") for trial in phase_trials(shared, "q")
    } == {"a", None}

    monkeypatch.setenv("DATASET", "a")
    child = Phase(name="r", n_trials=1, gpu_policy="none", inherits=["q"], fixed_overrides={"y": 1})
    restored = original.model_copy(update={"phases": [p, q, child]})
    for start in (None, "r"):
        for dry_run in (True, False):
            with pytest.raises(
                StudyFingerprintMismatchError, match="phase 'q'.*more than one.*DATASET"
            ):
                run_experiment(restored, from_phase=start, dry_run=dry_run)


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
    assert 'HF_HOME "/data/hf-cache" -> "/data/other-hf"' in caplog.text


def test_a_killed_trial_whose_retry_ran_holds_no_later_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer is killed under a tracked ``DATASET``, the variable moves to passthrough and the retry finishes. Nothing continues the killed trial's checkpoint again, so the config can drop the name altogether and train another value."""
    fail = tmp_path / "fail"
    fail.touch()
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if Path({str(fail)!r}).exists():
            (out.parent / "checkpoint").write_text("1")
            os.kill(os.getpid(), 9)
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
    with pytest.raises(PhaseSweepError, match="has no winner"):
        run_experiment(experiment(1, [1], ExecutionContext(inherit_env=["DATASET"])))
    fail.unlink()
    run_experiment(experiment(2, [1], ExecutionContext(passthrough_env=["DATASET"])))

    run_experiment(experiment(3, [1, 2], ExecutionContext()))

    assert count_launches(launches) == 3
