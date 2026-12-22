"""A launch refuses trials that could not start, before it allocates any.

The trial command runs through ``/bin/sh`` on the PATH the run starts with, in the trainer's
working directory. A program that PATH lacks, or a missing ``execution.cwd``, would fail every
trial before its trainer ran and record each as a failure, so the launch preflight refuses
them up front. The program check judges a plain first word when shell control flow permits.
``validate`` checks the directory and a program written with a ``/``, which do not depend on PATH.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Literal

import optuna
import pytest
from click.testing import CliRunner

from phasesweep import run_experiment
from phasesweep.cli import cli as cli_main
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import LaunchEnvironmentError, StudyFingerprintMismatchError
from phasesweep.engine.paths import _artifact_root_binding_path
from phasesweep.engine.study_policy import (
    _launch_preflight,
)
from phasesweep.engine.trial import (
    UnsetListedNames,
    _environment_identity,
    _unset_listed_names,
    unset_listed_sentence,
)
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.tracking.models import MlflowSettings
from tests.conftest import (
    cli_refusal_text,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    phase_trials,
    run_log_text,
    study_with_stamped_environment,
    write_constant_trainer,
    write_experiment_config,
)
from tests.plan_helpers import plan_text, plan_warnings

_MISSING = "phasesweep-test-no-such-trainer"


def _with_target(experiment: Experiment, n_trials: int) -> Experiment:
    """Return ``experiment`` with every phase's trial target set to ``n_trials``."""
    phases = [phase.model_copy(update={"n_trials": n_trials}) for phase in experiment.phases]
    return experiment.model_copy(update={"phases": phases})


def test_cohort_refusal_comes_before_the_program_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed listed PATH reads as a cohort change naming both entries, not as a missing program."""
    experiment = make_experiment(
        trial_command=f"{_MISSING} {{overrides}}",
        execution=ExecutionContext(inherit_env=["PATH"]),
    )
    monkeypatch.setenv("PATH", "/opt/old/bin")
    study = study_with_stamped_environment(_environment_identity(experiment, "p"))
    monkeypatch.setenv("PATH", "/opt/new/bin")

    with pytest.raises(
        StudyFingerprintMismatchError,
        match="PATH: only recorded: /opt/old/bin; only current: /opt/new/bin",
    ):
        _launch_preflight(experiment, "p", study, later=())


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(f"{_MISSING} --x 1 {{overrides}}", id="simple"),
        pytest.param(f"{_MISSING} --note 'a b' {{overrides}}", id="quoted-argument"),
        pytest.param(f"{_MISSING} --lr $LR {{overrides}}", id="parameter-argument"),
        pytest.param(f"{_MISSING} {{overrides}} >out.log", id="redirection"),
        pytest.param(f"{_MISSING} {{overrides}} >out.log 2>&1", id="file-descriptor-duplication"),
        pytest.param(f"{_MISSING} \\\n  --x 1 {{overrides}}", id="continued-command"),
        pytest.param(f"{_MISSING} --x 1 {{overrides}} && true", id="and-chain"),
        pytest.param(f"{_MISSING} --x 1 {{overrides}}\n", id="trailing-newline"),
        pytest.param(f"\n  {_MISSING} --x 1 {{overrides}}  ", id="surrounding-whitespace"),
        pytest.param(f"{_MISSING} --note 'a b' \\\n  {{overrides}} >out.log 2>&1", id="combined"),
    ],
)
def test_fresh_tree_refuses_a_missing_program_before_creating_anything(
    tmp_path: Path, command: str
) -> None:
    """A launch whose program PATH lacks is refused before it binds the tree or opens a ledger."""
    experiment = make_experiment(persistent=tmp_path, trial_command=command)

    with pytest.raises(
        PhaseSweepError, match=f"program {_MISSING!r} is not on the trainer's PATH"
    ) as caught:
        run_experiment(experiment)

    assert type(caught.value) is LaunchEnvironmentError
    assert caught.value.action is OperatorAction.FIX_CONFIG
    assert caught.value.remediation == f"Put {_MISSING!r} on the PATH PhaseSweep is launched with."
    assert not _artifact_root_binding_path(experiment).exists()
    assert not (tmp_path / "studies.journal").exists()


def test_fresh_tree_refuses_a_missing_trainer_directory_before_creating_anything(
    tmp_path: Path,
) -> None:
    """A launch whose trainer directory is missing is refused with the fix, before it binds the tree."""
    experiment = make_experiment(
        persistent=tmp_path, execution=ExecutionContext(cwd=str(tmp_path / "gone"))
    )

    with pytest.raises(PhaseSweepError, match="which is not a directory on this host") as caught:
        run_experiment(experiment)

    assert caught.value.action is OperatorAction.FIX_CONFIG
    assert caught.value.remediation == (
        f"Create {(tmp_path / 'gone').resolve()}, or set execution.cwd to an existing directory."
    )
    assert not _artifact_root_binding_path(experiment).exists()


@pytest.mark.integration
def test_resume_refuses_a_vanished_trainer_directory_without_recording_a_trial(
    tmp_path: Path,
) -> None:
    """The refusal precedes allocation, so the study holds exactly the trials it had."""
    trainer_dir = tmp_path / "trainer"
    trainer_dir.mkdir()
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        execution=ExecutionContext(cwd=str(trainer_dir)),
        n_trials=1,
    )
    run_experiment(experiment)
    before = [(trial.number, trial.state) for trial in phase_trials(experiment)]
    trainer_dir.rmdir()

    with pytest.raises(PhaseSweepError, match="which is not a directory on this host"):
        run_experiment(_with_target(experiment, 3))
    with pytest.raises(PhaseSweepError, match="which is not a directory on this host"):
        run_experiment(_with_target(experiment, 3), dry_run=True)

    assert [(trial.number, trial.state) for trial in phase_trials(experiment)] == before
    assert before == [(0, optuna.trial.TrialState.COMPLETE)]


@pytest.mark.integration
def test_resume_reports_an_experiment_wide_refusal_once_with_its_fix(tmp_path: Path) -> None:
    """Two phases that both need trials share one refusal, which keeps its type and fix line."""
    program = tmp_path / "bin" / "trainer"
    program.parent.mkdir()
    program.write_text(
        f'#!/bin/sh\nexec {sys.executable} {write_constant_trainer(tmp_path)} "$@"\n'
    )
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
        phases=phases,
        trial_command="trainer --out {trial_dir}/r.json {overrides}",
        env={"PATH": f"{program.parent}:/usr/bin:/bin"},
    )
    run_experiment(experiment)
    program.unlink()

    for dry_run in (False, True):
        with pytest.raises(PhaseSweepError, match="program 'trainer' is not on") as caught:
            run_experiment(_with_target(experiment, 3), dry_run=dry_run)

        error = caught.value
        assert type(error) is LaunchEnvironmentError
        assert str(error).count("is not on the trainer's PATH") == 1
        assert "multiple unsafe studies" not in str(error)
        assert error.action is OperatorAction.FIX_CONFIG
        assert error.remediation == "Put 'trainer' on the PATH the config's `env` sets."
        assert cli_refusal_text(error).endswith(f"\nfix: {error.remediation}")
    assert len(phase_trials(experiment, "a")) == len(phase_trials(experiment, "b")) == 1


def test_validate_checks_the_trainer_directory_but_not_the_program(tmp_path: Path) -> None:
    """Every shell gives the same directory answer; the launch's PATH need not be this shell's."""
    config = tmp_path / "experiment.yaml"
    write_experiment_config(
        config,
        make_experiment(workdir=tmp_path / "runs", trial_command=f"{_MISSING} {{overrides}}"),
    )
    invoke_cli(["validate", str(config)])

    write_experiment_config(
        config,
        make_experiment(
            workdir=tmp_path / "runs", execution=ExecutionContext(cwd=str(tmp_path / "gone"))
        ),
    )
    result = CliRunner().invoke(cli_main, ["validate", str(config)])
    assert result.exit_code != 0
    assert isinstance(result.exception, PhaseSweepError)
    assert "which is not a directory on this host" in str(result.exception)


_TOKEN = "PS_TEST_UNSET_TOKEN"
_SECOND = "PS_TEST_UNSET_OTHER"


def _unset_names(experiment: Experiment) -> UnsetListedNames:
    """Judge ``experiment``'s listed names against the environment a launch composes."""
    return _unset_listed_names(experiment.execution, _environment_identity(experiment, "p").values)


@pytest.mark.parametrize(
    ("execution", "env", "expected"),
    [
        pytest.param(
            ExecutionContext(passthrough_env=[_TOKEN]),
            {},
            UnsetListedNames((), (_TOKEN,)),
            id="passthrough-name-unset",
        ),
        pytest.param(
            ExecutionContext(inherit_env=[_TOKEN]),
            {},
            UnsetListedNames((_TOKEN,), ()),
            id="inherit-name-unset",
        ),
        pytest.param(
            ExecutionContext(inherit_env=[_SECOND], passthrough_env=[_TOKEN]),
            {},
            UnsetListedNames((_SECOND,), (_TOKEN,)),
            id="both-keys",
        ),
        pytest.param(
            ExecutionContext(inherit_env=["TZ", "PATH"], passthrough_env=["TMPDIR"]),
            {},
            UnsetListedNames((), ()),
            id="built-in-names-never-reported",
        ),
        pytest.param(
            ExecutionContext(inherit_env=[_SECOND], passthrough_env=[_TOKEN]),
            {_TOKEN: "x", _SECOND: "y"},
            UnsetListedNames((), ()),
            id="env-supplies-the-names",
        ),
        pytest.param(
            ExecutionContext(inherit_env="all", passthrough_env=[_TOKEN]),
            {},
            UnsetListedNames((), (_TOKEN,)),
            id="all-judges-only-passthrough",
        ),
    ],
)
def test_unset_listed_names_reports_only_names_nothing_supplies(
    monkeypatch: pytest.MonkeyPatch,
    execution: ExecutionContext,
    env: dict[str, str],
    expected: UnsetListedNames,
) -> None:
    """A listed name that is unset and that neither ``env`` nor a built-in covers is reported under its key."""
    for name in (_TOKEN, _SECOND, "TZ", "TMPDIR"):
        monkeypatch.delenv(name, raising=False)

    assert _unset_names(make_experiment(execution=execution, env=env)) == expected


def test_unset_listed_names_skips_a_set_name_and_a_tracker_composed_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A set name and one the MLflow block binds into the trainer environment are not reported."""
    monkeypatch.setenv(_TOKEN, "value")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    experiment = make_experiment(
        execution=ExecutionContext(passthrough_env=[_TOKEN, "MLFLOW_TRACKING_URI"])
    ).model_copy(
        update={
            "mlflow": MlflowSettings(
                tracking_uri="http://127.0.0.1:5000", experiment_name="phasesweep"
            )
        }
    )

    assert _unset_names(experiment) == UnsetListedNames((), ())


@pytest.mark.parametrize(
    ("unset", "where", "sentence"),
    [
        pytest.param(
            UnsetListedNames((), ("HF_TOKEN",)),
            "launch",
            "execution.passthrough_env lists `HF_TOKEN`, which is not set where phasesweep is "
            "launched, so the trainer starts without it; set it there, or remove the name if "
            "the trainer does not need it.",
            id="one-passthrough-name",
        ),
        pytest.param(
            UnsetListedNames(("A", "B", "C"), ()),
            "launch",
            "execution.inherit_env lists `A`, `B` and `C`, which are not set where phasesweep "
            "is launched, so the trainer starts without them; set them there, or remove the "
            "names if the trainer does not need them.",
            id="three-inherit-names",
        ),
        pytest.param(
            UnsetListedNames(("A",), ("B",)),
            "mcp",
            "execution.inherit_env lists `A` and execution.passthrough_env lists `B`, which "
            "are not set in the environment the MCP server runs trials with, so the trainer "
            "starts without them; set them in the client's server entry, or remove the names "
            "if the trainer does not need them.",
            id="both-keys-under-mcp",
        ),
        pytest.param(
            UnsetListedNames(("PYTHONPATH",), ()),
            "mcp-stripped",
            "execution.inherit_env lists `PYTHONPATH`, which the MCP server's runner never "
            "receives, so the trainer starts without it; set it in the config's env, or remove "
            "the name if the trainer does not need it.",
            id="stripped-under-mcp",
        ),
    ],
)
def test_unset_listed_sentence_names_the_key_and_agrees_in_number(
    unset: UnsetListedNames, where: Literal["launch", "mcp", "mcp-stripped"], sentence: str
) -> None:
    """The sentence names each key that lists an unset name, pluralizes, and carries names only."""
    assert unset_listed_sentence(unset, where=where) == sentence
    assert unset_listed_sentence(UnsetListedNames((), ()), where=where) is None


def _unset_token_experiment(tmp_path: Path) -> Experiment:
    """Build a two-phase experiment listing an unset pass-through name."""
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
    return make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        phases=phases,
        execution=ExecutionContext(passthrough_env=[_TOKEN]),
    )


_TOKEN_SENTENCE = (
    f"execution.passthrough_env lists `{_TOKEN}`, which is not set where phasesweep is "
    "launched, so the trainer starts without it; set it there, or remove the name if the "
    "trainer does not need it."
)


def test_a_real_run_warns_once_before_its_first_trial_that_a_listed_name_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two phases' preflights report one unset listed name once, on the console and in ``run.log``, and the run still succeeds. A dry run earlier in the same process does not use the warning up."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv(_TOKEN, raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    experiment = _unset_token_experiment(tmp_path)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    run_experiment(experiment, dry_run=True)
    capsys.readouterr()

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    console = capsys.readouterr().err
    run_log = run_log_text(experiment)
    for stream in (console, run_log):
        assert " ".join(stream.split()).count(_TOKEN_SENTENCE) == 1
    first_trial = console.index("trial 0") if "trial 0" in console else len(console)
    assert console.index(_TOKEN) < first_trial


def test_a_dry_run_lists_the_unset_name_with_the_plan_warnings_and_validate_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A dry run reports an unset listed name once among the plan's warnings; ``validate`` reads no environment and stays silent."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    monkeypatch.delenv(_TOKEN, raising=False)
    experiment = _unset_token_experiment(tmp_path)

    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)

    assert plan_warnings(caplog) == [_TOKEN_SENTENCE]

    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    output = invoke_cli(["validate", str(config)]).output
    assert "not set where phasesweep is launched" not in " ".join(output.split())
    assert "names any listed environment variable that is unset" in " ".join(output.split())


def test_a_set_listed_name_adds_no_warning_and_no_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A listed name that is set produces no sentence, and a dry run never prints its value."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    monkeypatch.setenv(_TOKEN, "s3cret-value")

    with caplog.at_level(logging.INFO):
        run_experiment(_unset_token_experiment(tmp_path), dry_run=True)

    assert plan_warnings(caplog) == []
    assert "s3cret-value" not in plan_text(caplog)
