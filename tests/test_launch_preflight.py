"""A launch refuses trials that could not start, before it allocates any and records each as a failure."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest
from click.testing import CliRunner

from phasesweep import run_experiment
from phasesweep.cli import cli as cli_main
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.engine.errors import LaunchEnvironmentError
from phasesweep.engine.paths import _artifact_root_binding_path
from phasesweep.engine.trial import (
    UnsetListedNames,
    _environment_identity,
    _unset_listed_names,
)
from phasesweep.errors import OperatorAction, PhaseSweepError
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    phase_trials,
    run_log_text,
    write_constant_trainer,
    write_experiment_config,
)

_MISSING = "phasesweep-test-no-such-trainer"


def _with_target(experiment: Experiment, n_trials: int) -> Experiment:
    """Return ``experiment`` with every phase's trial target set to ``n_trials``."""
    phases = [phase.model_copy(update={"n_trials": n_trials}) for phase in experiment.phases]
    return experiment.model_copy(update={"phases": phases})


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(f"{_MISSING} --lr $LR {{overrides}}", id="parameter-argument"),
        pytest.param(f"{_MISSING} --x 1 {{overrides}} && true", id="and-chain"),
        pytest.param(
            f"\n  {_MISSING} --note 'a b' \\\n  {{overrides}} >out.log 2>&1\n", id="combined"
        ),
    ],
)
def test_fresh_tree_refuses_a_missing_program_before_creating_anything(
    tmp_path: Path, command: str
) -> None:
    """A launch whose program PATH lacks is refused before it binds the tree or opens a ledger."""
    experiment = make_experiment(persistent=tmp_path, trial_command=command)

    with pytest.raises(
        LaunchEnvironmentError, match=f"program {_MISSING!r} is not on the trainer's PATH"
    ) as caught:
        run_experiment(experiment)

    assert caught.value.action is OperatorAction.FIX_CONFIG
    assert not _artifact_root_binding_path(experiment).exists()
    assert not (tmp_path / "studies.journal").exists()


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


@pytest.mark.parametrize(
    ("execution", "env", "expected"),
    [
        pytest.param(
            ExecutionContext(inherit_env=[_SECOND], passthrough_env=[_TOKEN]),
            {},
            UnsetListedNames((_SECOND,), (_TOKEN,)),
            id="both-keys",
        ),
        pytest.param(
            ExecutionContext(
                inherit_env=["TZ", "PHASESWEEP_TRIAL_DIR", "CUDA_VISIBLE_DEVICES"],
                passthrough_env=["TMPDIR", _TOKEN],
            ),
            {_TOKEN: "x"},
            UnsetListedNames((), ()),
            id="built-in-per-trial-and-env-names",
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
    """A listed name that is unset and that neither ``env``, a built-in nor the launch itself covers is reported under its key."""
    for name in (_TOKEN, _SECOND, "TZ", "TMPDIR", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)

    values = _environment_identity(make_experiment(execution=execution, env=env), "p").values
    assert _unset_listed_names(execution, values) == expected


_TOKEN_SENTENCE = (
    f"execution.passthrough_env lists `{_TOKEN}`, which is not set where phasesweep is "
    "launched, so the trainer starts without it."
)


def test_a_real_run_warns_once_before_its_first_trial_that_a_listed_name_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two phases' preflights report one unset listed name once, on the console and in ``run.log``, and the run still succeeds."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv(_TOKEN, raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        phases=[Phase(name=name, n_trials=1, gpu_policy="none") for name in ("a", "b")],
        execution=ExecutionContext(passthrough_env=[_TOKEN]),
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    console = capsys.readouterr().err
    run_log = run_log_text(experiment)
    for stream in (console, run_log):
        assert " ".join(stream.split()).count(_TOKEN_SENTENCE) == 1
    assert console.index(_TOKEN) < console.index("trial 0")
