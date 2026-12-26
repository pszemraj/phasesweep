"""``--from-phase`` carries published winners, skips absent unrelated ones and refuses a skipped phase the config no longer fits."""

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    StudyFingerprintMismatchError,
)
from tests.conftest import bounded_metric, invoke_cli_boundary, make_experiment
from tests.experiments import phase_payload, write_experiment


def test_from_phase_runs_independent_arm_after_failure(tmp_path: Path) -> None:
    """An aborted arm cannot prevent an independent arm from being resumed."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage="auto",
        trial_command="test {phase} = arm_b && echo x=0.5 {overrides}",
        metric=bounded_metric(),
        phases=[
            Phase(
                name=name,
                n_trials=1,
                max_consecutive_failures=1,
                gpu_policy="none",
                sampler=Sampler(type="random", seed=0),
                search_space={name: IntParam(type="int", low=0, high=1)},
            )
            for name in ("arm_a", "arm_b")
        ],
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)

    for _run in ("trains", "replays"):
        winners = run_experiment(experiment, from_phase="arm_b")
        assert set(winners) == {"arm_b"}
        assert winners["arm_b"].metric == 0.5


def _chained(
    workdir: Path,
    *,
    choices: tuple[int, ...] = (1, 2),
    command: str = "echo x=0.5 {overrides}",
    inherits: tuple[str, ...] = ("parent",),
) -> Experiment:
    """Build a ``parent`` grid over ``lr`` and a one-trial ``child``, on auto storage under ``workdir``."""
    parent = Phase(
        name="parent",
        n_trials=len(choices),
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"lr": CategoricalParam(type="categorical", choices=list(choices))},
    )
    child = Phase(name="child", n_trials=1, gpu_policy="none", inherits=list(inherits))
    return make_experiment(
        workdir=workdir,
        storage="auto",
        trial_command=command,
        metric=bounded_metric(),
        phases=[parent, child],
    )


def test_from_phase_retains_a_published_independent_winner(tmp_path: Path) -> None:
    """A resumed phase that inherits nothing still publishes the earlier phase's winner beside its own."""
    experiment = _chained(tmp_path, inherits=())
    original = run_experiment(experiment)

    resumed = run_experiment(experiment, from_phase="child")

    assert set(resumed) == {"parent", "child"}
    assert resumed["parent"].source == original["parent"].source


@pytest.mark.parametrize("change", ["command", "added-value"])
def test_from_phase_compares_a_skipped_phase_with_its_study_first(
    tmp_path: Path, change: str
) -> None:
    """A skipped phase whose study the config no longer fits is refused with the change, and one its study can continue under names the phase to run instead."""
    run_experiment(_chained(tmp_path))
    changed = (
        _chained(tmp_path, command="echo x=0.7 {overrides}")
        if change == "command"
        else _chained(tmp_path, choices=(1, 2, 3))
    )

    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError) as refused:
            run_experiment(changed, from_phase="child", dry_run=dry_run)
        if change == "command":
            assert "Changed: trial_command: " in str(refused.value)
        else:
            assert refused.value.remediation == "Run with `--from-phase parent`."

    if change == "command":
        with pytest.raises(StudyFingerprintMismatchError, match="Changed: trial_command: "):
            run_experiment(changed, from_phase="parent")
    else:
        winners = run_experiment(changed, from_phase="parent")
        assert winners["parent"].completion["finished_trials"] == 3


def test_from_phase_names_the_skipped_phase_to_reread(tmp_path: Path) -> None:
    """A changed reading setting points to the skipped phase that must re-read its trials, and that run trains nothing again."""
    original = _chained(tmp_path)
    previous = run_experiment(original)
    changed = original.model_copy(
        update={"metric": original.metric.model_copy(update={"goal": "maximize"})}
    )

    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError) as refused:
            run_experiment(changed, from_phase="child", dry_run=dry_run)
        assert refused.value.remediation == "Run with `--from-phase parent`."

    replayed = run_experiment(changed, from_phase="parent")
    assert replayed["child"].source == previous["child"].source


def test_cli_from_phase_into_a_workdir_without_results_names_the_phase_to_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A skipped phase with nothing published is refused with the run that trains it, and creates no directory."""
    config = write_experiment(
        tmp_path / "refine.yaml",
        storage="auto",
        workdir=str(tmp_path / "runs"),
        phases=[
            phase_payload(name="parent", gpu_policy="none"),
            phase_payload(name="child", gpu_policy="none", inherits=["parent"], search_space={}),
        ],
    )

    assert invoke_cli_boundary(["run", str(config), "--from-phase", "child"], monkeypatch) == 1

    assert capsys.readouterr().err.endswith("fix: Run with `--from-phase parent`.\n")
    assert not (tmp_path / "runs").exists()
