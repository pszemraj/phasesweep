"""Independent resumes retain published winners and skip absent unrelated ones."""

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    StudyFingerprintMismatchError,
)
from phasesweep.evidence.models import LogRegexExtractor, RequiredFileGate
from tests.conftest import after_banner, cli_refusal_text, invoke_cli_boundary, make_experiment
from tests.experiments import phase_payload, write_experiment


def test_from_phase_runs_independent_arm_after_failure(tmp_path: Path) -> None:
    """An aborted arm cannot prevent an independent arm from being resumed."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage="auto",
        trial_command="test {phase} = arm_b && echo x=0.5 {overrides}",
        metric=Metric(
            extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.]+)")
        ),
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

    winners = run_experiment(experiment, from_phase="arm_b")

    assert set(winners) == {"arm_b"}
    assert winners["arm_b"].metric == 0.5
    assert run_experiment(experiment, from_phase="arm_b")["arm_b"].metric == 0.5


def test_from_phase_retains_a_published_independent_winner(tmp_path: Path) -> None:
    """An independent resume carries earlier published results without requiring absent ones."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage="auto",
        trial_command="echo x=0.5 {overrides}",
        metric=Metric(
            extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.]+)")
        ),
        phases=[Phase(name=name, n_trials=1, gpu_policy="none") for name in ("arm_a", "arm_b")],
    )
    original = run_experiment(experiment)

    resumed = run_experiment(experiment, from_phase="arm_b")

    assert set(resumed) == {"arm_a", "arm_b"}
    assert resumed["arm_a"].source == original["arm_a"].source
    assert resumed["arm_a"].metric == original["arm_a"].metric


def _chained_experiment(workdir: Path) -> Experiment:
    """Two phases where ``child`` inherits ``parent``, on auto storage under ``workdir``."""
    return make_experiment(
        workdir=workdir,
        storage="auto",
        trial_command="echo x=0.5 {overrides}",
        metric=Metric(
            extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.]+)")
        ),
        phases=[
            Phase(name="parent", n_trials=1, gpu_policy="none"),
            Phase(name="child", n_trials=1, gpu_policy="none", inherits=["parent"]),
        ],
    )


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("change", ["command", "removed-value", "added-value"])
def test_from_phase_compares_a_skipped_phase_with_its_study_first(
    tmp_path: Path, change: str, dry_run: bool
) -> None:
    """A skipped phase whose study the config no longer fits is refused as a run of that phase would be, with the changed key's old and new value. A change its study can continue under names the phase to run instead."""

    def experiment(choices: list[int], command: str = "echo x=0.5 {overrides}") -> Experiment:
        built = _chained_experiment(tmp_path / "runs")
        parent = built.phases[0].model_copy(
            update={
                "n_trials": len(choices),
                "sampler": Sampler(type="grid"),
                "search_space": {"lr": CategoricalParam(type="categorical", choices=choices)},
            }
        )
        phases = [parent, built.phases[1]]
        return built.model_copy(update={"phases": phases, "trial_command": command})

    run_experiment(experiment([1, 2]))
    changed = {
        "command": experiment([1, 2], "echo x=0.7 {overrides}"),
        "removed-value": experiment([1, 3]),
        "added-value": experiment([1, 2, 3]),
    }[change]

    with pytest.raises(StudyFingerprintMismatchError) as refused:
        run_experiment(changed, from_phase="child", dry_run=dry_run)

    if change == "added-value":
        assert cli_refusal_text(refused.value) == (
            "Skipped phase 'parent' was selected under a different config.\n"
            "fix: Run with `--from-phase parent`."
        )
        winners = run_experiment(changed, from_phase="parent")
        assert winners["parent"].completion["finished_trials"] == 3
        return
    assert {
        "command": 'Changed: trial_command: "echo x=0.5 {overrides}" -> "echo x=0.7 {overrides}".',
        "removed-value": "Changed: phase.search_space.lr.choices: [1,2] -> [1,3].",
    }[change] in str(refused.value)
    with pytest.raises(StudyFingerprintMismatchError) as same:
        run_experiment(changed, from_phase="parent", dry_run=dry_run)
    assert cli_refusal_text(same.value).startswith(cli_refusal_text(refused.value).split("\n")[0])


@pytest.mark.parametrize("changed_setting", ["goal", "goal-and-training", "constraint", "gate"])
def test_from_phase_names_the_skipped_phase_to_reread(tmp_path: Path, changed_setting: str) -> None:
    """Changing a reading setting points to the skipped phase that must re-read its trials. A changed trainer input beside it is named first."""
    original = _chained_experiment(tmp_path / "runs")
    previous = run_experiment(original)
    if changed_setting == "constraint":
        constraint = Constraint(name="x", max=1, extractor=original.metric.extractor)
        changed = original.model_copy(update={"constraints": [constraint]})
    elif changed_setting == "gate":
        gate = RequiredFileGate(type="required_file", path="done")
        parent = original.phases[0].model_copy(update={"gates": [gate]})
        changed = original.model_copy(update={"phases": [parent, original.phases[1]]})
    else:
        changed = original.model_copy(
            update={"metric": original.metric.model_copy(update={"goal": "maximize"})}
        )
    training_changed = changed_setting == "goal-and-training"
    if training_changed:
        parent = changed.phases[0].model_copy(update={"fixed_overrides": {"width": 64}})
        changed = changed.model_copy(update={"phases": [parent, changed.phases[1]]})

    for dry_run in (True, False):
        with pytest.raises(StudyFingerprintMismatchError) as refused:
            run_experiment(changed, from_phase="child", dry_run=dry_run)
        message = cli_refusal_text(refused.value)
        if training_changed:
            assert "Changed: phase.fixed_overrides.width: " in message
        else:
            assert message == (
                "Skipped phase 'parent' was selected under different reading settings.\n"
                "fix: Run with `--from-phase parent`."
            )

    if training_changed:
        with pytest.raises(StudyFingerprintMismatchError, match="fixed_overrides.width"):
            run_experiment(changed, from_phase="parent")
    if changed_setting == "goal":
        replayed = run_experiment(changed, from_phase="parent")
        assert {name: winner.source for name, winner in replayed.items()} == {
            name: winner.source for name, winner in previous.items()
        }


def test_cli_from_phase_into_a_workdir_without_results_names_the_phase_to_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI prints the refusal in its `phasesweep:` format with a fix line, and creates no directory."""
    config = write_experiment(
        tmp_path / "refine.yaml",
        experiment="t",
        trial_command="echo x=0.5 {overrides}",
        override_format="argparse",
        metric={"extractor": {"type": "log_regex", "pattern": r"x=(?P<value>[0-9.]+)"}},
        storage="auto",
        workdir=str(tmp_path / "runs"),
        phases=[
            phase_payload(name="parent", gpu_policy="none"),
            phase_payload(
                name="child",
                gpu_policy="none",
                inherits=["parent"],
                search_space={"y": {"type": "int", "low": 0, "high": 10}},
            ),
        ],
    )

    status = invoke_cli_boundary(
        ["run", "--set", f"workdir={tmp_path / 'alt'}", "--from-phase", "child", str(config)],
        monkeypatch,
    )

    assert status == 1
    error = after_banner(capsys.readouterr().err)
    assert error.splitlines() == [
        "phasesweep: Skipped phase 'parent' has no published winner.",
        "fix: Run with `--from-phase parent`.",
    ]
    assert not (tmp_path / "alt").exists()
