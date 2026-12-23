"""Independent resumes retain published winners and skip absent unrelated ones."""

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Experiment, Metric, Phase
from phasesweep.config.search import IntParam, Sampler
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


@pytest.mark.parametrize("changed_setting", ["goal", "goal-and-training", "constraint", "gate"])
def test_from_phase_names_the_skipped_phase_to_reread(tmp_path: Path, changed_setting: str) -> None:
    """Changing a reading setting points to the skipped phase that must re-read its trials."""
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
            assert "Skipped phase 'parent' was selected under a different config." in message
            assert "Run with `--from-phase parent`, which reuses" in message
        else:
            assert (
                "Skipped phase 'parent' was selected under different reading settings." in message
            )
            assert "Run with `--from-phase parent` to re-read the phase's kept trials." in message

    if training_changed:
        with pytest.raises(StudyFingerprintMismatchError, match="fixed_overrides.width"):
            run_experiment(changed, from_phase="parent")
    if changed_setting == "goal":
        replayed = run_experiment(changed, from_phase="parent")
        assert {name: winner.source for name, winner in replayed.items()} == {
            name: winner.source for name, winner in previous.items()
        }


def test_cli_from_phase_into_a_workdir_without_results_names_the_fix(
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
    assert error.startswith("phasesweep: Winner file missing for phase 'parent'")
    assert "operational error" not in error
    assert "no generation has been published" in error
    assert error.rstrip().endswith("fix: Run without --from-phase so the earlier phases run first.")
    assert not (tmp_path / "alt").exists()
