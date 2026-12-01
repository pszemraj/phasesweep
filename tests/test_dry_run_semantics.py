"""A preview refuses incompatible recorded semantics before promising replay."""

from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Sampler
from phasesweep.engine.errors import (
    ResumeWinnerMissingError,
    StudyFingerprintMismatchError,
    TrialTargetRefusedError,
)
from phasesweep.evidence.models import JsonExtractor, LogRegexExtractor
from tests.conftest import (
    invoke_cli_boundary,
    make_experiment,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import tree_snapshot


@pytest.mark.parametrize(
    ("changed", "phase_name"),
    [
        pytest.param("search_space", "a", id="search_space-a"),
        pytest.param("search_space", "b", id="search_space-b"),
        pytest.param("trainer_config", None, id="trainer_config"),
        pytest.param("cwd", None, id="cwd"),
    ],
)
def test_dry_run_refuses_changed_recorded_semantics(
    tmp_path: Path, changed: str, phase_name: str | None
) -> None:
    """First and later studies use the real run's precise fingerprint refusal."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage="auto",
        trial_command="echo x=0.5 {overrides}",
        metric=Metric(
            extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.]+)")
        ),
        execution=ExecutionContext(cwd=str(tmp_path)),
        phases=[
            Phase(
                name=name,
                n_trials=1,
                gpu_policy="none",
                sampler=Sampler(type="random", seed=0),
                search_space={name: CategoricalParam(type="categorical", choices=[1, 2])},
            )
            for name in ("a", "b")
        ],
    )
    run_experiment(experiment)
    updated = experiment.model_dump(mode="json")
    if changed == "search_space":
        updated["phases"][0 if phase_name == "a" else 1]["search_space"][phase_name]["choices"] = [
            1,
            3,
        ]
    elif changed == "trainer_config":
        updated["trainer_config"] = {"base": 2}
    else:
        updated["execution"]["cwd"] = str(tmp_path / "other")
    modified = type(experiment).model_validate(updated)
    before = tree_snapshot(tmp_path / "runs")

    with pytest.raises(StudyFingerprintMismatchError, match="Changed:"):
        run_experiment(modified, dry_run=True)

    assert tree_snapshot(tmp_path / "runs") == before


@pytest.mark.parametrize(
    "phases",
    [
        pytest.param(
            [
                Phase(name="parent", n_trials=1, fixed_overrides={"depth": 2}),
                Phase(name="child", n_trials=1, inherits=["parent"]),
            ],
            id="fixed_only",
        ),
        pytest.param(
            [
                Phase(
                    name="arch",
                    fixed_overrides={"model_family": "llama"},
                    n_trials=1,
                    search_space={"n_layers": CategoricalParam(type="categorical", choices=[4, 8])},
                ),
                Phase(
                    name="lr",
                    inherits=["arch"],
                    n_trials=1,
                    search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-3, log=True)},
                ),
            ],
            id="sampled",
        ),
    ],
)
def test_dry_run_refuses_missing_inherited_winner(tmp_path: Path, phases: list[Phase]) -> None:
    """A missing required parent cannot become a plausible preview placeholder."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        phases=phases,
    )

    with pytest.raises(
        ResumeWinnerMissingError, match=f"Winner file missing for phase {phases[0].name!r}"
    ):
        run_experiment(experiment, from_phase=phases[1].name, dry_run=True)

    assert not (tmp_path / "runs").exists()


def test_dry_run_exits_nonzero_when_both_outcomes_of_its_one_re_read_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One re-read either measures or fails, so refusals of both outcomes refuse the dry run."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        args, _ = ap.parse_known_args()
        Path(args.out).write_text(json.dumps({"loss": 1.0, "acc": 2.0}))
        """,
    )

    def fixed(key: str, n_trials: int) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trial_command=f"{trainer} --out {{trial_dir}}/r.json {{overrides}}",
            metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key=key)),
            phases=[
                Phase(
                    name="p",
                    n_trials=n_trials,
                    gpu_policy="none",
                    fixed_overrides={"x": 1},
                    max_consecutive_failures=1,
                )
            ],
        )

    run_experiment(fixed("acc", 1))
    reread = fixed("loss", 2)
    config = write_experiment_config(tmp_path / "reread.yaml", reread)
    before = tree_snapshot(tmp_path / "runs")

    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 1
    err = capsys.readouterr().err
    assert "is refused whichever way its re-read ends. If it measures:" in err
    assert "If it fails:" in err
    assert "\nfix: " in err
    assert tree_snapshot(tmp_path / "runs") == before
    with pytest.raises(TrialTargetRefusedError):
        run_experiment(reread)
