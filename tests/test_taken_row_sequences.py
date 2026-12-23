"""What later runs and reads make of a row a child phase took from its parent's winner, whose trial directory stays under the parent."""

from __future__ import annotations

import logging
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.engine.errors import (
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
    TrialTargetRefusedError,
)
from phasesweep.engine.ledger import _resolve_storage, studies_of_phase
from phasesweep.engine.state import ATTEMPT_ID_ATTR, TRIAL_DIR_ATTR
from phasesweep.errors import PhaseSweepError
from phasesweep.runtime.json import JsonObject
from tests.conftest import (
    announce_start,
    count_launches,
    cut_trial_at_phase_deadline,
    held_run,
    invoke_cli,
    invoke_cli_boundary,
    killed_while_training,
    parent_child_experiment,
    phase_trials,
    write_counting_trainer,
    write_experiment_config,
    write_launching_trainer,
    write_xy_trainer,
)
from tests.plan_helpers import plan_lines

pytestmark = pytest.mark.integration

_MODEL: JsonObject = {"type": "required_file", "path": "model.bin"}
#: One parent cell, so a retry of the parent retrains the attempt the child took.
_ONE_CELL: JsonObject = {"search_space": {"x": {"type": "categorical", "choices": [2]}}}


def _newest_rows(experiment: Experiment, phase: str) -> list[optuna.trial.FrozenTrial]:
    """Read the rows of a phase's newest study."""
    storage = _resolve_storage(experiment.resolved_storage)
    return studies_of_phase(storage, experiment.experiment, phase)[-1].get_trials(deepcopy=False)


def test_a_running_launch_beside_a_take_reads_as_running(tmp_path: Path) -> None:
    """While the child trains its other cell, ``status``, ``status --trials`` and the dry run count the take and the running trial and find nothing wrong with the taken row's directory."""
    trainer, _ = write_xy_trainer(tmp_path, hold_y=1.0)
    config = write_experiment_config(
        tmp_path / "exp.yaml", parent_child_experiment(tmp_path, trainer)
    )

    with held_run(tmp_path, config):
        shown = [
            invoke_cli([*command, str(config), *options])
            for command, options in ((["status"], []), (["status"], ["--trials"]))
        ]
        preview = invoke_cli(["run", str(config), "--dry-run"])

    assert [result.exit_code for result in (*shown, preview)] == [0, 0, 0]
    assert "c: 1 of 2 trials (1 taken from p, 1 running)" in shown[1].output
    assert "would launch 1 trial, 1 of them a rerun (1 already finished)" in preview.output
    for result in (*shown, preview):
        assert "evidence directory" not in result.output


def test_a_take_due_after_the_first_launch_is_taken(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A run stops in the first launch of the child's repeat groups, and its grid then gains the cell its parent measured. The groups it had started train first, and the run still takes the parent's two members, as the dry run says."""
    repeats: JsonObject = {"repeats": {"key": "seed", "values": [1, 2]}}

    def experiment(trainer: Path, *cells: int) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**repeats, "n_trials": 6},
            child={
                **repeats,
                "n_trials": 2 * len(cells),
                "search_space": {"y": {"type": "categorical", "choices": [*cells]}},
            },
        )

    trainer, launches = write_xy_trainer(tmp_path, hold_y=1.0)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(trainer, 1))
    with held_run(tmp_path, config):
        pass
    before = count_launches(launches)
    grown = experiment(trainer, 1, 2, 0)

    with caplog.at_level(logging.INFO):
        run_experiment(grown, dry_run=True)
    winners = run_experiment(grown)

    assert "c  would launch 4 trials, 1 of them a rerun, and take 2 from p's winner" in plan_lines(
        caplog
    )
    assert count_launches(launches) - before == 4
    assert winners["c"].params == {"y": 0}


def test_a_dry_run_refuses_a_standing_abort_beside_a_take_to_come(tmp_path: Path) -> None:
    """The child stopped at its failure limit, and a new metric makes its parent's winner a take to come. The abort still stands, so the dry run refuses as the run does."""
    trainer, launches = write_xy_trainer(tmp_path)
    broken = trainer.read_text().replace("args.y == None", "args.y > 0")
    child: JsonObject = {
        "n_trials": 5,
        "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2, 3, 4]}},
        "max_consecutive_failures": 3,
    }
    parent: JsonObject = {"search_space": {}, "fixed_overrides": {"x": 2}, "n_trials": 1}

    def experiment(key: str, *, parent_only: bool = False) -> Experiment:
        return parent_child_experiment(
            tmp_path, trainer, parent=parent, child=child, key=key, parent_only=parent_only
        )

    run_experiment(experiment("loss", parent_only=True))
    trainer.write_text(broken)
    with pytest.raises(PhaseSweepError, match="max_consecutive_failures="):
        run_experiment(experiment("loss"))
    before = count_launches(launches)

    for dry_run in (True, False):
        with pytest.raises(PhaseAbortRefusedError, match="launches no trial: 3 consecutive"):
            run_experiment(experiment("loss2"), dry_run=dry_run)
    assert count_launches(launches) == before


def test_a_refused_environment_adds_no_take_to_the_childs_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child trained under another value of a tracked variable than its parent, and its grid then gains the cell the parent measured. A run under the parent's value is refused before it takes that result, so one ranking never holds both values and the child's value still continues its study."""
    trainer, launches = write_xy_trainer(tmp_path)
    tracked = ExecutionContext(inherit_env=["TAKE_PROBE"])

    def experiment(*cells: int, parent_only: bool = False) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            child={
                "n_trials": len(cells),
                "search_space": {"y": {"type": "categorical", "choices": [*cells]}},
            },
            parent_only=parent_only,
            execution=tracked,
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    run_experiment(experiment(1, parent_only=True))
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(1))
    before = [row.user_attrs[ATTEMPT_ID_ATTR] for row in phase_trials(experiment(1), "c")]

    monkeypatch.setenv("TAKE_PROBE", "parent")
    with pytest.raises(StudyFingerprintMismatchError, match="under another trainer environment"):
        run_experiment(experiment(1, 0))

    after = [row.user_attrs[ATTEMPT_ID_ATTR] for row in phase_trials(experiment(1, 0), "c")]
    assert after == before
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(1, 0))
    assert count_launches(launches) == 3 + 2


def test_an_accepted_partial_child_takes_its_parents_result_over_its_own_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child's gate made it train its parent's configuration itself. That trial crashed, one measured and the phase deadline cut the third, which the config accepts. Without the gate the accepted result replays with the parent's measurement in place of the crash, and wins with it."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch > 1 and args.y == 0:
            raise SystemExit(1)
        if launch == 4:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": args.y}}))
        """,
    )

    def experiment(*gates: JsonObject, parent_only: bool = False) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 1},
            child={
                "gates": list(gates),
                "n_trials": 3,
                "sampler": {"type": "grid", "seed": None},
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
                "timeout_seconds_per_phase": 60.0,
                "allow_incomplete_on_timeout": True,
            },
            parent_only=parent_only,
        )

    lent = run_experiment(experiment(parent_only=True))["p"]
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2, started=started)
    gated = run_experiment(experiment({"type": "required_file", "path": "r.json"}))["c"]
    assert killed_while_training(cut)
    assert gated.params != {"y": 0}

    winner = run_experiment(experiment())["c"]

    assert winner.attempt_id == lent.attempt_id
    assert count_launches(launches) == 4


def test_an_accepted_partial_child_keeps_its_parents_configuration_through_every_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child's timed-out grid was accepted with one cell cut and one never drawn. A new metric picks the parent's other trial, whose take stands for the earlier one, so the partial result replays without a launch and an unchanged config replays again. Under a gate the parent lacks the child trains that configuration itself instead of publishing without it."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch == 4:
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": args.y + launch / 100, "loss2": args.y - launch / 100}}))
        """,
    )

    def experiment(key: str, *gates: JsonObject) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 2, "sampler": {"type": "random", "seed": 0}},
            child={
                "gates": list(gates),
                "n_trials": 4,
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2, 3]}},
                "timeout_seconds_per_phase": 60.0,
                "allow_incomplete_on_timeout": True,
            },
            key=key,
        )

    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2, started=started)
    first = run_experiment(experiment("loss"))
    assert killed_while_training(cut)
    assert (first["p"].trial_number, first["c"].attempt_id) == (0, first["p"].attempt_id)

    for _ in range(2):
        winners = run_experiment(experiment("loss2"))
        assert winners["p"].trial_number == 1
        assert winners["c"].attempt_id == winners["p"].attempt_id
    assert count_launches(launches) == 4

    gated = run_experiment(experiment("loss", {"type": "required_file", "path": "r.json"}))
    assert gated["c"].params == first["c"].params == {"y": 0}


def test_a_metric_goal_change_previews_a_taken_row_as_the_run_reads_it(tmp_path: Path) -> None:
    """With a parent that searches nothing, only ``metric.goal`` changes. The dry run finds the taken row's directory under the parent, as the run does, and neither launches anything."""
    trainer, launches = write_xy_trainer(tmp_path)
    experiment = parent_child_experiment(
        tmp_path, trainer, parent={"n_trials": 1, "search_space": {}, "fixed_overrides": {"x": 2}}
    )
    run_experiment(experiment)
    changed = experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"goal": "maximize"})}
    )
    config = write_experiment_config(tmp_path / "exp.yaml", changed)

    preview = invoke_cli(["run", str(config), "--dry-run"])

    assert preview.exit_code == 0
    assert "would launch 0 trials and take 1 from a parent's winner" in preview.output
    assert run_experiment(changed)["c"].params == {"y": 1}
    assert count_launches(launches) == 2


def test_a_refused_target_leaves_no_take_behind(tmp_path: Path) -> None:
    """A target too low for the child's grown grid is refused before the parent's winner is taken for a cell it gained, and the target the refusal names takes it."""
    trainer, launches = write_xy_trainer(tmp_path, fail_y=1)

    def experiment(low: int, high: int, n_trials: int) -> Experiment:
        child: JsonObject = {
            "n_trials": n_trials,
            "search_space": {"y": {"type": "int", "low": low, "high": high}},
        }
        return parent_child_experiment(
            tmp_path, trainer, parent={**_ONE_CELL, "n_trials": 1}, child=child
        )

    for n_trials in (2, 3):
        run_experiment(experiment(1, 2, n_trials))
    before = phase_trials(experiment(1, 2, 3), "c")
    assert [row.state.name for row in before].count("FAIL") == 2
    with pytest.raises(TrialTargetRefusedError, match=r"too few trials .* it needs at least 5\.$"):
        run_experiment(experiment(0, 3, 4))

    assert phase_trials(experiment(1, 2, 3), "c") == before
    winners = run_experiment(experiment(0, 3, 5))
    assert winners["c"].attempt_id == winners["p"].attempt_id
    assert count_launches(launches) == 1 + 3 + 1


def test_a_child_says_when_its_parent_retrained_in_the_directory_it_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When a new parent gate retries the parent's trial in the directory the child took, the child keeps the result it holds and says its checkpoint was reused. After a metric change it takes the parent's current winner, and nothing trains again."""
    monkeypatch.setenv("COLUMNS", "500")
    trainer, launches = write_counting_trainer(tmp_path)

    def experiment(*gates: JsonObject, key: str = "loss") -> Experiment:
        parent: JsonObject = {**_ONE_CELL, "n_trials": 1 + len(gates), "gates": list(gates)}
        return parent_child_experiment(tmp_path, trainer, parent=parent, key=key)

    first = run_experiment(experiment())
    assert count_launches(launches) == 2
    (tmp_path / "saves").touch()
    config = write_experiment_config(tmp_path / "exp.yaml", experiment(_MODEL))
    capsys.readouterr()
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    shown = capsys.readouterr().err
    assert count_launches(launches) == 3
    (parent,) = [row for row in _newest_rows(experiment(_MODEL), "p") if row.value is not None]
    assert (
        Path(str(parent.user_attrs[TRIAL_DIR_ATTR])).name == str(first["p"].trial_dir).split("/")[1]
    )
    assert "was used again by a later attempt" in shown.partition("  c  ")[2]

    winners = run_experiment(experiment(_MODEL, key="loss2"))

    assert count_launches(launches) == 3
    assert winners["p"].attempt_id == parent.user_attrs[ATTEMPT_ID_ATTR]
    assert winners["c"].attempt_id == winners["p"].attempt_id != first["p"].attempt_id


def _launch_scores(
    tmp_path: Path, scores: list[float], loss2: list[float] | None = None
) -> tuple[Path, Path]:
    """Drop a trainer whose launches score ``scores`` in turn, and ``loss2`` under that key, ``scores`` again by default. Each writes its number to ``other.json`` and, once ``saves`` exists, ``model.bin``."""
    return write_launching_trainer(
        tmp_path,
        f"""
        scores = {{"loss": {scores!r}[launch - 1], "loss2": {loss2 or scores!r}[launch - 1]}}
        out.write_text(json.dumps(scores))
        (out.parent / "other.json").write_text(json.dumps({{"size": launch}}))
        if saves:
            (out.parent / "model.bin").write_text(str(launch))
        """,
    )


def test_prune_keeps_the_trial_that_wins_once_the_parent_replaces_a_taken_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child's best row is one it took. After the parent retrained that configuration worse, the next run takes the new measurement instead and selects the child's own best trial. Prune waits for that run and then keeps the trial's checkpoint."""
    trainer, launches = _launch_scores(tmp_path, [5.0, 1.0, 3.0, 2.0])

    def experiment(goal: str, parent: JsonObject, *, parent_only: bool = False) -> Experiment:
        built = parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, **parent},
            child={
                "n_trials": 3,
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
            },
            parent_only=parent_only,
        )
        metric = built.metric.model_copy(update={"goal": goal})
        return built.model_copy(update={"metric": metric})

    run_experiment(experiment("minimize", {"n_trials": 1}))
    (tmp_path / "saves").touch()
    retried: JsonObject = {"n_trials": 2, "gates": [_MODEL]}
    run_experiment(experiment("maximize", retried, parent_only=True))
    final = experiment("maximize", retried)
    config = write_experiment_config(tmp_path / "exp.yaml", final)

    assert invoke_cli_boundary(["prune", str(config), "--confirm"], monkeypatch) == 1
    run_experiment(final)
    result = invoke_cli(["prune", str(config), "--confirm"])
    assert result.exit_code == 0, result.output
    winners = run_experiment(final)

    assert count_launches(launches) == 4
    assert winners["c"].metric == 3.0
    assert (tmp_path / "runs" / "t" / str(winners["c"].trial_dir) / "r.json").exists()
