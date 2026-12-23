"""What later runs and reads make of a row a child phase took from its parent's winner, whose trial directory stays under the parent."""

from __future__ import annotations

from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.engine.errors import StudyFingerprintMismatchError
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


def test_a_refused_environment_adds_no_take_to_the_childs_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child started under another value of a tracked variable than its parent. A run under the parent's value is refused before it takes the parent's winner, so the child's value still continues its study."""
    trainer, launches = write_xy_trainer(tmp_path)
    tracked = ExecutionContext(inherit_env=["TAKE_PROBE"])

    def experiment(n_trials: int, *, parent_only: bool = False) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            child={"n_trials": n_trials, "allow_partial_grid": True},
            parent_only=parent_only,
            execution=tracked,
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    run_experiment(experiment(1, parent_only=True))
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(1))
    before = [row.user_attrs[ATTEMPT_ID_ATTR] for row in phase_trials(experiment(1), "c")]

    monkeypatch.setenv("TAKE_PROBE", "parent")
    with pytest.raises(StudyFingerprintMismatchError, match="different trainer environment"):
        run_experiment(experiment(2))

    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in phase_trials(experiment(2), "c")] == before
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(2))
    assert count_launches(launches) == 3 + 2


def test_a_take_never_mixes_two_environments_across_a_reading_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child trained one cell under another value than its parent. A metric change addresses a new study, still empty, so the run judges the child's kept trial as well and is refused under the parent's value instead of ranking the two values together."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        loss = args.y + (5 if os.environ["TAKE_PROBE"] == "parent" else 0)
        out.write_text(json.dumps({"loss": loss, "loss2": 2 * loss}))
        """,
    )

    def experiment(n_trials: int, key: str, *, parent_only: bool = False) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 1},
            child={"n_trials": n_trials, "allow_partial_grid": True},
            key=key,
            parent_only=parent_only,
            execution=ExecutionContext(inherit_env=["TAKE_PROBE"]),
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    run_experiment(experiment(1, "loss", parent_only=True))
    monkeypatch.setenv("TAKE_PROBE", "child")
    run_experiment(experiment(1, "loss"))
    monkeypatch.setenv("TAKE_PROBE", "parent")

    with pytest.raises(StudyFingerprintMismatchError, match="different trainer environment"):
        run_experiment(experiment(2, "loss2"))

    assert count_launches(launches) == 2


def test_a_changed_reading_under_another_environment_leaves_the_take_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child took its parent's winner and aborted on its own cells. Under a new metric and another value of a tracked variable, the child keeps its failures and trains the parent's cell itself, so the parent's measurement is never ranked beside a trial of the other value."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        parent = os.environ["TAKE_PROBE"] == "parent"
        if parent and args.y:
            raise SystemExit(1)
        loss = args.y + (5 if parent else 0)
        out.write_text(json.dumps({"loss": loss, "loss2": 2 * loss}))
        """,
    )

    def experiment(key: str, limit: int) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 1},
            child={
                "n_trials": 3,
                "max_consecutive_failures": limit,
                "search_space": {"y": {"type": "categorical", "choices": [0, 1, 2]}},
            },
            key=key,
            execution=ExecutionContext(inherit_env=["TAKE_PROBE"]),
        )

    monkeypatch.setenv("TAKE_PROBE", "parent")
    with pytest.raises(PhaseSweepError, match="aborted"):
        run_experiment(experiment("loss", 2))
    assert count_launches(launches) == 3
    monkeypatch.setenv("TAKE_PROBE", "child")

    winners = run_experiment(experiment("loss2", 9))

    assert (winners["p"].metric, winners["c"].metric) == (10, 0)
    assert winners["c"].attempt_id != winners["p"].attempt_id
    ranked = [row for row in _newest_rows(experiment("loss2", 9), "c") if row.value is not None]
    assert [row.value for row in ranked] == [0]
    assert count_launches(launches) == 3 + 1


def test_an_accepted_partial_child_replays_beside_the_take_of_a_new_parent_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child's timed-out grid was accepted with one cell cut and one never drawn. A new metric picks the parent's other trial, whose take stands for the earlier one, so the partial result replays without a launch and an unchanged config replays again."""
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

    def experiment(key: str) -> Experiment:
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 2, "sampler": {"type": "random", "seed": 0}},
            child={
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
    assert "would launch 0 trials across 0 phases" in preview.output
    assert run_experiment(changed)["c"].params == {"y": 1}
    assert count_launches(launches) == 2


def test_a_refused_target_leaves_no_take_behind(tmp_path: Path) -> None:
    """A target above the grid is refused before the parent's winner is taken, so the config the refusal asks to restore still runs."""
    trainer, launches = write_xy_trainer(tmp_path)

    def experiment(n_trials: int) -> Experiment:
        # This seed draws y=1 first, so the first trial leaves the parent's cell for a take.
        child: JsonObject = {
            "n_trials": n_trials,
            "allow_partial_grid": True,
            "sampler": {"type": "grid", "seed": 0},
        }
        return parent_child_experiment(
            tmp_path, trainer, parent={**_ONE_CELL, "n_trials": 1}, child=child
        )

    first = run_experiment(experiment(1))
    assert first["c"].params == {"y": 1}
    with pytest.raises(PhaseSweepError, match="n_trials"):
        run_experiment(experiment(3))

    assert [row.params for row in phase_trials(experiment(1), "c")] == [{"y": 1}]
    assert run_experiment(experiment(1))["c"].attempt_id == first["c"].attempt_id
    assert count_launches(launches) == 2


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
    assert "was reused by a later attempt" in shown.partition("  c  ")[2]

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


@pytest.mark.parametrize("together", [False, True], ids=["one-edit-at-a-time", "both-edits"])
def test_two_edits_give_the_same_cohort_together_as_one_at_a_time(
    tmp_path: Path, together: bool
) -> None:
    """A seeded random child draws y=0, 1, 0. It trained the first two under a gate its parent lacks. Dropping the gate and raising the target gives the third draw the parent's measurement either way, and keeps both of the child's own."""
    trainer, launches = _launch_scores(tmp_path, [0.25, 5.0, 1.0])

    def experiment(n_trials: int, *gates: JsonObject, parent_only: bool = False) -> Experiment:
        child: JsonObject = {
            "n_trials": n_trials,
            "sampler": {"type": "random", "seed": 0},
            "search_space": {"y": {"type": "categorical", "choices": [0, 1]}},
            "gates": list(gates),
        }
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**_ONE_CELL, "n_trials": 1},
            child=child,
            parent_only=parent_only,
        )

    run_experiment(experiment(2, parent_only=True))
    (tmp_path / "saves").touch()
    run_experiment(experiment(2, _MODEL))
    if not together:
        run_experiment(experiment(2))
    winners = run_experiment(experiment(3))

    assert count_launches(launches) == 3
    assert sorted(str(row.value) for row in _newest_rows(experiment(3), "c")) == [
        "0.25",
        "1.0",
        "5.0",
    ]
    assert winners["c"].attempt_id == winners["p"].attempt_id


def test_a_new_parent_winner_leaves_the_childs_own_attempt_at_its_draw(tmp_path: Path) -> None:
    """The child took the parent's first attempt and trained the same configuration again for a later draw. A new metric key makes the parent's second attempt its winner, which takes the first draw. The child's own attempt, now its best, keeps the draw it was trained for, and nothing launches."""
    trainer, launches = _launch_scores(
        tmp_path, [1.0, 2.0, 3.0, 3.0, 3.0], [2.0, 1.0, 0.5, 0.1, 0.6]
    )

    def experiment(key: str) -> Experiment:
        sampler: JsonObject = {"type": "random", "seed": 0}
        child: JsonObject = {
            "n_trials": 4,
            "sampler": sampler,
            "search_space": {"y": {"type": "categorical", "choices": [0, 1]}},
        }
        parent = {**_ONE_CELL, "n_trials": 2, "sampler": sampler}
        return parent_child_experiment(tmp_path, trainer, parent=parent, child=child, key=key)

    first = run_experiment(experiment("loss"))
    launched = count_launches(launches)

    winners = run_experiment(experiment("loss2"))

    assert winners["c"].metric == 0.1
    assert count_launches(launches) == launched
    held = {row.user_attrs[ATTEMPT_ID_ATTR] for row in _newest_rows(experiment("loss2"), "c")}
    assert winners["p"].attempt_id in held
    assert first["p"].attempt_id not in held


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
