"""Reuse sibling training at the target's own draws, budgets and failure boundaries."""

from __future__ import annotations

import logging
import shlex
from pathlib import Path
from typing import Literal
from unittest.mock import DEFAULT, patch

import optuna
import pytest
from optuna.samplers._base import _CONSTRAINTS_KEY

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import (
    LaunchEnvironmentError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    PhaseTrialsFailedError,
    StudyFingerprintMismatchError,
    TrialTargetRefusedError,
    phase_timeout,
)
from phasesweep.engine.optuna import tpe_feasibility
from phasesweep.engine.paths import _experiment_dir, _generation_config_snapshot_path
from phasesweep.engine.read import read_status
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
)
from phasesweep.engine.study_policy import _allocation_contexts, _record_reruns
from phasesweep.engine.trial import TrialResult
from phasesweep.engine.trial_dirs import producing_attempts
from phasesweep.evidence.models import JsonExtractor
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    cut_trial_at_phase_deadline,
    killed_while_training,
    make_experiment,
    record_accepted_partial_timeout,
    study_name,
    write_trainer,
)
from tests.conftest import count_launches as _launches
from tests.conftest import json_key_metric as _metric
from tests.conftest import reading_experiment as _experiment
from tests.ledger_fixtures import tree_changes, tree_snapshot


def _trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Write two equivalent readings, and optionally fail x=2 after counting its launch."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, sys
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1)
        ap.add_argument("--y", type=float, default=0)
        args = ap.parse_args()
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, file=handle)
        if args.x == 2 and Path({str(tmp_path / "fail")!r}).exists():
            sys.exit(7)
        loss = (args.x - 3) ** 2 + args.y
        Path(args.out).write_text(json.dumps({{"loss": loss, "acc": 100 + loss}}))
        """,
    )
    return trainer, launches


def _phase(sampler: Literal["grid", "random", "tpe"], n_trials: int) -> Phase:
    """Build a partial grid or seeded stochastic search with the same training contract."""
    space = (
        {"x": CategoricalParam(type="categorical", choices=[1, 2, 3])}
        if sampler == "grid"
        else {"x": FloatParam(type="float", low=0.1, high=3)}
    )
    settings = Sampler(type="grid") if sampler == "grid" else Sampler(type=sampler, seed=11)
    if sampler == "tpe":
        settings = settings.model_copy(update={"n_startup_trials": 1})
    return Phase(
        name="p",
        n_trials=n_trials,
        gpu_policy="none",
        allow_partial_grid=sampler == "grid",
        sampler=settings,
        search_space=space,
    )


def _config(
    tmp_path: Path,
    trainer: Path,
    phase: Phase,
    key: str = "loss",
    goal: str = "minimize",
) -> Experiment:
    """Read a trainer's selected JSON key without changing its launch command."""
    return make_experiment(
        persistent=tmp_path,
        trial_command=f"{shlex.quote(str(trainer))} --out {{trial_dir}}/r.json {{overrides}}",
        metric=Metric(
            name="score", goal=goal, extractor=JsonExtractor(type="json", path="r.json", key=key)
        ),
        phases=[phase],
    )


@pytest.mark.integration
def test_recovered_abort_accepts_sibling_draw_under_raised_target(tmp_path: Path) -> None:
    """A recovery target covers an adopted draw on both the recovering run and its replay."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        args, _ = parser.parse_known_args()
        count = Path(__file__).with_name("count")
        n = int(count.read_text()) + 1 if count.exists() else 1
        count.write_text(str(n))
        args.out.write_text(json.dumps({"alt": -n} if n == 2 else {"alt": -n, "loss": -n}))
        """,
    )
    phase = _phase("random", 2).model_copy(update={"max_consecutive_failures": 1})
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(_config(tmp_path, trainer, phase))
    raised = phase.model_copy(update={"n_trials": 3})
    donor = run_experiment(_config(tmp_path, trainer, raised, "alt"))["p"]
    target = _config(tmp_path, trainer, raised)
    for _ in range(2):
        winner = run_experiment(target)["p"]
        assert (winner.metric, winner.attempt_id) == (-3, donor.attempt_id)
    assert trainer.with_name("count").read_text() == "3"


@pytest.mark.integration
def test_returning_grid_reuses_finished_draws_without_launch_resources(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Preview and replay preserve sibling physical attempts even when the trainer is gone."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    raised = phase.model_copy(update={"n_trials": 3})
    wider = phase.model_copy(
        update={
            "n_trials": 4,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
        }
    )
    sibling = _config(tmp_path, trainer, wider, "acc")
    run_experiment(sibling)
    donors = addressed_phase_study(sibling).trials
    target = _config(tmp_path, trainer, raised)
    trainer.unlink()
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "would re-read 2 kept trials from other reading studies" in caplog.text
    assert "target met (3 of 3 trials recorded): would select from the re-read" in caplog.text
    run_experiment(target)
    rows = addressed_phase_study(target).trials

    assert _launches(launches) == 4
    assert sorted(row.params["x"] for row in rows) == [1, 2, 3]
    by_value = {row.params["x"]: row for row in donors}
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == [
        by_value[row.params["x"]].user_attrs[ATTEMPT_ID_ATTR] for row in rows
    ]
    assert all(RERUN_OF_ATTR not in row.user_attrs for row in rows)
    assert [row.value for row in rows] == [(row.params["x"] - 3) ** 2 for row in rows]
    assert read_status(target)["publication_integrity"] == "ok"
    run_experiment(target)
    assert _launches(launches) == 4


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_repeated_configs_keep_independent_draw_slots(
    tmp_path: Path, sampler: Literal["random", "tpe"]
) -> None:
    """Independent equal-parameter draws take separate slots in every reading."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase(sampler, 1).model_copy(
        update={"search_space": {"x": IntParam(type="int", low=1, high=1)}}
    )
    run_experiment(_config(tmp_path, trainer, phase))
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 3}), "acc")
    run_experiment(sibling)
    donors = addressed_phase_study(sibling).trials
    for target in (2, 3, 4):
        config = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": target}))
        run_experiment(config)
        rows = addressed_phase_study(config).trials
        assert len(rows) == target
        assert len({row.user_attrs[ATTEMPT_ID_ATTR] for row in rows}) == target
        assert _launches(launches) == max(3, target)
        assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows[:3]] == [
            row.user_attrs[ATTEMPT_ID_ATTR] for row in donors[:target]
        ]


@pytest.mark.integration
def test_grown_grid_reuses_a_later_donor_between_parallel_launches(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unmatched next cell neither hides a later donor nor inflates the preview's count."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(sibling)
    donor = addressed_phase_study(sibling).trials[-1]
    grown = phase.model_copy(
        update={
            "n_trials": 4,
            "n_jobs": 2,
            "allow_no_gpu_isolation": True,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
        }
    )
    target = _config(tmp_path, trainer, grown)
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "p  would launch 2 trials" in caplog.text
    assert _launches(launches) == 2
    run_experiment(target)

    rows = addressed_phase_study(target).trials
    assert _launches(launches) == 4
    assert sorted(row.params["x"] for row in rows) == [1, 2, 3, 4]
    assert donor.user_attrs[ATTEMPT_ID_ATTR] in [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows]
    assert read_status(target)["publication_integrity"] == "ok"


@pytest.mark.integration
@pytest.mark.parametrize("sibling", [False, True], ids=["one-study", "between-launches"])
def test_a_top_up_after_passing_through_a_tracked_variable_keeps_one_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sibling: bool
) -> None:
    """An unchanged TZ logged by only some trials needs pass-through to continue the grid."""
    monkeypatch.setenv("TZ", "UTC")
    trainer, launches = _trainer(tmp_path)
    pinned = ExecutionContext(inherit_env=["TZ"])
    passed = ExecutionContext(passthrough_env=["TZ"])
    run_experiment(
        _config(tmp_path, trainer, _phase("grid", 1)).model_copy(update={"execution": pinned})
    )
    other = _config(tmp_path, trainer, _phase("grid", 2), "acc" if sibling else "loss")
    run_experiment(other.model_copy(update={"execution": passed}))
    grown = _phase("grid", 4).model_copy(
        update={"search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])}}
    )
    target = _config(tmp_path, trainer, grown)
    for dry in (True, False):
        with pytest.raises(StudyFingerprintMismatchError) as refusal:
            run_experiment(target.model_copy(update={"execution": pinned}), dry_run=dry)
        assert "Move `TZ` to execution.passthrough_env" in refusal.value.remediation
        assert _launches(launches) == 2

    fixed = target.model_copy(update={"execution": passed})
    assert run_experiment(fixed)["p"].params == {"x": 3}
    assert sorted(row.params["x"] for row in addressed_phase_study(fixed).trials) == [1, 2, 3, 4]
    assert _launches(launches) == 4


@pytest.mark.integration
def test_returning_tpe_study_adopts_every_sibling_draw(tmp_path: Path) -> None:
    """A returning TPE study adopts every draw a sibling trained, whatever order it ranks them in."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("tpe", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    raised = phase.model_copy(update={"n_trials": 3})
    sibling = _config(tmp_path, trainer, raised, "acc", "maximize")
    run_experiment(sibling)
    donors = addressed_phase_study(sibling).trials
    target = _config(tmp_path, trainer, raised)

    run_experiment(target)

    rows = addressed_phase_study(target).trials
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == [
        row.user_attrs[ATTEMPT_ID_ATTR] for row in donors
    ]
    assert _launches(launches) == 3


@pytest.mark.integration
@pytest.mark.parametrize("fixed", [False, True], ids=["searched", "fixed"])
def test_a_reread_tpe_row_stores_the_constraint_only_where_tpe_samples(
    tmp_path: Path, fixed: bool
) -> None:
    """A re-read row of a ``tpe`` phase stores TPE's feasibility constraint, except for a fixed configuration, whose sampler is never TPE."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("tpe", 1)
    if fixed:
        phase = phase.model_copy(update={"search_space": {}, "fixed_overrides": {"x": 2.0}})
    run_experiment(_config(tmp_path, trainer, phase, "acc"))
    target = _config(tmp_path, trainer, phase)
    run_experiment(target)

    (row,) = addressed_phase_study(target).trials
    assert _launches(launches) == 1
    assert (_CONSTRAINTS_KEY in row.system_attrs) is not fixed
    assert (tpe_feasibility(phase, target, row) == {}) is fixed


@pytest.mark.integration
@pytest.mark.parametrize("interrupted_fill", [False, True])
def test_fill_preview_counts_donors_outside_its_source(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, interrupted_fill: bool
) -> None:
    """Bound new launches after a fresh or interrupted fill without writing its ledger."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase, "acc"))
    run_experiment(_config(tmp_path, trainer, phase))
    two = phase.model_copy(update={"n_trials": 2})
    sibling = _config(tmp_path, trainer, two, "acc")
    run_experiment(sibling)
    grown = two.model_copy(
        update={"search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])}}
    )
    run_experiment(_config(tmp_path, trainer, grown))
    target = _config(
        tmp_path, trainer, grown.model_copy(update={"n_trials": 3}), "loss", "maximize"
    )
    if interrupted_fill:
        with (
            patch.object(
                reread_ops,
                "read_finished_attempt",
                side_effect=phase_timeout("re-read stopped", scope="run", experiment=target),
            ),
            pytest.raises(PhaseTimeoutError),
        ):
            run_experiment(target)
        # Other studies recorded x=3 and x=4 under the loss extraction, so both are kept
        # unread; the x=2 re-read times out.
        assert [row.params["x"] for row in addressed_phase_study(target).trials] == [3, 4]
    trainer.unlink()
    journal = tmp_path / "studies.journal"
    before = journal.read_bytes()
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)

    assert "target met (3 of 3 trials recorded): would select from the re-read" in caplog.text
    sparse = _config(
        tmp_path, trainer, grown.model_copy(update={"n_trials": 4}), "loss", "maximize"
    )
    with pytest.raises(LaunchEnvironmentError, match="not an executable file"):
        run_experiment(sparse, dry_run=True)
    assert journal.read_bytes() == before
    run_experiment(target)
    assert _launches(launches) == 3
    rows = addressed_phase_study(target).trials
    assert [row.params["x"] for row in rows] == [3, 4, 2]
    assert (
        rows[-1].user_attrs[ATTEMPT_ID_ATTR]
        == addressed_phase_study(sibling).trials[-1].user_attrs[ATTEMPT_ID_ATTR]
    )
    assert read_status(target)["publication_integrity"] == "ok"


@pytest.mark.integration
def test_preview_finds_the_directory_of_a_trial_carried_under_a_new_number(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A dry run resolves a carried trial's directory by the attempt that opened it, as the run does, when the new study numbers that trial differently."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase, "acc"))
    run_experiment(_config(tmp_path, trainer, phase))
    two = phase.model_copy(update={"n_trials": 2})
    source = _config(tmp_path, trainer, two, "acc")
    run_experiment(source)
    grown = two.model_copy(
        update={"search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])}}
    )
    run_experiment(_config(tmp_path, trainer, grown))
    target = _config(tmp_path, trainer, grown.model_copy(update={"n_trials": 3}), "acc", "maximize")
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)

    assert "target met (3 of 3 trials recorded): would select from the re-read" in caplog.text
    assert "does not name the attempt that opened it" not in caplog.text
    assert "is refused" not in caplog.text
    winner = run_experiment(target)["p"]
    assert _launches(launches) == 3
    # The source study's second trial is the new study's third.
    carried = addressed_phase_study(target).trials[2].user_attrs[ATTEMPT_ID_ATTR]
    assert carried == addressed_phase_study(source).trials[1].user_attrs[ATTEMPT_ID_ATTR]
    assert (winner.metric, winner.params) == (101, {"x": 4})


@pytest.mark.integration
@pytest.mark.parametrize(
    ("scope", "allow_partial"), [("phase", False), ("phase", True), ("run", True)]
)
def test_mid_phase_adoption_deadline_preserves_new_training_on_restart(
    tmp_path: Path, scope: str, allow_partial: bool
) -> None:
    """A timed-out evidence read cannot freeze the target at a partial winner."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase, goal="maximize"))
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(sibling)
    donor = addressed_phase_study(sibling).trials[-1]
    grown = phase.model_copy(
        update={
            "n_trials": 4,
            "allow_incomplete_on_timeout": allow_partial,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
            "timeout_seconds_per_phase": 60 if scope == "phase" else None,
        }
    )
    target = _config(tmp_path, trainer, grown, goal="maximize")
    if scope == "run":
        target = target.model_copy(update={"timeout_seconds_per_run": 60})
    with (
        patch.object(
            reread_ops,
            "read_finished_attempt",
            return_value=TrialResult(
                metric=None,
                constraints={},
                return_code=0,
                duration_seconds=1.0,
                failure_reason="deadline",
                deadline_exhausted=True,
            ),
        ) as read,
        pytest.raises(PhaseTimeoutError, match=scope + " deadline") as exc,
    ):
        run_experiment(target)

    assert read.call_count == 1
    assert f"timeout_seconds_per_{scope}" in str(exc.value.remediation)
    assert len(addressed_phase_study(target).trials) == 2
    assert _launches(launches) == 3
    winner = run_experiment(target)["p"]
    rows = addressed_phase_study(target).trials
    assert sorted(row.params["x"] for row in rows) == [1, 2, 3, 4]
    assert _launches(launches) == 4
    assert donor.user_attrs[ATTEMPT_ID_ATTR] in [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows]
    assert winner.params["x"] == 1 and winner.metric == 4


@pytest.mark.integration
def test_returning_study_continues_a_siblings_interrupted_attempt_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Resuming a sibling's checkpoint leaves its finished draw available after a new grid cell."""
    launches = tmp_path / "launches"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1)
        args = ap.parse_args()
        step = Path(args.out).with_name("step")
        start = int(step.read_text()) if step.exists() else 0
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, start, file=handle)
        for done in range(start, 4):
            step.write_text(str(done + 1))
            if args.x == 2 and not Path({str(started)!r}).exists():
                {announce_start(started)}
                time.sleep(30)
        Path(args.out).write_text(json.dumps({{"loss": args.x, "acc": 100 + args.x}}))
        """,
    )
    # The sibling draws 3, 1, 2. Growing the grid after just 3 gives the target 3, 2, 4, 1.
    phase = _phase("grid", 1).model_copy(update={"sampler": Sampler(type="grid", seed=32)})
    run_experiment(_config(tmp_path, trainer, phase))
    timed = phase.model_copy(update={"n_trials": 3, "timeout_seconds_per_phase": 600})
    sibling = _config(tmp_path, trainer, timed, "acc")
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2, started=started)
    with pytest.raises(PhaseTimeoutError):
        run_experiment(sibling)
    assert killed_while_training(cut)
    _, donor, interrupted = addressed_phase_study(sibling).trials
    grown = phase.model_copy(
        update={
            "n_trials": 4,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
        }
    )
    target = _config(tmp_path, trainer, grown)
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "p  would launch 2 trials" in caplog.text
    winner = run_experiment(target)["p"]

    assert "model can be overwritten" not in caplog.text
    rows = addressed_phase_study(target).trials
    assert launches.read_text().splitlines() == ["3.0 0", "1.0 0", "2.0 0", "2.0 1", "4.0 0"]
    assert winner.attempt_id == donor.user_attrs[ATTEMPT_ID_ATTR]
    assert rows[1].user_attrs[ATTEMPT_ID_ATTR] == interrupted.user_attrs[ATTEMPT_ID_ATTR]
    assert rows[2].user_attrs[RERUN_OF_ATTR] == 1
    assert rows[2].user_attrs[TRIAL_DIR_ATTR] == interrupted.user_attrs[TRIAL_DIR_ATTR]


@pytest.mark.integration
def test_a_child_never_adopts_a_draw_trained_under_another_parent_value(tmp_path: Path) -> None:
    """Only studies whose inherited values match the child's own give it kept attempts."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1)
        ap.add_argument("--y", type=float, default=0)
        args = ap.parse_args()
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, args.y, file=handle)
        Path(args.out).write_text(json.dumps({{"loss": args.x + args.y, "alt": args.y - args.x}}))
        """,
    )
    parent = Phase(
        name="parent",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    child = Phase(
        name="child",
        inherits=["parent"],
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=3),
        search_space={"y": FloatParam(type="float", low=0, high=1)},
    )

    def config(key: str, goal: str) -> Experiment:
        experiment = _config(tmp_path, trainer, parent, key, goal)
        return experiment.model_copy(update={"phases": [parent, child]})

    run_experiment(config("loss", "minimize"))
    winners = run_experiment(config("alt", "minimize"))

    assert winners["parent"].params == {"x": 2}
    assert winners["child"].metric == pytest.approx(
        min(y - 2 for x, y in _child_launches(launches) if x == 2)
    )
    assert sorted({x for x, _ in _child_launches(launches)}) == [1, 2]
    assert len(_child_launches(launches)) == 4


def _child_launches(launches: Path) -> list[tuple[float, float]]:
    """Read the (x, y) of every child launch, which is any launch with a nonzero y."""
    rows = [tuple(map(float, line.split())) for line in launches.read_text().splitlines()]
    return [(x, y) for x, y in rows if y != 0]


def test_an_adopted_attempt_belongs_to_the_study_that_launched_it(tmp_path: Path) -> None:
    """Adoption copies no allocation context, so each attempt resolves to its launching study."""
    trainer, _ = _trainer(tmp_path)
    phase = _phase("grid", 1)
    first = _config(tmp_path, trainer, phase)
    run_experiment(first)
    second = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(second)
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2})))
    launched_by = {
        study.study_name: {
            row.user_attrs[ATTEMPT_ID_ATTR]
            for row in study.trials
            if row.user_attrs[GENERATION_ID_ATTR]
            in {record["generation_id"] for record in _allocation_contexts(study)}
        }
        for study in (addressed_phase_study(first), addressed_phase_study(second))
    }

    owners = producing_attempts(
        (addressed_phase_study(first), addressed_phase_study(second)), root=_experiment_dir(first)
    )

    assert all(len(attempts) == 1 for attempts in launched_by.values())
    assert {attempt_id: owner.study.study_name for attempt_id, owner in owners.items()} == {
        attempt_id: name for name, ids in launched_by.items() for attempt_id in ids
    }


@pytest.mark.integration
@pytest.mark.parametrize("case", ["restart", "full-union", "interrupted-retry"])
def test_partial_boundary_replays_past_an_unrelated_grid_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: Literal["restart", "full-union", "interrupted-retry"],
) -> None:
    """Carry a sibling's counted retry of a cell this reading measured, as a retry of its row.

    Cells A, B, C launch in grid order. Under "loss" A fails and B, C measure; under "acc" A
    measures and B, C fail. The "acc" donor retries B, then is stopped by its deadline in the
    retry of C and accepts 4 of 5. Its own next slot never offers B a retry, so the returning
    study takes B's retry only through the cohort's retry link, and launches nothing.
    """
    (tmp_path / "case").write_text(case)
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=int)
        args = parser.parse_args()
        count = Path(__file__).with_name("count")
        launch = int(count.read_text()) + 1 if count.exists() else 1
        count.write_text(str(launch))
        checkpoint = args.out.with_name("checkpoint")
        previous = checkpoint.read_text() if checkpoint.exists() else "fresh"
        with Path(__file__).with_name("starts").open("a") as starts:
            print(args.out.parent, previous, file=starts)
        checkpoint.write_text(str(launch))
        if launch == 5:
            {announce_start(started)}
            time.sleep(60)
        data = {{"loss": args.x, "acc": args.x}}
        if launch == 1:
            del data["loss"]
        if launch in (2, 3):
            del data["acc"]
        if launch == 3 and Path(__file__).with_name("case").read_text() == "interrupted-retry":
            del data["loss"]
        args.out.write_text(json.dumps(data))
        """,
    )
    original = _phase("grid", 2).model_copy(update={"allow_incomplete_on_timeout": True})
    target = original.model_copy(update={"n_trials": 5})
    returning = _config(tmp_path, trainer, target)
    donor = _config(
        tmp_path, trainer, target.model_copy(update={"timeout_seconds_per_phase": 600}), "acc"
    )
    run_experiment(_config(tmp_path, trainer, original))
    run_experiment(_config(tmp_path, trainer, original.model_copy(update={"n_trials": 3}), "acc"))
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=4, started=started)
    assert run_experiment(donor)["p"].completion["finished_trials"] == 4
    assert killed_while_training(cut)
    donor_rows = addressed_phase_study(donor).trials
    assert [row.user_attrs.get(RERUN_OF_ATTR) for row in donor_rows] == [None, None, None, 1, 2]
    cohort = [row.user_attrs[ATTEMPT_ID_ATTR] for row in donor_rows[:4]]
    caplog.set_level(logging.INFO)

    if case == "full-union":
        run_experiment(_config(tmp_path, trainer, target.model_copy(update={"n_trials": 4})))
        assert trainer.with_name("count").read_text() == "6"
        own = addressed_phase_study(returning).trials
        run_experiment(returning, dry_run=True)
        assert "target met (5 of 5 trials recorded)" in caplog.text
        assert "would launch 0 trials" in caplog.text
        assert not run_experiment(returning)["p"].completion["incomplete"]
        assert trainer.with_name("count").read_text() == "6"
        rows = addressed_phase_study(returning).trials
        assert rows[:-1] == own
        assert rows[-1].user_attrs[ATTEMPT_ID_ATTR] == cohort[3]
        assert rows[-1].user_attrs[RERUN_OF_ATTR] == 1
        return

    run_experiment(returning, dry_run=True)
    assert "accepted a partial result at 4 of 5 trials" in caplog.text
    assert "would launch 0 trials" in caplog.text
    if case == "interrupted-retry":
        assert run_experiment(returning)["p"].completion["incomplete"]
        rows = addressed_phase_study(returning).trials
        assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == cohort
        assert rows[3].user_attrs[RERUN_OF_ATTR] == 1
        run_experiment(_config(tmp_path, trainer, target.model_copy(update={"n_trials": 6})))
        starts = trainer.with_name("starts").read_text().splitlines()
        retried_dir, previous = starts[4].rsplit(" ", 1)
        assert (starts[2], previous) == (f"{retried_dir} fresh", "3")
        assert starts[6] == f"{retried_dir} 5"
        assert len(starts) == 7
        return

    with (
        patch.object(
            reread_ops,
            "_write_adopted",
            wraps=reread_ops._write_adopted,
            side_effect=[DEFAULT, RuntimeError("stop after the first accepted row")],
        ),
        pytest.raises(RuntimeError, match="stop after the first accepted row"),
    ):
        run_experiment(returning)
    rows = addressed_phase_study(returning).trials
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == cohort[:3]

    winner = run_experiment(returning)["p"]
    assert winner.completion["incomplete"]
    assert (winner.completion["finished_trials"], winner.completion["measured_trials"]) == (4, 3)
    assert trainer.with_name("count").read_text() == "5"
    rows = addressed_phase_study(returning).trials
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == cohort
    assert rows[3].user_attrs[RERUN_OF_ATTR] == 1

    with pytest.raises(TrialTargetRefusedError) as refused:
        run_experiment(_config(tmp_path, trainer, target.model_copy(update={"n_trials": 6})))
    assert str(refused.value) == (
        "phases[p].n_trials=6 exceeds what the grid allows: 4 finished attempts and "
        "2 COMPLETE or INFEASIBLE cells in a 3-cell grid allow at most 5."
    )
    assert refused.value.remediation == (
        "Set phases[p].n_trials to at most 5, or add values to its search_space to run more."
    )
    assert trainer.with_name("count").read_text() == "5"


@pytest.mark.integration
def test_a_raised_target_replaces_an_older_partial_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Replay the accepted sibling target after the original study accepted a smaller one."""
    original_started, donor_started = tmp_path / "original-started", tmp_path / "donor-started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=float)
        args = parser.parse_args()
        count = Path(__file__).with_name("count")
        launch = int(count.read_text()) + 1 if count.exists() else 1
        count.write_text(str(launch))
        if launch == 2:
            {announce_start(original_started)}
        if launch == 4:
            {announce_start(donor_started)}
        if launch in (2, 4):
            time.sleep(60)
        args.out.write_text(json.dumps({{"loss": args.x, "acc": 100 + args.x}}))
        """,
    )
    original = _phase("random", 3).model_copy(
        update={"allow_incomplete_on_timeout": True, "timeout_seconds_per_phase": 600}
    )
    target = original.model_copy(update={"n_trials": 4})
    donor = _config(tmp_path, trainer, target, "acc")
    returning = _config(
        tmp_path, trainer, target.model_copy(update={"timeout_seconds_per_phase": None})
    )
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=original_started)
    assert (
        run_experiment(_config(tmp_path, trainer, original))["p"].completion["finished_trials"] == 1
    )
    assert killed_while_training(cut)
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=3, started=donor_started)
    assert run_experiment(donor)["p"].completion["finished_trials"] == 2
    assert killed_while_training(cut)
    caplog.set_level(logging.INFO)

    run_experiment(returning, dry_run=True)
    assert "accepted a partial result at 2 of 4 trials" in caplog.text
    assert "would launch 0 trials" in caplog.text
    for _ in range(2):
        winner = run_experiment(returning)["p"]
        assert winner.completion["incomplete"]
        assert winner.completion["finished_trials"] == 2
    assert trainer.with_name("count").read_text() == "4"
    rows = addressed_phase_study(returning).trials
    donor_rows = addressed_phase_study(donor).trials
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == [
        row.user_attrs[ATTEMPT_ID_ATTR] for row in donor_rows
    ]


@pytest.mark.integration
@pytest.mark.parametrize("partial", [True, False], ids=["partial-sibling", "ordinary"])
def test_a_tripped_failure_streak_stops_adoption_in_the_run_and_its_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, partial: bool
) -> None:
    """A streak at the limit refuses before any kept attempt, partial cohort or not, adds a row.

    The phase deadline cuts the third launch once it trains, whatever the first two cost.
    """
    launches = tmp_path / "launches"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=float)
        args = parser.parse_args()
        with Path({str(launches)!r}).open("a") as log:
            print(args.x, file=log)
        launch = len(Path({str(launches)!r}).read_text().splitlines())
        if launch == 3:
            {announce_start(started)}
            time.sleep(30)
        data = {{"acc": args.x}} if launch < 3 else {{"loss": args.x, "acc": args.x}}
        args.out.write_text(json.dumps(data))
        """,
    )
    phase = _phase("random", 4).model_copy(update={"max_consecutive_failures": 10})
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2, started=started)
    with pytest.raises(PhaseTimeoutError):
        run_experiment(
            _config(tmp_path, trainer, phase.model_copy(update={"timeout_seconds_per_phase": 600}))
        )
    assert killed_while_training(cut)
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 3}), "acc")
    run_experiment(sibling)
    if partial:
        record_accepted_partial_timeout(addressed_phase_study(sibling), 4)
    returning = _config(
        tmp_path,
        trainer,
        phase.model_copy(
            update={"max_consecutive_failures": 2, "allow_incomplete_on_timeout": True}
        ),
    )
    rows = addressed_phase_study(returning).trials
    assert [row.state for row in rows[:2]] == [optuna.trial.TrialState.FAIL] * 2
    assert _launches(launches) == 4
    caplog.set_level(logging.INFO)

    for dry_run in (True, False):
        with pytest.raises(PhaseAbortRefusedError, match="max_consecutive_failures=2"):
            run_experiment(returning, dry_run=dry_run)

    assert "accepted a partial result" not in caplog.text
    assert addressed_phase_study(returning).trials == rows
    assert _launches(launches) == 4


@pytest.mark.integration
def test_a_new_reading_takes_kept_retries_of_two_failing_cells_in_their_rotation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Kept retries of two failing cells cover a new reading's target; one more raise launches one retry."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, sys
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1)
        args = ap.parse_args()
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, file=handle)
        if args.x != 3:
            sys.exit(7)
        Path(args.out).write_text(json.dumps({{"loss": args.x, "acc": args.x}}))
        """,
    )
    phase = _phase("grid", 3).model_copy(
        update={"allow_partial_grid": False, "max_consecutive_failures": 10}
    )
    for target in (3, 4, 5):
        run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": target})))
    kept = addressed_phase_study(_config(tmp_path, trainer, phase)).trials
    assert _launches(launches) == 5
    caplog.set_level(logging.INFO)

    for target, forecast, launched in (
        (5, "may need to launch up to 1 trial depending on the re-read results", 5),
        (6, "would launch 1 trial, 1 of them a rerun", 6),
    ):
        config = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": target}), "acc")
        caplog.clear()
        run_experiment(config, dry_run=True)
        assert forecast in caplog.text
        run_experiment(config)
        assert _launches(launches) == launched
    rows = addressed_phase_study(config).trials
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows[:5]] == [
        row.user_attrs[ATTEMPT_ID_ATTR] for row in kept
    ]
    assert [row.user_attrs.get(RERUN_OF_ATTR) for row in rows] == [None, None, None, 1, 2, 3]


@pytest.mark.integration
def test_a_finished_sibling_retry_replays_without_the_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A settled sibling retry fills the pending target even when no trainer can start."""
    launches = tmp_path / "launches.txt"
    pause, started = tmp_path / "pause", tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import json, os, sys, time
        from pathlib import Path
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        started = out.with_name("checkpoint")
        continued = started.exists()
        started.touch()
        with Path({str(launches)!r}).open("a") as log:
            log.write(os.environ["PHASESWEEP_ATTEMPT_ID"] + "\\n")
        pause = Path({str(pause)!r})
        if pause.exists():
            pause.unlink()
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 0.1 if continued else 0.9, "acc": 2 if continued else 3}}))
        """,
    )
    phase = Phase(
        name="p",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=5),
        search_space={"x": IntParam(type="int", low=1, high=100)},
    )
    command = f"{shlex.quote(str(trainer))} --out {{trial_dir}}/r.json {{overrides}}"

    def config(key: str, phase: Phase) -> Experiment:
        return make_experiment(
            persistent=tmp_path, trial_command=command, phases=[phase], metric=_metric(key)
        )

    original = config("loss", phase)
    assert run_experiment(original)["p"].metric == 0.9
    raised = phase.model_copy(update={"n_trials": 2})
    interrupted = config("loss", raised.model_copy(update={"timeout_seconds_per_phase": 600.0}))
    pause.touch()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    with pytest.raises(PhaseTimeoutError, match="timed out via phase guard"):
        run_experiment(interrupted)
    assert killed_while_training(cut)
    sibling = config("acc", raised)
    result = run_experiment(sibling)["p"]
    assert result.metric == 2
    parent_attempt, sibling_retry = addressed_phase_study(sibling).trials[-2:]
    assert sibling_retry.user_attrs[RERUN_OF_ATTR] == parent_attempt.number
    assert sibling_retry.user_attrs[TRIAL_DIR_ATTR] == parent_attempt.user_attrs[TRIAL_DIR_ATTR]
    assert _launches(launches) == 3
    trainer.unlink()

    restored = config("loss", raised)
    before = tree_snapshot(tmp_path)
    caplog.set_level(logging.INFO)
    run_experiment(restored, dry_run=True)
    assert "would re-read 1 kept trial from other reading studies" in caplog.text
    assert "target met (2 of 2 trials recorded)" in caplog.text
    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    needs_launch = config("loss", raised.model_copy(update={"n_trials": 3}))
    with pytest.raises(LaunchEnvironmentError, match="which is not an executable file"):
        run_experiment(needs_launch, dry_run=True)
    with pytest.raises(LaunchEnvironmentError, match="which is not an executable file"):
        run_experiment(needs_launch)
    returned = run_experiment(restored)["p"]
    assert returned.metric == 0.1
    assert returned.attempt_id == result.attempt_id
    assert _launches(launches) == 3


@pytest.mark.integration
def test_returning_to_an_initialized_study_adopts_a_finished_sibling_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed draw in a sibling's reopened directory fills a local queued rerun."""
    launches, pause, started = tmp_path / "launches", tmp_path / "pause", tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out", required=True)
        parser.add_argument("--x", type=float, required=True)
        args = parser.parse_args()
        marker = Path({str(pause)!r})
        with Path({str(launches)!r}).open("a") as handle:
            handle.write("launch\\n")
        if marker.exists():
            marker.unlink()
            {announce_start(started)}
            time.sleep(30)
        Path(args.out).write_text(json.dumps({{"loss": args.x, "acc": 100 + args.x}}))
        """,
    )
    phase = Phase(
        name="p",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=11),
        search_space={"x": FloatParam(type="float", low=0.1, high=3.0)},
    )
    raised = phase.model_copy(update={"n_trials": 2})
    timed = raised.model_copy(update={"timeout_seconds_per_phase": 600})
    original = _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])
    run_experiment(original)
    pause.touch()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    with pytest.raises(PhaseTimeoutError, match="timed out via phase guard"):
        run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[timed]))
    assert killed_while_training(cut)
    recorded = addressed_phase_study(original)
    interrupted_dir = Path(recorded.trials[-1].user_attrs[TRIAL_DIR_ATTR])
    interrupted_dir.rename(tmp_path / "pruned-original")
    for trial_id in (2, 3):
        pause.touch()
        started.unlink()
        cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=trial_id, started=started)
        with pytest.raises(PhaseTimeoutError, match="timed out via phase guard"):
            run_experiment(_experiment(tmp_path, trainer, _metric("acc"), phases=[timed]))
        assert killed_while_training(cut)
    sibling = _experiment(tmp_path, trainer, _metric("acc"), phases=[raised])
    run_experiment(sibling)
    donor_study = addressed_phase_study(sibling)
    donor = donor_study.trials[-1]
    donor_path = Path(donor.user_attrs[TRIAL_DIR_ATTR])
    assert donor_path != interrupted_dir
    _record_reruns(recorded, raised)
    queued = recorded.trials[-1]
    assert queued.state == optuna.trial.TrialState.WAITING
    launches_before = _launches(launches)

    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[raised]))

    adopted = recorded.trials[-1]
    assert _launches(launches) == launches_before
    assert adopted.number != donor.number
    assert adopted.user_attrs[ATTEMPT_ID_ATTR] == donor.user_attrs[ATTEMPT_ID_ATTR]
    assert adopted.user_attrs[RERUN_OF_ATTR] == queued.number
    assert adopted.value == adopted.params["x"]
    assert not recorded.get_trials(states=(optuna.trial.TrialState.WAITING,))
    attempt_id = donor.user_attrs[ATTEMPT_ID_ATTR]
    root = _experiment_dir(sibling)
    owner = producing_attempts((recorded, donor_study), root=root)[attempt_id]
    assert owner.study.study_name == study_name(sibling, "p")
    assert owner.trial.number == donor.number
    assert attempt_id not in producing_attempts((recorded,), root=root)
    generation = donor.user_attrs[GENERATION_ID_ATTR]
    snapshot = _generation_config_snapshot_path(donor_path.parent.parent, generation)
    snapshot.rename(tmp_path / "removed-generation-config")
    assert attempt_id not in producing_attempts((recorded,), root=root)
    assert producing_attempts((recorded, donor_study), root=root)[attempt_id] == owner
