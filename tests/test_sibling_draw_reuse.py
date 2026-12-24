"""Reuse sibling training at the target's own draws, budgets and failure boundaries."""

from __future__ import annotations

import logging
import shlex
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import (
    PhaseTimeoutError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
)
from phasesweep.engine.study_policy import _allocated_generations
from phasesweep.engine.trial import TrialResult
from phasesweep.engine.trial_dirs import producing_attempts
from phasesweep.evidence.models import JsonExtractor
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    cut_trial_at_phase_deadline,
    killed_while_training,
    make_experiment,
    read_status,
    write_trainer,
)
from tests.conftest import count_launches as _launches
from tests.conftest import json_key_metric as _metric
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
    assert "would re-read 2 finished trials" in caplog.text
    assert "nothing to run, 3 trials already finished" in caplog.text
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
def test_a_top_up_after_passing_through_a_tracked_variable_keeps_one_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TZ recorded by only some of two readings' trials refuses the grid, and listing TZ as passed through continues it."""
    monkeypatch.setenv("TZ", "UTC")
    trainer, launches = _trainer(tmp_path)
    pinned = ExecutionContext(inherit_env=["TZ"])
    passed = ExecutionContext(passthrough_env=["TZ"])
    run_experiment(
        _config(tmp_path, trainer, _phase("grid", 1)).model_copy(update={"execution": pinned})
    )
    other = _config(tmp_path, trainer, _phase("grid", 2), "acc")
    run_experiment(other.model_copy(update={"execution": passed}))
    grown = _phase("grid", 4).model_copy(
        update={"search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])}}
    )
    target = _config(tmp_path, trainer, grown)
    for dry in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match="they differ in `TZ`") as refusal:
            run_experiment(target.model_copy(update={"execution": pinned}), dry_run=dry)
        assert "execution.passthrough_env" in str(refusal.value.remediation)
        assert _launches(launches) == 2

    fixed = target.model_copy(update={"execution": passed})
    assert run_experiment(fixed)["p"].params == {"x": 3}
    assert sorted(row.params["x"] for row in addressed_phase_study(fixed).trials) == [1, 2, 3, 4]
    assert _launches(launches) == 4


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

    assert "nothing to run, 3 trials already finished" in caplog.text
    assert "recorded evidence is damaged" not in caplog.text
    assert "is refused" not in caplog.text
    winner = run_experiment(target)["p"]
    assert _launches(launches) == 3
    # The source study's second trial is the new study's third.
    carried = addressed_phase_study(target).trials[2].user_attrs[ATTEMPT_ID_ATTR]
    assert carried == addressed_phase_study(source).trials[1].user_attrs[ATTEMPT_ID_ATTR]
    assert (winner.metric, winner.params) == (101, {"x": 4})


@pytest.mark.integration
def test_mid_phase_adoption_deadline_preserves_new_training_on_restart(tmp_path: Path) -> None:
    """A timed-out evidence read cannot freeze the target at a partial winner, and the rerun keeps every trial."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase, goal="maximize"))
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(sibling)
    donor = addressed_phase_study(sibling).trials[-1]
    grown = phase.model_copy(
        update={
            "n_trials": 4,
            "allow_incomplete_on_timeout": True,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
            "timeout_seconds_per_phase": 60,
        }
    )
    target = _config(tmp_path, trainer, grown, goal="maximize")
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
        pytest.raises(PhaseTimeoutError, match="while re-reading finished trials"),
    ):
        run_experiment(target)

    assert read.call_count == 1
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
            if row.user_attrs[GENERATION_ID_ATTR] in _allocated_generations(study)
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
    with pytest.raises(PhaseTimeoutError, match="reached timeout_seconds_per_phase=600"):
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
    assert "would re-read 1 finished trial" in caplog.text
    assert "nothing to run, 2 trials already finished" in caplog.text
    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    returned = run_experiment(restored)["p"]
    assert returned.metric == 0.1
    assert returned.attempt_id == result.attempt_id
    assert _launches(launches) == 3
