"""Reuse sibling training at the target's own draws, budgets and failure boundaries."""

from __future__ import annotations

import logging
import shlex
from pathlib import Path
from typing import Literal
from unittest.mock import DEFAULT, patch

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.engine import phase as phase_ops
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import (
    LaunchEnvironmentError,
    PhaseTimeoutError,
    TrialTargetRefusedError,
    phase_timeout,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.paths import _generation_config_snapshot_path
from phasesweep.engine.read import inspect_status, read_status
from phasesweep.engine.selection import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
    ReplayWithoutFeasibleTrialError,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    PHASE_DECISION_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_TARGET_ATTR,
)
from phasesweep.engine.study_policy import _allocation_contexts, _record_reruns
from phasesweep.engine.trial import _failed_trial
from phasesweep.engine.trial_dirs import producing_attempts
from phasesweep.evidence.models import JsonExtractor, LogRegexExtractor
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
from tests.conftest import three_cell_grid as _phases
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


def test_ordinary_trainer_failure_is_spent_without_another_launch(tmp_path: Path) -> None:
    """A sibling's nonzero trainer exit spends the same grid slot in the target."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    (tmp_path / "fail").touch()
    raised = phase.model_copy(update={"n_trials": 2})
    sibling = _config(tmp_path, trainer, raised, "acc")
    run_experiment(sibling)
    failed = addressed_phase_study(sibling).trials[-1]
    assert failed.state == optuna.trial.TrialState.FAIL
    trainer.unlink()
    target = _config(tmp_path, trainer, raised)

    run_experiment(target)

    adopted = addressed_phase_study(target).trials[-1]
    assert _launches(launches) == 2
    assert adopted.state == optuna.trial.TrialState.FAIL
    assert adopted.user_attrs[RETURN_CODE_ATTR] == 7
    assert adopted.user_attrs[ATTEMPT_ID_ATTR] == failed.user_attrs[ATTEMPT_ID_ATTR]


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
    assert "DRY RUN phase=p would launch 2 trials" in caplog.text
    assert _launches(launches) == 2
    run_experiment(target)

    rows = addressed_phase_study(target).trials
    assert _launches(launches) == 4
    assert sorted(row.params["x"] for row in rows) == [1, 2, 3, 4]
    assert donor.user_attrs[ATTEMPT_ID_ATTR] in [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows]
    assert read_status(target)["publication_integrity"] == "ok"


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


def test_stochastic_preview_stops_after_the_final_possible_donor(tmp_path: Path) -> None:
    """A large top-up with one early donor forecasts only the positions it could supply."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("random", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc"))
    target = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 100000}))
    with patch.object(reread_ops, "_suggest_all", wraps=reread_ops._suggest_all) as suggest:
        run_experiment(target, dry_run=True)
    assert suggest.call_count < 10
    assert _launches(launches) == 2


@pytest.mark.integration
def test_kept_grid_retry_and_new_cell_need_no_launch_preflight(tmp_path: Path) -> None:
    """A successful sibling retry and the next grid cell can cover one top-up together."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 2)
    (tmp_path / "fail").touch()
    run_experiment(_config(tmp_path, trainer, phase))
    (tmp_path / "fail").unlink()
    raised = phase.model_copy(update={"n_trials": 4})
    sibling = _config(tmp_path, trainer, raised, "acc")
    run_experiment(sibling)
    target = _config(tmp_path, trainer, raised)
    trainer.unlink()

    run_experiment(target, dry_run=True)
    assert len(addressed_phase_study(target).trials) == 2
    run_experiment(target)

    rows = addressed_phase_study(target).trials
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == [
        row.user_attrs[ATTEMPT_ID_ATTR] for row in addressed_phase_study(sibling).trials
    ]
    assert RERUN_OF_ATTR not in rows[2].user_attrs
    assert rows[3].user_attrs[RERUN_OF_ATTR] == 1
    assert _launches(launches) == 4
    assert read_status(target)["publication_integrity"] == "ok"


def test_adaptive_donor_positions_bound_coverage_before_adoption(tmp_path: Path) -> None:
    """A definite launch beyond the last donor is checked before the target accepts work."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("tpe", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc"))
    target = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 4}))
    trainer.unlink()

    for dry_run in (True, False):
        with pytest.raises(LaunchEnvironmentError, match="not an executable file"):
            run_experiment(target, dry_run=dry_run)
        study = addressed_phase_study(target)
        assert len(study.trials) == study.user_attrs[TRIAL_TARGET_ATTR] == 1
    assert _launches(launches) == 2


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
        with patch.object(reread_ops, "_reread_trial", wraps=reread_ops._reread_trial) as read:
            read.side_effect = [phase_timeout("re-read stopped", scope="run", experiment=target)]
            with pytest.raises(PhaseTimeoutError):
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
@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_stopped_adoption_takes_the_siblings_continuation_of_an_interrupted_draw(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    sampler: Literal["random", "tpe"],
) -> None:
    """An adoption stopped part-way keeps its rows; the next run takes the continuation, not a rerun."""
    stage = tmp_path / "stage"
    launches = tmp_path / "launches"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import sys, time
        from pathlib import Path
        with Path({str(launches)!r}).open("a") as log:
            print("launch", file=log)
        stage = Path({str(stage)!r}).read_text()
        if stage == "interrupt":
            {announce_start(started)}
            time.sleep(30)
        if stage == "fail":
            raise SystemExit(9)
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text('{{"loss": 1, "acc": 2}}')
        """,
    )
    phase = _phase(sampler, 1).model_copy(
        update={
            "max_consecutive_failures": 10,
            "search_space": {"x": IntParam(type="int", low=1, high=1)},
        }
    )
    two = phase.model_copy(update={"n_trials": 2})
    stage.write_text("measure")
    run_experiment(_config(tmp_path, trainer, phase))
    run_experiment(_config(tmp_path, trainer, phase, "acc"))
    stage.write_text("interrupt")
    timed = two.model_copy(update={"timeout_seconds_per_phase": 600})
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    with pytest.raises(PhaseTimeoutError, match="timed out via phase guard"):
        run_experiment(_config(tmp_path, trainer, timed))
    assert killed_while_training(cut)
    stage.write_text("measure")
    run_experiment(_config(tmp_path, trainer, two, "acc"))
    stage.write_text("fail")
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 5}), "acc")
    run_experiment(sibling)
    stage.write_text("measure")
    target = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 4}), goal="maximize")
    caplog.set_level(logging.INFO)
    run_experiment(target, dry_run=True)
    assert "keep 1 interrupted trial as recorded" in caplog.text
    assert "would launch 0 trials" in caplog.text
    caplog.clear()
    with (
        patch.object(
            reread_ops,
            "_write_adopted",
            wraps=reread_ops._write_adopted,
            side_effect=[DEFAULT, DEFAULT, RuntimeError("stop after two rows")],
        ),
        pytest.raises(RuntimeError, match="stop after two rows"),
    ):
        run_experiment(target)
    assert len(addressed_phase_study(target).trials) == 2
    before = _launches(launches)
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "target met (4 of 4 trials recorded): would select from the re-read" in caplog.text
    assert _launches(launches) == before
    run_experiment(target)

    rows = addressed_phase_study(target).trials
    assert _launches(launches) == before
    assert RERUN_OF_ATTR not in rows[1].user_attrs
    assert rows[2].user_attrs[RERUN_OF_ATTR] == 1
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows[2:]] == [
        row.user_attrs[ATTEMPT_ID_ATTR] for row in addressed_phase_study(sibling).trials[2:5]
    ]


@pytest.mark.integration
def test_fill_preview_refuses_an_unavoidable_launch_outside_the_donor_domain(
    tmp_path: Path,
) -> None:
    """A wider sibling's out-of-range proposal cannot cover a narrow adaptive top-up."""
    trainer, launches = _trainer(tmp_path)
    narrow = _phase("tpe", 1).model_copy(
        update={"search_space": {"x": IntParam(type="int", low=1, high=2)}}
    )
    run_experiment(_config(tmp_path, trainer, narrow))
    wider = narrow.model_copy(
        update={"n_trials": 3, "search_space": {"x": IntParam(type="int", low=1, high=10000)}}
    )
    sibling = _config(tmp_path, trainer, wider, "acc")
    run_experiment(sibling)
    assert addressed_phase_study(sibling).trials[1].params["x"] > 2
    target = _config(tmp_path, trainer, narrow.model_copy(update={"n_trials": 2}), goal="maximize")
    journal = tmp_path / "studies.journal"
    before = journal.read_bytes()
    offline = trainer.rename(tmp_path / "offline")

    with pytest.raises(LaunchEnvironmentError, match="not an executable file"):
        run_experiment(target, dry_run=True)

    assert journal.read_bytes() == before
    assert _launches(launches) == 3
    offline.rename(trainer)
    run_experiment(target)
    assert _launches(launches) == 4
    assert addressed_phase_study(target).trials[-1].params["x"] in (1, 2)


@pytest.mark.integration
def test_adoption_stopped_before_launch_accepts_only_the_rows_it_holds(tmp_path: Path) -> None:
    """A Ctrl-C after adopting kept attempts leaves a floor of the adopted rows, not the requested target."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("random", 2)
    run_experiment(_config(tmp_path, trainer, phase))
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 4}), "acc"))
    target = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 5}))
    with (
        patch.object(phase_ops, "_launch_preflight", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        run_experiment(target)
    assert len(addressed_phase_study(target).trials) == 4

    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 4})))
    with pytest.raises(TrialTargetRefusedError, match="accepted a target of 4 finished trials"):
        run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 3})))
    assert _launches(launches) == 4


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
            return_value=(
                _failed_trial(
                    rc=0, duration=1.0, failure_reason="deadline", deadline_exhausted=True
                ),
                None,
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
    """A draw a sibling's deadline interrupted reruns from its checkpoint, unwarned, in its directory."""
    launches = tmp_path / "launches"
    slow = tmp_path / "slow"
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
            if Path({str(slow)!r}).exists():
                {announce_start(started)}
                time.sleep(30)
        Path(args.out).write_text(json.dumps({{"loss": args.x, "acc": 100 + args.x}}))
        """,
    )
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    slow.touch()
    timed = phase.model_copy(update={"n_trials": 2, "timeout_seconds_per_phase": 600})
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    with pytest.raises(PhaseTimeoutError):
        run_experiment(_config(tmp_path, trainer, timed, "acc"))
    assert killed_while_training(cut)
    slow.unlink()
    interrupted = addressed_phase_study(_config(tmp_path, trainer, timed, "acc")).trials[1]
    target = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}))
    caplog.set_level(logging.INFO)

    run_experiment(target)

    assert "model can be overwritten" not in caplog.text
    rows = addressed_phase_study(target).trials
    resumed = launches.read_text().splitlines()[-1].split()
    assert len(launches.read_text().splitlines()) == 3
    assert int(resumed[1]) > 0
    assert rows[1].user_attrs[ATTEMPT_ID_ATTR] == interrupted.user_attrs[ATTEMPT_ID_ATTR]
    assert rows[2].user_attrs[RERUN_OF_ATTR] == 1
    assert rows[2].user_attrs[TRIAL_DIR_ATTR] == interrupted.user_attrs[TRIAL_DIR_ATTR]


def _failed_retry_sibling(tmp_path: Path) -> tuple[Path, Path, Phase]:
    """Run a grid cell, then a sibling whose x=2 trainer exits 7 and whose retry succeeds."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    (tmp_path / "fail").touch()
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 3}), "acc"))
    (tmp_path / "fail").unlink()
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 4}), "acc"))
    return trainer, launches, phase


@pytest.mark.integration
def test_returning_and_fresh_readings_reach_one_verdict_over_a_kept_retry(tmp_path: Path) -> None:
    """A returning study and a new reading both adopt a failed cell and its retry, launching nothing."""
    trainer, launches, phase = _failed_retry_sibling(tmp_path)
    four = phase.model_copy(update={"n_trials": 4})
    for config in (
        _config(tmp_path, trainer, four),
        _config(tmp_path, trainer, four, "loss", "maximize"),
    ):
        run_experiment(config)
        rows = addressed_phase_study(config).trials
        assert sorted(row.params["x"] for row in rows) == [1, 2, 2, 3]
        assert sum(RERUN_OF_ATTR in row.user_attrs for row in rows) == 1
    assert _launches(launches) == 4


@pytest.mark.integration
def test_the_run_names_a_kept_trainer_failure_as_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A copied nonzero trainer exit is reported as a trainer failure, apart from the re-reads."""
    trainer, launches, phase = _failed_retry_sibling(tmp_path)
    caplog.set_level(logging.INFO)

    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 4})))

    assert (
        'p  reading settings changed (metric.extractor.key: "acc" -> "loss"): re-read 2 kept '
        "trials from other reading studies (2 changed outcome), kept 1 trainer failure as "
        "recorded; no kept trial was retrained." in caplog.text
    )
    assert "unfinished" not in caplog.text
    assert _launches(launches) == 4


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


def test_a_partly_adopted_study_reports_its_rows_not_a_pending_re_read(tmp_path: Path) -> None:
    """Status counts the rows an interrupted adoption wrote and names no pending re-read."""
    trainer, _ = _trainer(tmp_path)
    phase = _phase("grid", 3)
    run_experiment(_config(tmp_path, trainer, phase))
    target = _config(tmp_path, trainer, phase, "loss", "maximize")
    with (
        patch.object(
            reread_ops,
            "_write_adopted",
            wraps=reread_ops._write_adopted,
            side_effect=[DEFAULT, RuntimeError("stop after one row")],
        ),
        pytest.raises(RuntimeError, match="stop after one row"),
    ):
        run_experiment(target)

    status = read_status(target)["phases"][0]

    assert status["reread_pending"] is None
    assert status["trials"]["COMPLETE"] == 1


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

    owners = producing_attempts((addressed_phase_study(first), addressed_phase_study(second)))

    assert all(len(attempts) == 1 for attempts in launched_by.values())
    assert {attempt_id: owner.study.study_name for attempt_id, owner in owners.items()} == {
        attempt_id: name for name, ids in launched_by.items() for attempt_id in ids
    }


@pytest.mark.integration
def test_an_accepted_partial_result_replays_until_its_target_rises(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A study at its accepted partial target adopts nothing; a raised target adopts the rest."""
    trainer, launches = _trainer(tmp_path)
    partial = _phase("random", 6).model_copy(
        update={"timeout_seconds_per_phase": 30, "allow_incomplete_on_timeout": True}
    )
    accepted = _config(tmp_path, trainer, partial)
    run_experiment(_config(tmp_path, trainer, partial.model_copy(update={"n_trials": 2})))
    record_accepted_partial_timeout(addressed_phase_study(accepted), 6)
    run_experiment(_config(tmp_path, trainer, _phase("random", 8), "acc"))
    assert _launches(launches) == 8
    caplog.set_level(logging.INFO)

    run_experiment(accepted, dry_run=True)
    replayed = run_experiment(accepted)["p"]

    assert "accepted a partial result at 2 of 6 trials" in caplog.text
    assert replayed.completion["incomplete"]
    assert len(addressed_phase_study(accepted).trials) == 2
    raised = _config(tmp_path, trainer, _phase("random", 8))
    run_experiment(raised)
    assert len(addressed_phase_study(raised).trials) == 8
    assert _launches(launches) == 8


@pytest.mark.integration
def test_adopting_the_remaining_cells_retires_an_accepted_partial_timeout(tmp_path: Path) -> None:
    """Restoring the opt-in replays a complete result after an adoption-only continuation."""
    trainer, launches = _trainer(tmp_path)
    short = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, short))
    strict = short.model_copy(update={"n_trials": 2})
    accepting = strict.model_copy(update={"allow_incomplete_on_timeout": True})
    original = _config(tmp_path, trainer, accepting)
    record_accepted_partial_timeout(addressed_phase_study(original), strict.n_trials)
    run_experiment(_config(tmp_path, trainer, strict, "acc"))

    continued = run_experiment(_config(tmp_path, trainer, strict))["p"]
    replayed = run_experiment(original)["p"]

    assert not continued.completion["incomplete"]
    assert not replayed.completion["incomplete"]
    assert replayed.completion["finished_trials"] == strict.n_trials
    assert _launches(launches) == strict.n_trials


@pytest.mark.integration
def test_a_grown_grid_is_judged_with_the_cells_its_growth_adds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Growth and adoption cover a grown grid, so neither the preview nor preflight needs a trainer."""
    trainer, launches = _trainer(tmp_path)

    def grid(n_trials: int, top: int) -> Phase:
        space = {"x": CategoricalParam(type="categorical", choices=list(range(1, top + 1)))}
        return _phase("grid", n_trials).model_copy(update={"search_space": space})

    run_experiment(_config(tmp_path, trainer, grid(3, 3)))
    run_experiment(_config(tmp_path, trainer, grid(6, 6), "acc"))
    trainer.unlink()
    grown = _config(tmp_path, trainer, grid(6, 6))
    caplog.set_level(logging.INFO)

    run_experiment(grown, dry_run=True)
    run_experiment(grown)

    assert "target met (6 of 6 trials recorded)" in caplog.text
    assert sorted(row.params["x"] for row in addressed_phase_study(grown).trials) == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert _launches(launches) == 6


@pytest.mark.integration
def test_a_preview_counts_launches_when_only_failing_re_reads_would_abort(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A streak only all-failing re-reads reach is one conditional line beside the launch count."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("random", 6).model_copy(update={"max_consecutive_failures": 5})
    run_experiment(_config(tmp_path, trainer, phase, "acc"))
    raised = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 8}))
    raised = raised.model_copy(update={"metric": raised.metric.model_copy(update={"max": 10})})
    caplog.set_level(logging.INFO)

    run_experiment(raised, dry_run=True)
    run_experiment(raised)

    assert "phase=p aborts if every re-read fails (max_consecutive_failures=5)" in caplog.text
    assert "DRY RUN phase=p would launch 2 trials" in caplog.text
    assert "previously aborted" not in caplog.text
    assert _launches(launches) == 8


@pytest.mark.integration
def test_status_judges_a_grown_grid_target_over_the_attempts_it_adopts(tmp_path: Path) -> None:
    """A target only another reading's new cells and retry can fill reads as runnable, and runs."""
    trainer, launches = _trainer(tmp_path)

    def grid(n_trials: int, choices: list[int]) -> Phase:
        space = {"x": CategoricalParam(type="categorical", choices=choices)}
        return _phase("grid", n_trials).model_copy(update={"search_space": space})

    run_experiment(_config(tmp_path, trainer, grid(2, [1, 3])))
    run_experiment(_config(tmp_path, trainer, grid(2, [1, 3]), "acc"))
    (tmp_path / "fail").touch()
    run_experiment(_config(tmp_path, trainer, grid(3, [1, 3, 2])))
    (tmp_path / "fail").unlink()
    run_experiment(_config(tmp_path, trainer, grid(4, [1, 3, 2])))
    grown = _config(tmp_path, trainer, grid(4, [1, 3, 2]), "acc")

    assert "p" not in inspect_status(grown, validate_ledger(grown)).refusals
    run_experiment(grown)
    assert len(addressed_phase_study(grown).trials) == 4
    assert _launches(launches) == 4


def test_projecting_adoption_prints_no_optuna_study_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status of a phase other readings hold kept attempts for stays free of Optuna's notices."""
    trainer, _ = _trainer(tmp_path)
    run_experiment(_config(tmp_path, trainer, _phase("random", 3)))
    changed = _config(tmp_path, trainer, _phase("random", 4), "acc")
    previous = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.INFO)
    notices: list[str] = []
    handler = logging.Handler()
    monkeypatch.setattr(handler, "emit", lambda record: notices.append(record.getMessage()))
    logging.getLogger("optuna").addHandler(handler)
    try:
        inspect_status(changed, validate_ledger(changed))
    finally:
        logging.getLogger("optuna").removeHandler(handler)
        optuna.logging.set_verbosity(previous)

    assert not [notice for notice in notices if "A new study created in memory" in notice]


@pytest.mark.integration
def test_adopted_interrupted_trials_rerun_together(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Every interrupted attempt another reading kept is adopted, and their reruns share a batch."""
    stage = tmp_path / "stage"
    events = tmp_path / "events"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import sys, time
        from pathlib import Path
        events = Path({str(events)!r})
        with events.open("a") as log:
            print("start", file=log)
        if Path({str(stage)!r}).read_text() == "interrupt":
            time.sleep(30)
        deadline = time.monotonic() + 5
        while events.read_text().count("start") < 4 and time.monotonic() < deadline:
            time.sleep(0.05)
        with events.open("a") as log:
            print("end", file=log)
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text('{{"loss": 1, "acc": 2}}')
        """,
    )
    phase = _phase("random", 2).model_copy(
        update={"n_jobs": 2, "allow_no_gpu_isolation": True, "timeout_seconds_per_phase": 3}
    )
    stage.write_text("interrupt")
    with pytest.raises(PhaseTimeoutError, match="timed out via phase guard"):
        run_experiment(_config(tmp_path, trainer, phase))
    stage.write_text("measure")
    changed = _config(
        tmp_path, trainer, phase.model_copy(update={"timeout_seconds_per_phase": None}), "acc"
    )
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)
    run_experiment(changed)

    assert "would launch 2 trials, 2 of them reruns" in caplog.text
    assert events.read_text().split() == ["start", "start", "start", "start", "end", "end"]
    assert len(addressed_phase_study(changed).trials) == 4


@pytest.mark.integration
def test_an_accepted_partial_result_keeps_an_adopted_interrupted_trial_as_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An interrupted attempt an accepted partial result holds is not said to continue."""
    launches = tmp_path / "launches"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import sys, time
        from pathlib import Path
        with Path({str(launches)!r}).open("a") as log:
            print("launch", file=log)
        if len(Path({str(launches)!r}).read_text().split()) == 3:
            {announce_start(started)}
            time.sleep(30)
        Path(sys.argv[sys.argv.index("--out") + 1]).write_text('{{"loss": 1, "acc": 2}}')
        """,
    )
    phase = _phase("random", 3).model_copy(
        update={"timeout_seconds_per_phase": 600, "allow_incomplete_on_timeout": True}
    )
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2, started=started)
    run_experiment(_config(tmp_path, trainer, phase))
    assert killed_while_training(cut)
    changed = _config(tmp_path, trainer, phase, "acc")
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)
    run_experiment(changed)

    assert "keep 1 interrupted trial as recorded" in caplog.text
    assert "kept 1 interrupted trial as recorded" in caplog.text
    assert "continue from its checkpoint" not in caplog.text
    assert _launches(launches) == 3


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

    with patch.object(reread_ops, "_reread_trial", wraps=reread_ops._reread_trial) as reread:
        winner = run_experiment(returning)["p"]
    assert [call.args[2].user_attrs[ATTEMPT_ID_ATTR] for call in reread.call_args_list] == [
        cohort[3]
    ]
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
    assert refused.value.remediation == "Set phases[p].n_trials to at most 5."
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
def test_kept_attempts_that_reach_the_target_outrank_a_siblings_partial_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A sibling's partial cohort is placed first, and a third study's draws then fill the target."""
    trainer, launches = _trainer(tmp_path)
    phase = _phase("random", 4).model_copy(update={"allow_incomplete_on_timeout": True})
    returning = _config(tmp_path, trainer, phase)
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 1})))
    partial = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(partial)
    record_accepted_partial_timeout(addressed_phase_study(partial), 4)
    run_experiment(
        _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 5}), goal="maximize")
    )
    assert _launches(launches) == 5
    caplog.set_level(logging.INFO)

    run_experiment(returning, dry_run=True)
    winner = run_experiment(returning)["p"]

    assert "target met (4 of 4 trials recorded)" in caplog.text
    assert "would launch 0 trials" in caplog.text
    assert "accepted a partial result" not in caplog.text
    assert not winner.completion["incomplete"]
    assert winner.completion["finished_trials"] == 4
    assert _launches(launches) == 5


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


def test_the_pending_notice_promises_no_retraining_only_of_the_trials_it_re_reads(
    tmp_path: Path,
) -> None:
    """A raised target owes a new launch, so the notice limits "without retraining" to its re-reads."""
    trainer, launches = _trainer(tmp_path)
    fixed = Phase(name="p", n_trials=1, gpu_policy="none")
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_config(tmp_path, trainer, fixed, "typo"))
    changed = _config(tmp_path, trainer, fixed.model_copy(update={"n_trials": 2}), "other_typo")

    notice = inspect_status(changed, validate_ledger(changed)).refusals["p"]

    assert isinstance(notice, reread_ops.PendingRereadNotice)
    assert notice.statement == (
        "Phase 'p' has not started under the current reading settings (metric.extractor.key "
        "changed); the next run reuses 1 finished trial without retraining them."
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(changed)
    assert _launches(launches) == 2


def test_a_preview_refuses_a_met_target_whose_kept_attempts_hold_no_winner(
    tmp_path: Path,
) -> None:
    """A changed reading over a known trainer failure that fills the target refuses in both."""
    trainer = write_trainer(tmp_path / "trainer.py", "raise SystemExit(2)")
    fixed = Phase(name="p", n_trials=1, gpu_policy="none")
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_config(tmp_path, trainer, fixed, "acc"))
    changed = _config(tmp_path, trainer, fixed)

    for dry_run in (True, False):
        with pytest.raises(ReplayWithoutFeasibleTrialError, match="launched no trial"):
            run_experiment(changed, dry_run=dry_run)


@pytest.mark.integration
def test_every_grid_cell_takes_a_slot_before_retries_of_a_failing_cell(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A new reading adopts each measured cell before the kept retries of a cell that keeps failing."""
    trainer, launches = _trainer(tmp_path)
    (tmp_path / "fail").touch()
    phase = _phase("grid", 3).model_copy(update={"allow_partial_grid": False})
    for target in (3, 4, 5, 6):
        run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": target})))
    assert _launches(launches) == 6
    caplog.set_level(logging.INFO)

    for target, forecast in (
        (4, "would keep 2 finished trials as recorded, keep 2 trainer failures as recorded"),
        (5, "would keep 1 trainer failure as recorded; no kept trial would retrain"),
    ):
        config = _config(
            tmp_path, trainer, phase.model_copy(update={"n_trials": target}), "loss", "maximize"
        )
        caplog.clear()
        run_experiment(config, dry_run=True)
        assert forecast in caplog.text
        winner = run_experiment(config)["p"]
        rows = addressed_phase_study(config).trials
        assert sorted(row.params["x"] for row in rows) == [1] + [2] * (target - 2) + [3]
        assert winner.params["x"] == 1
    assert _launches(launches) == 6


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
def test_a_preview_over_a_re_read_failure_and_its_kept_retry_leaves_the_target_open(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A grid's kept retry of an unreadable cell keeps a raised target open in the dry run it fills."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1)
        args = ap.parse_args()
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, file=handle)
        first = Path({str(tmp_path / "fail")!r}).exists()
        Path(args.out).write_text(json.dumps({{}} if args.x == 2 and first else {{"loss": args.x, "acc": args.x}}))
        """,
    )
    phase = _phase("grid", 3).model_copy(update={"allow_partial_grid": False})
    (tmp_path / "fail").touch()
    run_experiment(_config(tmp_path, trainer, phase, "acc"))
    (tmp_path / "fail").unlink()
    four = phase.model_copy(update={"n_trials": 4})
    run_experiment(_config(tmp_path, trainer, four, "acc"))
    target = _config(tmp_path, trainer, four, "loss", "maximize")
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "phase=p is refused if every re-read measures" in caplog.text
    assert "phase=p may need to launch up to 1 trial depending on the re-read results" in (
        caplog.text
    )
    assert "Launch counts are unresolved for 1 phase" in caplog.text
    assert run_experiment(target)["p"].params["x"] == 3
    rows = addressed_phase_study(target).trials
    assert [row.state.name for row in rows] == ["COMPLETE", "FAIL", "COMPLETE", "COMPLETE"]
    assert _launches(launches) == 4


@pytest.mark.integration
def test_a_returning_study_carries_a_siblings_partial_result_over_adopted_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopped study adopts a sibling's later trials and its accepted partial result, unlaunched.

    The boundary counts the measurements under the returning study's own reading.
    """
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, required=True)
        args, _ = ap.parse_known_args()
        launches = Path({str(launches)!r})
        with launches.open("a") as handle:
            handle.write("launch\\n")
        count = len(launches.read_text().splitlines())
        if count in (2, 4):
            Path({str(tmp_path)!r}, f"started-{{count}}").touch()
            time.sleep(60)
        values = {{"acc": args.x}} if count == 3 else {{"acc": args.x, "loss": args.x}}
        Path(args.out).write_text(json.dumps(values))
        """,
    )
    phase = _phases()[0].model_copy(update={"timeout_seconds_per_phase": 600.0})
    accepting = phase.model_copy(update={"allow_incomplete_on_timeout": True})
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=tmp_path / "started-2")
    with pytest.raises(PhaseTimeoutError, match="timed out via phase guard"):
        run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[phase]))
    assert killed_while_training(cut)
    sibling = _experiment(tmp_path, trainer, _metric("acc"), phases=[accepting])
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=3, started=tmp_path / "started-4")
    assert run_experiment(sibling)["p"].completion["incomplete"]
    assert killed_while_training(cut)
    assert addressed_phase_study(sibling).user_attrs[PHASE_DECISION_ATTR]["measured_trials"] == 2
    assert _launches(launches) == 4

    returning = _experiment(tmp_path, trainer, _metric("loss"), phases=[accepting])
    winner = run_experiment(returning)["p"]

    assert _launches(launches) == 4
    decision = addressed_phase_study(returning).user_attrs[PHASE_DECISION_ATTR]
    assert decision["decision"] == "accepted_partial_timeout"
    assert (decision["finished_trials"], decision["measured_trials"]) == (2, 1)
    assert winner.completion["incomplete"] and winner.completion["measured_trials"] == 1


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
def test_a_budgeted_sibling_retry_fills_the_retry_slot_without_a_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A sibling's retry fills the paid retry slot whatever it reads; a raised target relaunches."""
    retry, started = tmp_path / "retry", tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--x", type=int, required=True)
        args = ap.parse_args()
        if args.x == 2:
            print("first=0.9")
            print("second=0.9")
        elif (stage := Path({str(retry)!r})).exists():
            if stage.read_text() == "pause":
                stage.write_text("resume")
                {announce_start(started)}
                time.sleep(30)
            if stage.read_text() == "resume":
                print("first=0.2")
            print("second=0.1")
        """,
    )
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )

    def config(key: str, target: int) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trial_command=f"{shlex.quote(str(trainer))} {{overrides}}",
            metric=Metric(
                extractor=LogRegexExtractor(type="log_regex", pattern=key + r"=(?P<value>[0-9.]+)")
            ),
            phases=[phase.model_copy(update={"n_trials": target})],
        )

    original = config("first", 2)
    assert run_experiment(original)["p"].metric == 0.9
    retry.touch()
    assert run_experiment(config("second", 3))["p"].metric == 0.1
    before = addressed_phase_study(original).trials
    offline = trainer.rename(tmp_path / "offline")

    targeted_retry = config("first", 3)
    caplog.set_level(logging.INFO)
    artifacts = tree_snapshot(tmp_path)
    run_experiment(targeted_retry, dry_run=True)
    assert "would re-read 1 kept trial from other reading studies" in caplog.text
    assert "target met (3 of 3 trials recorded)" in caplog.text
    assert tree_changes(artifacts, tree_snapshot(tmp_path)) == {}
    assert run_experiment(targeted_retry)["p"].metric == 0.9
    *kept, adopted = addressed_phase_study(original).trials
    assert kept == before
    assert adopted.state == optuna.trial.TrialState.FAIL
    assert adopted.params == {"x": 1} and RERUN_OF_ATTR in adopted.user_attrs

    offline.rename(trainer)
    retry.write_text("pause")
    raised = config("first", 4)
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=3, started=started)
    with pytest.raises(PhaseTimeoutError, match="run guard"):
        run_experiment(raised.model_copy(update={"timeout_seconds_per_run": 600.0}))
    assert killed_while_training(cut)
    assert retry.read_text() == "resume"
    assert run_experiment(raised)["p"].metric == 0.2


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
    owner = producing_attempts((recorded, donor_study))[attempt_id]
    assert owner.study.study_name == study_name(sibling, "p")
    assert owner.trial.number == donor.number
    assert attempt_id not in producing_attempts((recorded,))
    generation = donor.user_attrs[GENERATION_ID_ATTR]
    snapshot = _generation_config_snapshot_path(donor_path.parent.parent, generation)
    snapshot.rename(tmp_path / "removed-generation-config")
    assert attempt_id not in producing_attempts((recorded,))
    assert producing_attempts((recorded, donor_study))[attempt_id] == owner


@pytest.mark.integration
def test_budgeted_sibling_retry_can_use_an_older_measurement(tmp_path: Path) -> None:
    """A newer sibling without the target metric leaves a usable older attempt."""
    stage, launches = tmp_path / "stage", tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int)
        args, _ = parser.parse_known_args()
        with Path({str(launches)!r}).open("a") as out:
            out.write("launch\\n")
        stage = Path({str(stage)!r}).read_text()
        if stage == "first" and args.x == 2:
            print("first=0.9 older=0.9 newer=0.9")
        if stage == "older" and args.x == 1:
            print("first=0.2 older=0.1")
        if stage == "newer" and args.x == 1:
            print("newer=0.1")
        """,
    )
    grid = _phases()[0].model_copy(
        update={"search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2])}}
    )

    def config(key: str, target: int) -> Experiment:
        metric = Metric(
            extractor=LogRegexExtractor(type="log_regex", pattern=key + r"=(?P<value>[0-9.]+)")
        )
        return _experiment(
            tmp_path, trainer, metric, phases=[grid.model_copy(update={"n_trials": target})]
        )

    stage.write_text("first")
    assert run_experiment(config("first", 2))["p"].metric == 0.9
    stage.write_text("older")
    older = run_experiment(config("older", 3))["p"]
    stage.write_text("newer")
    newer = run_experiment(config("newer", 4))["p"]
    assert older.metric == newer.metric == 0.1
    assert older.attempt_id != newer.attempt_id
    assert _launches(launches) == 4

    returned = run_experiment(config("first", 3))["p"]

    assert returned.attempt_id == older.attempt_id
    assert returned.metric == 0.2
    assert _launches(launches) == 4
