"""A changed reading setting re-reads the kept evidence of finished trials without retraining them."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Repeats, Sampler
from phasesweep.engine import adoption_plan as adoption_plan_ops
from phasesweep.engine import preview as preview_ops
from phasesweep.engine import prune as prune_ops
from phasesweep.engine import reread as reread_ops
from phasesweep.engine import trial as trial_ops
from phasesweep.engine.adoption_plan import PendingRereadNotice
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    StudyFingerprintMismatchError,
    TrialEvidenceMissingError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.optuna import _PositionCmaEsSampler
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.engine.read import inspect_status, read_trial_tables
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FAILURE_REASON_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    PHASE_DECISION_ATTR,
    PHASE_IDENTITY_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_TARGET_ATTR,
    _trial_attempt_dir,
)
from phasesweep.evidence.evaluation import GateResult, TrialContext
from phasesweep.evidence.models import (
    Gate,
    JsonEnvelopeExtractor,
    JsonScalarBoundGate,
    LogRegexExtractor,
    RequiredFileGate,
    Sha256Gate,
    WandbExtractor,
)
from phasesweep.evidence.wandb import WandbRunMissingError
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import (
    addressed_phase_study,
    install_manual_clock,
    invoke_cli_boundary,
    record_accepted_partial_timeout,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)
from tests.conftest import count_launches as _launches
from tests.conftest import json_key_metric as _metric
from tests.conftest import reading_experiment as _experiment
from tests.conftest import three_cell_grid as _phases
from tests.ledger_fixtures import tree_changes, tree_snapshot
from tests.plan_helpers import example_commands, plan_lines, plan_total


def _counting_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Drop a trainer that appends one line per launch and writes loss, acc and mem for ``--x``."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1.0)
        ap.add_argument("--y", type=float, default=0.0)
        args, _ = ap.parse_known_args()
        with open({str(launches)!r}, "a") as handle:
            handle.write("launch\\n")
        loss = (args.x - 3) ** 2 + args.y
        Path(args.out).write_text(json.dumps({{"loss": loss, "acc": args.x, "mem": 10 * args.x}}))
        print(f"loss={{loss}}")
        """,
    )
    return trainer, launches


def _random_phase(name: str, n_trials: int, *, limit: int = 5) -> Phase:
    """A seeded random phase over ``x``, whose raised target draws new trials and retries none."""
    return Phase(
        name=name,
        n_trials=n_trials,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=99)},
        max_consecutive_failures=limit,
    )


def _stop_after_adopted_rows(rows: int) -> Callable[..., None]:
    """Write adopted rows as a run does, then stop the run once its study holds ``rows`` rows."""
    write = reread_ops._write_adopted

    def write_then_stop(
        study: optuna.Study,
        phase: Phase,
        step: reread_ops.Adopt,
        *,
        launch_follows: bool,
    ) -> None:
        write(study, phase, step, launch_follows=launch_follows)
        if len(study.get_trials(deepcopy=False)) == rows:
            raise RuntimeError("stop after adopted rows")

    return write_then_stop


def test_a_misspelled_key_is_corrected_by_re_reading_every_finished_trial(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Every trial failed at extraction under a typo; the corrected key completes them all unlaunched, and the dry run says so instead of a refusal over evidence no reading has recorded yet."""
    trainer, launches = _counting_trainer(tmp_path)
    typo = _experiment(tmp_path, trainer, _metric("los"))
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
        run_experiment(typo)
    assert _launches(launches) == 3

    fixed = _experiment(tmp_path, trainer, _metric("loss"))
    caplog.set_level(logging.INFO)
    run_experiment(fixed, dry_run=True)
    assert (
        "p  nothing to run if the re-read leaves a usable winner, 3 trials already finished"
    ) in plan_lines(caplog)
    assert "refused" not in caplog.text
    winners = run_experiment(fixed)

    assert _launches(launches) == 3
    assert winners["p"].effective_overrides == {"x": 4}
    trials = addressed_phase_study(fixed).get_trials()
    assert [trial.state for trial in trials] == [optuna.trial.TrialState.COMPLETE] * 3
    assert sorted(trial.value for trial in trials) == [1.0, 1.0, 4.0]
    assert [t.number for t in trials] == [
        t.number for t in addressed_phase_study(typo).get_trials()
    ]


@pytest.mark.parametrize(
    ("first", "corrected"), [(None, "mem"), ("mem", "acc")], ids=["rejects", "accepts"]
)
def test_a_re_read_counts_the_trials_a_constraint_newly_rejects_or_accepts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, first: str | None, corrected: str
) -> None:
    """The scores stay the same, so only the bound tells which outcomes changed. A constraint the first reading never read rejected nothing under it."""
    trainer, launches = _counting_trainer(tmp_path)

    def experiment(key: str | None) -> Experiment:
        # x is 1, 2 and 4: mem is ten times it and acc is x itself.
        limits = (
            []
            if key is None
            else [Constraint(name="limit", max=15, extractor=_metric(key).extractor)]
        )
        return _experiment(tmp_path, trainer, _metric("loss"), constraints=limits)

    run_experiment(experiment(first))
    caplog.set_level(logging.INFO)
    run_experiment(experiment(corrected))

    assert "(2 changed outcome)" in caplog.text
    assert _launches(launches) == 3


def test_a_dry_run_allows_the_one_trial_a_corrected_key_would_measure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A fixed configuration's only trial failed at extraction under a typo. A dry run of the corrected key plans the re-read, and the child phase behind it, instead of refusing both outcomes; the run then measures the trial without launching it."""
    trainer, launches = _counting_trainer(tmp_path)
    fixed = Phase(name="p", n_trials=1, gpu_policy="none", fixed_overrides={"x": 2})
    child = _phases()[0].model_copy(
        update={
            "name": "c",
            "inherits": ["p"],
            "search_space": {"y": CategoricalParam(type="categorical", choices=[1, 2, 3])},
        }
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_experiment(tmp_path, trainer, _metric("los"), phases=[fixed, child]))
    corrected = _experiment(tmp_path, trainer, _metric("loss"), phases=[fixed, child])
    caplog.set_level(logging.INFO)

    run_experiment(corrected, dry_run=True)

    lines = plan_lines(caplog)
    assert (
        "p  nothing to run if the re-read leaves a usable winner, 1 trial already finished"
    ) in lines
    assert "c  would launch 0 to 3 trials, depending on the re-read results" in lines
    assert run_experiment(corrected)["p"].metric == 1.0
    assert _launches(launches) == 1 + 3


def test_reread_uses_recorded_trainer_exit_after_evidence_worker_timeout(tmp_path: Path) -> None:
    """The process slot's last worker cannot override the committed trainer exit."""
    trainer, launches = _counting_trainer(tmp_path)
    phase = Phase(name="p", n_trials=1, gpu_policy="none")
    original = _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])
    assert run_experiment(original)["p"].metric == 4
    [measured] = addressed_phase_study(original).trials
    attempt_dir = _trial_attempt_dir(measured, _experiment_dir(original))
    assert attempt_dir is not None
    write_attempt_lifecycle(
        attempt_dir,
        attempt_id=measured.user_attrs[ATTEMPT_ID_ATTR],
        state="exited",
        ended_by="timed_out",
        cleanup_confirmed=True,
    )

    corrected = _experiment(tmp_path, trainer, _metric("acc"), phases=[phase])
    assert run_experiment(corrected)["p"].metric == 1
    assert _launches(launches) == 1


@pytest.mark.integration
def test_reread_keeps_a_repeat_measurement_before_an_unsuccessful_retry(tmp_path: Path) -> None:
    """A repeat that measures on re-read takes no retry slot, so only its own group is selected."""
    counter = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        from pathlib import Path
        launches = Path({str(counter)!r})
        prior = launches.read_text().splitlines() if launches.exists() else []
        with launches.open("a") as log:
            log.write("launch\\n")
        if len(prior) < 2:
            print(f"loss={{len(prior) + 1.0}}")
        """,
    )
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        max_consecutive_failures=5,
        sampler=Sampler(type="grid"),
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    retry = phase.model_copy(update={"n_trials": 3})
    for planned in (phase, retry):
        with pytest.raises(NoFeasibleTrialError, match="has no winner"):
            run_experiment(_experiment(tmp_path, trainer, _metric("typo"), phases=[planned]))
    regex = Metric(
        extractor=LogRegexExtractor(type="log_regex", pattern=r"loss=(?P<value>[0-9.]+)")
    )
    fixed = _experiment(tmp_path, trainer, regex, phases=[retry])

    winner = run_experiment(fixed)["p"]

    assert winner.metric == 1.5
    assert _launches(counter) == 4  # the in-place retry found no r.json and reran fresh once
    assert [trial.state.name for trial in addressed_phase_study(fixed).trials] == [
        "COMPLETE",
        "COMPLETE",
    ]
    [group] = read_trial_tables(fixed).phases[0].groups
    assert group.n == 2 and group.aggregate == 1.5 and group.winner


@pytest.mark.integration
def test_reread_releases_retry_budget_for_cells_that_now_have_a_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An old retry budget lapses once the corrected reading measures every cell.

    Each retry rewrote its cell's file, so its retry slot takes it: five kept attempts, not six.
    """
    trainer, launches = _counting_trainer(tmp_path)
    typo = _experiment(tmp_path, trainer, _metric("los"))
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
        run_experiment(typo)
    phase = _phases()[0]
    retry = phase.model_copy(update={"n_trials": 6})
    with pytest.raises(NoFeasibleTrialError, match="5 consecutive trials failed"):
        run_experiment(_experiment(tmp_path, trainer, _metric("los"), phases=[retry]))
    source = addressed_phase_study(typo).get_trials()
    assert source[-1].state == optuna.trial.TrialState.WAITING
    assert _launches(launches) == 5

    corrected = _experiment(tmp_path, trainer, _metric("loss"), phases=[retry])
    caplog.set_level(logging.INFO)
    before = tree_snapshot(tmp_path)
    run_experiment(corrected, dry_run=True)
    assert "is refused" not in caplog.text
    assert ("p  would launch 0 to 3 trials, depending on the re-read results") in plan_lines(caplog)
    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    assert _launches(launches) == 5

    for _ in range(2):
        assert run_experiment(corrected)["p"].metric == 1.0
    assert _launches(launches) == 5
    assert addressed_phase_study(typo).user_attrs[TRIAL_TARGET_ATTR] == 6
    copied = addressed_phase_study(corrected).get_trials()
    assert sorted(t.user_attrs[ATTEMPT_ID_ATTR] for t in copied) == sorted(
        t.user_attrs[ATTEMPT_ID_ATTR] for t in source[:-1]
    )
    assert addressed_phase_study(typo).get_trials()[-1].state == optuna.trial.TrialState.WAITING


@pytest.mark.integration
def test_a_retry_that_scored_keeps_its_cell_from_the_nan_it_replaced(tmp_path: Path) -> None:
    """One configuration diverges to NaN with exit code 0, and its retry scores best. A new gate that rejects only another configuration keeps that score as the winner."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out")
        ap.add_argument("--x", type=int)
        args, _ = ap.parse_known_args()
        diverged = Path(__file__).with_name("diverged")
        loss = float(args.x)
        if args.x == 1 and not diverged.exists():
            diverged.touch()
            loss = float("nan")
        Path(args.out).write_text(json.dumps({"loss": loss, "size": args.x}))
        """,
    )

    def experiment(*gates: Gate) -> Experiment:
        cells = CategoricalParam(type="categorical", choices=[1, 2, 3])
        phase = Phase(
            name="p",
            n_trials=4,
            sampler=Sampler(type="grid"),
            search_space={"x": cells},
            gates=list(gates),
        )
        return _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])

    first = run_experiment(experiment())["p"]
    bound = JsonScalarBoundGate(type="json_scalar_bound", path="r.json", key="size", max=2)

    again = run_experiment(experiment(bound))["p"]

    assert (again.attempt_id, again.params) == (first.attempt_id, {"x": 1})


def test_cmaes_topup_relearns_from_the_reread_values(tmp_path: Path) -> None:
    """A direction change replays all retained CMA-ES batches before the next draw."""
    trainer, launches = _counting_trainer(tmp_path)
    phase = Phase(
        name="p",
        n_trials=19,
        gpu_policy="none",
        sampler=Sampler(type="cmaes", seed=5),
        search_space={key: FloatParam(type="float", low=-1, high=1) for key in ("x", "y")},
    )
    original = _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])
    run_experiment(original)
    before = addressed_phase_study(original).trials
    sampler = _PositionCmaEsSampler(seed=5)
    assert sampler._restore_optimizer(before) is not None

    top_up = phase.model_copy(update={"n_trials": 20})
    changed = _experiment(tmp_path, trainer, _metric("loss", goal="maximize"), phases=[top_up])
    assert run_experiment(changed)["p"].metric >= max(
        t.value for t in before if t.value is not None
    )
    after = addressed_phase_study(changed).trials
    retained = after[:-1]
    assert _launches(launches) == len(after) == 20
    assert [trial.params for trial in retained] == [trial.params for trial in before]
    assert [trial.system_attrs.get(sampler._attr_key_generation) for trial in retained] == [
        trial.system_attrs.get(sampler._attr_key_generation) for trial in before
    ]
    assert sampler._restore_optimizer(retained) is None
    assert after[-1].system_attrs[sampler._attr_key_generation] == 3
    optimizer = sampler._restore_optimizer(after)
    assert optimizer is not None
    assert optimizer.generation == 3


@pytest.mark.integration
def test_managed_envelope_path_change_reuses_the_producing_envelope(tmp_path: Path) -> None:
    """Existing attempts keep their output path and new attempts use the changed path."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import json, os
        from pathlib import Path
        from phasesweep import report_objective
        path = Path(os.environ["PHASESWEEP_OBJECTIVE_PATH"])
        with Path({str(launches)!r}).open("a") as log:
            log.write(path.name + "\\n")
        report_objective(name="loss", split="test", value=0.8, policy="final", checkpoint="last", step=10)
        constraint = json.loads(path.read_text())
        constraint["objective"]["value"] = 1.5
        path.with_name("constraint.json").write_text(json.dumps(constraint))
        """,
    )
    phase = Phase(
        name="p",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        allow_partial_grid=True,
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )

    def config(path: str, trials: int) -> Experiment:
        metric = Metric(
            extractor=JsonEnvelopeExtractor(
                type="json_envelope", path=path, objective_name="loss", split="test", policy="final"
            )
        )
        constraint = Constraint(
            name="resource",
            max=2,
            extractor=metric.extractor.model_copy(update={"path": "constraint.json"}),
        )
        return _experiment(
            tmp_path,
            trainer,
            metric,
            phases=[phase.model_copy(update={"n_trials": trials})],
            constraints=[constraint],
        )

    original = config("original.json", 1)
    assert run_experiment(original)["p"].metric == 0.8
    original_id = addressed_phase_study(original).trials[0].user_attrs[ATTEMPT_ID_ATTR]
    changed = config("next.json", 2)
    winner = run_experiment(changed)["p"]
    assert winner.metric == 0.8 and winner.constraints == {"resource": 1.5}
    old, new = addressed_phase_study(changed).trials
    assert old.value == new.value == 0.8
    assert old.user_attrs[ATTEMPT_ID_ATTR] == original_id
    assert all(
        json.loads(record.user_attrs[OBJECTIVE_PROVENANCE_ATTR])["source"]["path"] == path
        for record, path in [(old, "original.json"), (new, "next.json")]
    )
    assert run_experiment(original)["p"].attempt_id == original_id
    assert launches.read_text().splitlines() == ["original.json", "next.json"]


def test_wandb_project_change_keeps_prior_trials_and_routes_new_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W&B lookup and offline winner verification use the launch target of each result."""
    launches = tmp_path / "launches.jsonl"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import json, os
        from pathlib import Path
        with Path({str(launches)!r}).open("a") as log:
            log.write(json.dumps([os.environ["WANDB_PROJECT"], os.environ["WANDB_RUN_ID"]]) + "\\n")
        """,
    )
    phase = Phase(
        name="p",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        allow_partial_grid=True,
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )

    def config(project: str, trials: int) -> Experiment:
        metric = Metric(
            extractor=WandbExtractor(
                type="wandb",
                entity="owner",
                project=project,
                metric_key="score",
            )
        )
        return _experiment(
            tmp_path,
            trainer,
            metric,
            phases=[phase.model_copy(update={"n_trials": trials})],
            env={"WANDB_PROJECT": project},
        )

    def launched_runs() -> list[list[str]]:
        return [json.loads(line) for line in launches.read_text().splitlines()]

    summary_paths: list[list[str]] = []
    position_paths: list[list[str]] = []

    def summary(*, project: str, run_id: str, **_: object) -> dict[str, object]:
        path = [project, run_id]
        summary_paths.append(path)
        if path not in launched_runs():
            raise WandbRunMissingError(run_id)
        return {
            "values": {"score": 0.25 if project == "original" else 0.5},
            "present_keys": [],
            "retrieved_at": "2026-01-01T00:00:00+00:00",
        }

    def position(*, project: str, run_id: str, **_: object) -> int:
        position_paths.append([project, run_id])
        return 10

    monkeypatch.setattr("phasesweep.evidence.wandb.require_wandb_sdk", lambda: None)
    monkeypatch.setattr("phasesweep.evidence.evaluation.poll_wandb_summary", summary)
    monkeypatch.setattr("phasesweep.evidence.evaluation.locate_wandb_position", position)
    original = config("original", 1)
    original_id = run_experiment(original)["p"].attempt_id
    changed = config("new-project", 2)
    winner = run_experiment(changed)["p"]
    old, new = addressed_phase_study(changed).trials
    new_id = new.user_attrs[ATTEMPT_ID_ATTR]
    assert [old.value, new.value] == [0.25, 0.5]
    assert winner.attempt_id == original_id and winner.metric == 0.25
    assert launched_runs() == [["original", original_id], ["new-project", new_id]]
    assert (
        summary_paths
        == position_paths
        == [
            ["original", original_id],
            ["original", original_id],
            ["new-project", new_id],
        ]
    )
    assert run_experiment(original)["p"].attempt_id == original_id
    assert len(launched_runs()) == 2


@pytest.mark.integration
@pytest.mark.parametrize("fixed", [False, True], ids=["grid", "fixed"])
@pytest.mark.parametrize("private", [False, True], ids=["shared-json", "private-stdout"])
def test_reread_attributes_results_to_their_attempt_and_keeps_the_retry_budget(
    tmp_path: Path, fixed: bool, private: bool
) -> None:
    """A directory retry keeps its own result and is taken only for a first attempt that fails.

    A private stream keeps the first score, so the raised target has no failure left to retry.

    :param Path tmp_path: Scratch directory for the experiment and trainer.
    :param bool fixed: Retry a fixed configuration instead of a grid cell.
    :param bool private: Read the attempt's private captured stream instead of shared JSON.
    """
    trainer, launches = _counting_trainer(tmp_path)
    phase = Phase(name="p", n_trials=1, gpu_policy="none") if fixed else _phases()[0]
    target = phase.n_trials + 1
    retried = phase.model_copy(update={"n_trials": target})
    for planned in (phase, retried):
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(_experiment(tmp_path, trainer, _metric("typo"), phases=[planned]))

    metric = (
        Metric(extractor=LogRegexExtractor(type="log_regex", pattern=r"loss=(?P<value>[0-9.]+)"))
        if private
        else _metric("loss")
    )
    corrected = _experiment(tmp_path, trainer, metric, phases=[retried])
    run_experiment(corrected)
    trials = addressed_phase_study(corrected).get_trials()
    first = trials[0]
    retries = [trial for trial in trials if RERUN_OF_ATTR in trial.user_attrs]
    if private:
        assert first.state == optuna.trial.TrialState.COMPLETE
        assert not retries
    else:
        [retry] = retries
        assert retry.user_attrs[RERUN_OF_ATTR] == first.number
        assert retry.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]
        assert retry.state == optuna.trial.TrialState.COMPLETE
        assert first.state == optuna.trial.TrialState.FAIL
        assert "may come from a later attempt" in first.user_attrs[FAILURE_REASON_ATTR]

    more = retried.model_copy(update={"n_trials": target + 1})
    for planned in (retried, more):
        run_experiment(_experiment(tmp_path, trainer, metric, phases=[planned]))
    assert _launches(launches) == target


@pytest.mark.integration
def test_reread_does_not_score_a_file_overwritten_from_another_reading_study(
    tmp_path: Path,
) -> None:
    """A later retry's shared file is unavailable to a reread from a sibling study.

    :param Path tmp_path: Scratch directory for the experiment and trainer.
    """
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        args = argparse.ArgumentParser()
        args.add_argument("--out", type=Path, required=True)
        out = args.parse_known_args()[0].out
        launches = Path({str(launches)!r})
        with launches.open("a") as handle:
            handle.write("launch\\n")
        count = len(launches.read_text().splitlines())
        out.write_text(json.dumps({{"loss": count}}))
        if count == 4:
            raise SystemExit(3)
        """,
    )
    phase = _phases()[0]
    older = _experiment(tmp_path, trainer, _metric("typo"))
    sibling = _experiment(tmp_path, trainer, _metric("another-typo"))
    retried = _experiment(
        tmp_path, trainer, _metric("typo"), phases=[phase.model_copy(update={"n_trials": 4})]
    )
    for planned in (older, sibling, retried):
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(planned)

    corrected = _experiment(tmp_path, trainer, _metric("loss"))
    assert run_experiment(corrected)["p"].metric == 2
    trials = addressed_phase_study(corrected).get_trials()
    assert len(trials) == len(addressed_phase_study(sibling).get_trials()) == 3
    assert trials[0].state == optuna.trial.TrialState.FAIL
    assert "may come from a later attempt" in trials[0].user_attrs[FAILURE_REASON_ATTR]
    assert _launches(launches) == 4


@pytest.mark.integration
def test_older_winner_warns_about_its_reused_checkpoint_directory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warn before overwriting a shared checkpoint and identify the older winner's own model on read."""

    from phasesweep.engine import read
    from tests.conftest import invoke_cli

    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import json, os
        from pathlib import Path
        directory = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        shared = directory / "best.ckpt"
        value = 2 if shared.exists() else 1
        shared.write_text(str(value))
        (directory / os.environ["PHASESWEEP_ATTEMPT_ID"]).write_text(str(value))
        (directory / "r.json").write_text(json.dumps({"loss": value}))
        """,
    )

    def config(value: int) -> Experiment:
        digest = hashlib.sha256(str(value).encode()).hexdigest()
        gate = Sha256Gate(type="sha256", path="best.ckpt", sha256=digest)
        phase = Phase(
            name="p", gpu_policy="none", n_trials=value, sampler=Sampler(type="grid"), gates=[gate]
        )
        return _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])

    original = config(1)
    first = run_experiment(original)["p"]
    assert not any("shared checkpoint directory" in message for message in caplog.messages)
    read_studies = read.read_every_phase_study

    def retry_before_trial_capture(ledger, phase_names):
        later = run_experiment(config(2))["p"]
        assert first.trial_dir == later.trial_dir and first.attempt_id != later.attempt_id
        return read_studies(ledger, phase_names)

    with monkeypatch.context() as patch:
        patch.setattr(read, "read_every_phase_study", retry_before_trial_capture)
        table = read_trial_tables(original).phases[0]
    warning = (
        f"Trial 0's directory {Path(str(first.trial_dir)).name} was used again by a later "
        "attempt, so its checkpoint may hold a later model."
    )
    assert table.checkpoint_warnings == (warning,)
    caplog.clear()
    winner = run_experiment(original)["p"]
    assert winner.metric == 1 and winner.attempt_id == first.attempt_id
    assert first.attempt_id is not None and first.trial_dir is not None
    directory = _experiment_dir(original) / first.trial_dir
    assert (directory / "best.ckpt").read_text() == "2"
    assert (directory / first.attempt_id).read_text() == "1"
    assert any(warning in message for message in caplog.messages)
    path = write_experiment_config(tmp_path / "sweep.yaml", original)
    for args in (["show-winners", str(path)], ["status", str(path), "--trials"]):
        shown = invoke_cli(args, env={"COLUMNS": "300"})
        assert warning in " ".join(shown.output.split())


@pytest.mark.integration
def test_a_child_follows_its_re_read_parent_from_its_own_study(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With the parent's winner unchanged, the child re-reads its own trials: nothing launches."""
    trainer, launches = _counting_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=_phases(child=True)))
    assert _launches(launches) == 5
    regex = Metric(
        name="loss",
        extractor=LogRegexExtractor(type="log_regex", pattern=r"loss=(?P<value>[0-9.eE+-]+)"),
    )

    changed = _experiment(tmp_path, trainer, regex, phases=_phases(child=True))
    before = tree_snapshot(tmp_path)
    caplog.set_level(logging.INFO)
    run_experiment(changed, dry_run=True)
    assert "c  launch count unresolved until 'p' selects x" in plan_lines(caplog)
    assert example_commands(caplog)[-1][1] == "until 'p' selects x"
    assert plan_total(caplog) == "Launch counts are unresolved for 1 phase"

    caplog.clear()
    # A child with no studies will need its full budget under every parent winner.
    new_child = changed.phases[1].model_copy(update={"name": "new_child"})
    run_experiment(
        changed.model_copy(update={"phases": [*changed.phases, new_child]}), dry_run=True
    )
    assert (
        "new_child  would launch 0 to 2 trials, depending on the re-read results"
    ) in plan_lines(caplog)
    assert plan_total(caplog) == "Launch counts are unresolved for 2 phases"
    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    assert _launches(launches) == 5
    # Status agrees with the dry run: the child's re-read holds only if the parent keeps x.
    child = inspect_status(changed, validate_ledger(changed)).refusals["c"]
    assert str(child).endswith("; the next run reuses up to 2 finished trials.")

    winners = run_experiment(changed)

    assert _launches(launches) == 5
    assert winners["p"].effective_overrides == {"x": 4}
    assert winners["c"].effective_overrides == {"x": 4, "y": 0}


def test_status_announces_no_re_read_when_no_trainer_finished(tmp_path: Path) -> None:
    """Trials whose trainer failed give a changed reading nothing to reuse, so status names no pending re-read."""
    trainer = write_trainer(tmp_path / "trainer.py", "raise SystemExit(1)")
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
        run_experiment(_experiment(tmp_path, trainer, _metric("loss")))
    changed = _experiment(tmp_path, trainer, _metric("acc"))

    assert inspect_status(changed, validate_ledger(changed)).refusals == {}


def test_a_changed_trainer_beside_a_changed_reader_is_refused_not_retrained(
    tmp_path: Path,
) -> None:
    """A study with the same inherited values but another trainer config is refused by name."""
    trainer, launches = _counting_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss")))

    both = _experiment(tmp_path, trainer, _metric("acc"), trainer_config={"y": 5})
    with pytest.raises(StudyFingerprintMismatchError, match="trainer_config"):
        run_experiment(both)
    assert _launches(launches) == 3


@pytest.mark.parametrize("moved", [False, True], ids=["changed-values", "moved-from-env"])
def test_a_changed_reader_beside_a_passthrough_change_re_reads_without_retraining(
    tmp_path: Path, moved: bool
) -> None:
    """Pass-through values say nothing about what a trial trained, so a changed reading re-reads every kept trial when ``env`` changes ``TMPDIR`` or a listed pass-through value, or a tracked ``env`` name moves to pass-through."""
    trainer, launches = _counting_trainer(tmp_path)
    passthrough = ExecutionContext(passthrough_env=["PS_PROXY"])
    if moved:
        before: dict[str, object] = {"env": {"PS_PROXY": "first"}}
        after: dict[str, object] = {"execution": passthrough}
    else:
        before = {"env": {"TMPDIR": str(tmp_path), "PS_PROXY": "first"}, "execution": passthrough}
        after = {
            "env": {"TMPDIR": str(tmp_path / "runs"), "PS_PROXY": "second"},
            "execution": passthrough,
        }
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), **before))

    run_experiment(_experiment(tmp_path, trainer, _metric("acc"), **after))

    assert _launches(launches) == 3


def test_a_dry_run_says_it_would_re_read_and_writes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The preview names the re-read and launches no trainer; the ledger and runs stay as they were."""
    trainer, launches = _counting_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss")))
    changed = _experiment(tmp_path, trainer, _metric("acc"))
    before = tree_snapshot(tmp_path)
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)

    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    assert _launches(launches) == 3
    lines = plan_lines(caplog)
    assert (
        'p  reading settings changed (metric.extractor.key: "loss" -> "acc"): '
        "would re-read 3 finished trials"
    ) in lines
    assert (
        "p  nothing to run if the re-read leaves a usable winner, 3 trials already finished"
    ) in lines
    assert plan_total(caplog) == "would launch 0 trials"
    assert not any("warning:" in line for line in lines)


def test_trials_read_under_two_earlier_settings_have_no_one_old_value(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After loss and then acc, a change to mem names the key alone and counts no changed outcomes: the reader last ran acc, and the trials were first read as loss."""
    trainer, _ = _counting_trainer(tmp_path)
    for key in ("loss", "acc"):
        run_experiment(_experiment(tmp_path, trainer, _metric(key)))
    changed = _experiment(tmp_path, trainer, _metric("mem"))

    notice = inspect_status(changed, validate_ledger(changed)).refusals["p"]
    assert isinstance(notice, PendingRereadNotice)
    assert str(notice) == notice.statement
    assert "(metric.extractor.key changed)" in notice.statement
    with pytest.raises(prune_ops.PruneRefusedError, match=r"scored \(metric\.extractor\.key\), so"):
        prune_ops.plan_prune(changed)
    caplog.set_level(logging.INFO)
    for dry_run, reuses in ((True, "would re-read"), (False, "re-read")):
        caplog.clear()
        run_experiment(changed, dry_run=dry_run)
        lines = plan_lines(caplog) if dry_run else caplog.messages
        expected = f"p  reading settings changed (metric.extractor.key): {reuses} 3 finished trials"
        assert expected in lines


@pytest.mark.integration
def test_a_dry_run_counts_the_member_retry_a_failing_re_read_would_owe(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A re-read that may fail a seeded random repeat member owes it a retry from the target's remainder, so the preview gives that launch as conditional rather than promising none."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--seed", type=int)
        args, _ = ap.parse_known_args()
        with open({str(launches)!r}, "a") as handle:
            handle.write("launch\\n")
        result = {{"loss": 1.0}}
        if args.seed == 1:
            result["acc"] = 1.0
        Path(args.out).write_text(json.dumps(result))
        """,
    )
    phase = Phase(
        name="p",
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=1, high=9)},
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[phase]))
    assert _launches(launches) == 2
    changed = _experiment(tmp_path, trainer, _metric("acc"), phases=[phase])
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)

    assert _launches(launches) == 2
    assert "p  would launch 0 to 1 trial, depending on the re-read results" in plan_lines(caplog)

    caplog.clear()
    top_up = changed.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 5})]})
    run_experiment(top_up, dry_run=True)
    lines = plan_lines(caplog)
    assert (
        "p  would launch 2 to 3 trials, depending on the re-read results and any trial failures"
    ) in lines
    assert not any("additional rerun" in line for line in lines)
    assert _launches(launches) == 2

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(changed)
    assert _launches(launches) == 3


@pytest.mark.integration
@pytest.mark.parametrize("limit", [2, 4])
def test_a_dry_run_leaves_open_every_launch_a_failing_re_read_can_stop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, limit: int
) -> None:
    """Re-reads that fail up to the failure limit end the run before this phase or a later one launches, so neither count is certain; below the limit both are."""
    trainer, launches = _counting_trainer(tmp_path)
    phase = _random_phase("p", 3, limit=limit)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[phase]))
    raised = [phase.model_copy(update={"n_trials": 5}), _random_phase("q", 2)]
    changed = _experiment(tmp_path, trainer, _metric("never_written"), phases=raised)
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)

    lines = plan_lines(caplog)
    if limit == 4:
        assert "p  would launch 2 trials (3 already finished)" in lines
        assert "q  would launch 2 trials" in lines
        assert plan_total(caplog) == "would launch 4 trials across 2 phases"
        return
    assert "p  would launch 0 to 2 trials, depending on the re-read results" in lines
    assert "q  would launch 0 to 2 trials, depending on the re-read results" in lines
    assert plan_total(caplog) == "Launch counts are unresolved for 2 phases"
    with pytest.raises(PhaseAbortRefusedError):
        run_experiment(changed)
    assert _launches(launches) == 3


@pytest.mark.integration
def test_a_phase_its_re_reads_stop_claims_no_earlier_stop(tmp_path: Path) -> None:
    """No earlier run stopped on a streak of re-read trials, so the run that reads them, the next one, its dry run and status all say that the phase launches no trial."""
    trainer, launches = _counting_trainer(tmp_path)
    phase = _random_phase("p", 3, limit=2)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[phase]))
    raised = phase.model_copy(update={"n_trials": 5})
    changed = _experiment(tmp_path, trainer, _metric("never_written"), phases=[raised])

    refusals = []
    for dry_run in (False, True, False):
        with pytest.raises(PhaseAbortRefusedError) as refused:
            run_experiment(changed, dry_run=dry_run)
        refusals.append(str(refused.value))
    refusals.append(str(inspect_status(changed, validate_ledger(changed)).refusals["p"]))

    assert set(refusals) == {
        "Phase 'p' launches no trial: 3 consecutive trials failed or were outside the bounds "
        "(max_consecutive_failures=2). It runs again once phases[p].n_trials is at least 6."
    }
    assert _launches(launches) == 3


@pytest.mark.integration
def test_a_dry_run_leaves_open_the_launches_after_a_re_read_outside_the_bounds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The spare trial of a grid retries a cell that fails, not one measured outside the bounds, so such re-reads end the run at a phase that would launch nothing."""
    trainer, launches = _counting_trainer(tmp_path)
    grid = _phases()[0].model_copy(update={"n_trials": 4})
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[grid]))
    bounded = _metric("acc").model_copy(update={"max": 0.0})
    changed = _experiment(tmp_path, trainer, bounded, phases=[grid, _random_phase("q", 2)])
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)

    assert "q  would launch 0 to 2 trials, depending on the re-read results" in plan_lines(caplog)
    with pytest.raises(NoFeasibleTrialError, match="'p' has no winner"):
        run_experiment(changed)
    assert _launches(launches) == 3


@pytest.mark.integration
def test_a_dry_run_leaves_open_a_count_whose_re_read_can_select_a_pruned_trial(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The run refuses to select a trial without its directory, and only the re-read says which trial wins."""
    trainer, launches = write_launching_trainer(
        tmp_path, 'out.write_text(json.dumps({"loss": 1 / launch, "acc": launch}))'
    )
    phase = _random_phase("p", 3)
    recorded = _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])
    run_experiment(recorded)
    raised = phase.model_copy(update={"n_trials": 5})
    changed = _experiment(tmp_path, trainer, _metric("acc"), phases=[raised])
    caplog.set_level(logging.INFO)
    run_experiment(changed, dry_run=True)
    assert "p  would launch 2 trials (3 already finished)" in plan_lines(caplog)

    prune_trial_directories(recorded, planned=lambda plan: None, deleted=lambda path, size: None)

    caplog.clear()
    run_experiment(changed, dry_run=True)
    assert "p  would launch 0 to 2 trials, depending on the re-read results" in plan_lines(caplog)
    with pytest.raises(TrialEvidenceMissingError, match="would select trial 0, whose directory"):
        run_experiment(changed)
    assert _launches(launches) == 3


@pytest.mark.integration
def test_a_dry_run_leaves_open_a_kept_score_that_wins_without_its_directory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two scores carry over to the reversed goal and the third is read again. If that read fails, the better of the two wins, whose directory was pruned."""
    trainer, launches = write_launching_trainer(
        tmp_path, 'out.write_text(json.dumps({"loss": 1 / launch, "acc": launch}))'
    )
    phase = _random_phase("p", 3)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[phase]))
    placed = _experiment(
        tmp_path, trainer, _metric("acc"), phases=[phase.model_copy(update={"n_trials": 2})]
    )
    run_experiment(placed)
    prune_trial_directories(placed, planned=lambda plan: None, deleted=lambda path, size: None)
    reversed_goal = _experiment(tmp_path, trainer, _metric("acc", "maximize"), phases=[phase])
    caplog.set_level(logging.INFO)

    run_experiment(reversed_goal, dry_run=True)

    assert (
        "p  nothing to run if the re-read leaves a usable winner, 3 trials already finished"
    ) in plan_lines(caplog)
    assert run_experiment(reversed_goal)["p"].metric == 3
    assert _launches(launches) == 3


@pytest.mark.integration
def test_a_fill_killed_part_way_is_finished_by_the_next_run(tmp_path: Path) -> None:
    """A runner killed after one copied trial leaves a fill the next run completes in place."""
    trainer, launches = _counting_trainer(tmp_path)
    typo = _experiment(tmp_path, trainer, _metric("los"))
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
        run_experiment(typo)
    fixed = _experiment(tmp_path, trainer, _metric("loss"))
    config = write_experiment_config(tmp_path / "fixed.yaml", fixed)
    killer = textwrap.dedent(
        """
        import os, sys
        import optuna
        from phasesweep.cli import main
        real = optuna.Study.add_trial
        def add_then_die(self, trial):
            real(self, trial)
            # The run first plans the fill in memory.
            if not isinstance(self._storage, optuna.storages.InMemoryStorage):
                os._exit(9)
        optuna.Study.add_trial = add_then_die
        sys.argv = ["phasesweep", "run", sys.argv[1]]
        main()
        """
    )
    killed = subprocess.run(
        [sys.executable, "-c", killer, str(config)],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert killed.returncode == 9, killed.stderr
    assert len(addressed_phase_study(fixed).get_trials()) == 1

    winners = run_experiment(fixed)

    assert _launches(launches) == 3
    assert winners["p"].effective_overrides == {"x": 4}
    filled = addressed_phase_study(fixed).get_trials()
    source = addressed_phase_study(typo).get_trials()
    assert [(t.number, t.params, t.user_attrs[TRIAL_DIR_ATTR]) for t in filled] == [
        (t.number, t.params, t.user_attrs[TRIAL_DIR_ATTR]) for t in source
    ]
    assert all(trial.state == optuna.trial.TrialState.COMPLETE for trial in filled)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("scope", "kept", "ending"),
    [
        ("run", 1, "while re-reading finished trials. A rerun continues it with a fresh budget."),
        ("phase", 1, "while re-reading finished trials. A rerun continues it with a fresh budget."),
        ("phase", 0, "before it finished a trial in this run."),
    ],
)
def test_reread_keeps_rows_committed_before_its_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, kept: int, ending: str
) -> None:
    """The expired read stays pending, and the next invocation skips the committed row. A budget that ended in the first read kept none, so no rerun is promised.

    The phase budget starts with the phase, so the re-read before its first launch spends it too.
    """
    trainer, launches = _counting_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss")))
    changed = _experiment(tmp_path, trainer, _metric("acc"))
    if scope == "run":
        bounded = changed.model_copy(update={"timeout_seconds_per_run": 60.0})
    else:
        phases = [p.model_copy(update={"timeout_seconds_per_phase": 60.0}) for p in changed.phases]
        bounded = changed.model_copy(update={"phases": phases})
    reads: list[int] = []

    evaluate = trial_ops.evaluate_gates

    def gates(ctx: TrialContext, gates: list[Gate], *, deadline: float | None) -> list[GateResult]:
        reads.append(ctx.trial_id)
        if len(reads) == kept + 1 and deadline is not None:
            clock.now = deadline - time.monotonic() + 1
        return evaluate(ctx, gates, deadline=deadline)

    with monkeypatch.context() as during_read:
        clock = install_manual_clock(during_read, reread_ops, trial_ops, base="real", sleep="real")
        during_read.setattr(trial_ops, "evaluate_gates", gates)
        with pytest.raises(PhaseTimeoutError) as stopped:
            run_experiment(bounded)
        assert str(stopped.value) == f"Phase 'p' reached timeout_seconds_per_{scope}=60 {ending}"
        assert reads == list(range(kept + 1))

    study = addressed_phase_study(changed)
    assert [trial.number for trial in study.get_trials()] == list(range(kept))
    assert PHASE_IDENTITY_ATTR in study.user_attrs
    reads.clear()
    monkeypatch.setattr(trial_ops, "evaluate_gates", gates)
    assert run_experiment(changed)["p"].metric == 1
    assert reads == list(range(kept, 3))
    assert _launches(launches) == 3


@pytest.mark.integration
def test_preview_checks_the_inherited_fills_trainer_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child that keeps its parent's values preflights against its donor's cohort."""
    trainer, _ = _counting_trainer(tmp_path)
    parent, child = _phases(child=True)
    short = child.model_copy(update={"n_trials": 1, "allow_partial_grid": True})
    listed = ExecutionContext(inherit_env=["TZ"])
    monkeypatch.setenv("TZ", "UTC")
    run_experiment(
        _experiment(tmp_path, trainer, _metric("loss"), phases=[parent, short], execution=listed)
    )
    gated = child.model_copy(
        update={"gates": [RequiredFileGate(type="required_file", path="r.json")]}
    )
    changed = _experiment(
        tmp_path, trainer, _metric("loss"), phases=[parent, gated], execution=listed
    )
    monkeypatch.setenv("TZ", "US/Pacific")

    with pytest.raises(StudyFingerprintMismatchError, match='TZ "UTC" -> "US/Pacific"'):
        run_experiment(changed, dry_run=True)


@pytest.mark.integration
def test_preview_replays_the_partial_boundary_of_a_fully_read_fill(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Preview reuses the checked plan to carry the partial boundary of a fully read fill."""
    trainer, launches = _counting_trainer(tmp_path)
    four = {"x": CategoricalParam(type="categorical", choices=[1, 2, 4, 5])}
    short = _phases()[0].model_copy(update={"search_space": four, "allow_partial_grid": True})
    original = _experiment(tmp_path, trainer, _metric("absent"), phases=[short])
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
        run_experiment(original)
    source = addressed_phase_study(original)
    directory = Path(source.get_trials()[0].user_attrs[TRIAL_DIR_ATTR])
    (directory / "r.json").write_text('{"loss": 1}')
    record_accepted_partial_timeout(source, 4)
    phase = short.model_copy(update={"n_trials": 4, "allow_incomplete_on_timeout": True})
    changed = _experiment(tmp_path, trainer, _metric("acc"), phases=[phase])
    with (
        patch.object(reread_ops, "_write_adopted", _stop_after_adopted_rows(3)),
        pytest.raises(RuntimeError, match="stop after adopted rows"),
    ):
        run_experiment(changed)
    assert addressed_phase_study(changed).user_attrs.get(PHASE_DECISION_ATTR) is None

    caplog.set_level(logging.INFO)
    with patch.object(preview_ops, "plan_adoption", wraps=adoption_plan_ops.plan_adoption) as plan:
        run_experiment(changed, dry_run=True)
    plan.assert_not_called()
    assert "p  nothing to run, accepted a partial result at 3 of 4 trials" in plan_lines(caplog)
    winner = run_experiment(changed)["p"]
    assert winner.completion["incomplete"] and winner.completion["measured_trials"] == 2
    assert _launches(launches) == 3


@pytest.mark.integration
def test_goal_flip_carries_the_scores_from_the_changed_reader(tmp_path: Path) -> None:
    """A goal flip reuses the changed reader's verdicts and requires the selected winner."""
    trainer, launches = _counting_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss")))
    reread = _experiment(tmp_path, trainer, _metric("mem"))
    run_experiment(reread)
    trials = {row.params["x"]: row for row in addressed_phase_study(reread).trials}
    winner_dir = Path(trials[4].user_attrs[TRIAL_DIR_ATTR])
    parked = winner_dir.rename(tmp_path / "parked")
    maximize = _experiment(tmp_path, trainer, _metric("mem", goal="maximize"))

    for dry_run in (True, False):
        with pytest.raises(TrialEvidenceMissingError, match="would select trial") as refused:
            run_experiment(maximize, dry_run=dry_run)
        assert f"whose directory {winner_dir} no longer exists" in str(refused.value)

    parked.rename(winner_dir)
    loser_dir = Path(trials[1].user_attrs[TRIAL_DIR_ATTR])
    evidence = loser_dir / "r.json"
    metrics = json.loads(evidence.read_text())
    metrics["mem"] = 90.0
    evidence.write_text(json.dumps(metrics))
    winner = run_experiment(maximize)["p"]
    assert (winner.params, winner.metric, winner.attempt_id) == (
        {"x": 4},
        40.0,
        trials[4].user_attrs[ATTEMPT_ID_ATTR],
    )
    assert _launches(launches) == 3


def test_dry_run_refuses_a_reread_that_leaves_no_result_either_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A crashed repeat leaves no whole group to rank, whether its partner's reread measures or fails."""
    launches = tmp_path / "launches.txt"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, sys
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--seed", type=int)
        args, _ = ap.parse_known_args()
        with open({str(launches)!r}, "a") as handle:
            handle.write("launch\\n")
        if args.seed == 1:
            sys.exit(1)
        Path(args.out).write_text(json.dumps({{"loss": 1.0, "acc": 1.0}}))
        """,
    )
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    with pytest.raises(NoFeasibleTrialError, match="has no winner"):
        run_experiment(_experiment(tmp_path, trainer, _metric("acc"), phases=[phase]))
    reread = _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])
    config = write_experiment_config(tmp_path / "reread.yaml", reread)
    before = tree_snapshot(tmp_path / "runs")

    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 1
    assert "no repeat group is complete" in capsys.readouterr().err
    assert tree_snapshot(tmp_path / "runs") == before
    with pytest.raises(NoFeasibleTrialError, match="no repeat group is complete"):
        run_experiment(reread)
    assert _launches(launches) == 2
