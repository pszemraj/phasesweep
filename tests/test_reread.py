"""A changed reading setting re-reads the kept evidence of finished trials without retraining them."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Repeats, Sampler
from phasesweep.engine.adoption_plan import PendingRereadNotice
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
    TrialEvidenceMissingError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.optuna import _PositionCmaEsSampler
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.engine.read import inspect_status
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FAILURE_REASON_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    _trial_attempt_dir,
)
from phasesweep.evidence.models import (
    Gate,
    JsonEnvelopeExtractor,
    JsonScalarBoundGate,
    LogRegexExtractor,
    Sha256Gate,
    WandbExtractor,
)
from phasesweep.evidence.wandb import WandbRunMissingError
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import (
    addressed_phase_study,
    invoke_cli,
    write_experiment_config,
    write_launching_trainer,
    write_trainer,
)
from tests.conftest import count_launches as _launches
from tests.conftest import json_key_metric as _metric
from tests.conftest import reading_experiment as _experiment
from tests.conftest import three_cell_grid as _phases
from tests.ledger_fixtures import tree_changes, tree_snapshot
from tests.plan_helpers import most_launches, plan_lines, plan_total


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


def test_a_misspelled_key_is_corrected_by_re_reading_every_finished_trial(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Every trial failed at extraction under a typo; the corrected key completes them all unlaunched, and the dry run says so and writes nothing."""
    trainer, launches = _counting_trainer(tmp_path)
    typo = _experiment(tmp_path, trainer, _metric("los"))
    with pytest.raises(NoFeasibleTrialError, match="all 3 trials failed"):
        run_experiment(typo)
    assert _launches(launches) == 3

    fixed = _experiment(tmp_path, trainer, _metric("loss"))
    before = tree_snapshot(tmp_path)
    caplog.set_level(logging.INFO)
    run_experiment(fixed, dry_run=True)
    assert "would re-read 3 finished trials" in caplog.text
    assert plan_total(caplog) == "would launch 0 trials"
    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    winners = run_experiment(fixed)

    assert _launches(launches) == 3
    assert winners["p"].effective_overrides == {"x": 4}
    trials = addressed_phase_study(fixed).get_trials()
    assert [trial.state for trial in trials] == [optuna.trial.TrialState.COMPLETE] * 3
    assert sorted(trial.value for trial in trials) == [1.0, 1.0, 4.0]
    assert [t.number for t in trials] == [
        t.number for t in addressed_phase_study(typo).get_trials()
    ]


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
        import os
        from pathlib import Path
        from phasesweep import report_objective
        path = Path(os.environ["PHASESWEEP_OBJECTIVE_PATH"])
        with Path({str(launches)!r}).open("a") as log:
            log.write(path.name + "\\n")
        report_objective(name="loss", split="test", value=0.8, policy="final", checkpoint="last", step=10)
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
        return _experiment(
            tmp_path, trainer, metric, phases=[phase.model_copy(update={"n_trials": trials})]
        )

    original = config("original.json", 1)
    assert run_experiment(original)["p"].metric == 0.8
    original_id = addressed_phase_study(original).trials[0].user_attrs[ATTEMPT_ID_ATTR]
    changed = config("next.json", 2)
    run_experiment(changed)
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
    """Each result is read from the W&B project its trial was launched under."""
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

    def summary(*, project: str, run_id: str, **_: object) -> dict[str, object]:
        if [project, run_id] not in launched_runs():
            raise WandbRunMissingError(run_id)
        return {
            "values": {"score": 0.25 if project == "original" else 0.5},
            "present_keys": [],
            "retrieved_at": "2026-01-01T00:00:00+00:00",
        }

    monkeypatch.setattr("phasesweep.evidence.wandb.require_wandb_sdk", lambda: None)
    monkeypatch.setattr("phasesweep.evidence.evaluation.poll_wandb_summary", summary)
    monkeypatch.setattr("phasesweep.evidence.evaluation.locate_wandb_position", lambda **_: 10)
    original = config("original", 1)
    original_id = run_experiment(original)["p"].attempt_id
    changed = config("new-project", 2)
    winner = run_experiment(changed)["p"]
    old, new = addressed_phase_study(changed).trials
    new_id = new.user_attrs[ATTEMPT_ID_ATTR]
    assert [old.value, new.value] == [0.25, 0.5]
    assert winner.attempt_id == original_id and winner.metric == 0.25
    assert launched_runs() == [["original", original_id], ["new-project", new_id]]
    assert run_experiment(original)["p"].attempt_id == original_id
    assert len(launched_runs()) == 2


@pytest.mark.integration
@pytest.mark.parametrize("private", [False, True], ids=["shared-json", "private-stdout"])
def test_reread_attributes_results_to_their_attempt_and_keeps_the_retry_budget(
    tmp_path: Path, private: bool
) -> None:
    """A retry in its trial's directory keeps its own result, and the first attempt fails, since the shared file may be the retry's. A stream each attempt keeps for itself still scores the first attempt."""
    trainer, launches = _counting_trainer(tmp_path)
    phase = _phases()[0]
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
    """A later retry's shared file is unavailable to a reread from a sibling study."""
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
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A replayed winner whose directory a later attempt reused says that its checkpoint may hold a later model, in the run and on read."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import json, os
        from pathlib import Path
        directory = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        shared = directory / "best.ckpt"
        value = 2 if shared.exists() else 1
        shared.write_text(str(value))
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
    later = run_experiment(config(2))["p"]
    assert first.trial_dir == later.trial_dir and first.attempt_id != later.attempt_id
    caplog.clear()

    winner = run_experiment(original)["p"]

    assert winner.metric == 1 and winner.attempt_id == first.attempt_id
    warning = "was used again by a later attempt, so its checkpoint may hold a later model."
    assert warning in caplog.text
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
    caplog.set_level(logging.INFO)
    run_experiment(changed, dry_run=True)
    assert most_launches(caplog, "c") is None
    # The child's re-read holds only if the parent keeps x.
    child = inspect_status(changed, validate_ledger(changed)).refusals["c"]
    assert isinstance(child, PendingRereadNotice) and child.finished_trials == 2

    winners = run_experiment(changed)

    assert _launches(launches) == 5
    assert winners["p"].effective_overrides == {"x": 4}
    assert winners["c"].effective_overrides == {"x": 4, "y": 0}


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


@pytest.mark.parametrize("listed", [["PS_PROXY"], []], ids=["passed-through", "moved-from-env"])
def test_a_changed_reader_beside_a_passthrough_change_re_reads_without_retraining(
    tmp_path: Path, listed: list[str]
) -> None:
    """Pass-through values say nothing about what a trial trained, so a changed reading re-reads every kept trial when ``env`` changes ``TMPDIR`` or a pass-through value, also one listed only after the trials ran."""
    trainer, launches = _counting_trainer(tmp_path)

    def run(key: str, tmpdir: Path, proxy: str, passthrough: list[str]) -> None:
        run_experiment(
            _experiment(
                tmp_path,
                trainer,
                _metric(key),
                env={"TMPDIR": str(tmpdir), "PS_PROXY": proxy},
                execution=ExecutionContext(passthrough_env=passthrough),
            )
        )

    run("loss", tmp_path, "first", listed)
    run("acc", tmp_path / "runs", "second", ["PS_PROXY"])

    assert _launches(launches) == 3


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
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(changed)

    assert _launches(launches) - 2 == most_launches(caplog, "p") == 1


@pytest.mark.integration
def test_a_dry_run_leaves_open_every_launch_a_failing_re_read_can_stop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Re-reads that fail up to the failure limit end the run before this phase or a later one launches, so neither count is certain."""
    trainer, launches = _counting_trainer(tmp_path)
    phase = _random_phase("p", 3, limit=2)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[phase]))
    raised = [phase.model_copy(update={"n_trials": 5}), _random_phase("q", 2)]
    changed = _experiment(tmp_path, trainer, _metric("never_written"), phases=raised)
    caplog.set_level(logging.INFO)

    run_experiment(changed, dry_run=True)

    lines = plan_lines(caplog)
    assert "p  would launch 0 to 2 trials, depending on the re-read results" in lines
    assert "q  would launch 0 to 2 trials, depending on the re-read results" in lines
    with pytest.raises(PhaseAbortRefusedError):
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
    prune_trial_directories(recorded, planned=lambda plan: None, deleted=lambda path, size: None)

    caplog.set_level(logging.INFO)
    run_experiment(changed, dry_run=True)
    assert "p  would launch 0 to 2 trials, depending on the re-read results" in plan_lines(caplog)
    with pytest.raises(TrialEvidenceMissingError, match="would select trial 0, whose directory"):
        run_experiment(changed)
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
def test_goal_flip_carries_the_scores_from_the_changed_reader(tmp_path: Path) -> None:
    """A goal flip ranks the scores the changed reader recorded, whatever the files hold now."""
    trainer, launches = _counting_trainer(tmp_path)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss")))
    reread = _experiment(tmp_path, trainer, _metric("mem"))
    run_experiment(reread)
    trials = {row.params["x"]: row for row in addressed_phase_study(reread).trials}
    loser_dir = Path(trials[1].user_attrs[TRIAL_DIR_ATTR])
    evidence = loser_dir / "r.json"
    metrics = json.loads(evidence.read_text())
    metrics["mem"] = 90.0
    evidence.write_text(json.dumps(metrics))
    winner = run_experiment(_experiment(tmp_path, trainer, _metric("mem", goal="maximize")))["p"]
    assert (winner.params, winner.metric, winner.attempt_id) == (
        {"x": 4},
        40.0,
        trials[4].user_attrs[ATTEMPT_ID_ATTR],
    )
    assert _launches(launches) == 3


def test_a_goal_flip_names_the_goal_beside_a_trial_it_reads_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The key that measured nothing for trial 0 is still the current one, so only the goal changed."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        'out.write_text(json.dumps({"loss": launch} | ({"acc": launch} if launch > 1 else {})))',
    )
    for key in ("loss", "acc"):
        run_experiment(_experiment(tmp_path, trainer, _metric(key)))
    flipped = _experiment(tmp_path, trainer, _metric("acc", goal="maximize"))

    notice = inspect_status(flipped, validate_ledger(flipped)).refusals["p"]
    assert isinstance(notice, PendingRereadNotice)
    assert "(metric.goal changed)" in notice.statement
    caplog.set_level(logging.INFO)
    caplog.clear()
    run_experiment(flipped)

    (line,) = (each for each in caplog.messages if "reading settings changed" in each)
    assert '(metric.goal: "minimize" -> "maximize"): re-read 1 finished trial, kept 2' in line
    assert _launches(launches) == 3
