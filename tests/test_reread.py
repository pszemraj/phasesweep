"""A changed reading setting re-reads the kept evidence of finished trials without retraining them."""

from __future__ import annotations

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
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.engine.adoption_plan import PendingRereadNotice
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.optuna import _PositionCmaEsSampler
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.engine.read import inspect_status
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    TRIAL_DIR_ATTR,
    _trial_attempt_dir,
)
from phasesweep.evidence.models import (
    Gate,
    JsonEnvelopeExtractor,
    JsonScalarBoundGate,
    LogRegexExtractor,
    WandbExtractor,
)
from phasesweep.evidence.wandb import WandbRunMissingError
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import (
    addressed_phase_study,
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

_THREE_METRICS = {
    "body": """
        import json
        loss = (args.x - 3) ** 2 + args.y
        Path(args.out).write_text(json.dumps({"loss": loss, "acc": args.x, "mem": 10 * args.x}))
        print(f"loss={loss}")
    """,
    "arguments": (
        '"--out", required=True',
        '"--x", type=float, default=1.0',
        '"--y", type=float, default=0.0',
    ),
    "log": ("launches.txt", "launch"),
}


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
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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

    def experiment(*gates: Gate, n_trials: int = 4) -> Experiment:
        cells = CategoricalParam(type="categorical", choices=[1, 2, 3])
        phase = Phase(
            name="p",
            n_trials=n_trials,
            sampler=Sampler(type="grid"),
            search_space={"x": cells},
            gates=list(gates),
        )
        return _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])

    run_experiment(experiment(n_trials=3))
    first = run_experiment(experiment())["p"]
    bound = JsonScalarBoundGate(type="json_scalar_bound", path="r.json", key="size", max=2)

    again = run_experiment(experiment(bound))["p"]

    assert (again.attempt_id, again.params) == (first.attempt_id, {"x": 1})


def test_cmaes_topup_relearns_from_the_reread_values(tmp_path: Path) -> None:
    """A direction change replays all retained CMA-ES batches before the next draw."""
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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
def test_reread_scores_a_retried_value_once_and_keeps_the_retry_budget(tmp_path: Path) -> None:
    """A value whose trainer finished twice under a mistyped key scores from its newest attempt once the key is corrected. The other attempt keeps the trial it spent, and nothing trains again."""
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
    phase = _phases()[0]
    target = phase.n_trials + 1
    retried = phase.model_copy(update={"n_trials": target})
    for planned in (phase, retried):
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(_experiment(tmp_path, trainer, _metric("typo"), phases=[planned]))

    corrected = _experiment(tmp_path, trainer, _metric("loss"), phases=[retried])
    run_experiment(corrected)
    trials = addressed_phase_study(corrected).get_trials()
    mistyped = _experiment(tmp_path, trainer, _metric("typo"), phases=[retried])
    retry = addressed_phase_study(mistyped).get_trials()[-1]
    assert trials[0].params == retry.params
    assert trials[-1].user_attrs[ATTEMPT_ID_ATTR] == retry.user_attrs[ATTEMPT_ID_ATTR]
    assert [trial.state.name for trial in trials] == ["FAIL"] + ["COMPLETE"] * phase.n_trials

    more = retried.model_copy(update={"n_trials": target + 1})
    for planned in (retried, more):
        run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[planned]))
    assert _launches(launches) == target


@pytest.mark.integration
def test_removing_a_float_step_keeps_the_scored_retry(tmp_path: Path) -> None:
    """A continuous search keeps the retry that scored, even when a corrected key also scores the first attempt."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        loss = (0, 10, 100)[launch - 1]
        out.write_text(json.dumps({"loss": loss, **({"old": loss} if launch > 1 else {})}))
        """,
    )
    stepped = FloatParam(type="float", low=1.0, high=4.0, step=3.0)
    continuous = stepped.model_copy(update={"step": None})

    def config(axis: FloatParam, target: int, key: str) -> Experiment:
        phase = _random_phase("p", target).model_copy(update={"search_space": {"x": axis}})
        return _experiment(tmp_path, trainer, _metric(key), phases=[phase])

    initial = run_experiment(config(stepped, 2, "old"))["p"]
    run_experiment(config(stepped, 3, "old"))
    for axis in (stepped, continuous, stepped):
        winner = run_experiment(config(axis, 3, "loss"))["p"]
        assert (winner.attempt_id, winner.metric) == (initial.attempt_id, 10)
    assert _launches(launches) == 3


@pytest.mark.integration
def test_a_crashed_retry_leaves_the_finished_attempts_result_readable_after_a_prune(
    tmp_path: Path,
) -> None:
    """A mistyped key left every trainer's result unread, and the retry of the first value wrote another result before it crashed. The corrected key scores the attempt that finished, also after a prune, counts the crash as a trial spent and trains nothing."""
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
    retried = _experiment(
        tmp_path, trainer, _metric("typo"), phases=[phase.model_copy(update={"n_trials": 4})]
    )
    for planned in (_experiment(tmp_path, trainer, _metric("typo")), retried):
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(planned)
    prune_trial_directories(retried, planned=lambda plan: None, deleted=lambda path, size: None)

    corrected = _experiment(tmp_path, trainer, _metric("loss"))
    assert run_experiment(corrected)["p"].metric == 1
    trials = addressed_phase_study(corrected).get_trials()
    assert sorted(trial.value for trial in trials if trial.value is not None) == [1, 2, 3]
    assert len(trials) == _launches(launches) == 4


@pytest.mark.integration
def test_a_child_follows_its_re_read_parent_from_its_own_study(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With the parent's winner unchanged, the child re-reads its own trials: nothing launches."""
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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
    assert "if 'p' keeps its winner" in child.message

    winners = run_experiment(changed)

    assert _launches(launches) == 5
    assert winners["p"].effective_overrides == {"x": 4}
    assert winners["c"].effective_overrides == {"x": 4, "y": 0}


def test_a_changed_trainer_beside_a_changed_reader_is_refused_not_retrained(
    tmp_path: Path,
) -> None:
    """A study with the same inherited values but another trainer config is refused by name."""
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)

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
def test_a_dry_run_leaves_open_every_launch_a_failing_re_read_can_stop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Re-reads that fail up to the failure limit end the run before this phase or a later one launches, so neither count is certain."""
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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
@pytest.mark.parametrize("n_trials", [8, 10])
def test_a_typo_beside_a_changed_search_stops_before_the_first_launch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, n_trials: int
) -> None:
    """A changed search starts the failure count anew for what earlier runs judged. Results that a mistyped metric key leaves without a score are judged for the first time, in the study that the search edit opened and in the one after it, so the phase stops before it trains more under a key that nothing can read."""
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
    phase = _random_phase("p", 6)
    run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[phase]))
    wider = {"x": IntParam(type="int", low=1, high=120)}
    edited = phase.model_copy(update={"search_space": wider, "n_trials": n_trials})
    if n_trials == 10:
        added = edited.model_copy(update={"n_trials": 7})
        run_experiment(_experiment(tmp_path, trainer, _metric("loss"), phases=[added]))
    before = _launches(launches)
    typo = _experiment(tmp_path, trainer, _metric("never_written"), phases=[edited])
    caplog.set_level(logging.INFO)

    run_experiment(typo, dry_run=True)

    most = n_trials - before
    assert f"p  would launch 0 to {most} trials, depending on the re-read results" in plan_lines(
        caplog
    )
    with pytest.raises(PhaseAbortRefusedError):
        run_experiment(typo)
    assert _launches(launches) == before


@pytest.mark.integration
def test_a_dry_run_leaves_no_room_for_what_crashed_trials_spent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A search that its results steer may launch less than its budget, since another phase trained some of the values it could draw, and never more. Two of its six trials crashed, so after a corrected metric key eight trials leave room for two."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        if launch in (5, 7):
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": launch, "alt": launch}))
        """,
    )
    cells = {"x": CategoricalParam(type="categorical", choices=[5, 10, 15])}
    lender = Phase(
        name="a", n_trials=3, gpu_policy="none", sampler=Sampler(type="grid"), search_space=cells
    )
    steered = lender.model_copy(
        update={
            "name": "p",
            "sampler": Sampler(type="tpe", seed=1, n_startup_trials=2),
            "search_space": {"x": IntParam(type="int", low=0, high=30)},
        }
    )

    def config(key: str, n_trials: int) -> Experiment:
        phases = [lender, steered.model_copy(update={"n_trials": n_trials})]
        return _experiment(tmp_path, trainer, _metric(key), phases=phases)

    run_experiment(config("loss", 6))
    before = _launches(launches)
    caplog.set_level(logging.INFO)

    run_experiment(config("alt", 8), dry_run=True)

    verdict = "p  would launch 0 to 2 trials, depending on the values its sampler draws"
    assert verdict in plan_lines(caplog)
    run_experiment(config("alt", 8))
    assert _launches(launches) <= before + 2


@pytest.mark.integration
def test_a_fill_killed_part_way_is_finished_by_the_next_run(tmp_path: Path) -> None:
    """A runner killed after one copied trial leaves a fill the next run completes in place."""
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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
    trainer, launches = write_launching_trainer(tmp_path, **_THREE_METRICS)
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


@pytest.mark.integration
@pytest.mark.parametrize("crashing", [False, True], ids=["measured", "crashed"])
def test_status_names_the_trials_that_an_earlier_search_gets_from_a_later_one(
    tmp_path: Path, crashing: bool
) -> None:
    """Going back to an earlier seed goes on from its three trials and the two that the other seed trained. ``status`` counts all five before that run, crashes included, and nothing trains."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if {crashing} and launch > 3:
            raise SystemExit(1)
        out.write_text(json.dumps({{"loss": launch}}))
        """,
    )

    def experiment(seed: int, n_trials: int) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=n_trials,
            max_consecutive_failures=9,
            sampler=Sampler(type="random", seed=seed),
            search_space={"x": FloatParam(type="float", low=0, high=1)},
        )
        return _experiment(tmp_path, trainer, _metric("loss"), phases=[phase])

    run_experiment(experiment(0, 3))
    run_experiment(experiment(1, 5))
    back = experiment(0, 3)
    notice = inspect_status(back, validate_ledger(back)).refusals["p"]
    assert "the next run reuses up to 5 finished trials" in str(notice)

    assert run_experiment(back)["p"].metric == 1.0
    assert _launches(launches) == len(addressed_phase_study(back).trials) == 5
    assert not inspect_status(back, validate_ledger(back)).refusals
