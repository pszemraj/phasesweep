"""Runtime semantics: NaN/inf propagation through extractors, parallel trial behavior, sampler configuration at study-creation time, max_consecutive_failures abort, and Optuna logging suppression."""

from __future__ import annotations

import errno
import json
import logging
import shlex
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, TypedDict

import optuna
import pytest
from optuna.samplers._base import _CONSTRAINTS_KEY

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import (
    IntParam,
    Sampler,
)
from phasesweep.engine import phase as phase_module
from phasesweep.engine.cleanup import RecoveryPass
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import (
    _resolve_storage,
)
from phasesweep.engine.optuna import (
    _trial_count_state,
    _trial_run_state,
)
from phasesweep.engine.paths import (
    _attempts_dir,
    _generation_path,
    _generation_summary_path,
    _generation_winner_path,
    _last_successful_generation_path,
)
from phasesweep.engine.read import read_result
from phasesweep.engine.run import TerminalReport
from phasesweep.engine.state import (
    CLEANUP_CONFIRMED_ATTR,
    CLEANUP_RECOVERED_TRIALS_ATTR,
    DURATION_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
    _parsed_trial_outcome,
)
from phasesweep.engine.study_policy import (
    _load_phase_policy_state,
)
from phasesweep.engine.trial import (
    ExecutedTrial,
    TrialExecutionError,
    TrialResult,
    extract_trial_result,
)
from phasesweep.errors import (
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
    operator_step,
)
from phasesweep.evidence.models import (
    Gate,
    JsonExtractor,
    LogRegexExtractor,
    WandbSummaryRequiredGate,
)
from phasesweep.formats import TRIAL_OUTCOME_SCHEMA_VERSION
from phasesweep.mcp.failures import terminal_failure_payload
from phasesweep.runtime import process as process_module
from phasesweep.runtime import remote_worker
from phasesweep.runtime.process import (
    ProcessResult,
    read_attempt_lifecycle,
    write_attempt_lifecycle,
)
from phasesweep.runtime.reaper import PROCESS_IDENTITY_FILE
from phasesweep.runtime.remote_worker import WorkerPreparationError, run_worker
from tests.conftest import (
    bounded_metric,
    cli_refusal_text,
    make_experiment,
    make_trial_context,
    patch_rejected_trial_user_attr,
    phase_study,
    phase_trials,
    read_status,
    requires_nonroot,
    study_name,
    write_constant_trainer,
    write_trainer,
)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        b"not-json",
        pytest.param("unreadable", marks=requires_nonroot),
    ],
)
def test_json_primary_invalid_evidence_fails_trial(tmp_path, payload):
    source = tmp_path / "r.json"
    if payload == "unreadable":
        source.write_text('{"loss": 0.2}')
        source.chmod(0)
    elif payload is not None:
        source.write_bytes(payload)
    experiment = make_experiment(
        metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key="loss"))
    )
    executed = ExecutedTrial(
        ctx=make_trial_context(tmp_path),
        process=ProcessResult(return_code=0, timed_out=False, pid=123, duration_seconds=0.1),
    )
    try:
        result = extract_trial_result(experiment=experiment, executed=executed)
        assert result.metric is None
        assert result.failure_reason.startswith("metric extractor")
    finally:
        if source.exists():
            source.chmod(0o600)


@pytest.mark.parametrize(("value", "state"), [(3, "COMPLETE"), (10**400, "FAIL")])
@pytest.mark.integration
def test_invalid_remote_constraint_fails_but_measured_violation_is_complete(
    tmp_path,
    wandb_worker_sdk,
    value,
    state,
):
    from phasesweep.evidence.models import WandbExtractor

    wandb_worker_sdk(f"""
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                return type("Run", (), {{"state": "finished", "summary_metrics": {{"memory": {value!r}}}}})()
    """)
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command="echo {overrides} x=0.25",
        n_trials=1,
        constraints=[
            Constraint(
                name="memory",
                max=1,
                extractor=WandbExtractor(
                    type="wandb", entity="e", project="p", metric_key="memory", timeout_seconds=5
                ),
            )
        ],
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)
    (trial,) = phase_trials(experiment)
    assert trial.state.name == state
    if state == "COMPLETE":
        assert trial.value == 0.25
    else:
        assert "numeric evidence" in json.dumps(trial.user_attrs)


@pytest.mark.integration
def test_repeated_in_memory_run_cannot_reuse_stale_trial_and_preserves_last_good_results(
    tmp_path: Path,
) -> None:
    success = write_trainer(
        tmp_path / "success.py",
        """
        import json, pathlib, sys
        pathlib.Path(sys.argv[1]).write_text(json.dumps({"x": 0.123}))
        print("x=0.123")
        """,
    )
    no_result = write_trainer(tmp_path / "no_result.py", "pass")
    workdir = tmp_path / "runs"
    first = make_experiment(
        workdir=workdir,
        trial_command=f"python {success} {{trial_dir}}/r.json {{overrides}}",
        n_trials=1,
    )

    winner = run_experiment(first)["p"]
    assert winner.metric == pytest.approx(0.123)
    phase_dir = workdir / "t" / "p"
    first_trial_dir = next(phase_dir.glob("trial_*"))
    assert (first_trial_dir / "r.json").is_file()
    generation_id = winner.generation_id
    assert generation_id is not None
    protected = {
        path: path.read_bytes()
        for path in (
            _generation_winner_path(first, generation_id, "p"),
            _generation_summary_path(first, generation_id),
            _last_successful_generation_path(first),
        )
    }

    second = first.model_copy(
        update={"trial_command": f"python {no_result} {{trial_dir}}/r.json {{overrides}}"}
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(second)

    _, (published_winner,) = read_result(second)
    status = read_status(second)
    assert published_winner is not None
    # The failed rerun (second) claimed a new current generation, but the
    # winner published on disk still comes from the first, successful one -
    # the two identities must be reported distinctly, never conflated.
    assert published_winner.source is not None
    assert status["current_generation_id"] != published_winner.source.generation_id
    assert status["published_generation_id"] == published_winner.source.generation_id
    assert status["phases"][0]["winner_present"] is True

    trial_dirs = sorted(phase_dir.glob("trial_*"))
    assert len(trial_dirs) == 2
    assert first_trial_dir in trial_dirs
    second_trial_dir = next(path for path in trial_dirs if path != first_trial_dir)
    assert not (second_trial_dir / "r.json").exists()
    assert {path: path.read_bytes() for path in protected} == protected


@pytest.mark.integration
def test_existing_tree_preflights_missing_reached_phase_before_claim_or_topup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newly reached W&B phase must validate before an existing phase can top up."""
    trainer = write_constant_trainer(tmp_path)
    local = Phase(
        name="local",
        n_trials=1,
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=10)},
    )
    initial = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[local],
        execution=ExecutionContext(inherit_env=["WANDB_MODE"]),
    )
    run_experiment(initial)
    generation_before = _generation_path(initial).read_bytes()

    remote = Phase(
        name="remote",
        n_trials=1,
        sampler=Sampler(type="random", seed=0),
        gates=[
            WandbSummaryRequiredGate(
                type="wandb_summary_required",
                entity="entity",
                project="project",
                keys=["complete"],
            )
        ],
    )
    expanded = initial.model_copy(
        update={"phases": [local.model_copy(update={"n_trials": 2}), remote]}
    )
    monkeypatch.setenv("WANDB_MODE", "offline")

    with pytest.raises(PhaseSweepError, match="requires online"):
        run_experiment(expanded)

    assert _generation_path(initial).read_bytes() == generation_before
    assert len(phase_trials(initial, "local")) == 1


@pytest.mark.parametrize(
    ("claims", "stage", "studies_reconciled"),
    [(False, "preflight", False), (True, "execution", True)],
    ids=["unclaimed", "claimed"],
)
def test_failure_stage_and_reconciliation_follow_whether_the_generation_was_claimed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claims: bool,
    stage: str,
    studies_reconciled: bool,
) -> None:
    """A failure reports ``execution`` and reconciles the studies exactly when it claimed its generation."""
    experiment = make_experiment(workdir=tmp_path / "runs")
    captured: list[TerminalReport] = []
    preflight_calls = 0

    def preflight(*_args, **_kwargs):
        nonlocal preflight_calls
        preflight_calls += 1
        return {}

    def run_outcome(*_args, generation, **_kwargs):
        if claims:
            generation.claim()
        raise PhaseTrialsFailedError("phase failed")

    monkeypatch.setattr("phasesweep.engine.guards._preflight_existing_studies", preflight)
    monkeypatch.setattr("phasesweep.engine.run._run_experiment_inner", run_outcome)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment, terminal_callback=captured.append)

    assert [report.failure_stage for report in captured] == [stage]
    # The second call is the post-failure reconciliation.
    assert preflight_calls == (2 if studies_reconciled else 1)


def test_parallel_abort_stamps_environment_before_stopping_a_queued_trial(tmp_path, monkeypatch):
    """A worker entering after a peer abort stops interrupted, and the raised target reruns it."""
    experiment = make_experiment(
        workdir=tmp_path / "work",
        storage=f"journal:///{tmp_path / 'study.journal'}",
        n_trials=2,
        n_jobs=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=1,
    )
    first_finished = threading.Event()
    second_entered = threading.Event()
    leading_trial_number = 0
    original_optimize = optuna.Study.optimize
    launched = []

    def optimize(study, objective, **kwargs):
        def scheduled_objective(trial):
            if trial.number == leading_trial_number:
                assert second_entered.wait(10)
                try:
                    return objective(trial)
                finally:
                    first_finished.set()
            second_entered.set()
            assert first_finished.wait(10)
            return objective(trial)

        original_optimize(study, scheduled_objective, **kwargs)

    def failed_launch(**kwargs):
        launched.append(kwargs["trial_id"])
        raise TrialExecutionError("simulated trainer failure; no process launched")

    monkeypatch.setattr("phasesweep.engine.phase.launch_trial", failed_launch)
    with monkeypatch.context() as patch:
        patch.setattr(optuna.Study, "optimize", optimize)
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment)

    study = phase_study(experiment)
    previous = study.trials
    assert [_trial_run_state(trial) for trial in previous] == ["FAIL", "INTERRUPTED"]
    stopped = _parsed_trial_outcome(previous[1].user_attrs[TRIAL_OUTCOME_ATTR])
    assert stopped is not None and "before this trial's trainer launched" in stopped.cause
    for trial in previous:
        assert trial.user_attrs[TRAINER_ENV_DIGEST_ATTR]
        assert TRAINER_ENV_ATTR in trial.user_attrs

    updated = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 3})]}
    )
    # Schedule the rerun ahead of the fresh draw while both workers are present.
    leading_trial_number = 2
    first_finished.clear()
    second_entered.clear()
    with monkeypatch.context() as patch:
        patch.setattr(optuna.Study, "optimize", optimize)
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(updated)
    assert launched[0] == 0 and 2 in launched and 1 not in launched
    assert study.trials[2].user_attrs[RERUN_OF_ATTR] == 1
    assert [trial.user_attrs for trial in study.trials[:2]] == [
        trial.user_attrs for trial in previous
    ]


class _ParallelPhaseFields(TypedDict, total=False):
    """Phase keywords that run trials in parallel without GPU isolation."""

    n_jobs: int
    gpu_policy: Literal["none"]
    allow_no_gpu_isolation: bool


def _outcome_write_experiment(
    tmp_path: Path,
    *,
    trainer_body: str,
    constraints: list[Constraint] | None = None,
    n_jobs: int = 1,
) -> Experiment:
    """Build the two-trial experiment the outcome-write-failure tests share."""
    trainer = write_trainer(tmp_path / "trainer.py", trainer_body)
    extra: _ParallelPhaseFields = {}
    if n_jobs > 1:
        extra = {"n_jobs": n_jobs, "gpu_policy": "none", "allow_no_gpu_isolation": True}
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        constraints=constraints,
        max_consecutive_failures=5,
        sampler={"type": "random", "seed": 7},
        **extra,
    )


@pytest.mark.parametrize(
    ("trainer_body", "constraints", "recovered_complete"),
    [
        pytest.param('print("x=0.5")', None, True, id="successful_trial"),
        pytest.param(
            """
            import os, sys
            if os.environ["PHASESWEEP_TRIAL_ID"] == "0":
                sys.exit(1)
            print("x=0.5")
            """,
            None,
            False,
            id="trainer_failure_trial",
        ),
        pytest.param(
            """
            import os
            print("bytes=5000" if os.environ["PHASESWEEP_TRIAL_ID"] == "0" else "bytes=100")
            print("x=0.5")
            """,
            [
                Constraint(
                    name="param_bytes",
                    extractor=LogRegexExtractor(
                        type="log_regex",
                        pattern=r"bytes=(?P<value>[0-9.]+)",
                    ),
                    max=1000,
                )
            ],
            True,
            id="infeasible_trial",
        ),
    ],
)
@pytest.mark.parametrize("worker_return_code", [0, 7])
@pytest.mark.integration
def test_persistent_outcome_write_failure_leaves_trial_running_until_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trainer_body: str,
    constraints: list[Constraint] | None,
    recovered_complete: bool,
    worker_return_code: int,
) -> None:
    """An unwritable outcome ledger must never produce a terminal row without one.

    Optuna commits the trial for *any* ``Exception`` leaving the objective and
    then refuses user-attr writes on the finished trial, so a FAIL recorded
    without its outcome attr would wedge the study permanently: every later
    invocation rejects it in ``_load_phase_policy_state``. The objective
    therefore aborts outside Optuna's catch set, leaving the trial RUNNING with
    its registry entry intact, and the phase reports a retryable storage
    outage. The next run recovers it through the ordinary stale-attempt
    protocol, which writes the outcome *before* the terminal transition.
    """
    launches = tmp_path / "launches"
    trainer_body = (
        "import os\nfrom pathlib import Path\n"
        f"with Path({str(launches)!r}).open('a') as handle:\n"
        "    handle.write(os.environ['PHASESWEEP_TRIAL_ID'] + '\\n')\n"
        + textwrap.dedent(trainer_body)
    )
    exp = _outcome_write_experiment(
        tmp_path,
        trainer_body=trainer_body,
        constraints=constraints,
    )

    trainer_durations: list[float] = []
    worker = write_trainer(
        tmp_path / "sdk_worker.py",
        f"""
        import sys
        from pathlib import Path
        Path(sys.argv[2]).write_text('{{"status": "ok"}}')
        raise SystemExit({worker_return_code})
    """,
    )
    original_extract = phase_module.extract_trial_result

    def extract_after_sdk_worker(
        *,
        experiment: Experiment,
        executed: ExecutedTrial,
        gates: list[Gate] | None = None,
        deadline: float | None = None,
    ) -> TrialResult:
        """Reuse the cleanup slot while preserving trainer evidence recorded before extraction."""
        ctx = executed.ctx
        if ctx.trial_id == 0 and recovered_complete:
            recorded = phase_trials(experiment)[0]
            assert recorded.user_attrs[DURATION_ATTR] == executed.process.duration_seconds
            assert recorded.user_attrs[RETURN_CODE_ATTR] == 0
            trainer_durations.append(executed.process.duration_seconds)
            result, _response, _diagnostic = run_worker(
                {},
                worker,
                "fake-sdk",
                statuses=frozenset({"ok"}),
                run_id=ctx.attempt_id,
                attempt_dir=ctx.attempt_dir,
                environment={},
                deadline=time.monotonic() + 10,
            )
            lifecycle = read_attempt_lifecycle(ctx.attempt_dir, expected_attempt_id=ctx.attempt_id)
            assert result.return_code == worker_return_code
            assert lifecycle is not None and lifecycle.return_code == worker_return_code
        return original_extract(
            experiment=experiment, executed=executed, gates=gates, deadline=deadline
        )

    monkeypatch.setattr(phase_module, "extract_trial_result", extract_after_sdk_worker)
    real_set_user_attr = patch_rejected_trial_user_attr(
        monkeypatch,
        TRIAL_OUTCOME_ATTR,
        "injected outcome write failure",
    )
    with pytest.raises(StudyStorageUnavailableError, match="The trial stays RUNNING"):
        run_experiment(exp)

    trials = phase_trials(exp)
    assert [trial.state for trial in trials] == [optuna.trial.TrialState.RUNNING]
    assert not [
        trial
        for trial in trials
        if trial.state.is_finished() and TRIAL_OUTCOME_ATTR not in trial.user_attrs
    ]
    # The durable attempt record is what the next run recovers through.
    assert list((tmp_path / "runs" / "t" / "attempts").glob("*.json"))
    assert not _last_successful_generation_path(exp).exists()

    monkeypatch.setattr(optuna.Trial, "set_user_attr", real_set_user_attr)
    winners = run_experiment(exp)

    assert winners["p"].metric == pytest.approx(0.5)
    study = phase_study(exp)
    trials = study.get_trials(deepcopy=False)
    if recovered_complete:
        assert [trial.state for trial in trials] == [optuna.trial.TrialState.COMPLETE] * 2
        assert _trial_count_state(trials[0], exp) == (
            "COMPLETE" if constraints is None else "INFEASIBLE"
        )
        assert trials[0].user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "success"
        assert not any(RERUN_OF_ATTR in trial.user_attrs for trial in trials)
        assert _load_phase_policy_state(study, exp).max_sequence == 2
        assert launches.read_text().splitlines() == ["0", "1"]
        assert trials[0].user_attrs[DURATION_ATTR] == trainer_durations[0]
        assert len(trainer_durations) == 1
    else:
        assert [trial.state for trial in trials] == [
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.COMPLETE,
        ]
        assert trials[0].user_attrs[TRIAL_OUTCOME_ATTR] == {
            "schema_version": TRIAL_OUTCOME_SCHEMA_VERSION,
            "sequence": 1,
            "outcome": "failure",
            "cause": "non-zero exit code 1",
        }
        assert not any(RERUN_OF_ATTR in trial.user_attrs for trial in trials)
        assert _load_phase_policy_state(study, exp).max_sequence == 2
        assert launches.read_text().splitlines() == ["0", "1"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("value", "fixed", "feasibility"),
    [
        pytest.param(0.5, False, (0.0,), id="inside-bounds"),
        pytest.param(1.0, False, (1.0,), id="outside-metric-bound"),
        pytest.param(0.5, True, None, id="fixed"),
    ],
)
def test_tpe_feasibility_is_retained_in_stale_trial_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: float,
    fixed: bool,
    feasibility: tuple[float] | None,
) -> None:
    """Recovery keeps the measured trial's feasibility for TPE when the phase samples a search space.

    :param Path tmp_path: Directory for the trainer, journal and artifacts.
    :param pytest.MonkeyPatch monkeypatch: Fixture used to interrupt the outcome write.
    :param float value: Objective reported by the trainer.
    :param bool fixed: Whether the phase runs a fixed configuration.
    :param tuple[float] | None feasibility: Expected stored constraint, or None when absent.
    """
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path, value=value),
        metric=bounded_metric(min=0.25, max=0.75),
        n_trials=1,
        sampler={"type": "tpe", "seed": 7},
        search_space={} if fixed else {"x": IntParam(type="int", low=0, high=10)},
        fixed_overrides={"x": 0} if fixed else {},
    )
    with monkeypatch.context() as interrupted:
        patch_rejected_trial_user_attr(interrupted, TRIAL_OUTCOME_ATTR, "outcome write stopped")
        with pytest.raises(StudyStorageUnavailableError, match="The trial stays RUNNING"):
            run_experiment(experiment)

    (stale,) = phase_trials(experiment)
    assert stale.state is optuna.trial.TrialState.RUNNING
    assert _CONSTRAINTS_KEY not in stale.system_attrs

    recovery = RecoveryPass(experiment, confirm=True)
    recovery.registry()

    assert recovery.report.retained_results == 1
    (settled,) = phase_trials(experiment)
    assert settled.number == stale.number
    assert settled.state is optuna.trial.TrialState.COMPLETE
    assert settled.value == value
    if feasibility is None:
        assert _CONSTRAINTS_KEY not in settled.system_attrs
    else:
        assert tuple(settled.system_attrs[_CONSTRAINTS_KEY]) == feasibility


def _assert_settled_cleanup_abort(error: PhaseAbortRefusedError, target: int) -> None:
    """Assert the CLI and the MCP word a confirmed cleanup abort alike: no streak, no recovery, a raised target.

    :param PhaseAbortRefusedError error: The refusal of the phase whose cleanup is now confirmed.
    :param int target: The target the phase aborted at.
    """
    cli = cli_refusal_text(error)
    mcp = terminal_failure_payload(error, run_id="r0", stage="preflight", cleanup_confirmed=True)
    assert "aborted for unconfirmed trial cleanup, which is now confirmed" in cli
    assert f"phases[p].n_trials above {target}" in cli
    assert "for unconfirmed trial cleanup" in mcp["remediation"]
    assert "that cleanup is now settled" in mcp["remediation"]
    assert "`phases[p].n_trials` above the target it aborted at" in mcp["remediation"]
    for text in (cli, mcp["remediation"]):
        for wrong in ("recover-run", "streak", "max_consecutive_failures"):
            assert wrong not in text, text


@pytest.mark.parametrize("cleanup_attr_persists", [True, False])
@pytest.mark.parametrize("identity_persists", [True, False])
@pytest.mark.integration
def test_unsafe_cleanup_blocks_topup_until_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_attr_persists: bool,
    identity_persists: bool,
) -> None:
    """A larger target cannot acknowledge a possibly live trainer.

    The fatal outcome policy is the fallback authority when the redundant
    cleanup attribute write fails. In both cases the active-attempt locator
    remains until ordinary preflight positively confirms cleanup and commits
    the study recovery ledger.
    """
    import phasesweep.engine.trial as trial_mod

    db = tmp_path / "abort.journal"

    def _exp(n_trials: int) -> Experiment:
        return make_experiment(
            workdir=tmp_path / "runs",
            storage=f"journal:///{db}",
            # This fixture must produce no metric, regardless of override rendering.
            trial_command="true {overrides}",
            n_trials=n_trials,
            sampler={"type": "random", "seed": 7},
        )

    real_run_supervised = trial_mod.run_supervised
    real_set_user_attr = optuna.Trial.set_user_attr
    calls = {"n": 0}
    cleanup_safe = {"value": False}

    def uncertain_on_second(*args: object, **kwargs: object) -> ProcessResult:
        calls["n"] += 1
        result = real_run_supervised(*args, **kwargs)
        if calls["n"] == 2:
            result.cleanup_confirmed = False
            # ``real_run_supervised`` already observed a clean exit before this
            # fault injection. Restore a durable pre-exit shape: with an identity,
            # preflight must consult it and our cleanup verdict; without one, the
            # identity write failed before any payload crossed.
            attempt_dir = Path(str(kwargs["attempt_dir"]))
            write_attempt_lifecycle(
                attempt_dir,
                attempt_id=str(kwargs["attempt_id"]),
                state="allocated" if identity_persists else "launching",
            )
            if not identity_persists:
                (attempt_dir / PROCESS_IDENTITY_FILE).unlink()
        return result

    def maybe_refuse_cleanup_attr(
        trial: optuna.Trial,
        key: str,
        value: object,
    ) -> None:
        if not cleanup_attr_persists and key == CLEANUP_CONFIRMED_ATTR:
            raise RuntimeError("injected cleanup attribute write failure")
        real_set_user_attr(trial, key, value)

    monkeypatch.setattr("phasesweep.engine.trial.run_supervised", uncertain_on_second)
    monkeypatch.setattr(optuna.Trial, "set_user_attr", maybe_refuse_cleanup_attr)
    monkeypatch.setattr(
        "phasesweep.engine.attempts.cleanup_stale_trial_process",
        lambda _identity, **_kwargs: cleanup_safe["value"],
    )
    with pytest.raises(ProcessCleanupUncertainError, match="cleanup could not be confirmed"):
        run_experiment(_exp(2))

    study = optuna.load_study(
        study_name=study_name(_exp(2)), storage=_resolve_storage(f"journal:///{db}")
    )
    record = _load_phase_policy_state(study, _exp(2)).abort
    assert record is not None
    assert record["policy"] == "unsafe_process_cleanup"
    assert "cleanup could not be confirmed" in record["cause"]
    unsafe_trial = next(
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "fatal"
    )
    assert unsafe_trial.user_attrs[TRIAL_OUTCOME_ATTR]["policy"] == "unsafe_process_cleanup"
    if cleanup_attr_persists:
        assert unsafe_trial.user_attrs[CLEANUP_CONFIRMED_ATTR] is False
    else:
        assert CLEANUP_CONFIRMED_ATTR not in unsafe_trial.user_attrs
    if not identity_persists:
        # No trainer received its payload, so the run's own reconciliation settles the
        # launch without a cleanup verdict and only the recorded abort remains.
        assert list(_attempts_dir(_exp(2)).glob("*.json")) == []
        assert study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [unsafe_trial.number]
        with pytest.raises(PhaseAbortRefusedError, match="previously aborted") as settled:
            run_experiment(_exp(2))
        _assert_settled_cleanup_abort(settled.value, 2)
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(_exp(3))
        return
    assert list(_attempts_dir(_exp(2)).glob("*.json"))

    # A preview cannot confirm cleanup, so it names the recovery that retires the abort.
    with pytest.raises(PhaseAbortRefusedError, match="previously aborted") as previewed:
        run_experiment(_exp(2), dry_run=True)
    message = cli_refusal_text(previewed.value)
    assert "cleanup could not be confirmed" in message
    assert "First confirm the cleanup:" in message
    assert "phasesweep run" in message and "phasesweep mcp recover-run" in message
    assert "Then raise phases[p].n_trials above 2" in message
    awaiting = terminal_failure_payload(
        previewed.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )["remediation"]
    assert awaiting.index("`recover-run`") < awaiting.index("`phases[p].n_trials`")
    assert "streak" not in awaiting and "max_consecutive_failures" not in awaiting
    # A preview of the larger target refuses the same way, as the live run below does,
    # and asks only for the cleanup that target still waits on.
    with pytest.raises(PhaseAbortRefusedError, match="previously aborted") as raised:
        run_experiment(_exp(3), dry_run=True)
    message = cli_refusal_text(raised.value)
    assert "First confirm the cleanup:" in message
    assert "phasesweep mcp recover-run" in message
    assert "Then n_trials=3 retires the abort." in message

    # A larger target is not cleanup authority and launches no new trial.
    before = len(study.trials)
    with pytest.raises(ProcessCleanupUncertainError):
        run_experiment(_exp(3))
    study = optuna.load_study(
        study_name=study_name(_exp(3)), storage=_resolve_storage(f"journal:///{db}")
    )
    assert len(study.trials) == before
    assert list(_attempts_dir(_exp(3)).glob("*.json"))
    assert CLEANUP_RECOVERED_TRIALS_ATTR not in study.user_attrs

    # Positive cleanup is durably consumed before the registry is retired and
    # the ordinary fatal-abort top-up path becomes available.
    cleanup_safe["value"] = True
    monkeypatch.setattr("phasesweep.engine.trial.run_supervised", real_run_supervised)
    # Once the preflight has confirmed cleanup, only the target is left to raise.
    with pytest.raises(PhaseAbortRefusedError, match="previously aborted") as confirmed:
        run_experiment(_exp(2))
    _assert_settled_cleanup_abort(confirmed.value, 2)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(_exp(3))

    study = optuna.load_study(
        study_name=study_name(_exp(3)), storage=_resolve_storage(f"journal:///{db}")
    )
    assert len(study.trials) == before + 1
    assert study.user_attrs[CLEANUP_RECOVERED_TRIALS_ATTR] == [unsafe_trial.number]
    assert list(_attempts_dir(_exp(3)).glob("*.json")) == []


@pytest.mark.integration
def test_parallel_failure_threshold_uses_completion_order(tmp_path: Path) -> None:
    """Two fast failures trip the abort before a slow later success can reset it.

    The threshold is decided in the objective's completion-order critical
    section, not by a post-trial callback reading a mutable aggregate counter
    (a success finishing between two failures' callbacks could erase them).
    With the success still sleeping, the abort must be tripped at completion
    sequence 2.
    The abort is recorded with that outcome, so the success recorded after it
    resets the replayed streak but not the decision, and an identical retry
    stays refused instead of publishing the success.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os, sys, time
        if os.environ["PHASESWEEP_TRIAL_ID"] == "2":
            time.sleep(8)
            print("x=0.5")
        else:
            sys.exit(1)
        """,
    )
    db = tmp_path / "parallel.journal"
    exp = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{db}",
        trainer=trainer,
        # More than the three workers can start before the second failure.
        n_trials=5,
        n_jobs=3,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=2,
        sampler={"type": "random", "seed": 7},
    )

    with pytest.raises(NoFeasibleTrialError, match="aborted"):
        run_experiment(exp)

    study = optuna.load_study(
        study_name=study_name(exp), storage=_resolve_storage(f"journal:///{db}")
    )
    outcomes = sorted(
        (trial.user_attrs[TRIAL_OUTCOME_ATTR] for trial in study.trials),
        key=lambda outcome: outcome["sequence"],
    )
    recorded = [outcome["outcome"] for outcome in outcomes]
    assert recorded[:2] == ["failure", "failure"] and recorded[-1] == "success"
    # The abort was decided when the second failure recorded its outcome —
    # before the sleeping success could reset the consecutive counter — and
    # is written with that outcome.
    record = outcomes[1][TRIAL_OUTCOME_ABORT_KEY]
    assert record["completion_sequence"] == 2
    assert record["consecutive_failures"] == 2
    replayed = _load_phase_policy_state(study, exp)
    assert replayed.consecutive_failures == 0
    assert replayed.abort == record

    with pytest.raises(PhaseAbortRefusedError, match="previously aborted"):
        run_experiment(exp)
    assert not _last_successful_generation_path(exp).exists()


@pytest.mark.integration
def test_metric_outside_bounds_is_complete_and_infeasible(tmp_path: Path) -> None:
    """A metric outside min/max completes with its real value, cannot win, and counts as a failure."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        print("x=" + {"0": "0.5", "1": "20.0", "2": "5.0"}[os.environ["PHASESWEEP_TRIAL_ID"]])
        """,
    )
    storage = f"journal:///{tmp_path / 'bounds.journal'}"
    exp = make_experiment(
        workdir=tmp_path / "runs",
        storage=storage,
        trainer=trainer,
        metric=bounded_metric(min=1.0, max=10.0),
        n_trials=3,
        max_consecutive_failures=5,
    )

    winners = run_experiment(exp)

    assert (winners["p"].trial_number, winners["p"].metric) == (2, 5.0)
    trials = phase_trials(exp)
    assert [t.state for t in trials] == [optuna.trial.TrialState.COMPLETE] * 3
    assert [t.value for t in trials] == [0.5, 20.0, 5.0]
    assert [_trial_count_state(t, exp) for t in trials] == ["INFEASIBLE", "INFEASIBLE", "COMPLETE"]
    # The outcomes record measurements; the failure streak judges them under the bounds.
    assert [t.user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] for t in trials] == ["success"] * 3
    assert _load_phase_policy_state(phase_study(exp), exp).consecutive_failures == 0

    always_out = make_experiment(
        experiment="aborts",
        workdir=tmp_path / "aborts-runs",
        storage=f"journal:///{tmp_path / 'aborts.journal'}",
        trainer=write_trainer(tmp_path / "high.py", 'print("x=20.0")'),
        metric=bounded_metric(max=10.0),
        n_trials=6,
        max_consecutive_failures=2,
    )
    with pytest.raises(NoFeasibleTrialError, match="aborted"):
        run_experiment(always_out)


@pytest.mark.parametrize("failure", [pytest.param("directory", marks=requires_nonroot), "request"])
def test_sdk_worker_cache_failure_prevents_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Only a prepared request can launch, and its scratch files are cleaned on failure."""
    cache_home = tmp_path / "worker-cache"
    cache_home.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    worker_cache = cache_home / "phasesweep" / "mlflow" / "workers"

    def no_worker(*_args: object, **_kwargs: object) -> ProcessResult:
        pytest.fail("worker launched with an unprepared request")

    def disk_full(path: Path, _text: str) -> None:
        raise OSError(errno.ENOSPC, "No space left on device", path)

    monkeypatch.setattr(process_module, "run_supervised", no_worker)
    if failure == "directory":
        cache_home.chmod(0o500)
        expected_cause = "Permission denied"
    else:
        monkeypatch.setattr(remote_worker, "private_atomic_write_text", disk_full)
        expected_cause = "No space left on device"
    try:
        with pytest.raises(WorkerPreparationError, match=expected_cause) as caught:
            run_worker(
                {},
                tmp_path / "worker.py",
                "mlflow",
                statuses=frozenset(),
                run_id="a",
                attempt_dir=tmp_path,
                environment={},
                deadline=time.monotonic() + 10,
            )
    finally:
        cache_home.chmod(0o700)
    assert f"cannot prepare worker cache directory {worker_cache}" in str(caught.value)
    assert operator_step(caught.value) == remote_worker.WORKER_CACHE_STEP
    assert not list(worker_cache.glob("operation-*"))


def test_sdk_worker_logs_supervision_notice_before_cleanup_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A supervision warning is visible even when the tracker worker cannot confirm cleanup."""
    notice = "Lease guardian exited while the process group stayed alive."
    result = ProcessResult(-1, False, 123, 0.1, cleanup_confirmed=False, notices=(notice,))
    monkeypatch.setattr(process_module, "run_supervised", lambda *args, **kwargs: result)
    with pytest.raises(UnsafeProcessCleanupError):
        run_worker(
            {},
            tmp_path / "worker.py",
            "wandb",
            statuses=frozenset(),
            run_id="a",
            attempt_dir=tmp_path,
            environment={},
            deadline=time.monotonic() + 10,
        )
    assert ("phasesweep.runtime.remote_worker", logging.WARNING, notice) in caplog.record_tuples


@pytest.mark.parametrize("no_user_site", [0, 1])
def test_sdk_worker_ignores_the_user_site_exactly_when_its_controller_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_user_site: int
) -> None:
    """A worker is launched with ``-s`` only under a controller that ignores the user site."""
    worker = tmp_path / "worker.py"

    def launch(cmd: str, **_kwargs: object) -> ProcessResult:
        raise InterruptedError(cmd)

    flags = SimpleNamespace(no_user_site=no_user_site)
    monkeypatch.setattr(remote_worker, "sys", SimpleNamespace(executable="python", flags=flags))
    monkeypatch.setattr(process_module, "run_supervised", launch)
    with pytest.raises(InterruptedError) as launched:
        run_worker(
            {}, worker, "sdk", statuses=frozenset(), run_id="a", attempt_dir=tmp_path,
            environment={}, deadline=time.monotonic() + 10,
        )  # fmt: skip
    # The flags must precede the script, or the interpreter passes them to the script.
    expected = ["python", *(["-s"] if no_user_site else []), "-P", str(worker)]
    assert shlex.split(str(launched.value))[: len(expected)] == expected
