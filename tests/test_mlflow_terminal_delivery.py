"""Terminal delivery preserves engine outcome and cleanup authority."""

from __future__ import annotations

import errno
import json
import os
import signal
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from optuna.trial import TrialState, create_trial

from phasesweep.config.models import Experiment
from phasesweep.engine import guards
from phasesweep.engine import phase as phase_module
from phasesweep.engine.attempts import _cleanup_recovered_trial_numbers
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    TrackingSyncRefusedError,
    TrackingTargetUnavailableError,
)
from phasesweep.engine.generation import _recorded_generation
from phasesweep.engine.ledger import claim_ledger, open_phase_study, validate_ledger
from phasesweep.engine.paths import (
    _attempts_dir,
    _experiment_dir,
    _generation_dir,
    _generation_record_path,
)
from phasesweep.engine.provenance import _write_generation_provenance
from phasesweep.engine.read import experiment_status
from phasesweep.engine.run import run_experiment
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CLEANUP_CONFIRMED_ATTR,
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    GENERATION_ID_ATTR,
    LOST_RUN_REASON_PREFIX,
    OVERRIDES_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    STUDY_SCHEMA_ATTR,
    TRIAL_DIR_ATTR,
    _trial_attempt_dir,
    _trial_interrupted,
)
from phasesweep.errors import (
    OperatorAction,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
)
from phasesweep.formats import (
    MLFLOW_RECORD_SCHEMA_VERSION,
    STUDY_SCHEMA_VERSION,
)
from phasesweep.runtime import process
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.remote_worker import WorkerPreparationError
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.tracking import mlflow as worker
from phasesweep.tracking import publication, session
from phasesweep.tracking.mlflow import (
    OperationRejectedError,
    OperationUnavailableError,
    _publish,
)
from phasesweep.tracking.session import (
    BINDING_FILE,
    INHERITS_FILE,
    DeliveryTally,
    read_record,
    tracking_root,
    write_record,
)
from tests.conftest import (
    addressed_phase_study,
    interrupt_self_after,
    lose_record_writes,
    read_status,
    study_name,
    write_trainer,
)
from tests.tracking_helpers import (
    RunnerKilled,
    attempt_finish_statuses,
    generation_finish_statuses,
    killed_sweep,
    leave_cleanup_uncertain_attempt,
    mlflow_binding,
    mlflow_run,
    native_experiment,
    one_trial_mlflow_example,
    patch_mlflow_requests,
    remote_mlflow_example,
)


def test_unsent_mirror_keeps_the_result_and_pending_delivery_for_a_later_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A local cache failure leaves accepted results intact, and a sync refuses with the same error."""
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    failure = WorkerPreparationError(
        tmp_path / "cache/phasesweep/mlflow/workers",
        OSError(errno.ENOSPC, "No space left on device"),
    )
    actual_call = publication.call_tracking

    def unsent(*_: object, **__: object) -> None:
        raise failure

    monkeypatch.setattr(publication, "call_tracking", unsent)
    winners = run_experiment(experiment)
    assert set(winners) == {"depth", "rate"}
    assert not uploads
    counts = publication.delivery_counts(experiment)
    assert counts.pending > 0
    assert str(failure) in caplog.text
    with pytest.raises(WorkerPreparationError) as caught:
        publication.sync_tracking(experiment)
    assert caught.value is failure
    assert publication.delivery_counts(experiment).pending == counts.pending
    monkeypatch.setattr(publication, "call_tracking", actual_call)
    assert publication.sync_tracking(experiment)["pending"] == 0
    assert publication.delivery_counts(experiment).delivered == counts.pending


@pytest.mark.integration
def test_unsent_attempt_creation_stops_before_launch_and_retries_the_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache error before trainer launch interrupts its draw so the next run can retry it."""
    real_request = worker.request_operation
    config, _ = one_trial_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    cache = tmp_path / "tracker-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    worker_cache = cache / "phasesweep" / "mlflow" / "workers"
    worker_cache.parent.mkdir(parents=True)
    worker_cache.touch()
    mock_request = session.request_operation

    def attempt_creation(
        request: Mapping[str, object],
        *,
        operation_id: str,
        directory: Path,
        environment: Mapping[str, str],
        deadline: float,
    ) -> JsonObject:
        """Send only an attempt's creation through actual worker preparation."""
        binding = request.get("binding")
        send = (
            real_request
            if request["action"] == "create"
            and isinstance(binding, dict)
            and binding["phase"] == "depth"
            else mock_request
        )
        return send(
            request,
            operation_id=operation_id,
            directory=directory,
            environment=environment,
            deadline=deadline,
        )

    with monkeypatch.context() as fault:
        fault.setattr(session, "request_operation", attempt_creation)
        with pytest.raises(WorkerPreparationError, match="nothing was sent") as refused:
            run_experiment(experiment)
    assert str(worker_cache) in str(refused.value)
    assert refused.value.remediation is None
    [interrupted] = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert _trial_interrupted(interrupted)
    attempt_id = interrupted.user_attrs[ATTEMPT_ID_ATTR]
    attempt_dir = _trial_attempt_dir(interrupted, _experiment_dir(experiment))
    assert attempt_dir is not None
    lifecycle = process.read_attempt_lifecycle(attempt_dir, expected_attempt_id=attempt_id)
    assert lifecycle is not None and lifecycle.state == "allocated"

    worker_cache.unlink()
    assert run_experiment(experiment)["depth"].metric == 1.0
    original, retried = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert _trial_interrupted(original)
    assert retried.state == TrialState.COMPLETE
    assert retried.params == original.params
    assert retried.user_attrs[RERUN_OF_ATTR] == original.number


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["unavailable", "unconfirmed"])
def test_an_outage_between_two_trials_stops_the_phase_and_spends_no_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A server gone after the first of four trials stops a managed phase before its next launch, and the run after the outage measures every value once, whether or not MLflow may have taken the lost creation."""
    config, _ = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = "auto"
    config["phases"] = config["phases"][:1]
    config["phases"][0]["n_trials"] = 4
    config["phases"][0]["search_space"]["model.depth"]["choices"] = [1, 2, 3, 4]
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    created: list[str] = []
    outage = True

    def tracker(request: JsonObject, **kwargs: object) -> JsonObject:
        if outage and len(created) == 2:
            if failure == "unavailable":
                raise OperationUnavailableError("MLflow create failed (ConnectionError).")
            raise TimeoutError("MLflow did not answer in time.")
        if request["action"] == "find":
            return {"found": False}
        if request["action"] == "create":
            created.append(request["binding"]["attempt_id"])
        return respond(request, **kwargs)

    # The summary run and the first trial's run are created before the server goes away.
    monkeypatch.setattr(session, "request_operation", tracker)
    with pytest.raises(TrackingTargetUnavailableError) as stopped:
        run_experiment(experiment)
    assert stopped.value.action is OperatorAction.RETRY
    first, unlaunched = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert first.state == TrialState.COMPLETE and _trial_interrupted(unlaunched)
    assert len(session.pending_creation_records(experiment)) == (failure == "unconfirmed")

    outage = False
    run_experiment(experiment)

    trials = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    measured = [t.params["model.depth"] for t in trials if t.state == TrialState.COMPLETE]
    assert sorted(measured) == [1, 2, 3, 4]
    assert [t.number for t in trials if t.state != TrialState.COMPLETE] == [unlaunched.number]
    assert len(created) == len(set(created))


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_a_deleted_interrupted_mlflow_run_does_not_discard_the_completed_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry keeps its checkpoint and wins with three total launches even if its earlier MLflow run was soft-deleted."""
    import mlflow

    config, _ = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = "auto"
    config["phases"] = config["phases"][:1]
    config["phases"][0]["gates"] = []
    config["constraints"] = []
    launches = tmp_path / "launches"
    waiting = tmp_path / "waiting"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os, time
        from pathlib import Path

        launches = Path({str(launches)!r})
        with launches.open("a") as log:
            print(os.environ["MLFLOW_RUN_ID"], file=log)
        checkpoint = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "checkpoint"
        if len(launches.read_text().splitlines()) == 2:
            checkpoint.touch()
            Path({str(waiting)!r}).touch()
            time.sleep(60)
        if len(launches.read_text().splitlines()) == 3:
            assert checkpoint.is_file()
        """,
    )
    config["trial_command"] = f"{sys.executable} {trainer} {{config_path}}"
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    runs: dict[str, SimpleNamespace] = {}

    def get_run(run_id: str) -> SimpleNamespace:
        run = runs[run_id]
        launched = launches.read_text().splitlines() if launches.is_file() else []
        run.data.metrics = (
            {"eval/loss": 0.75 if launched.index(run_id) == 0 else 0.25}
            if run_id in launched
            else {}
        )
        return run

    def get_metric_history(run_id: str, key: str) -> list[SimpleNamespace]:
        run = get_run(run_id)
        if key not in run.data.metrics:
            return []
        return [SimpleNamespace(value=run.data.metrics[key], step=1, timestamp=1)]

    client = SimpleNamespace(
        get_run=get_run,
        get_experiment_by_name=lambda _: SimpleNamespace(
            experiment_id="1", lifecycle_stage="active"
        ),
        get_metric_history=get_metric_history,
    )
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **_: client)

    def tracker(request: JsonObject, **kwargs: object) -> JsonObject:
        action = request["action"]
        if action in ("resolve", "capture"):
            try:
                return worker._dispatch(request)
            except ValueError as exc:
                raise OperationRejectedError(str(exc)) from exc
        answer = respond(request, **kwargs)
        if action == "create":
            run_id = answer["run_id"]
            assert isinstance(run_id, str)
            runs[run_id] = mlflow_run(answer)
        return answer

    patch_mlflow_requests(monkeypatch, tracker)
    sender = threading.Thread(target=interrupt_self_after, args=(waiting.is_file,), daemon=True)
    sender.start()
    with pytest.raises(PhaseSweepShutdown):
        run_experiment(experiment)
    sender.join(timeout=5.0)
    first, interrupted = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert (first.state, first.value) == (TrialState.COMPLETE, 0.75)
    assert _trial_interrupted(interrupted)
    first_run, interrupted_run = launches.read_text().splitlines()
    runs[interrupted_run].info.lifecycle_stage = "deleted"

    winner = run_experiment(experiment)["depth"]

    [launch1, launch2, retry_run] = launches.read_text().splitlines()
    assert (launch1, launch2) == (first_run, interrupted_run)
    assert retry_run != interrupted_run
    retry = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)[-1]
    assert retry.user_attrs[RERUN_OF_ATTR] == interrupted.number
    assert retry.user_attrs[TRIAL_DIR_ATTR] == interrupted.user_attrs[TRIAL_DIR_ATTR]
    assert (winner.params, winner.metric) == (interrupted.params, 0.25)
    assert (retry.state, retry.value) == (TrialState.COMPLETE, 0.25)


@pytest.mark.integration
def test_a_result_that_went_with_a_store_given_up_is_trained_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished trial no run had read keeps every run waiting while a store without its runs is served; once ``--new-store`` gives its own up, the next run records the trial as interrupted, trains its value again in a fresh directory and keeps the scored trial. A changed reading setting then fails the scored trial for its missing run, never waits for it, and says that its score still counts under the earlier settings beside the target that trains the missing results."""
    config, _ = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = "auto"
    config["phases"] = config["phases"][:1]
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    held: set[str] = set()
    lost: set[str] = set()
    captures: list[str] = []

    def tracker(request: JsonObject, **kwargs: object) -> JsonObject:
        action, run_id = request["action"], request.get("binding", {}).get("run_id")
        if action == "resolve":
            witness, probe = request.get("witness"), request.get("probe", [])
            return {
                "experiment_id": "1",
                **({} if witness is None else {"witness_found": witness["run_id"] not in lost}),
                "absent": [run["run_id"] for run in probe if run["run_id"] in lost],
            }
        if action == "capture":
            captures.append(run_id)
            if len(captures) == 2 or run_id in lost:
                raise OperationUnavailableError("MLflow capture failed (ConnectionError).")
        if action == "publish" and run_id in lost:
            raise OperationRejectedError("the experiment or run does not exist")
        answer = respond(request, **kwargs)
        if action == "create":
            held.add(answer["run_id"])
        return answer

    patch_mlflow_requests(monkeypatch, tracker)
    with pytest.raises(TrackingTargetUnavailableError, match="finished training, but"):
        run_experiment(experiment)
    lost.update(held)
    with pytest.raises(TrackingTargetUnavailableError, match="does not hold run") as refused:
        run_experiment(experiment)
    assert refused.value.remediation is not None
    assert refused.value.remediation.startswith("serve the store that holds it")
    scored, unread = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert scored.state == TrialState.COMPLETE and unread.state == TrialState.RUNNING

    publication.sync_tracking(experiment, new_store=True)
    run_experiment(experiment)

    kept, interrupted, rerun = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert (kept.number, kept.state, kept.value) == (scored.number, scored.state, scored.value)
    assert _trial_interrupted(interrupted) and interrupted.number == unread.number
    assert rerun.state == TrialState.COMPLETE and rerun.params == unread.params
    assert rerun.user_attrs[RERUN_OF_ATTR] == unread.number
    assert rerun.user_attrs[TRIAL_DIR_ATTR] != unread.user_attrs[TRIAL_DIR_ATTR]
    assert publication.delivery_counts(experiment).pending == 0

    config["metric"]["extractor"]["metric_key"] = "alt"
    edited = Experiment.model_validate(config)
    with pytest.raises(
        NoFeasibleTrialError,
        match=r"under the settings that read it\. phases\[depth\]\.n_trials=4 runs",
    ):
        run_experiment(edited)
    reread = addressed_phase_study(edited, "depth").get_trials(deepcopy=False)[0]
    assert reread.user_attrs[FAILURE_REASON_ATTR].startswith(LOST_RUN_REASON_PREFIX)


@pytest.mark.parametrize("requested", ["FINISHED", "FAILED", "KILLED"])
@pytest.mark.parametrize("actual", ["RUNNING", "FINISHED", "FAILED", "KILLED"])
def test_publish_applies_the_owned_run_outcome(actual: str, requested: str) -> None:
    """The retained managed outcome overrides a different trainer status and retries idempotently."""
    pytest.importorskip("mlflow")
    binding = mlflow_binding()
    calls = []
    client = SimpleNamespace(
        get_run=lambda _: mlflow_run(binding, status=actual),
        log_batch=lambda *args, **kwargs: calls.append("batch"),
        log_artifact=lambda *args, **kwargs: calls.append("artifact"),
        set_terminated=lambda run_id, status: calls.append(status),
    )
    _publish(
        client,
        {
            "name": "generation",
            "binding": binding,
            "projection": publication._projection(metrics={}, params={}, tags={}, summary={}),
            "finish": requested,
        },
    )
    assert calls == ["batch", "artifact", *([requested] if actual != requested else [])]


@pytest.mark.integration
@pytest.mark.parametrize("outcome", ["completed", "uncertain"])
def test_managed_creation_before_launch_recovers_the_unlaunched_draw(
    tmp_path, monkeypatch, outcome
):
    """Creation workers never become trainer evidence, and an unlaunched draw is retried."""
    config, uploads = one_trial_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    created = {}
    search_generations = []

    def create_before_trainer(request, *, operation_id, directory, environment, deadline):
        binding = request.get("binding", {})
        if request["action"] == "find" and binding.get("attempt_id") == created.get("attempt_id"):
            search_generations.append(directory.parents[1].name)
            return {"found": True, "binding": created}
        if request["action"] == "create" and binding.get("phase") != "generation" and not created:
            created.update(respond(request))
            with Path(os.devnull).open("w") as sink:
                process.run_supervised(
                    "true",
                    env=dict(os.environ),
                    stdout=sink,
                    stderr=sink,
                    timeout=10,
                    attempt_dir=directory,
                    attempt_id=operation_id,
                )
            if outcome == "uncertain":
                process.write_attempt_lifecycle(
                    directory,
                    attempt_id=operation_id,
                    state="terminating",
                    ended_by="cancelled",
                    cleanup_confirmed=False,
                )
                raise UnsafeProcessCleanupError("creation worker cleanup is uncertain")
            raise RunnerKilled()
        return respond(
            request,
            operation_id=operation_id,
            directory=directory,
            environment=environment,
            deadline=deadline,
        )

    monkeypatch.setattr(session, "request_operation", create_before_trainer)
    with monkeypatch.context() as stopped:
        preflight = guards._preflight_existing_studies
        stopped.setattr(
            guards,
            "_preflight_existing_studies",
            lambda *args, after_run=False, **kwargs: (
                None if after_run else preflight(*args, **kwargs)
            ),
        )
        if outcome == "completed":
            stopped.setattr(phase_module, "_record_outcome", lambda *args, **kwargs: None)
        with pytest.raises(RunnerKilled if outcome == "completed" else UnsafeProcessCleanupError):
            run_experiment(experiment)
    (original,) = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert original.state == TrialState.RUNNING
    attempt_dir = _trial_attempt_dir(original, _experiment_dir(experiment))
    assert attempt_dir is not None
    lifecycle = process.read_attempt_lifecycle(
        attempt_dir, expected_attempt_id=created["attempt_id"]
    )
    assert lifecycle is not None and lifecycle.state == "allocated"
    # The creation is unconfirmed; an uncertain cleanup also left the summary run's record unsaved.
    expected = 2 if outcome == "uncertain" else 1
    assert experiment_status(experiment)["tracking_delivery"]["pending"] == expected

    reports = []
    run_experiment(experiment, terminal_callback=reports.append)
    original, retried = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert _trial_interrupted(original)
    assert retried.state == TrialState.COMPLETE
    assert retried.params == original.params
    assert retried.user_attrs[RERUN_OF_ATTR] == original.number
    assert search_generations == [reports[0].generation_id]
    tracking_dir = session.attempt_tracking_dir(
        _experiment_dir(experiment), created["generation_id"], created["attempt_id"]
    )
    assert session.read_binding(tracking_dir) == created
    assert attempt_finish_statuses(uploads, [created["attempt_id"]]) == ["KILLED"]
    assert publication.delivery_counts(experiment).pending == 0


@pytest.mark.integration
@pytest.mark.parametrize("appears_late", [True, False], ids=["late-run", "abandoned"])
def test_interrupted_summary_creation_is_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, appears_late: bool
) -> None:
    """Recovery binds an interrupted summary or clears its expired, unmatched intent."""
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    created: dict[str, str] = {}
    appeared = False

    def create_summary(request, **kwargs):
        if request["action"] == "create" and not created:
            assert request["binding"]["phase"] == "generation"
            created.update(respond(request))
            raise RunnerKilled()
        if request["action"] == "find":
            assert request["binding"]["generation_id"] == created["generation_id"]
            return {"found": True, "binding": created} if appeared else {"found": False}
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", create_summary)
    with pytest.raises(RunnerKilled):
        run_experiment(experiment)
    previous = created["generation_id"]
    assert experiment_status(experiment)["tracking_delivery"] == {"delivered": 0, "pending": 1}
    assert publication.sync_tracking(experiment, previous) == {"delivered": 0, "pending": 1}

    [pending] = session.pending_creation_records(experiment, previous)
    os.utime(pending, (0, 0))
    counts = {"delivered": 0, "pending": 0}
    if appears_late:
        appeared = True
        run_experiment(experiment)
        counts["delivered"] = 1
    else:
        assert publication.sync_tracking(experiment, previous) == counts

    expected = [(previous, "KILLED")] if appears_late else []
    assert [
        (gid, state) for gid, state in generation_finish_statuses(uploads) if gid == previous
    ] == expected
    assert publication.sync_tracking(experiment, previous) == counts
    assert experiment_status(experiment)["tracking_delivery"]["pending"] == 0
    assert not pending.exists()


@pytest.mark.parametrize("storage", ["journal", "memory"])
def test_failed_invocation_leaves_a_pending_trials_managed_run_open_only_when_persistent(
    tmp_path, monkeypatch, storage
):
    """A failed run ends the run of a RUNNING trial only when no later recovery can settle it.

    With persistent storage, ending it FAILED would read as a verdict when recovery captures
    the run, discarding the training; left open, recovery's accepted result reaches it instead.
    An in-memory trial is gone when the process exits, so its run ends with the invocation.
    """
    config, _uploads = remote_mlflow_example(tmp_path, monkeypatch)
    if storage == "journal":
        config["storage"] = f"journal:///{tmp_path}/study.journal"
    experiment = Experiment.model_validate(config)
    phase = experiment.phases[0]
    generation = "a" * 32
    write_record(
        tracking_root(experiment) / generation / "generation-binding.json",
        {**mlflow_binding(), "phase": "generation", "attempt_id": generation},
    )
    ledger = claim_ledger(validate_ledger(experiment))
    study = open_phase_study(ledger, phase, study_name(experiment, phase.name))
    study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    attempt = "1" * 32
    directory = session.attempt_tracking_dir(_experiment_dir(experiment), generation, attempt)
    write_record(
        directory / BINDING_FILE,
        {
            **mlflow_binding(),
            "phase": phase.name,
            "generation_id": generation,
            "attempt_id": attempt,
        },
    )
    study.add_trial(
        create_trial(
            state=TrialState.RUNNING,
            user_attrs={
                ATTEMPT_ID_ATTR: attempt,
                GENERATION_ID_ATTR: generation,
                OVERRIDES_ATTR: json.dumps({"model.depth": 2}),
                RETURN_CODE_ATTR: 0,
                DURATION_ATTR: 3.0,
            },
        )
    )
    write_record(
        directory / INHERITS_FILE, {"schema_version": MLFLOW_RECORD_SCHEMA_VERSION, "inherits": {}}
    )
    requests = []
    monkeypatch.setattr(publication, "call_tracking", lambda *args: requests.append(args[2]))
    publication.deliver_closeout(experiment, ledger, generation, error=RuntimeError("outage"))
    delivery = tracking_root(experiment) / generation / "delivery"
    if storage == "memory":
        assert [(r["binding"]["attempt_id"], r["finish"]) for r in requests] == [
            (attempt, "FAILED"),
            (generation, "FAILED"),
        ]
        assert read_record(delivery / f"attempt-{attempt}.json")["state"] == "delivered"
        return
    assert [(r["binding"]["attempt_id"], r["finish"]) for r in requests] == [(generation, "FAILED")]
    assert not (delivery / f"attempt-{attempt}.json").exists()
    # Recovery later accepts the completed training; the claim's config snapshot judges it.
    (pending,) = study.get_trials()
    study.tell(pending.number, 0.5)
    _write_generation_provenance(experiment, generation, caller_owned_id=True)
    publication._stage_outstanding(
        experiment, validate_ledger(experiment), [generation], unresolved={}
    )
    record = read_record(delivery / f"attempt-{attempt}.json")
    assert record["finish"] == "FINISHED"
    assert record["projection"]["metrics"]["phasesweep.objective"] == 0.5


@pytest.mark.integration
def test_sync_rebuilds_accepted_attempt_records_from_the_ledger(tmp_path, monkeypatch):
    """A published generation's lost attempt records are rebuilt from its ledger rows.

    The closeout saves what no trial callback saved, and sync-tracking rebuilds a record deleted
    later even while the generation's summary record is still present.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"
    experiment = Experiment.model_validate(config)
    monkeypatch.setattr(publication, "publish_trial", lambda *args: None)
    run_experiment(experiment)
    [generation] = [path.name for path in tracking_root(experiment).iterdir() if path.is_dir()]
    delivery = tracking_root(experiment) / generation / "delivery"
    saved = sorted(delivery.glob("attempt-*.json"))
    assert len(saved) == 3 and all(read_record(path)["state"] == "delivered" for path in saved)
    for path in saved:
        path.unlink()
    journal = (tmp_path / "study.journal").read_bytes()

    assert publication.sync_tracking(experiment, generation) == {"pending": 0, "delivered": 6}
    assert (tmp_path / "study.journal").read_bytes() == journal
    records = [read_record(path) for path in sorted(delivery.glob("attempt-*.json"))]
    assert len(records) == 3
    for record in records:
        assert record["finish"] == "FINISHED"
        assert record["projection"]["metrics"]["phasesweep.objective"] == 1.0
    rate = [r for r in records if r["binding"]["phase"] == "rate"]
    depth_runs = {r["binding"]["run_id"] for r in records if r["binding"]["phase"] == "depth"}
    assert all(r["projection"]["tags"]["phasesweep.inherits.depth"] in depth_runs for r in rate)


@pytest.mark.integration
def test_the_run_that_confirms_an_attempts_cleanup_finishes_its_managed_run(tmp_path, monkeypatch):
    """Recovery never rewrites the failed trial; the study's ledger settles its attempt, and the run that confirmed it sends the outcome once."""
    config, uploads = one_trial_mlflow_example(tmp_path, monkeypatch)
    attempt = leave_cleanup_uncertain_attempt(Experiment.model_validate(config), monkeypatch)
    # The same config with a larger budget, so the resumed invocation is ordinary preflight.
    config["phases"][0]["n_trials"] = 2
    experiment = Experiment.model_validate(config)
    [generation] = [path.name for path in tracking_root(experiment).iterdir() if path.is_dir()]
    delivery = tracking_root(experiment) / generation / "delivery"
    record = delivery / f"attempt-{attempt}.json"
    journal = tmp_path / "study.journal"
    before = journal.read_bytes()

    # While its cleanup is unresolved, the attempt reports nothing; only the failed run's summary
    # run is finished, as that run recorded.
    uploads.clear()
    assert publication.sync_tracking(experiment) == {"pending": 0, "delivered": 1}
    assert not record.exists()
    assert [(r["name"], r["finish"]) for r in uploads] == [("generation", "FAILED")]
    assert journal.read_bytes() == before

    run_experiment(experiment)
    study = addressed_phase_study(experiment, "depth")
    failed = next(
        trial
        for trial in study.get_trials(deepcopy=False)
        if trial.user_attrs[ATTEMPT_ID_ATTR] == attempt
    )
    assert failed.state == TrialState.FAIL
    assert failed.user_attrs[CLEANUP_CONFIRMED_ATTR] is False
    assert failed.number in _cleanup_recovered_trial_numbers(study)
    [upload] = [r for r in uploads if r["binding"]["attempt_id"] == attempt]
    assert upload["finish"] == "FAILED"
    assert read_record(record)["state"] == "delivered"
    before = journal.read_bytes()

    counts = publication.sync_tracking(experiment)
    assert counts["pending"] == 0
    assert publication.sync_tracking(experiment) == counts
    # Neither sync delivers it again or rewrites the ledger.
    assert [r for r in uploads if r["binding"]["attempt_id"] == attempt] == [upload]
    assert journal.read_bytes() == before


def _fail_engine(tmp_path, monkeypatch, error):
    """Fail after generation preparation with a durable owned summary binding."""
    experiment = native_experiment(tmp_path)

    def fail(*args, generation, **kwargs):
        generation_id = generation.generation_id
        binding = {**mlflow_binding(), "phase": "generation", "generation_id": generation_id}
        write_record(tracking_root(experiment) / generation_id / "generation-binding.json", binding)
        raise error

    monkeypatch.setattr("phasesweep.engine.run._run_experiment_inner", fail)
    return experiment


@pytest.mark.parametrize("failure", ["ordinary", "signal", "keyboard"])
def test_failure_projection_outage_preserves_error_and_retries(tmp_path, monkeypatch, failure):
    """Terminal failures retain status intent and original error despite upload outage.

    An ordinary failure sends its summary record once; a shutdown only saves it.
    """
    error = (
        PhaseSweepShutdown(
            signal.SIGTERM,
            ShutdownCleanupReport(signum=signal.SIGTERM, cleanup_confirmed=True, child_pgids=()),
        )
        if failure == "signal"
        else KeyboardInterrupt()
        if failure == "keyboard"
        else RuntimeError("private trainer failure")
    )
    experiment = _fail_engine(tmp_path, monkeypatch, error)
    requests = []

    def outage(*args, **kwargs):
        requests.append(args[2])
        raise RuntimeError("Transport disconnected")

    def unanswered(*args, **kwargs):
        raise OperationUnavailableError("MLflow did not answer in time.")

    monkeypatch.setattr(publication, "call_tracking", outage)
    # The question whether the refused record's run still exists meets the same outage.
    monkeypatch.setattr(session, "call_tracking", unanswered)
    reports = []
    with pytest.raises(type(error)) as caught:
        run_experiment(experiment, terminal_callback=reports.append)
    assert caught.value is error
    assert reports[0].cleanup_confirmed
    generation = reports[0].generation_id
    record_path = tracking_root(experiment) / generation / "delivery/generation.json"
    record = read_record(record_path)
    assert record["state"] == "pending"
    assert record["finish"] == ("FAILED" if failure == "ordinary" else "KILLED")
    assert "private trainer failure" not in str(record)
    assert record["projection"]["metrics"] == {}
    assert len(requests) == (1 if failure == "ordinary" else 0)
    monkeypatch.setattr(publication, "call_tracking", lambda *args: requests.append(args[2]))
    assert publication.sync_tracking(experiment, generation) == {"pending": 0, "delivered": 1}
    assert requests[0] == requests[-1]
    # sync-tracking sends the saved summary record as it is and never rebuilds it.
    assert read_record(record_path) == {**record, "state": "delivered"}


def _fail_mirror(monkeypatch, failure):
    """Break the first winner delivery after the pointer commit in one way.

    :return BaseException | None: The injected error, or ``None`` for a failed write.
    """
    if failure in {"intent", "acknowledgement"}:
        state = "pending" if failure == "intent" else "delivered"
        actual_write = publication.write_record

        def read_only(path, record):
            if path.name == "winner-depth.json" and record["state"] == state:
                raise PermissionError("tracking filesystem became read-only")
            actual_write(path, record)

        monkeypatch.setattr(publication, "write_record", read_only)
        return None
    error = (
        UnsafeProcessCleanupError("upload worker still unresolved")
        if failure == "worker"
        else PhaseSweepShutdown(
            signal.SIGTERM,
            ShutdownCleanupReport(signum=signal.SIGTERM, cleanup_confirmed=True, child_pgids=()),
        )
    )
    actual_call = publication.call_tracking

    def interrupted(*args, **kwargs):
        if args[2]["name"] == "winner-depth":
            raise error
        return actual_call(*args, **kwargs)

    monkeypatch.setattr(publication, "call_tracking", interrupted)
    return error


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["intent", "acknowledgement", "worker", "shutdown"])
def test_mirror_failure_after_publication_keeps_the_result(tmp_path, monkeypatch, failure):
    """Publication, returned winners, and the terminal report agree; sync finishes the mirror."""
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    error = _fail_mirror(monkeypatch, failure)
    reports = []
    if failure == "shutdown":
        with pytest.raises(PhaseSweepShutdown) as caught:
            run_experiment(experiment, terminal_callback=reports.append)
        assert caught.value is error and caught.value.published_result_committed
    else:
        winners = run_experiment(experiment, terminal_callback=reports.append)
        assert set(winners) == {"depth", "rate"}
    [report] = reports
    generation = report.generation_id
    assert report.primary_error is None
    assert set(report.winners) == {"depth", "rate"}
    # Only a worker that may still be running is cleanup evidence.
    assert report.cleanup_confirmed is (failure != "worker")
    assert read_status(experiment)["published_generation_id"] == generation
    assert _recorded_generation(_generation_record_path(experiment, generation)).state == (
        "published"
    )
    counts = publication.delivery_counts(experiment, generation)
    assert (counts.pending, counts.delivered) == {
        # The failed write left the summary run's record unsaved.
        "intent": (1, 3),
        "acknowledgement": (1, 5),
        "worker": (3, 3),
        "shutdown": (3, 3),
    }[failure]
    monkeypatch.setattr(publication, "write_record", session.write_record)
    monkeypatch.setattr(publication, "call_tracking", session.call_tracking)
    assert publication.sync_tracking(experiment, generation) == {"pending": 0, "delivered": 6}
    latest = {request["name"]: request for request in uploads}
    assert latest["winner-depth"]["projection"]["tags"]["phasesweep.winner"] == "true"
    winner_run = latest["winner-depth"]["binding"]["run_id"]
    assert latest["generation"]["projection"]["tags"]["phasesweep.winner.depth"] == winner_run
    if failure == "acknowledgement":
        # The frozen projection MLflow already accepted is resent unchanged.
        resent = [r for r in uploads if r["name"] == "winner-depth"]
        assert resent == [latest["winner-depth"]] * 2


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["append", "rewire"])
def test_rebuilt_winner_references_keep_the_generation_graph(tmp_path, monkeypatch, edit):
    """Sync rebuilds an older generation from its own phase plan and lineage, not today's."""
    config, _uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"
    # Without depth's rate in its grid, the rate phase trains every cell and its winner has its own run.
    config["phases"][1]["search_space"]["optimizer.rate"]["choices"] = [3, 6]
    if edit == "rewire":
        config["phases"][1]["inherits"] = []
    _fail_mirror(monkeypatch, "intent")
    reports = []
    run_experiment(Experiment.model_validate(config), terminal_callback=reports.append)
    generation = reports[0].generation_id
    monkeypatch.setattr(publication, "write_record", session.write_record)
    if edit == "append":
        config["phases"].append(
            {
                "name": "momentum",
                "inherits": ["rate"],
                "n_trials": 1,
                "sampler": {"type": "grid"},
                "search_space": {"optimizer.momentum": {"type": "categorical", "choices": [0.9]}},
            }
        )
    else:
        config["phases"][1]["inherits"] = ["depth"]
    edited = Experiment.model_validate(config)
    if edit == "append":
        # Extending a finished experiment reuses its studies and publishes anew.
        assert list(run_experiment(edited)) == ["depth", "rate", "momentum"]

    assert publication.sync_tracking(edited, generation) == {"pending": 0, "delivered": 7}
    delivery = tracking_root(edited) / generation / "delivery"
    assert sorted(path.name for path in delivery.glob("[!a]*.json")) == [
        "generation.json",
        "winner-depth.json",
        "winner-rate.json",
    ]
    depth_run = read_record(delivery / "winner-depth.json")["binding"]["run_id"]
    rate_tags = read_record(delivery / "winner-rate.json")["projection"]["tags"]
    expected = {"phasesweep.inherits.depth": depth_run} if edit == "append" else {}
    assert {k: v for k, v in rate_tags.items() if "inherits" in k} == expected
    summary_tags = read_record(delivery / "generation.json")["projection"]["tags"]
    assert sorted(summary_tags) == ["phasesweep.winner.depth", "phasesweep.winner.rate"]


@pytest.mark.integration
def test_sync_rebuilds_a_generation_whose_record_a_post_commit_crash_lost(tmp_path, monkeypatch):
    """A controller that dies right after the pointer commit loses neither its proof nor its mirror.

    The first invocation dies before it writes the lifecycle record and before
    the in-process mirror. The pointer alone keeps the generation published, a
    later no-work replay leaves it there and never ends its summary run as a
    killed run's, and ``sync-tracking`` rebuilds its winner and summary uploads.
    """
    from phasesweep.engine.paths import _last_successful_generation_path

    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"  # the replay must find the studies
    experiment = Experiment.model_validate(config)
    pointer_path = _last_successful_generation_path(experiment)

    with monkeypatch.context() as crash:
        lose_record_writes(crash, OSError("controller died after the pointer commit"))
        crash.setattr(publication, "deliver_closeout", lambda *args, **kwargs: None)
        run_experiment(experiment)
    first = yaml.safe_load(pointer_path.read_text())["generation_id"]
    first_delivery = tracking_root(experiment) / first / "delivery"
    intents = ["winner-depth.json", "winner-rate.json", "generation.json"]
    assert not _generation_record_path(experiment, first).exists()
    assert len(list(first_delivery.glob("attempt-*.json"))) == 3
    assert not any((first_delivery / name).exists() for name in intents)
    uploads.clear()  # the attempt uploads are already delivered; only sync's remain to count

    reports = []
    run_experiment(experiment, terminal_callback=reports.append)
    assert not _generation_dir(_experiment_dir(experiment), reports[0].generation_id).exists()
    assert yaml.safe_load(pointer_path.read_text())["generation_id"] == first
    assert not _generation_record_path(experiment, first).exists()
    assert publication._published(experiment, first)

    assert publication.sync_tracking(experiment) == {"pending": 0, "delivered": 6}
    assert all((first_delivery / name).exists() for name in intents)
    assert read_record(first_delivery / "generation.json")["finish"] == "FINISHED"
    assert sorted(request["name"] for request in uploads) == [
        "generation",
        "winner-depth",
        "winner-rate",
    ]


@pytest.mark.integration
def test_scoped_sync_reads_only_its_generations_attempt_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ended generation's sync ignores other bindings and reports its own unreadable intents."""
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["phases"] = config["phases"][:1]
    config["phases"][0].update(n_trials=2, gpu_policy="none", sampler={"type": "random", "seed": 1})
    experiment = Experiment.model_validate(config)
    run_experiment(experiment, generation_id="older")
    run_experiment(experiment, generation_id="newer")
    assert not experiment.persistent

    def loser(generation: str) -> Path:
        """Return the binding of the attempt its generation did not select."""
        winner = read_record(session.delivery_record_path(experiment, generation, "winner-depth"))
        (binding,) = (
            path
            for path in session.attempt_tracking_records(experiment, BINDING_FILE, generation)
            if read_record(path)["attempt_id"] != winner["binding"]["attempt_id"]
        )
        return binding

    # The newer generation holds a record for the older winner, whose tag it cleared, and none
    # for the older loser.
    older_binding = loser("older")
    older_attempt = read_record(older_binding)["attempt_id"]
    broken = session.delivery_record_path(experiment, "older", f"attempt-{older_attempt}")
    write_record(broken, {**read_record(broken), "state": "garbage"})
    with pytest.raises(ValueError, match=f"{broken} is damaged"):
        publication._read_delivery(broken)
    newer_binding = loser("newer")
    name = f"attempt-{read_record(newer_binding)['attempt_id']}"
    selected = session.delivery_record_path(experiment, "newer", name)
    write_record(selected, {**read_record(selected), "state": "pending"})
    uploads.clear()
    assert publication.sync_tracking(experiment, "newer") == {"pending": 0, "delivered": 5}
    assert [request["name"] for request in uploads] == [name]
    assert read_record(selected)["state"] == "delivered"
    assert read_record(broken)["state"] == "garbage"

    older_binding.write_text("{}", encoding="utf-8")
    summary = session.delivery_record_path(experiment, "newer", session.SUMMARY_RECORD)
    write_record(summary, {**read_record(summary), "state": "pending"})
    uploads.clear()

    reopened = Experiment.model_validate(config)
    assert publication.sync_tracking(reopened, "newer") == {"pending": 0, "delivered": 5}
    assert [request["binding"]["generation_id"] for request in uploads] == ["newer"]

    orphan = session.attempt_tracking_dir(_experiment_dir(experiment), "newer", "orphan")
    orphan.mkdir()
    pending = orphan / session.PENDING_ATTEMPT_BINDING_FILE
    pending.write_text("{}", encoding="utf-8")
    counts = publication.delivery_counts(reopened, "newer")
    assert (counts.pending, counts.delivered) == (1, 5)
    with pytest.raises(TrackingSyncRefusedError, match=f"{pending} is damaged"):
        publication.sync_tracking(reopened, "newer")
    assert pending.read_text(encoding="utf-8") == "{}"


def test_scoped_sync_confirms_workers_from_other_generations_before_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier record waits for a later run's worker to clear before its upload can retry."""
    experiment = native_experiment(tmp_path)
    ledger = validate_ledger(experiment)
    claim_ledger(ledger)
    binding = {**mlflow_binding(), "generation_id": "older"}
    record = publication._save_intent(
        experiment,
        "older",
        "attempt-probe",
        binding,
        publication._projection(metrics={}, params={}, tags={}, summary={}),
    )
    write_record(
        session.summary_binding_path(experiment, "newer"),
        {**binding, "generation_id": "newer", "attempt_id": "newer"},
    )
    uploads: list[tuple[str, Path]] = []

    def upload(
        request: Mapping[str, object], *, operation_id: str, directory: Path, **_: object
    ) -> dict[str, object]:
        """Leave the newer run's worker unresolved as it sends the older record."""
        assert request["action"] == "publish"
        assert request["binding"] == binding
        uploads.append((operation_id, directory))
        if directory.parent.parent.name == "newer":
            process.write_attempt_lifecycle(
                directory,
                attempt_id=operation_id,
                state="terminating",
                ended_by="cancelled",
                cleanup_confirmed=False,
            )
            raise ProcessCleanupUncertainError("The upload worker's cleanup is unconfirmed.")
        return {}

    monkeypatch.setattr(worker, "require_mlflow_sdk", lambda: None)
    monkeypatch.setattr(session, "request_operation", upload)
    with pytest.raises(ProcessCleanupUncertainError, match="upload worker's cleanup"):
        publication.deliver_ended_generations(experiment, ledger, "newer", DeliveryTally())
    ((operation_id, directory),) = uploads
    entry = _attempts_dir(experiment) / f"{operation_id}.json"
    with pytest.raises(
        ProcessCleanupUncertainError, match="A tracker worker of run newer: .*cannot be checked"
    ):
        publication.sync_tracking(experiment, "older")
    assert entry.is_file()
    assert uploads == [(operation_id, directory)]
    assert read_record(record)["state"] == "pending"

    process.write_attempt_lifecycle(
        directory,
        attempt_id=operation_id,
        state="exited",
        ended_by="cancelled",
        cleanup_confirmed=True,
        duration_seconds=1.0,
    )
    assert publication.sync_tracking(experiment, "older") == {"pending": 0, "delivered": 1}
    assert not entry.exists()
    assert [path.parent.parent.name for _, path in uploads] == ["newer", "older"]
    assert read_record(record)["state"] == "delivered"
    assert publication.sync_tracking(experiment, "older") == {"pending": 0, "delivered": 1}
    assert len(uploads) == 2


@pytest.mark.integration
def test_an_in_memory_published_generations_late_created_run_is_finished_failed(
    tmp_path, monkeypatch
):
    """A managed run whose creation an outage left unconfirmed, created after its in-memory generation published, is ended FAILED by the sync that binds it: its trainer never launched, and no ledger holds its trial."""
    from phasesweep.tracking.mlflow import OperationOutcomeUnknownError

    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    assert not experiment.persistent
    respond = session.request_operation
    late: dict[str, str] = {}
    appeared = {"late": False}

    def first_attempt_creation(request, **kwargs):
        binding = request.get("binding", {})
        if request["action"] == "create" and binding["phase"] != "generation" and not late:
            late.update(binding, run_id="late-run")
            raise OperationOutcomeUnknownError("response lost")
        if request["action"] == "find":
            found = appeared["late"] and binding["attempt_id"] == late.get("attempt_id")
            return {"found": True, "binding": late} if found else {"found": False}
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", first_attempt_creation)
    reports = []
    run_experiment(experiment, terminal_callback=reports.append)
    generation = reports[0].generation_id
    assert read_status(experiment)["published_generation_id"] == generation
    appeared["late"] = True
    uploads.clear()
    publication.sync_tracking(experiment, generation)
    attempt = session.attempt_tracking_dir(
        _experiment_dir(experiment), generation, late["attempt_id"]
    )
    assert session.read_binding(attempt)["run_id"] == "late-run"
    assert [r["finish"] for r in uploads if r["binding"]["run_id"] == "late-run"] == ["FAILED"]
    assert publication.delivery_counts(experiment, generation).pending == 0


@pytest.mark.integration
@pytest.mark.parametrize("in_flight", [True, False], ids=["in-flight", "between-trials"])
@pytest.mark.parametrize("caller", ["own-run", "next-run", "recover-run", "sync-tracking"])
def test_a_killed_runs_summary_run_is_finished_by_recovery_never_by_itself(
    tmp_path, monkeypatch, caller, in_flight
):
    """A run killed outright leaves its summary run open until the next run, recover-run or sync-tracking handles it.

    It ends KILLED, as its run recorded no failure, and is sent once, whether the run was
    killed with its trials in flight or between them, with no trial left to settle. A run's
    delivery of ended generations never finishes that run's own summary run, which its terminal
    delivery owns, and a dry run writes and sends nothing.
    """
    experiment, uploads, _attempts = killed_sweep(
        tmp_path, monkeypatch, n_jobs=1, in_flight=in_flight
    )
    [generation] = [path.name for path in tracking_root(experiment).iterdir() if path.is_dir()]
    record = tracking_root(experiment) / generation / "delivery" / "generation.json"
    ledger = validate_ledger(experiment)
    uploads.clear()
    if caller == "own-run":
        publication.deliver_ended_generations(experiment, ledger, generation, DeliveryTally())
        assert not record.exists()
        assert uploads == []
        return
    if caller == "next-run":
        tree = sorted(tracking_root(experiment).rglob("*"))
        run_experiment(experiment, dry_run=True)
        assert (sorted(tracking_root(experiment).rglob("*")), uploads) == (tree, [])
        reports = []
        run_experiment(experiment, terminal_callback=reports.append)
        # The run publishes whether or not it reruns a trial, so its summary run is finished.
        own = (reports[0].generation_id, "FINISHED")
        assert sorted(generation_finish_statuses(uploads)) == sorted([(generation, "KILLED"), own])
        uploads.clear()
        run_experiment(experiment)
        assert uploads == []
    else:
        if caller == "recover-run":
            publication.deliver_ended_generations(
                experiment, ledger, generation, DeliveryTally(), recovering=True
            )
            assert generation_finish_statuses(uploads) == [(generation, "KILLED")]
            assert publication.delivery_counts(experiment).pending == 0
        else:
            # A finished attempt's accepted outcome was delivered before the kill.
            delivered = 1 if in_flight else 2
            assert publication.sync_tracking(experiment) == {"delivered": delivered, "pending": 0}
        publication.sync_tracking(experiment)
        assert generation_finish_statuses(uploads) == [(generation, "KILLED")]
    assert read_record(record)["projection"]["summary"]["error_class"] is None


@pytest.mark.parametrize(
    ("storage", "recorded", "finish"),
    [
        (None, None, "KILLED"),
        (None, "failed", "FAILED"),
        (None, "published", "FAILED"),
        ("journal", None, None),
    ],
    ids=["in-memory-killed", "in-memory-failed", "in-memory-published", "persistent"],
)
def test_only_an_in_memory_generation_ends_an_attempt_its_ledger_lost(
    tmp_path, storage, recorded, finish
):
    """A bound attempt the ledger does not hold ends with its ended generation's status only without persistent storage.

    It ends KILLED, or with the status the generation's recorded failure maps to. A published
    generation's attempt, bound after its trials ended their runs, never launched and ends FAILED.
    With persistent storage a missing trial stays unresolved.
    """
    from phasesweep.engine.generation import _write_generation_state

    journal = f"journal:///{tmp_path}/study.journal"
    experiment = native_experiment(tmp_path, storage=journal if storage else None)
    ledger = claim_ledger(validate_ledger(experiment))
    generation = "a" * 32
    if recorded is not None:
        _write_generation_state(
            experiment,
            generation_id=generation,
            state=recorded,
            from_phase=None,
            publish_current=False,
            error_class="RuntimeError" if recorded == "failed" else None,
        )
    write_record(
        tracking_root(experiment) / generation / "generation-binding.json",
        {**mlflow_binding(), "phase": "generation", "attempt_id": generation},
    )
    attempt = "1" * 32
    directory = session.attempt_tracking_dir(_experiment_dir(experiment), generation, attempt)
    binding = {
        **mlflow_binding(),
        "phase": "depth",
        "generation_id": generation,
        "attempt_id": attempt,
    }
    write_record(directory / BINDING_FILE, binding)

    recorded = {generation: publication._generation_publication_record(experiment, generation)}
    publication._rebuild_attempt_intents(
        experiment, ledger, [generation], unresolved={}, recorded=recorded
    )

    record = tracking_root(experiment) / generation / "delivery" / f"attempt-{attempt}.json"
    assert (read_record(record)["finish"] if record.exists() else None) == finish


def _tree_listing(root):
    """List every entry below ``root`` with its size and modification time."""
    return {
        path.relative_to(root).as_posix(): (path.lstat().st_size, path.lstat().st_mtime_ns)
        for path in [root, *sorted(root.rglob("*"))]
    }


@pytest.mark.integration
def test_sync_refuses_a_tree_of_another_format_as_run_does_and_writes_nothing(
    tmp_path, monkeypatch
):
    """sync-tracking checks the artifact-root binding under its lock before it writes anything."""
    from phasesweep.engine.errors import ArtifactRootConflictError
    from phasesweep.engine.paths import _artifact_root_binding_path

    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"
    experiment = Experiment.model_validate(config)
    deliver = publication.call_tracking

    def offline(*args, **kwargs):
        raise OSError("tracking server offline")

    monkeypatch.setattr(publication, "call_tracking", offline)
    run_experiment(experiment)
    counts = publication.delivery_counts(experiment)
    assert (counts.pending, counts.delivered) == (6, 0)
    binding_path = _artifact_root_binding_path(experiment)
    current = binding_path.read_text()
    binding = json.loads(current)
    binding["schema_version"] -= 1
    binding_path.write_text(json.dumps(binding) + "\n")
    monkeypatch.setattr(publication, "call_tracking", deliver)
    journal = tmp_path / "study.journal"
    before = (_tree_listing(_experiment_dir(experiment)), journal.read_bytes())

    with pytest.raises(ArtifactRootConflictError) as run_refusal:
        run_experiment(experiment)
    uploads.clear()
    with pytest.raises(ArtifactRootConflictError) as sync_refusal:
        publication.sync_tracking(experiment)
    assert str(sync_refusal.value) == str(run_refusal.value)
    assert "this PhaseSweep reads format" in str(sync_refusal.value)
    assert uploads == []
    assert (_tree_listing(_experiment_dir(experiment)), journal.read_bytes()) == before

    # Restoring the binding lets the next sync deliver every pending upload.
    binding_path.write_text(current)
    assert publication.sync_tracking(experiment) == {"pending": 0, "delivered": 6}
    assert len(uploads) == 6
