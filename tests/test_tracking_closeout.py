"""Run closeout distinguishes accepted incomplete results and pending MLflow delivery, and delivers what earlier runs left pending."""

from __future__ import annotations

import logging
import math
import os
import re
import shlex
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from optuna.trial import TrialState

from phasesweep.config.models import Experiment
from phasesweep.engine import run as run_module
from phasesweep.engine.errors import (
    PhaseTimeoutError,
    StudyFingerprintMismatchError,
    TrackingSyncRefusedError,
    TrackingTargetUnavailableError,
)
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import read_status
from phasesweep.engine.run import TerminalReport, run_experiment
from phasesweep.engine.selection import NoFeasibleTrialError
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    TRIAL_OUTCOME_ATTR,
    _trial_interrupted,
)
from phasesweep.errors import (
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    UnsafeProcessCleanupError,
)
from phasesweep.next_steps import sync_stopped_text
from phasesweep.runtime import shutdown
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.runtime.shutdown import (
    PhaseSweepShutdown,
    ShutdownCleanupReport,
    ShutdownLaunchRefusedError,
)
from phasesweep.runtime.terminal import REPORT_LOGGER, ReportBlock
from phasesweep.tracking import mlflow as worker
from phasesweep.tracking import publication, session
from phasesweep.tracking.mlflow import (
    OperationOutcomeUnknownError,
    OperationRejectedError,
    OperationUnavailableError,
)
from phasesweep.tracking.session import SYNC_TRACKING_STEP, read_record, tracking_root
from tests.conftest import (
    addressed_phase_study,
    invoke_cli_boundary,
    make_experiment,
    write_experiment_config,
)
from tests.tracking_helpers import (
    RunnerKilled,
    _sent,
    _summaries,
    attempt_identity,
    hang_uploads_until_killed,
    killed_sweep,
    leak_tracking_worker,
    mlflow_run,
    native_experiment,
    remote_mlflow_example,
    resolve_creations,
    signal_when_uploads_start,
)

_PENDING_STEP = f"results are saved locally. Send them with {SYNC_TRACKING_STEP}."
_ONE_PENDING_STEP = _PENDING_STEP.replace("Send them", "Send it")
_REFUSAL = "its cause is in its warning above."


@pytest.mark.integration
@pytest.mark.parametrize(
    "failure",
    [OperationRejectedError("RESOURCE_DOES_NOT_EXIST"), OperationUnavailableError("unreachable")],
    ids=["rejected", "no-answer"],
)
def test_pending_mlflow_uploads_get_final_closeout_without_failing_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: Exception,
) -> None:
    """The final warning names pending delivery while the committed result remains successful.

    Each trial's upload fails as it ends, whether MLflow rejects it or gives no answer, and
    neither failure reaches the trial or the run. Records MLflow refused at closeout are counted
    in the final warning, which says what keeps them pending.
    """
    config, _uploads = remote_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)

    def outage(*_args: object, **_kwargs: object) -> JsonObject:
        raise failure

    monkeypatch.setattr(publication, "call_tracking", outage)
    caplog.set_level(logging.INFO)
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, terminal_callback=reports.append)
    [report] = reports
    assert set(winners) == {"depth", "rate"}
    assert report.primary_error is None
    assert read_status(experiment)["published_generation_id"] == report.generation_id
    counts = publication.delivery_counts(experiment, report.generation_id)
    assert (counts.pending, counts.delivered) == (7, 0)

    records = [record for record in caplog.records if record.name == publication.__name__]
    final = records[-1]
    assert final.levelno == logging.WARNING
    message = final.getMessage()
    refused = (
        " MLflow refused 7 records; each cause is in its warning above."
        if isinstance(failure, OperationRejectedError)
        and not isinstance(failure, OperationUnavailableError)
        else ""
    )
    assert message == f"MLflow: 7 records pending; {_PENDING_STEP}{refused}"
    assert message in (_experiment_dir(experiment) / "run.log").read_text()


class _Interrupted(NamedTuple):
    """A sweep stopped by a shutdown that left its MLflow outcomes pending."""

    experiment: Experiment
    uploads: list[JsonObject]
    generation: str

    @property
    def summary(self) -> Path:
        """Return the interrupted generation's summary-run delivery record."""
        return tracking_root(self.experiment) / self.generation / "delivery" / "generation.json"

    def summaries(self) -> list[object]:
        """Return the finish status of each upload of the interrupted generation's summary run."""
        finishes: list[object] = []
        for request in self.uploads:
            projection = request["projection"]
            summary = projection.get("summary") if isinstance(projection, dict) else None
            if (
                request["name"] == "generation"
                and isinstance(summary, dict)
                and summary.get("generation_id") == self.generation
            ):
                finishes.append(request["finish"])
        return finishes


def _interrupted_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, persistent: bool
) -> _Interrupted:
    """Stop the native example the way a Ctrl-C during its first upload does.

    The shutdown arrives while trial 0's accepted outcome is being sent, and every upload after
    it is refused as a worker launch is while a shutdown is serviced. The run saves its records,
    the trial's accepted outcome and its summary run's KILLED end, and sends neither, so its
    summary run stays RUNNING.

    :param bool persistent: Record the trials in a journal; ``False`` keeps them in memory.
    :return _Interrupted: The experiment, the upload log and the interrupted generation.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    if persistent:
        config["storage"] = f"journal:///{tmp_path}/study.journal"
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    interrupted: list[int] = []

    def ctrl_c_at_first_upload(request: dict[str, object], **kwargs: object) -> JsonObject:
        if request["action"] == "publish":
            if interrupted:
                raise ShutdownLaunchRefusedError(interrupted[0])
            interrupted.append(signal.SIGINT)
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        return respond(request, **kwargs)

    reports: list[TerminalReport] = []
    with monkeypatch.context() as patch:
        patch.setattr(session, "request_operation", ctrl_c_at_first_upload)
        patch.setattr(worker, "request_operation", ctrl_c_at_first_upload)
        with pytest.raises(PhaseSweepShutdown):
            run_experiment(experiment, terminal_callback=reports.append)
    assert uploads == []
    return _Interrupted(experiment, uploads, reports[0].generation_id)


def _listing(root: Path) -> dict[str, tuple[int, int]]:
    """Map every entry below ``root`` to its size and modification time."""
    return {
        path.relative_to(root).as_posix(): (path.lstat().st_size, path.lstat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
    }


def _kill_at_summary_creation(monkeypatch: pytest.MonkeyPatch, experiment: Experiment) -> Path:
    """Run ``experiment`` as a run killed outright while it creates its summary run.

    The creation is left unconfirmed and no closeout runs, as with ``killed_sweep``.

    :param pytest.MonkeyPatch monkeypatch: Replaces the request function for this run only.
    :param Experiment experiment: The experiment to start and kill.
    :return Path: The creation record the killed run left pending.
    """
    respond = session.request_operation

    def killed_at_summary_creation(request: dict[str, object], **kwargs: object) -> JsonObject:
        if request["action"] == "create":
            raise RunnerKilled()
        return respond(request, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(session, "request_operation", killed_at_summary_creation)
        patch.setattr(publication, "deliver_closeout", lambda *args, **kwargs: None)
        with pytest.raises(RunnerKilled):
            run_experiment(experiment)
    [intent] = session.pending_creation_records(experiment)
    return intent


@pytest.mark.integration
@pytest.mark.parametrize("persistent", [True, False], ids=["journal", "in-memory"])
def test_the_next_run_delivers_an_interrupted_runs_pending_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    persistent: bool,
) -> None:
    """The next run sends what an interrupted earlier run saved before its own first trial, each record once.

    A dry run writes and sends nothing. The next real run, right after its target check, says
    on the console how many records it is sending and ends the earlier summary run KILLED once,
    before its first trial's outcome goes out; its closeout sends only its own records, and its
    closing line counts the earlier ones. Nothing is left for sync-tracking, whose pass then
    sends and says nothing.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=persistent)
    experiment = sweep.experiment
    summary = read_record(sweep.summary)
    assert (summary["state"], summary["finish"]) == ("pending", "KILLED")
    counts = publication.delivery_counts(experiment)
    assert (counts.pending, counts.delivered) == (2, 0)
    tree = _listing(tracking_root(experiment))

    run_experiment(experiment, dry_run=True)
    assert (_listing(tracking_root(experiment)), sweep.uploads) == (tree, [])

    caplog.set_level(logging.INFO)
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, terminal_callback=reports.append)

    assert set(winners) == {"depth", "rate"}
    assert reports[0].primary_error is None
    assert sweep.summaries() == ["KILLED"]
    assert read_record(sweep.summary)["state"] == "delivered"
    sent = [(request["binding"]["generation_id"], request["name"]) for request in sweep.uploads]
    # The earlier run's trial outcome and its summary run's end, before any trial of this run.
    assert sent[:2] == [(sweep.generation, sent[0][1]), (sweep.generation, "generation")]
    assert sent[0][1].startswith("attempt-")
    assert (reports[0].generation_id, sent[2][1]) == sent[2]
    report = [r.getMessage() for r in caplog.records if r.name == REPORT_LOGGER]
    sending = [line for line in report if line.startswith("MLflow: sending")]
    assert sending[0] == "MLflow: sending 2 records left pending by earlier runs."
    assert len(sending) == 2 and re.fullmatch(r"MLflow: sending \d+ records?\.", sending[1])
    assert report.index(sending[1]) < report.index(
        "MLflow: delivered 2 records left pending by earlier runs."
    )
    # Report blocks, so the console wraps them to the terminal.
    blocks = [
        r.msg
        for r in caplog.records
        if r.name == REPORT_LOGGER and r.getMessage().startswith("MLflow: ")
    ]
    assert len(blocks) == 3 and all(isinstance(block, ReportBlock) for block in blocks)
    assert publication.delivery_counts(experiment).pending == 0
    sweep.uploads.clear()
    caplog.clear()
    publication.sync_tracking(experiment)
    assert sweep.uploads == []
    assert "MLflow: sending" not in caplog.text


@pytest.mark.integration
def test_the_pass_before_the_first_trial_leaves_the_phase_its_whole_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow pass over an earlier run's records spends none of the phase's timeout.

    The two records the interrupted run left take longer to send than the depth phase's
    ``timeout_seconds_per_phase``; the phase's budget starts once the pass ends, so its trial
    runs and the sweep publishes.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    phases = [
        phase.model_copy(update={"timeout_seconds_per_phase": 4.0})
        if phase.name == "depth"
        else phase
        for phase in sweep.experiment.phases
    ]
    experiment = sweep.experiment.model_copy(update={"phases": phases})
    respond = session.request_operation

    def slow_for_earlier_records(request: dict[str, object], **kwargs: object) -> JsonObject:
        binding = request.get("binding")
        if (
            request["action"] == "publish"
            and isinstance(binding, dict)
            and binding["generation_id"] == sweep.generation
        ):
            time.sleep(2.5)
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", slow_for_earlier_records)
    monkeypatch.setattr(worker, "request_operation", slow_for_earlier_records)

    assert set(run_experiment(experiment)) == {"depth", "rate"}
    assert sweep.summaries() == ["KILLED"]


@pytest.mark.integration
def test_the_pass_before_the_first_trial_never_outlasts_the_run_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tracker silent during the pass before the first trial is given up on at the run deadline.

    The upload gets ``timeout_seconds_per_run``'s deadline rather than ``mlflow.timeout_seconds``,
    so the run stops on its own guard before any trial, and its closeout sends the record once
    the tracker answers.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    assert sweep.experiment.mlflow is not None
    experiment = sweep.experiment.model_copy(
        update={
            "timeout_seconds_per_run": 3.0,
            "mlflow": sweep.experiment.mlflow.model_copy(update={"timeout_seconds": 60.0}),
        }
    )
    respond = session.request_operation
    deadlines: list[float] = []

    def silent_once(request: dict[str, object], *, deadline: float, **kwargs: object) -> JsonObject:
        if request["action"] == "publish" and not deadlines:
            deadlines.append(deadline)
            time.sleep(max(0.0, deadline - time.monotonic()))
            raise TimeoutError("MLflow operation exceeded its deadline.")
        return respond(request, deadline=deadline, **kwargs)

    monkeypatch.setattr(session, "request_operation", silent_once)
    monkeypatch.setattr(worker, "request_operation", silent_once)
    started = time.monotonic()

    with pytest.raises(PhaseTimeoutError, match="Run wallclock deadline reached before phase"):
        run_experiment(experiment)

    # The run's deadline, set as it started, rather than one 60 s after the upload began.
    assert len(deadlines) == 1 and deadlines[0] - started < 5.0
    assert sweep.summaries() == ["KILLED"]


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["trial", "target-check", "early-pass", "closeout"])
def test_a_shutdown_requests_nothing_more_and_still_counts_what_stays_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    moment: str,
) -> None:
    """A Ctrl-C stops MLflow delivery without blaming MLflow, and the closing line counts what stays pending.

    The shutdown arrives during a trial's upload; during the next run's target check while an
    earlier run's records are pending; after the first record of the pass that follows that
    check, before any trial; or after the first record of that run's closeout. No request
    follows it, no line says MLflow did not answer or was not ready, the closing lines count
    the earlier records the run delivered, and the closing line counts every pending record,
    the earlier run's in parentheses.
    """
    caplog.set_level(logging.INFO)
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    pending, earlier = 2, 0
    if moment != "trial":
        caplog.clear()
        respond = session.request_operation
        closing: list[bool] = []
        publishes: list[str] = []
        closeout_requests: list[str] = []
        after: list[str] = []

        def ctrl_c(request: dict[str, object], **kwargs: object) -> JsonObject:
            if shutdown.servicing_shutdown_signal() is not None:
                # What the supervisor does to every launch while the shutdown is serviced.
                after.append(str(request["action"]))
                raise ShutdownLaunchRefusedError(signal.SIGINT)
            if request["action"] == "publish":
                publishes.append(str(request["name"]))
            if closing:
                closeout_requests.append(str(request["action"]))
            if (
                (moment == "target-check" and request["action"] == "resolve")
                or (moment == "early-pass" and len(publishes) == 2)
                or (moment == "closeout" and len(closeout_requests) == 2)
            ):
                monkeypatch.setattr(shutdown, "_servicing_signum", signal.SIGINT)
                report = ShutdownCleanupReport(signal.SIGINT, True, ())
                raise PhaseSweepShutdown(signal.SIGINT, report)
            return respond(request, **kwargs)

        close = publication.deliver_closeout

        def closeout(*args: object, **kwargs: object) -> None:
            closing.append(True)
            close(*args, **kwargs)

        monkeypatch.setattr(session, "request_operation", ctrl_c)
        monkeypatch.setattr(worker, "request_operation", ctrl_c)
        monkeypatch.setattr(publication, "deliver_closeout", closeout)
        reports: list[TerminalReport] = []
        with pytest.raises(PhaseSweepShutdown):
            run_experiment(sweep.experiment, terminal_callback=reports.append)
        assert (closing, after) == ([True], [])
        earlier = {"target-check": 2, "early-pass": 1, "closeout": 0}[moment]
        pending = publication.delivery_counts(sweep.experiment).pending
        own = publication.delivery_counts(sweep.experiment, reports[0].generation_id).pending
        assert pending == earlier + own
        # Only a run whose target check bound its summary run saves its own records.
        assert (own > 0) is (moment != "target-check")
        delivered = {
            "target-check": None,
            "early-pass": "MLflow: delivered 1 record left pending by earlier runs.",
            "closeout": "MLflow: delivered 2 records left pending by earlier runs.",
        }[moment]
        lines = [r.getMessage() for r in caplog.records if r.name == REPORT_LOGGER]
        assert [line for line in lines if line.startswith("MLflow: delivered")] == (
            [delivered] if delivered else []
        )
    assert "did not answer" not in caplog.text
    assert "is not ready" not in caplog.text
    assert "launch refused" not in caplog.text
    in_parentheses = f" ({earlier} from earlier runs)" if earlier else ""
    assert pending > 1
    assert f"MLflow: {pending} records pending{in_parentheses}; {_PENDING_STEP}" in caplog.text


@pytest.mark.integration
@pytest.mark.signals_own_pid
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_ctrl_c_while_trials_upload_stops_delivery_without_blaming_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, n_jobs: int
) -> None:
    """A real SIGINT while each trial's outcome is uploading stops MLflow delivery quietly.

    The shutdown handler kills every upload worker in flight. On the main thread the shutdown
    raises out of the upload; on each parallel trial's worker thread the killed upload ends its
    pass. No request follows, no line blames MLflow, and the closing line counts every record
    left pending: each trial's accepted outcome and the summary run's KILLED end.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"
    config["phases"] = config["phases"][:1]
    # With one job the signal arrives during the first trial's upload, so the second never runs.
    config["phases"][0].update(n_jobs=n_jobs, allow_no_gpu_isolation=True)
    experiment = Experiment.model_validate(config)
    requests: list[str] = []

    hang_uploads_until_killed(monkeypatch, requests)
    caplog.set_level(logging.INFO)
    sender = signal_when_uploads_start(requests, signal.SIGINT, count=n_jobs)
    with pytest.raises(PhaseSweepShutdown):
        run_experiment(experiment)
    sender.join(timeout=5.0)

    stopping = "1 MLflow request" if n_jobs == 1 else f"{n_jobs} MLflow requests"
    assert f"Interrupted (SIGINT): no trial is running; stopping {stopping}." in caplog.text
    assert sorted(requests) == sorted({name for name in requests if name.startswith("attempt-")})
    assert (len(requests), uploads) == (n_jobs, [])
    counts = publication.delivery_counts(experiment)
    assert (counts.pending, counts.delivered) == (n_jobs + 1, 0)
    for blame in ("did not answer", "is not ready", "launch refused", "is pending ("):
        assert blame not in caplog.text
    assert f"MLflow: {n_jobs + 1} records pending; {_PENDING_STEP}" in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize("creation", [False, True], ids=["uploads", "creation-and-uploads"])
@pytest.mark.parametrize("failure", ["outage", "rejection"])
@pytest.mark.parametrize("ending", ["normal", "failed"])
def test_each_delivery_pass_sends_earlier_records_first_and_stops_at_the_first_unanswered_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ending: str,
    failure: str,
    creation: bool,
) -> None:
    """A run sends what earlier runs left after its target check and at closeout, and one unanswered request ends a pass.

    The pass after the target check sends the earlier run's records before any trial, its
    summary record last of them, so MLflow never shows this run's result before the outcomes an
    earlier run left; the closeout sends what is still pending before the run's own records. An
    outage costs each pass one request, the search for an earlier creation intent when one is
    pending and otherwise the earlier run's first record, and one warning; the run trains on
    between them, and every record stays pending, the run's own too. The run keeps its
    outcome, its winners or its own error, whether it ended normally or failed after checking
    its target. A rejection of one earlier record, after an answered search, is a verdict on
    that record alone, so every other record is still sent, and the closing line counts the
    record once though both passes met the refusal.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    respond = session.request_operation
    intents: list[Path] = []
    if creation:
        intents = [_kill_at_summary_creation(monkeypatch, sweep.experiment)]
        assert sweep.uploads == []
    closing: list[bool] = []
    delivering: list[bool] = []
    requested: list[list[str]] = []
    rejected: list[str] = []
    sent: list[list[tuple[str, str]]] = []

    def failing(request: dict[str, object], **kwargs: object) -> JsonObject:
        if delivering:
            name = str(request.get("name", request["action"]))
            requested[-1].append(name)
            if failure == "outage":
                raise OperationUnavailableError("tracking server unreachable")
            if name == "find":
                return {"found": False}
            if name.startswith("attempt-") and name == (rejected or [name])[0]:
                rejected.append(name)
                raise OperationRejectedError("RESOURCE_DOES_NOT_EXIST: run was deleted")
        return respond(request, **kwargs)

    close = publication.deliver_closeout
    deliver_pass = publication.deliver_ended_generations
    call = publication.call_tracking

    def closeout(*args: object, **kwargs: object) -> None:
        closing.append(True)
        close(*args, **kwargs)

    def delivery_pass(*args: object, **kwargs: object) -> None:
        delivering.append(True)
        requested.append([])
        sent.append([])
        try:
            deliver_pass(*args, **kwargs)
        finally:
            delivering.clear()

    read_delivery = publication._read_delivery
    read: list[Path] = []

    def reading(path: Path) -> object:
        read.append(path)
        return read_delivery(path)

    def recording(experiment, generation_id, action, *args, **kwargs):
        # A record is sent right after it is read.
        if delivering and action["action"] == "publish":
            sent[-1].append((read[-1].parent.parent.name, read[-1].stem))
        return call(experiment, generation_id, action, *args, **kwargs)

    monkeypatch.setattr(session, "request_operation", failing)
    monkeypatch.setattr(worker, "request_operation", failing)
    monkeypatch.setattr(publication, "deliver_closeout", closeout)
    monkeypatch.setattr(publication, "deliver_ended_generations", delivery_pass)
    monkeypatch.setattr(publication, "_read_delivery", reading)
    monkeypatch.setattr(publication, "call_tracking", recording)
    lost = RuntimeError("trainer host lost")
    if ending == "failed":
        run_phase = run_module._run_phase
        phases: list[str] = []

        def second_phase_fails(*args: object, **kwargs: object) -> object:
            # The first phase checked the target and bound the run's summary run.
            if phases:
                raise lost
            phases.append("depth")
            return run_phase(*args, **kwargs)

        monkeypatch.setattr(run_module, "_run_phase", second_phase_fails)
    caplog.set_level(logging.INFO)
    caplog.clear()
    reports: list[TerminalReport] = []

    if ending == "failed":
        with pytest.raises(RuntimeError) as caught:
            run_experiment(sweep.experiment, terminal_callback=reports.append)
        assert caught.value is lost
        assert reports[0].primary_error is lost
    else:
        winners = run_experiment(sweep.experiment, terminal_callback=reports.append)
        assert set(winners) == {"depth", "rate"}
        assert reports[0].primary_error is None
        assert read_status(sweep.experiment)["published_generation_id"] == reports[0].generation_id
    own = reports[0].generation_id
    own_pending = publication.delivery_counts(sweep.experiment, own).pending
    assert closing == [True]
    assert len(intents) == creation
    assert all(intent.exists() for intent in intents)
    searched = ["find"] if creation else []
    # The pass after the target check, then the closeout's.
    assert len(requested) == len(sent) == 2
    if failure == "outage":
        for requests, sends in zip(requested, sent, strict=True):
            [request] = requests
            assert request == "find" if creation else request.startswith("attempt-")
            assert sends == ([] if creation else [(sweep.generation, request)])
        assert read_record(sweep.summary)["state"] == "pending"
        assert own_pending > 0
        assert caplog.text.count("MLflow did not answer") == 2
        earlier = 2 + len(intents)
        creations = " and 1 unconfirmed run creation" if creation else ""
        assert (
            f"MLflow: {2 + own_pending} records{creations} pending ({earlier} from earlier runs); "
            f"{_PENDING_STEP}" in caplog.text
        )
        assert "MLflow: delivered" not in caplog.text
    else:
        early, closeout_pass = sent
        assert [requests[: len(searched)] for requests in requested] == [searched, searched]
        attempt = rejected[0]
        assert rejected == [attempt, attempt]
        assert early == [(sweep.generation, attempt), (sweep.generation, "generation")]
        assert closeout_pass[0] == (sweep.generation, attempt)
        assert closeout_pass[1:] and {generation for generation, _ in closeout_pass[1:]} == {own}
        assert closeout_pass[-1] == (own, "generation")
        assert sweep.summaries() == ["KILLED"]
        assert own_pending == 0
        assert "MLflow: delivered 1 record left pending by earlier runs." in caplog.text
        pending = 1 + len(intents)
        # The search answered that no run carries the identity yet, inside the creation window.
        creations = " and 1 unconfirmed run creation" if creation else ""
        step = _PENDING_STEP if creation else _ONE_PENDING_STEP
        assert (
            f"MLflow: 1 record{creations} pending ({pending} from earlier runs); {step} "
            f"MLflow refused 1 record; {_REFUSAL}" in caplog.text
        )
        assert (
            f"MLflow: attempt record {attempt} of generation {sweep.generation} is pending "
            "(RESOURCE_DOES_NOT_EXIST: run was deleted)." in caplog.text
        )


@pytest.mark.integration
def test_the_closing_lines_account_for_every_creation_and_record_the_sending_lines_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A closeout counts run creations apart from records, and its closing line adds them up.

    An interrupted run left its trial's outcome and its summary run's end pending, and a run
    killed while creating its summary run left that creation unconfirmed. The closeout first
    says it is checking that creation; the search binds the run, so the killed run's summary
    record is rebuilt and sent in the same pass, counted in the sending line that follows the
    search. The closing line names the creation settled and every record delivered.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    respond = session.request_operation
    intent = _kill_at_summary_creation(monkeypatch, sweep.experiment)
    killed = intent.parent.name

    def late_run(request: dict[str, object], **kwargs: object) -> JsonObject:
        if request["action"] == "find":
            binding = request["binding"]
            assert isinstance(binding, dict)
            return {"found": True, "binding": {**binding, "run_id": "late-run"}}
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", late_run)
    monkeypatch.setattr(worker, "request_operation", late_run)
    caplog.set_level(logging.INFO)
    caplog.clear()
    publication.deliver_closeout(sweep.experiment, validate_ledger(sweep.experiment), "f" * 32)

    assert [r.getMessage() for r in caplog.records if r.name == REPORT_LOGGER] == [
        "MLflow: checking 1 unconfirmed run creation left by earlier runs.",
        "MLflow: sending 3 records left pending by earlier runs.",
        "MLflow: delivered 3 records and settled 1 unconfirmed run creation left pending by "
        "earlier runs.",
    ]
    assert not intent.exists()
    killed_summaries = [
        request["finish"]
        for request in sweep.uploads
        if request["name"] == "generation" and request["binding"]["generation_id"] == killed
    ]
    assert killed_summaries == ["KILLED"]
    assert sweep.summaries() == ["KILLED"]
    assert publication.delivery_counts(sweep.experiment).pending == 0
    assert "pending;" not in caplog.text


@pytest.mark.integration
def test_an_unconfirmed_worker_of_the_early_pass_still_ends_the_run_with_its_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A worker the pass after the target check leaves unconfirmed stops the run, which still counts.

    Nothing more is requested once cleanup is uncertain, but the closing count is a local read,
    so it names what stays pending, the earlier run's records included, and the run's own
    summary run, whose record its uncertain cleanup kept it from saving.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    leaked = leak_tracking_worker(monkeypatch, action="publish")
    caplog.set_level(logging.INFO)

    with pytest.raises(ProcessCleanupUncertainError):
        run_experiment(sweep.experiment)

    assert leaked and sweep.uploads == []
    assert f"MLflow: 3 records pending (2 from earlier runs); {_PENDING_STEP}" in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize(
    "bad_state", [None, "refused", [], {}], ids=["no-source", "unknown-state", "list", "object"]
)
def test_a_malformed_earlier_record_costs_a_warning_naming_it_and_the_run_trains_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    bad_state: JsonValue,
) -> None:
    """An earlier run's record that lost its target, or holds an unknown state, is refused by name.

    Both delivery passes warn naming the record's file and send nothing of the earlier run, the
    record is left as it is rather than sent and rewritten, and the run trains and publishes.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    [attempt] = sweep.summary.parent.glob("attempt-*.json")
    record = read_record(attempt)
    damaged = (
        {key: value for key, value in record.items() if key != "source"}
        if bad_state is None
        else {**record, "state": bad_state}
    )
    session.write_record(attempt, damaged)
    caplog.set_level(logging.INFO)
    reports: list[TerminalReport] = []

    winners = run_experiment(sweep.experiment, terminal_callback=reports.append)

    assert set(winners) == {"depth", "rate"}
    assert reports[0].primary_error is None
    assert read_record(attempt) == damaged
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "were not all sent" in r.getMessage()
    ]
    assert len(warnings) == 2 and all(str(attempt) in warning for warning in warnings)
    assert sweep.generation not in {
        request["binding"]["generation_id"] for request in sweep.uploads
    }


@pytest.mark.integration
def test_a_run_refused_before_its_target_check_never_waits_on_the_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A run that fails before checking its target makes no MLflow request for earlier records.

    Earlier records stay pending and are counted, so a refusal is reported at once rather
    than after a down tracker's timeout; the next run that checks its target sends them.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    experiment = sweep.experiment
    changed = experiment.model_copy(update={"env": {**experiment.env, "EXTRA_FLAG": "1"}})

    requests: list[object] = []

    def no_request(request: dict[str, object], **kwargs: object) -> JsonObject:
        # A raise from here is swallowed by the closeout, so the request is recorded instead.
        requests.append(request["action"])
        raise OperationUnavailableError("tracking server unreachable")

    caplog.set_level(logging.INFO)
    with monkeypatch.context() as patch:
        patch.setattr(session, "request_operation", no_request)
        patch.setattr(worker, "request_operation", no_request)
        # The trainer environment is part of the kept trial's cohort, so the changed config is
        # refused before it allocates anything or checks its target.
        with pytest.raises(StudyFingerprintMismatchError):
            run_experiment(changed)

    assert requests == []
    assert read_record(sweep.summary)["state"] == "pending"
    assert "MLflow: sending" not in caplog.text
    assert f"MLflow: 2 records pending (2 from earlier runs); {_PENDING_STEP}" in caplog.text
    run_experiment(experiment)
    assert sweep.summaries() == ["KILLED"]


@pytest.mark.integration
def test_a_pass_whose_target_resolve_gets_no_answer_never_says_it_is_sending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pass that resolves the target first, as a replay's closeout does, reports sending only once it answered.

    With the tracker silent, the resolve's warning is the pass's only line and nothing is sent.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)

    def silent(request: dict[str, object], **kwargs: object) -> JsonObject:
        raise TimeoutError("MLflow operation exceeded its deadline.")

    monkeypatch.setattr(session, "request_operation", silent)
    monkeypatch.setattr(worker, "request_operation", silent)
    caplog.set_level(logging.INFO)
    caplog.clear()
    tally = session.DeliveryTally()

    # A generation that bound no summary run made no target check of its own.
    publication.deliver_ended_generations(
        sweep.experiment, validate_ledger(sweep.experiment), "f" * 32, tally
    )

    assert not tally.sending
    assert [r.getMessage() for r in caplog.records if r.name == REPORT_LOGGER] == []
    assert "did not answer within timeout_seconds" in caplog.text
    assert publication.delivery_counts(sweep.experiment).pending == 2


@pytest.mark.integration
@pytest.mark.parametrize("refused", ["record", "creation"])
def test_a_run_warns_once_about_what_mlflow_refuses_in_both_its_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refused: str,
) -> None:
    """An earlier run's record or creation search MLflow refuses in both of a run's passes is warned about once.

    The pass after the target check warns; the closeout meets the same refusal and leaves it to
    the closing line, which counts it as refused, a creation search as a creation.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    respond = session.request_operation
    if refused == "creation":
        _kill_at_summary_creation(monkeypatch, sweep.experiment)
    [stem] = [path.stem for path in sweep.summary.parent.glob("attempt-*.json")]

    def refusing(request: dict[str, object], **kwargs: object) -> JsonObject:
        if (refused == "creation" and request["action"] == "find") or (
            refused == "record" and request["action"] == "publish" and request["name"] == stem
        ):
            raise OperationRejectedError("MLflow run is deleted; restore it, or its experiment.")
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", refusing)
    monkeypatch.setattr(worker, "request_operation", refusing)
    caplog.set_level(logging.INFO)
    caplog.clear()

    run_experiment(sweep.experiment)

    warned = "is pending (MLflow run is deleted" if refused == "record" else "is still unresolved ("
    assert caplog.text.count(warned) == 1
    # A refused creation search is counted as a creation, never as a record.
    counted = (
        "MLflow refused 1 record; its cause is in its warning above"
        if refused == "record"
        else "MLflow refused the search for 1 unconfirmed run creation; its cause is in its warning"
    )
    assert caplog.text.count(counted) == 1


@pytest.mark.integration
@pytest.mark.parametrize("refused", ["record", "creation"])
def test_what_mlflow_refuses_once_and_accepts_later_in_a_run_is_not_counted_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refused: str,
) -> None:
    """A record or creation search refused before the first trial and accepted at closeout leaves the refused count.

    The closeout delivers the record or settles the creation, so the run's closing line counts
    as refused only the earlier attempt record MLflow refuses throughout, the one record left
    pending.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    respond = session.request_operation
    if refused == "creation":
        intent = _kill_at_summary_creation(monkeypatch, sweep.experiment)
        # Its window has closed, so a search that finds no run retires it.
        os.utime(intent, (time.time() - 3600, time.time() - 3600))
    [stem] = [path.stem for path in sweep.summary.parent.glob("attempt-*.json")]
    refusals: list[str] = []

    def refusing(request: dict[str, object], **kwargs: object) -> JsonObject:
        deleted = OperationRejectedError("MLflow run is deleted; restore it, or its experiment.")
        if request["action"] == "publish" and request["name"] == stem:
            raise deleted
        if (refused == "creation" and request["action"] == "find") or (
            refused == "record"
            and request["action"] == "publish"
            and request["name"] == sweep.summary.stem
        ):
            if not refusals:
                refusals.append(str(request["action"]))
                raise deleted
            if request["action"] == "find":
                return {"found": False}
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", refusing)
    monkeypatch.setattr(worker, "request_operation", refusing)
    caplog.set_level(logging.INFO)
    caplog.clear()

    run_experiment(sweep.experiment)

    assert len(refusals) == 1
    assert publication.delivery_counts(sweep.experiment).pending == 1
    assert caplog.text.count("MLflow refused") == 1
    assert "MLflow refused 1 record; its cause is in its warning above" in caplog.text


@pytest.mark.integration
def test_a_different_target_sends_nothing_and_the_original_config_delivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A config naming another MLflow target leaves an earlier run's records as they are, under one warning.

    The original config's sync-tracking then delivers them.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    experiment = sweep.experiment
    moved = experiment.model_copy(
        update={
            "mlflow": experiment.mlflow.model_copy(update={"tracking_uri": "http://moved:5000"})
        }
    )
    before = _listing(tracking_root(experiment))

    # The tracking URI is part of the trainer environment, so the kept trial's cohort refuses
    # the moved config before it allocates anything; its closeout still runs.
    with pytest.raises(StudyFingerprintMismatchError, match="http://moved:5000"):
        run_experiment(moved)

    assert sweep.uploads == []
    assert _listing(tracking_root(experiment)) == before
    assert caplog.text.count("records of earlier runs were neither saved nor sent") == 1
    assert publication.sync_tracking(experiment) == {"pending": 0, "delivered": 2}
    assert sweep.summaries() == ["KILLED"]
    # Once nothing is left to send, the moved target costs no warning.
    caplog.clear()
    publication.deliver_ended_generations(
        moved, validate_ledger(experiment), "f" * 32, session.DeliveryTally()
    )
    assert "neither saved nor sent" not in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["no-answer", "refusal"])
def test_sync_tracking_names_what_keeps_its_records_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    """sync-tracking ends with the step that clears what is left: a retry or a fix in MLflow.

    A tracker that gives no answer is named with its tracking URI, and the step is a retry. A
    record MLflow refuses, as for a run deleted in MLflow, is named in its warning, printed on
    the console under a ``warning:`` label, and the step is to fix that cause in MLflow, since
    a retry alone meets the same refusal. Either step ends with the command as typed, its
    ``--set`` and ``--generation`` flags included, on a line of its own.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    experiment = sweep.experiment
    assert experiment.mlflow is not None
    [stem] = [path.stem for path in sweep.summary.parent.glob("attempt-*.json")]
    respond = session.request_operation

    def failing(request: dict[str, object], **kwargs: object) -> JsonObject:
        if failure == "no-answer":
            raise TimeoutError("MLflow operation exceeded its deadline.")
        if request["action"] == "publish" and request["name"] == stem:
            raise OperationRejectedError("MLflow run is deleted; restore it, or its experiment.")
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", failing)
    monkeypatch.setattr(worker, "request_operation", failing)
    config = write_experiment_config(Path.cwd() / "experiment.yaml", experiment)
    capsys.readouterr()
    arguments = [str(config), "--set", "phases.0.n_trials=2", "--generation", sweep.generation]

    # A tracker that gave no answer exits 75, which a later identical run can clear; a refusal
    # MLflow answered exits 1.
    expected_status = 75 if failure == "no-answer" else 1
    assert invoke_cli_boundary(["sync-tracking", *arguments], monkeypatch) == expected_status

    error = capsys.readouterr().err
    command = shlex.join(["phasesweep", "sync-tracking", *arguments]) + "\n"
    if failure == "no-answer":
        assert error.endswith(
            "phasesweep: MLflow delivery remains pending: MLflow tracking target "
            f"experiment_name={experiment.mlflow.experiment_name!r} at "
            f"{experiment.mlflow.tracking_uri!r} did not answer within timeout_seconds.\n"
            f"fix: Once the server answers, run this command again:\n{command}"
        )
        assert sweep.summaries() == []
    else:
        assert error.endswith(
            f"phasesweep: MLflow delivery remains pending: MLflow refused 1 record; {_REFUSAL}\n"
            f"fix: Fix the cause in MLflow, then run this command again:\n{command}"
        )
        assert (
            f"MLflow: attempt record {stem} of generation {sweep.generation} is pending (MLflow "
            "run is deleted; restore it, or its experiment)." in caplog.text
        )
        [warning] = [line for line in error.splitlines() if "MLflow: attempt record" in line]
        assert re.fullmatch(r"\d\d:\d\d:\d\d  warning: MLflow: attempt record\b.*", warning)
        assert sweep.summaries() == ["KILLED"]


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["finished", "failed", "stopped"])
def test_a_run_started_with_overrides_prints_the_sync_command_that_sends_what_it_left(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ending: str,
) -> None:
    """A run that leaves MLflow work pending prints the sync-tracking command as typed, and it delivers.

    Whether the run finishes with its uploads unanswered, fails when its tracker stops answering
    before the second phase, or a shutdown stops it, the lines after the closing warning give
    the command with the run's ``--set`` overrides, once, whole on a line of its own; only the
    log path follows it, after the error when the run failed. The closing warning says in words
    what that command needs. Run as printed, the command finds the study the overrides named
    and sends everything.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = "auto"
    path = write_experiment_config(
        Path.cwd() / "experiment.yaml", Experiment.model_validate(config)
    )
    respond = session.request_operation
    stopped: list[int] = []
    resolved: list[str] = []

    def unsent(request: dict[str, object], **kwargs: object) -> JsonObject:
        if request["action"] == "resolve" and ending == "failed":
            # The first phase's target check answers; the second phase's gets no answer.
            resolved.append("resolve")
            if len(resolved) > 1:
                raise OperationUnavailableError("tracking server unreachable")
        if request["action"] != "publish":
            return respond(request, **kwargs)
        if ending != "stopped":
            raise OperationUnavailableError("tracking server unreachable")
        if stopped:
            raise ShutdownLaunchRefusedError(stopped[0])
        stopped.append(signal.SIGINT)
        raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))

    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(session, "request_operation", unsent)
        patch.setattr(worker, "request_operation", unsent)
        status = invoke_cli_boundary(["run", str(path), "--set", "experiment=tuned"], monkeypatch)

    assert status == {"finished": 0, "failed": 75, "stopped": 130}[ending]
    lines = capsys.readouterr().err.splitlines()
    printed = shlex.join(["phasesweep", "sync-tracking", str(path), "--set", "experiment=tuned"])
    step = lines.index("MLflow: to send what is pending without training, run:")
    assert lines[step + 1] == printed
    assert lines.count(printed) == 1
    following = lines[step + 2 :]
    if ending == "failed":
        assert following[0].startswith("phasesweep: MLflow tracking target ")
        assert following[0].endswith("tracking server unreachable. No trial was started.")
        assert following[1].startswith("fix: ")
        following = following[2:]
    # The log path may break after its slashes.
    assert following[0][:5] == "log: "
    # The closing warning wraps to the terminal.
    assert _PENDING_STEP in " ".join(" ".join(lines).split())
    assert uploads == []

    assert invoke_cli_boundary(shlex.split(printed)[1:], monkeypatch) == 0
    assert capsys.readouterr().out.splitlines()[0] == "pending: 0"
    assert uploads and all(request["action"] == "publish" for request in uploads)


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_a_ctrl_c_during_sync_tracking_says_what_stays_pending_and_exits_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real SIGINT while sync-tracking uploads prints the interrupt, what stays pending and the command.

    The shutdown handler kills the upload worker in flight and the command exits 130, after
    the interrupt line and a line counting what stays pending, followed by the command as
    typed on a line of its own. Nothing is delivered.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    uploading: list[str] = []

    hang_uploads_until_killed(monkeypatch, uploading)
    config = write_experiment_config(Path.cwd() / "experiment.yaml", sweep.experiment)
    capsys.readouterr()
    sender = signal_when_uploads_start(uploading, signal.SIGINT)

    status = invoke_cli_boundary(["sync-tracking", str(config)], monkeypatch)
    sender.join(timeout=5)

    error = capsys.readouterr().err
    assert status == 130
    assert len(uploading) == 1
    assert re.search(
        r"^\d\d:\d\d:\d\d  Interrupted \(SIGINT\): no trial is running; "
        r"stopping 1 MLflow request\.$",
        error,
        re.MULTILINE,
    )
    lines = error.splitlines()
    # The sentence wraps to the terminal; the command stays whole on the last line.
    assert lines[-1] == f"phasesweep sync-tracking {config}"
    stopped = next(i for i, line in enumerate(lines) if line.startswith("phasesweep: stopped"))
    assert " ".join(lines[stopped:-1]) == (
        "phasesweep: stopped with 2 records pending. Rerun the same command to send what is left:"
    )
    counts = publication.delivery_counts(sweep.experiment)
    assert (counts.pending, counts.delivered) == (2, 0)
    for blame in ("did not answer", "is not ready", "is pending ("):
        assert blame not in error


def test_a_stopped_sync_that_cannot_count_its_records_still_names_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable record leaves the count out, in the words the run's closing line uses."""

    def unreadable(*_args: object, **_kwargs: object) -> None:
        raise OSError("record unreadable.")

    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(publication, "delivery_counts", unreadable)

    assert sync_stopped_text(make_experiment(), None, "CMD").splitlines() == [
        "phasesweep: stopped; pending records could not be counted (record unreadable). "
        "Rerun the same command to send what is left:",
        "CMD",
    ]


@pytest.mark.integration
@pytest.mark.parametrize("window", ["open", "closing"])
def test_sync_tracking_says_when_a_creation_inside_its_window_can_be_settled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    window: str,
) -> None:
    """A creation MLflow has no run for yet, inside its window, gets its cause and when to retry.

    The search answers that no run carries the identity, so the lost request may still create
    one until timeout_seconds after it was sent; the step names that time, rounded up so a
    retry at the printed second is past it, and the command. A window that closes during the
    search gets the same cause and a step to retry now, which settles the creation.
    """
    sweep = _interrupted_sweep(tmp_path, monkeypatch, persistent=True)
    timeout = 600.0 if window == "open" else 2.0
    experiment = sweep.experiment.model_copy(
        update={"mlflow": sweep.experiment.mlflow.model_copy(update={"timeout_seconds": timeout})}
    )
    respond = session.request_operation
    intent = _kill_at_summary_creation(monkeypatch, experiment)
    end = intent.stat().st_mtime + timeout

    def no_run_yet(request: dict[str, object], **kwargs: object) -> JsonObject:
        if request["action"] == "find":
            if window == "closing":
                # Past the second the step would print as the window's end.
                time.sleep(max(0.0, math.ceil(end) - time.time()) + 0.2)
            return {"found": False}
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", no_run_yet)
    monkeypatch.setattr(worker, "request_operation", no_run_yet)
    config = write_experiment_config(Path.cwd() / "experiment.yaml", experiment)
    capsys.readouterr()

    assert invoke_cli_boundary(["sync-tracking", str(config)], monkeypatch) == 75

    error = capsys.readouterr().err
    until = time.strftime("%H:%M:%S", time.localtime(math.ceil(end)))
    step = (
        rf"Wait until {until}, about (\d+) s from now, then"
        if window == "open"
        else "That window has closed since the search, so"
    )
    match = re.search(
        r"phasesweep: MLflow delivery remains pending: no run yet for 1 unconfirmed "
        r"run creation, which may still be created until "
        rf"timeout_seconds \({timeout:g} s\) after the request was sent\.\n"
        rf"fix: {step} run this command again:\n"
        rf"phasesweep sync-tracking {re.escape(str(config))}\n$",
        error,
    )
    assert match is not None, error
    assert intent.exists()
    if window == "open":
        assert 0 < int(match.group(1)) <= 601
    else:
        assert invoke_cli_boundary(["sync-tracking", str(config)], monkeypatch) == 0
        assert not intent.exists()


@pytest.mark.parametrize(
    ("failure", "action", "exit_code"),
    [
        ("refused", OperatorAction.FIX_CONFIG, 1),
        ("timeout", OperatorAction.RETRY, 75),
        ("unavailable", OperatorAction.RETRY, 75),
        ("outcome-unknown", OperatorAction.RETRY, 75),
        ("creation-unconfirmed", OperatorAction.RETRY, 75),
    ],
)
def test_a_run_whose_target_gives_no_answer_ends_with_the_retry_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
    action: OperatorAction,
    exit_code: int,
) -> None:
    """A target check that gets no usable answer advises retrying the run."""
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    experiment = Experiment.model_validate(config)
    assert experiment.mlflow is not None
    timeout = TimeoutError("MLflow operation exceeded its deadline.")
    errors = {
        "refused": OperationRejectedError("MLflow experiment is missing or deleted."),
        "timeout": timeout,
        "unavailable": OperationUnavailableError("the tracking server refused the connection"),
        "outcome-unknown": OperationOutcomeUnknownError("MLflow worker failed (exit 1)."),
    }

    def silent(request: dict[str, object], **_: object) -> JsonObject:
        if failure != "creation-unconfirmed":
            raise errors[failure]
        if request["action"] == "resolve":
            return {"experiment_id": "1"}
        if request["action"] == "create":
            raise timeout
        return {"found": False}

    monkeypatch.setattr(session, "request_operation", silent)
    monkeypatch.setattr(worker, "request_operation", silent)
    with pytest.raises(TrackingTargetUnavailableError) as refused:
        session.require_tracking_target(
            experiment.model_copy(update={"workdir": tmp_path / "direct"}),
            generation_id="diagnostic",
            environment={},
            deadline=None,
        )
    assert refused.value.action is action
    assert refused.value.remediation == (session.NO_ANSWER_STEP if exit_code == 75 else None)

    path = write_experiment_config(Path.cwd() / "experiment.yaml", experiment)
    capsys.readouterr()
    assert invoke_cli_boundary(["run", str(path)], monkeypatch) == exit_code

    assert uploads == []
    stderr = capsys.readouterr().err
    target = (
        f"phasesweep: MLflow tracking target experiment_name={experiment.mlflow.experiment_name!r} "
        f"at {experiment.mlflow.tracking_uri!r}"
    )
    fix = "fix: Start the MLflow server or correct `mlflow.tracking_uri`, then run again.\n"
    assert target in stderr and "No trial was started." in stderr
    assert (fix in stderr) == (exit_code == 75)
    if failure == "timeout":
        assert (
            f"{target} did not answer within timeout_seconds. No trial was started.\n{fix}"
            in stderr
        )


def test_a_silent_search_names_a_creation_record_whatever_its_generation_id_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A search MLflow does not answer stops the pass at the first creation record and names it.

    An MCP run's generation id is named after its catalog id, which may hold ``__``. The
    record's warning names the attempt and the generation that owns it, no local error is
    reported, and the second record is not searched.
    """
    experiment = native_experiment(tmp_path)
    generation = "lr__sweep-" + "a" * 8
    attempts = ["b" * 32, "c" * 32]
    for attempt in attempts:
        path = (
            session.attempt_tracking_dir(_experiment_dir(experiment), generation, attempt)
            / session.PENDING_ATTEMPT_BINDING_FILE
        )
        path.parent.mkdir(parents=True)
        intent = {"identity": attempt_identity(generation, attempt), "run_name": "r"}
        session.write_record(path, {"schema_version": 1, **intent})
    searches: list[str] = []

    def silent(*args: object, **kwargs: object) -> JsonObject:
        searches.append("find")
        raise TimeoutError("MLflow operation exceeded its deadline.")

    monkeypatch.setattr(session, "call_tracking", silent)
    tally = session.DeliveryTally()
    errors = resolve_creations(experiment, None, tally=tally)

    assert (searches, errors, tally.sending) == (["find"], [], False)
    assert (
        f"MLflow: the run-creation record of attempt {attempts[0]} of generation {generation} is "
        "still unresolved (MLflow operation exceeded its deadline)." in caplog.text
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "answer,upload",
    [
        ("accepted", "up"),
        ("objective-missing", "up"),
        ("accepted", "offline"),
        ("accepted", "unsaved"),
    ],
    ids=["accepted", "objective-missing", "upload-offline", "record-unsaved"],
)
def test_recovery_delivers_the_outcome_it_records_for_a_pending_trial(
    tmp_path, monkeypatch, caplog, answer, upload
):
    """A pending trial's managed run receives the outcome recovery commits.

    Accepted evidence sends its accepted projection. Evidence the tracker answers with a
    failure records the finished trial failed with that reason, as a live trial would be, and
    trains nothing again; the run then fails before any target check, so it only saves the
    outcome, and sync-tracking ends the run FAILED. An upload that fails, or a record that
    cannot be saved, leaves the outcome for sync-tracking and the run still publishes its result.
    """
    from phasesweep.engine.errors import TrackingTargetUnavailableError
    from phasesweep.tracking.mlflow import OperationUnavailableError

    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path}/study.journal"
    config["phases"] = config["phases"][:1]
    config["phases"][0].update(n_trials=1, sampler={"type": "random", "seed": 123})
    config["mlflow"].update(timeout_seconds=6, poll_seconds=1)
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    refused_upload: dict[str, str] = {}

    def capture_after_outage(request, **kwargs):
        if request["action"] == "capture":
            if request["settings"]["timeout_seconds"] < 10:
                raise OperationUnavailableError("tracking server did not answer in time")
            assert request["settings"]["poll_seconds"] == 3
            if answer == "objective-missing":
                run = mlflow_run(request["binding"], metrics={"cost": 1.0})
                return worker._capture(SimpleNamespace(get_run=lambda _: run), request)
        if request["action"] == "publish" and request["name"] == refused_upload.get("name"):
            raise OSError("upload refused")
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", capture_after_outage)
    monkeypatch.setattr(worker, "request_operation", capture_after_outage)
    with pytest.raises(TrackingTargetUnavailableError):
        run_experiment(experiment)
    (pending,) = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert pending.state == TrialState.RUNNING
    attempt = pending.user_attrs[ATTEMPT_ID_ATTR]
    generation = pending.user_attrs[GENERATION_ID_ATTR]

    config["mlflow"].update(timeout_seconds=30, poll_seconds=3)
    experiment = Experiment.model_validate(config)
    if upload == "offline":
        refused_upload["name"] = f"attempt-{attempt}"
    delivery = tracking_root(experiment) / generation / "delivery"
    if upload == "unsaved":
        delivery.chmod(0o500)
    uploads.clear()
    if answer == "accepted":
        run_experiment(experiment)
    else:
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment)
    (recovered,) = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert recovered.state == (TrialState.COMPLETE if answer == "accepted" else TrialState.FAIL)
    record_path = delivery / f"attempt-{attempt}.json"
    if answer == "objective-missing":
        assert [r for r in uploads if r["name"] == f"attempt-{attempt}"] == []
        assert read_record(record_path)["state"] == "pending"
        publication.sync_tracking(experiment)
    if upload == "unsaved":
        assert read_status(experiment)["published_generation_id"] not in {None, generation}
        assert not record_path.exists()
        assert "phasesweep sync-tracking" in caplog.text
        delivery.chmod(0o700)
        uploads.clear()
        publication.sync_tracking(experiment)
    if upload == "offline":
        assert read_record(record_path)["state"] == "pending"
        assert (
            f"MLflow: attempt record attempt-{attempt} of generation {generation} is pending (upload "
            "refused)." in caplog.text
        )
        refused_upload.clear()
        uploads.clear()
        publication.sync_tracking(experiment)
    [delivered] = [r for r in uploads if r["name"] == f"attempt-{attempt}"]
    record = read_record(record_path)
    assert record["state"] == "delivered"
    assert delivered["projection"] == record["projection"]
    if answer == "accepted":
        assert delivered["finish"] == "FINISHED"
        assert delivered["projection"]["metrics"]["phasesweep.objective"] == 1.0
    else:
        assert not _trial_interrupted(recovered)
        cause = recovered.user_attrs[TRIAL_OUTCOME_ATTR]["cause"]
        assert "MLflow run finished without metric 'eval/loss'" in cause
        assert delivered["finish"] == "FAILED"
        assert delivered["projection"]["tags"] == {"phasesweep.outcome": "FAILED"}
    # Nothing is left for sync-tracking to send again for that attempt.
    uploads.clear()
    publication.sync_tracking(experiment)
    assert [r for r in uploads if r["name"] == f"attempt-{attempt}"] == []


@pytest.mark.parametrize("in_flight", [True, False], ids=["in-flight", "between-trials"])
def test_a_run_with_another_mlflow_target_saves_no_recovered_outcome(
    tmp_path, monkeypatch, caplog, in_flight
):
    """A run whose MLflow target is not the one the tree recorded saves no record of a killed sweep.

    The changed launch is refused, and the killed sweep's attempt and summary-run outcomes,
    whether recovery settled a trial or only found the summary run left open, wait unsaved
    under one warning. sync-tracking with the config the sweep ran with then delivers each once.
    """
    experiment, uploads, attempts = killed_sweep(
        tmp_path, monkeypatch, n_jobs=1, in_flight=in_flight
    )
    [generation] = [path.name for path in tracking_root(experiment).iterdir() if path.is_dir()]
    delivery = tracking_root(experiment) / generation / "delivery"
    recorded = sorted(delivery.glob("*.json"))
    moved = experiment.model_copy(
        update={
            "mlflow": experiment.mlflow.model_copy(update={"tracking_uri": "http://moved:5000"})
        }
    )
    uploads.clear()

    # The moved target changes the trainer environment of a rerun or the evidence of a kept trial.
    with pytest.raises(PhaseSweepError):
        run_experiment(moved)

    assert sorted(delivery.glob("*.json")) == recorded
    assert uploads == []
    # The warning and the refusal give one step, which names the overrides as well as the file.
    assert f'-> "http://moved:5000". {session.ORIGINAL_TARGET_STEP}' in caplog.text
    with pytest.raises(TrackingSyncRefusedError, match="not the one those runs used") as refused:
        publication.sync_tracking(moved)
    assert refused.value.remediation == session.ORIGINAL_TARGET_STEP
    assert "`--set` overrides the sweep ran with" in session.ORIGINAL_TARGET_STEP
    assert (sorted(delivery.glob("*.json")), uploads) == (recorded, [])
    assert publication.sync_tracking(experiment)["pending"] == 0
    # With nothing left to send, the moved config's sync-tracking reports that instead of refusing.
    assert publication.sync_tracking(moved)["pending"] == 0
    assert _sent(uploads, attempts) == (["KILLED"] if in_flight else [])
    assert _summaries(uploads) == [(generation, "KILLED")]
    for path in delivery.glob("*.json"):
        assert read_record(path)["source"] == experiment.mlflow.evidence_identity()


def test_recovery_sends_nothing_to_a_tracker_that_is_down(tmp_path, monkeypatch):
    """Recovery commits what a killed run left RUNNING without contacting the tracker.

    While MLflow is down the next run makes one request, its target check, and leaves each
    settled attempt's record pending, and the killed run's summary-run record; sync-tracking
    then sends each exactly once.
    """
    from phasesweep.engine.errors import TrackingTargetUnavailableError
    from phasesweep.tracking.mlflow import OperationUnavailableError

    experiment, uploads, attempts = killed_sweep(tmp_path, monkeypatch, n_jobs=3)
    respond = session.request_operation
    requests = []

    def down(request, **kwargs):
        requests.append(request["action"])
        raise OperationUnavailableError("tracking server unreachable")

    monkeypatch.setattr(session, "request_operation", down)
    monkeypatch.setattr(worker, "request_operation", down)
    with pytest.raises(TrackingTargetUnavailableError):
        run_experiment(experiment)
    assert requests == ["resolve"]
    trials = addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
    assert all(_trial_interrupted(trial) for trial in trials)
    [generation] = {trial.user_attrs[GENERATION_ID_ATTR] for trial in trials}
    delivery = tracking_root(experiment) / generation / "delivery"
    assert [read_record(delivery / f"attempt-{a}.json")["state"] for a in attempts] == [
        "pending"
    ] * 3
    assert read_record(delivery / "generation.json")["state"] == "pending"

    monkeypatch.setattr(session, "request_operation", respond)
    monkeypatch.setattr(worker, "request_operation", respond)
    uploads.clear()
    publication.sync_tracking(experiment)
    assert _sent(uploads, attempts) == ["KILLED"] * 3
    assert _summaries(uploads) == [(generation, "KILLED")]
    uploads.clear()
    publication.sync_tracking(experiment)
    assert uploads == []


@pytest.mark.integration
def test_a_reachable_tracker_receives_recovered_outcomes_after_its_check(tmp_path, monkeypatch):
    """A run that reaches MLflow sends each outcome its recovery committed once, after the target check.

    The killed run's summary run ends KILLED with them, and the run's own summary run still ends
    as its own publication does.
    """
    experiment, uploads, attempts = killed_sweep(tmp_path, monkeypatch, n_jobs=3)
    [killed] = [path.name for path in tracking_root(experiment).iterdir() if path.is_dir()]
    respond = session.request_operation
    requests = []

    def logged(request, **kwargs):
        requests.append(request["action"] + ":" + request.get("name", ""))
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", logged)
    monkeypatch.setattr(worker, "request_operation", logged)
    uploads.clear()
    reports = []
    run_experiment(experiment, terminal_callback=reports.append)
    assert _sent(uploads, attempts) == ["KILLED"] * 3
    first_send = min(requests.index(f"publish:attempt-{attempt}") for attempt in attempts)
    assert requests.index("resolve:") < first_send
    assert sorted(_summaries(uploads)) == sorted(
        [(killed, "KILLED"), (reports[0].generation_id, "FINISHED")]
    )
    uploads.clear()
    publication.sync_tracking(experiment)
    assert uploads == []


@pytest.mark.integration
def test_an_upload_workers_unconfirmed_cleanup_is_not_charged_to_the_recovered_attempt(
    tmp_path, monkeypatch
):
    """The worker sending a recovered outcome is what leaves cleanup uncertain, never the trial it reports.

    The outcome is sent right after the run's target check, so, as with a target check's own
    worker, the run stops there and starts no trial.
    """
    experiment, _uploads, [attempt] = killed_sweep(tmp_path, monkeypatch, n_jobs=1)
    leaked = leak_tracking_worker(monkeypatch, name=f"attempt-{attempt}")
    reports = []
    with pytest.raises(UnsafeProcessCleanupError):
        run_experiment(experiment, terminal_callback=reports.append)
    [report] = reports
    assert leaked
    assert not report.cleanup_confirmed
    assert attempt not in report.uncertain_attempt_ids
    assert report.failure_stage == "preflight"
    [recovered] = [
        trial
        for trial in addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
        if trial.user_attrs[ATTEMPT_ID_ATTR] == attempt
    ]
    assert recovered.state == TrialState.FAIL


@pytest.mark.integration
@pytest.mark.parametrize("stage", ["before-saving", "before-sending"])
def test_a_run_killed_before_delivering_a_recovered_outcome_leaves_it_for_sync(
    tmp_path, monkeypatch, stage
):
    """A runner killed between recovery's commit and the upload loses no outcome and sends none twice."""
    experiment, uploads, [attempt] = killed_sweep(tmp_path, monkeypatch, n_jobs=1)
    with monkeypatch.context() as patch:
        if stage == "before-saving":
            patch.setattr(
                publication,
                "_rebuild_attempt_intents",
                lambda *args, **kwargs: (_ for _ in ()).throw(RunnerKilled()),
            )
        else:
            call = publication.call_tracking

            def killed_at_send(experiment, generation_id, action, *args, **kwargs):
                if action["action"] == "publish" and action["name"] == f"attempt-{attempt}":
                    raise RunnerKilled()
                return call(experiment, generation_id, action, *args, **kwargs)

            patch.setattr(publication, "call_tracking", killed_at_send)
        with pytest.raises(RunnerKilled):
            run_experiment(experiment)
    [recovered] = [
        trial
        for trial in addressed_phase_study(experiment, "depth").get_trials(deepcopy=False)
        if trial.user_attrs[ATTEMPT_ID_ATTR] == attempt
    ]
    assert _trial_interrupted(recovered)
    record = (
        tracking_root(experiment)
        / recovered.user_attrs[GENERATION_ID_ATTR]
        / "delivery"
        / f"attempt-{attempt}.json"
    )
    assert record.exists() is (stage == "before-sending")
    uploads.clear()
    run_experiment(experiment)
    publication.sync_tracking(experiment)
    publication.sync_tracking(experiment)
    assert _sent(uploads, [attempt]) == ["KILLED"]
    assert read_record(record)["state"] == "delivered"
