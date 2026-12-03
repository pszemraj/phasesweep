"""Run closeout distinguishes accepted incomplete results and pending MLflow delivery, and delivers what earlier runs left pending."""

from __future__ import annotations

import logging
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
from phasesweep.engine.errors import (
    PhaseTimeoutError,
    StudyFingerprintMismatchError,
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
    _trial_interrupted,
)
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
    OperationRejectedError,
    OperationUnavailableError,
)
from phasesweep.tracking.session import SYNC_TRACKING_STEP, read_record, tracking_root
from tests.conftest import (
    addressed_phase_study,
    invoke_cli_boundary,
    write_experiment_config,
)
from tests.tracking_helpers import (
    RunnerKilled,
    _sent,
    hang_uploads_until_killed,
    killed_sweep,
    mlflow_run,
    remote_mlflow_example,
    signal_when_uploads_start,
)

_PENDING_STEP = f"results are saved locally. Send them with {SYNC_TRACKING_STEP}."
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


@pytest.mark.integration
@pytest.mark.parametrize("objective_missing", [True, False], ids=["failed", "accepted"])
def test_recovery_delivers_the_outcome_it_records_for_a_pending_trial(
    tmp_path, monkeypatch, objective_missing
):
    """The first final tracker answer settles the original trial and its managed run."""

    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    config["storage"] = f"journal:///{tmp_path / 'study.journal'}"
    config["phases"] = config["phases"][:1]
    config["phases"][0].update(n_trials=1, sampler={"type": "random", "seed": 123})
    experiment = Experiment.model_validate(config)
    respond = session.request_operation
    available = False

    def tracker(request, **kwargs):
        if request["action"] == "capture":
            if not available:
                raise OperationUnavailableError("tracking server did not answer")
            if objective_missing:
                run = mlflow_run(request["binding"], metrics={"cost": 1.0})
                return worker._capture(SimpleNamespace(get_run=lambda _: run), request)
        return respond(request, **kwargs)

    monkeypatch.setattr(session, "request_operation", tracker)
    monkeypatch.setattr(worker, "request_operation", tracker)
    with pytest.raises(TrackingTargetUnavailableError):
        run_experiment(experiment)
    (pending,) = addressed_phase_study(experiment, "depth").get_trials()
    assert pending.state == TrialState.RUNNING
    attempt = pending.user_attrs[ATTEMPT_ID_ATTR]
    generation = pending.user_attrs[GENERATION_ID_ATTR]

    available = True
    uploads.clear()
    if objective_missing:
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment)
        publication.sync_tracking(experiment)
    else:
        run_experiment(experiment)

    (recovered,) = addressed_phase_study(experiment, "depth").get_trials()
    assert recovered.user_attrs[ATTEMPT_ID_ATTR] == attempt
    assert recovered.state == (TrialState.FAIL if objective_missing else TrialState.COMPLETE)
    path = tracking_root(experiment) / generation / "delivery" / f"attempt-{attempt}.json"
    assert read_record(path)["state"] == "delivered"
    (delivered,) = [item for item in uploads if item["name"] == f"attempt-{attempt}"]
    assert delivered["finish"] == ("FAILED" if objective_missing else "FINISHED")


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
