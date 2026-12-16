from __future__ import annotations

import errno
import hashlib
import json
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import phasesweep.evidence.wandb as wandb_reader
from phasesweep.config.models import Phase
from phasesweep.evidence.baseline import write_evidence_baseline
from phasesweep.evidence.evaluation import (
    DeadlineExceededError,
    EvidenceUnreadableError,
    ExtractorError,
    evaluate_gates,
    run_extractor,
)
from phasesweep.evidence.models import (
    ArtifactSizeGate,
    JsonEnvelopeExtractor,
    JsonExtractor,
    LogRegexExtractor,
    RequiredFileGate,
    Sha256Gate,
    WandbExtractor,
    WandbSummaryRequiredGate,
)
from phasesweep.runtime.json import canonical_json_sha256
from tests.conftest import make_experiment, make_trial_context


@pytest.mark.parametrize("reader", ["mlflow-summary", "wandb-summary", "wandb-position"])
def test_tracker_cache_failure_keeps_its_directory_and_repair_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    reader: str,
) -> None:
    """Summary reads preserve the unsent failure; advisory reads warn without losing the score."""
    from phasesweep.errors import operator_step
    from phasesweep.evidence.evaluation import _capture_mlflow, locate_objective_position
    from phasesweep.runtime import remote_worker
    from phasesweep.runtime.remote_worker import WORKER_CACHE_STEP, WorkerPreparationError
    from tests.tracking_helpers import bind_mlflow_attempt

    source = WandbExtractor(type="wandb", entity="e", project="p", metric_key="loss")
    ctx = make_trial_context(tmp_path, wandb=source)
    provenance = {}
    if reader == "wandb-position":
        monkeypatch.setattr(
            "phasesweep.evidence.evaluation.poll_wandb_summary",
            lambda **_: {"values": {"loss": 0.25}, "present_keys": [], "retrieved_at": "now"},
        )
        assert run_extractor(ctx, source, provenance=provenance) == 0.25
    elif reader == "mlflow-summary":
        _, ctx = bind_mlflow_attempt(tmp_path)

    def full_disk(*_: object, **__: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(remote_worker, "private_atomic_write_text", full_disk)
    if reader == "wandb-position":
        locate_objective_position(ctx, source, provenance, 0.25, deadline=None)
        message = caplog.text
        assert provenance["source"]["evaluation"]["progress"]["value"] is None
        assert "objective position not recorded" in message
        assert WORKER_CACHE_STEP in message
    else:
        with pytest.raises(WorkerPreparationError) as caught:
            if reader == "mlflow-summary":
                _capture_mlflow(ctx, deadline=None)
            else:
                run_extractor(ctx, source)
        message = str(caught.value)
        assert operator_step(caught.value) == WORKER_CACHE_STEP
    backend = reader.split("-", 1)[0]
    assert str(remote_worker.worker_cache_directory(backend)) in message
    assert "[Errno 28] No space left on device" in message
    assert "Tracker request was not sent" in message


def _wandb_poll(**kwargs):
    from phasesweep.evidence.wandb import _poll_wandb_summary

    return _poll_wandb_summary(
        **{
            "base_url": "https://example.test",
            "entity": "entity",
            "project": "project",
            "run_id": "attempt",
            "poll_seconds": 0.001,
            "timeout_seconds": 1,
            **kwargs,
        }
    )


def test_reread_artifact_gates_require_state_from_before_the_next_launch(tmp_path):
    """A shared file, directory or digest a later retry changed cannot pass an earlier attempt's gate, judged against the stamps the retry's launch recorded, while an untouched one still passes."""
    trial_dir, attempt_dir = tmp_path / "trial", tmp_path / "attempt"
    (trial_dir / "checkpoints").mkdir(parents=True)
    attempt_dir.mkdir()
    (trial_dir / "earlier.txt").write_bytes(b"checkpoint")
    (trial_dir / "checkpoints" / "old.pt").write_bytes(b"checkpoint")
    ctx = replace(make_trial_context(tmp_path), trial_dir=trial_dir, attempt_dir=attempt_dir)
    gates = [
        RequiredFileGate(type="required_file", path="earlier.txt"),
        RequiredFileGate(type="required_file", path="checkpoints/new.pt"),
        Sha256Gate(
            type="sha256",
            path="checkpoints/new.pt",
            sha256=hashlib.sha256(b"checkpoint").hexdigest(),
        ),
        ArtifactSizeGate(
            type="artifact_size", source="file", path="checkpoints/new.pt", min_bytes=1
        ),
        ArtifactSizeGate(type="artifact_size", source="directory", path="checkpoints", min_bytes=1),
    ]
    phase = Phase(name="p", n_trials=1, gpu_policy="none", gates=gates)
    experiment = make_experiment(persistent=tmp_path, phases=[phase])
    later = write_evidence_baseline(experiment, phase, trial_dir, attempt_dir, reused=True)
    (trial_dir / "checkpoints" / "new.pt").write_bytes(b"checkpoint")
    assert all(gate.passed for gate in evaluate_gates(ctx, gates))
    old, *new = evaluate_gates(replace(ctx, next_launch=later), gates)
    assert old.passed
    assert all(not gate.passed and "another attempt reused" in gate.detail for gate in new), new
    # A path the later launch's reading settings did not read has no stamp to attribute it by.
    (trial_dir / "old.txt").write_bytes(b"checkpoint")
    (unrecorded,) = evaluate_gates(
        replace(ctx, next_launch=later), [RequiredFileGate(type="required_file", path="old.txt")]
    )
    assert not unrecorded.passed
    assert "`old.txt` cannot be attributed" in unrecorded.detail
    assert "reading settings that do not read it" in unrecorded.detail


@pytest.mark.parametrize("state", ["failed", "crashed", "killed", "preempted"])
def test_wandb_terminal_runs_cannot_win(monkeypatch, state):
    public = pytest.importorskip("wandb.apis.public")
    from phasesweep.evidence.wandb import WandbRunTerminalError

    monkeypatch.setattr(
        public,
        "Api",
        lambda **kwargs: SimpleNamespace(
            run=lambda path: SimpleNamespace(state=state, summary_metrics={"loss": 0.2})
        ),
    )
    with pytest.raises(WandbRunTerminalError) as caught:
        _wandb_poll(required_keys=["loss"])
    assert caught.value.state == state


class _HistoryRun:
    """A finished run whose history, and the index describing it, a test controls.

    The index looks like the live service's: it lists every logged key and every
    summary key, aggregates such as ``eval/loss.min`` included although no row carries
    them, each with a count of 2 whatever the row count. ``indexed_steps`` are the
    index's last steps on successive loads before it reaches the last row, ``None`` for
    a null index and -1 for one without keys, as W&B serves before indexing; ``visible``
    slices the rows successive sampled reads return, as W&B has served scanned rows
    before sampled ones; ``summaries`` are the summaries successive loads serve after the
    one the lookup returned.
    """

    def __init__(self, summary, rows, indexed_steps=(), visible=(), summaries=()):
        self.state = "finished"
        self.summary_metrics = summary
        self.rows = rows
        self.indexed_steps = iter(indexed_steps)
        self.visible = iter(visible)
        self.summaries = iter(summaries)
        self.history_keys = None
        self.reads = []

    def load(self, force=False):
        assert force is True
        self.summary_metrics = next(self.summaries, self.summary_metrics)
        listed = {key for row in self.rows for key in row} | set(self.summary_metrics)
        indexed = next(self.indexed_steps, max((row["_step"] for row in self.rows), default=-1))
        self.history_keys = (
            None
            if indexed is None
            else {
                "lastStep": indexed,
                "keys": {
                    key: {"typeCounts": [{"type": "number", "count": 2}]}
                    for key in listed | {"_runtime", "_timestamp"}
                    if indexed >= 0
                },
            }
        )

    def _logged(self, keys):
        # Like the server, only rows that logged every requested key.
        return [row for row in self.rows if all(key in row for key in keys)]

    def history(self, keys, samples=500, pandas=True):
        assert pandas is False
        self.reads.append(("history", keys))
        rows = self._logged(keys)[next(self.visible, slice(None))]
        # The server returns a series of at least ``samples`` rows as a sample.
        return rows if len(rows) < samples else rows[::2][:samples]

    def scan_history(self, keys, page_size=1000, use_cache=True):
        assert use_cache is False
        self.reads.append(("scan", keys))
        self.page_size = page_size
        return self._logged(keys)


def _history_position(
    monkeypatch,
    run,
    metric_key="eval/loss",
    axis="_step",
    poll_seconds=0.001,
    timeout_seconds=1,
    value=None,
):
    public = pytest.importorskip("wandb.apis.public")
    monkeypatch.setattr(public, "Api", lambda **_: SimpleNamespace(run=lambda path: run))
    return wandb_reader._locate_wandb_position(
        base_url="https://example.test",
        entity="entity",
        project="project",
        run_id="attempt",
        poll_seconds=poll_seconds,
        metric_key=metric_key,
        axis=axis,
        value=run.summary_metrics[metric_key] if value is None else value,
        deadline=wandb_reader.time.monotonic() + timeout_seconds,
    )


_EVAL_ROWS = [
    {"_step": 0, "train/loss": 2.0},
    {"_step": 1, "eval/loss": 0.4, "eval/step": 100},
    {"_step": 2, "train/loss": 1.0},
    {"_step": 3, "eval/loss": 0.2, "eval/step": 200},
    {"_step": 4, "eval/loss": 0.3, "eval/step": 300},
    {"_step": 5, "eval/loss": 0.2, "eval/step": 400},
]


@pytest.mark.parametrize(
    ("summary", "metric_key", "axis", "expected"),
    [
        ({"eval/loss": 0.2, "_step": 5}, "eval/loss", "_step", 5),
        ({"eval/loss": 0.2, "_step": 5}, "eval/loss", "eval/step", 400),
        # The server returns define_metric aggregates as flat series.aggregation
        # keys. An aggregate covers its whole series, so it is positioned where
        # the series ends, not where its best value fell (eval/step 100 here).
        ({"eval/loss.max": 0.4, "_step": 5}, "eval/loss.max", "eval/step", 400),
        ({"eval/loss.min": 0.2, "_step": 5}, "eval/loss.min", "eval/step", 400),
        ({"eval/loss.mean": 0.275, "_step": 5}, "eval/loss.mean", "eval/step", 400),
        ({"eval/loss.last": 0.2, "_step": 5}, "eval/loss.last", "eval/step", 400),
        ({"eval/loss.first": 0.4, "_step": 5}, "eval/loss.first", "eval/step", 400),
        ({"eval/loss": 0.1, "_step": 5}, "eval/loss", "eval/step", None),
        ({"eval/loss": 0.2}, "eval/loss", "eval/step", None),
    ],
    ids=[
        "last-on-_step",
        "last-on-eval-step",
        "max",
        "min",
        "mean",
        "last",
        "first",
        "assigned",
        "no-history",
    ],
)
def test_wandb_locates_where_the_objective_summary_was_logged(
    monkeypatch, summary, metric_key, axis, expected
):
    run = _HistoryRun(summary, _EVAL_ROWS)
    assert _history_position(monkeypatch, run, metric_key, axis) == expected


def test_wandb_series_at_the_sample_cap_is_scanned_in_pages_never_sampled(monkeypatch):
    monkeypatch.setattr("phasesweep.evidence.wandb._HISTORY_SAMPLES", 2)
    run = _HistoryRun({"eval/loss.min": 0.2, "_step": 5}, _EVAL_ROWS)
    assert _history_position(monkeypatch, run, "eval/loss.min", "eval/step") == 400
    # Six rows exceed the cap of two, so the aggregate key and then its head are scanned.
    assert [kind for kind, _ in run.reads] == ["scan", "scan"]
    # A page of as many steps as the cap holds at most that many rows.
    assert run.page_size == 2


@pytest.mark.parametrize("suffix", ["ema", "min"])
def test_wandb_dotted_history_series_is_read_before_its_head(monkeypatch, suffix):
    """A series really logged under a dotted name, even an aggregate-looking one, is positioned by its own rows."""
    key = f"eval/loss.{suffix}"
    rows = [
        {"_step": 0, "eval/loss": 0.2, key: 0.3, "eval/step": 10},
        {"_step": 1, "eval/loss": 0.3, key: 0.2, "eval/step": 20},
        {"_step": 2, "eval/loss": 0.4, key: 0.25, "eval/step": 30},
    ]
    run = _HistoryRun({key: 0.2, "_step": 2}, rows)
    assert _history_position(monkeypatch, run, key, "eval/step") == 20
    reads = [("history", [key, "eval/step"])]
    if suffix == "min":
        reads.insert(0, ("history", [key, "_step"]))
    assert run.reads == reads


# The capture budget includes the supervised worker's startup, which takes 0.5 to 0.9 s
# from spawn to its first poll, alone or under ``pytest -n 12`` on this file. A test that
# needs a poll before its deadline, or polling to continue past startup, gets several
# times that so a loaded host cannot leave it without one.
_WORKER_POLL_BUDGET_SECONDS = 6


@pytest.mark.integration
@pytest.mark.parametrize(
    ("answer", "limit"),
    [("connection", "source"), ("running", "source"), ("running", "phase")],
)
def test_wandb_worker_timeout_says_whether_the_run_answered(
    wandb_worker_sdk, tmp_path, answer, limit
):
    """The source's timeout after transport failures is unreadable and after an unfinished run fails it.

    A phase deadline nearer than the source's timeout ends either poll as the phase interruption,
    although the worker stops a reserve before it and answers with the clock still short of it.
    """
    from phasesweep.evidence.wandb import WandbPollTimeout

    wandb_worker_sdk(f"""
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                if {answer!r} == "connection":
                    raise ConnectionError("tracker unreachable")
                return type("Run", (), {{"state": "running", "summary_metrics": {{}}}})()
    """)
    phase = limit == "phase"
    source = WandbExtractor(
        type="wandb",
        entity="e",
        project="p",
        metric_key="loss",
        poll_seconds=0.01,
        timeout_seconds=10 * _WORKER_POLL_BUDGET_SECONDS if phase else _WORKER_POLL_BUDGET_SECONDS,
    )
    deadline = time.monotonic() + _WORKER_POLL_BUDGET_SECONDS if phase else None
    with pytest.raises(ExtractorError) as refused:
        run_extractor(make_trial_context(tmp_path, wandb=source), source, deadline=deadline)
    assert isinstance(refused.value, DeadlineExceededError) is phase
    assert isinstance(refused.value, EvidenceUnreadableError) is (
        answer == "connection" and not phase
    )
    timeout = refused.value.__cause__
    assert isinstance(timeout, WandbPollTimeout)
    assert timeout.reached is (answer == "running")


@pytest.mark.parametrize(
    ("server", "unreadable"),
    [
        ("refused", True),
        ("refused-cause", True),
        ("refused-context", True),
        ("denied", True),
        ("failed-run", False),
        ("missing-run", True),
        ("deleted-run", False),
    ],
)
def test_mlflow_capture_is_unreadable_only_when_mlflow_gave_no_answer(
    tmp_path, monkeypatch, server, unreadable
):
    """A refused connection or denied access leaves the evidence unreadable; a FAILED or deleted run fails it."""
    import errno

    import mlflow
    from mlflow.exceptions import MlflowException
    from mlflow.protos import databricks_pb2
    from requests.exceptions import ConnectionError as RequestsConnectionError

    from phasesweep.evidence.evaluation import _capture_mlflow
    from phasesweep.tracking.mlflow import OperationUnavailableError
    from tests.tracking_helpers import bind_mlflow_attempt, mlflow_run, run_mlflow_worker_in_process

    binding, ctx = bind_mlflow_attempt(tmp_path)

    def get_run(_run_id):
        if server == "refused":
            raise MlflowException("private") from ConnectionRefusedError(
                errno.ECONNREFUSED, "private"
            )
        if server in {"refused-cause", "refused-context"}:
            try:
                raise RequestsConnectionError("private wrapper") from ConnectionRefusedError(
                    errno.ECONNREFUSED, "private endpoint"
                )
            except RequestsConnectionError as exc:
                wrapper = exc
            failure = MlflowException("private")
            if server == "refused-cause":
                raise failure from wrapper
            # An implicit context, which a cause clause would replace and `from None` suppress.
            failure.__context__ = wrapper
            raise failure
        if server == "denied":
            raise MlflowException("private", error_code=databricks_pb2.PERMISSION_DENIED)
        if server == "missing-run":
            raise MlflowException("private", error_code=databricks_pb2.RESOURCE_DOES_NOT_EXIST)
        if server == "deleted-run":
            run = mlflow_run(binding)
            run.info.lifecycle_stage = "deleted"
            return run
        return mlflow_run(binding, status="FAILED")

    monkeypatch.setattr(
        mlflow, "MlflowClient", lambda tracking_uri: SimpleNamespace(get_run=get_run)
    )

    run_mlflow_worker_in_process(monkeypatch)
    with pytest.raises(ExtractorError) as refused:
        _capture_mlflow(ctx, deadline=None)
    assert isinstance(refused.value, EvidenceUnreadableError) is unreadable
    assert "private" not in str(refused.value)
    if server.startswith("refused"):
        assert isinstance(refused.value.__cause__, OperationUnavailableError)
        assert "connection" in str(refused.value).lower()
        assert "refused" in str(refused.value).lower()


@pytest.mark.parametrize("definite_gate", [False, True], ids=["unreadable-only", "with-definite"])
def test_a_definite_gate_failure_outranks_an_unreadable_one(tmp_path, monkeypatch, definite_gate):
    """A result is unreadable only when every failed gate is; one definite failure fails the trial."""
    from phasesweep.config.models import Metric
    from phasesweep.engine.trial import ExecutedTrial, extract_trial_result
    from phasesweep.evidence.models import RequiredFileGate
    from phasesweep.evidence.wandb import WandbSetupError
    from phasesweep.runtime.process import ProcessResult

    def denied(**kwargs):
        raise WandbSetupError("attempt-test", "HTTPError (HTTP 401)")

    monkeypatch.setattr("phasesweep.evidence.evaluation.poll_wandb_summary", denied)
    (tmp_path / "r.json").write_text(json.dumps({"x": 0.5}))
    experiment = make_experiment(
        metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key="x"))
    )
    gates = [
        WandbSummaryRequiredGate(
            type="wandb_summary_required", entity="e", project="p", keys=["done"]
        )
    ]
    if definite_gate:
        gates.append(RequiredFileGate(type="required_file", path="checkpoint.pt"))
    result = extract_trial_result(
        experiment=experiment,
        executed=ExecutedTrial(
            make_trial_context(tmp_path, wandb=gates[0]), ProcessResult(0, False, -1, 1.0)
        ),
        gates=gates,
    )
    assert result.failure_reason is not None
    assert result.gate_results is not None
    assert [gate.passed for gate in result.gate_results] == [False] * len(gates)
    assert result.evidence_unreadable is not definite_gate
    assert not result.deadline_exhausted


def test_wandb_worker_transfers_only_requested_evidence(wandb_worker_sdk, tmp_path, monkeypatch):
    from phasesweep.evidence.wandb import locate_wandb_position, poll_wandb_summary
    from phasesweep.runtime.process import read_attempt_lifecycle

    monkeypatch.setenv("WANDB_API_KEY", "excluded-parent-secret")
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    wandb_worker_sdk("""
        import os
        class Run:
            state = "finished"
            summary_metrics = {"loss": 0.25, "_step": 7, "done": object(), "unrelated": object()}
            history_keys = {"lastStep": 7, "keys": {"loss": {"typeCounts": [{"count": 2}]},
                                                    "_step": {"typeCounts": [{"count": 2}]}}}
            def load(self, force=False):
                pass
            def history(self, keys, samples=500, pandas=True):
                return [{"loss": 0.25, "_step": 7}]
        class Api:
            def __init__(self, **kwargs):
                assert "WANDB_API_KEY" not in os.environ
                assert os.environ["HTTPS_PROXY"] == "https://transport.test"
                assert "PYTHONHOME" not in os.environ
                assert os.environ["DO_NOT_TRACK"] == "1"
                assert kwargs["overrides"] == {"base_url": "https://example.test"}
            def run(self, path):
                assert path == "entity/project/attempt"
                return Run()
    """)
    target = {
        "base_url": "https://example.test",
        "entity": "entity",
        "project": "project",
        "run_id": "attempt",
        "attempt_id": "attempt",
        "attempt_dir": tmp_path,
        "poll_seconds": 0.01,
        "timeout_seconds": 5,
        "environment": {"HTTPS_PROXY": "https://transport.test", "PYTHONHOME": "/trainer/python"},
    }
    capture = poll_wandb_summary(
        **target, required_keys=["loss"], presence_keys=["done", "missing"]
    )
    assert capture == {
        "values": {"loss": 0.25},
        "present_keys": ["done"],
        "retrieved_at": capture["retrieved_at"],
    }
    assert read_attempt_lifecycle(tmp_path, expected_attempt_id="attempt").cleanup_confirmed
    # The advisory position is a separate request in the same attempt slot.
    assert locate_wandb_position(**target, metric_key="loss", axis="_step", value=0.25) == 7
    assert read_attempt_lifecycle(tmp_path, expected_attempt_id="attempt").cleanup_confirmed


@pytest.mark.integration
def test_wandb_missing_summary_key_reports_available_names_after_polling(
    wandb_worker_sdk, tmp_path
):
    """A finished summary that never gains the key fails at the deadline, naming the missing and available keys."""
    calls = tmp_path / "lookup-count"
    wandb_worker_sdk(f"""
        from pathlib import Path
        class Run:
            state = "finished"
            summary_metrics = {{"eval/loss": 0.25, "train/runtime": 123456.789}}
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                target = Path({str(calls)!r})
                target.write_text(str(int(target.read_text()) + 1) if target.exists() else "1")
                return Run()
    """)
    extractor = WandbExtractor(
        type="wandb",
        entity="e",
        project="p",
        metric_key="eval_loss",
        poll_seconds=0.02,
        timeout_seconds=_WORKER_POLL_BUDGET_SECONDS,
    )

    with pytest.raises(ExtractorError) as caught:
        run_extractor(make_trial_context(tmp_path, wandb=extractor), extractor)

    message = str(caught.value)
    assert "eval_loss" in message
    assert "available" in message.lower()
    assert "eval/loss" in message
    assert "train/runtime" in message
    assert "123456.789" not in message
    assert int(calls.read_text()) > 1


@pytest.mark.parametrize("stage", ["constructor", "lookup"])
@pytest.mark.integration
def test_wandb_supervision_bounds_blocked_sdk_and_descendants(wandb_worker_sdk, tmp_path, stage):
    from phasesweep.evidence.wandb import WandbPollTimeout, poll_wandb_summary
    from phasesweep.runtime.reaper import is_pid_alive
    from tests.conftest import is_pid_zombie

    pid_file = tmp_path / "descendant"
    wandb_worker_sdk(f"""
        import os, subprocess, sys, time
        from pathlib import Path
        def block():
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            Path({str(pid_file)!r}).write_text(str(child.pid))
            time.sleep(60)
        class Api:
            def __init__(self, **kwargs):
                if {stage!r} == "constructor": block()
            def run(self, path):
                block()
    """)
    start = time.monotonic()
    with pytest.raises(WandbPollTimeout):
        poll_wandb_summary(
            base_url="https://example.test",
            entity="e",
            project="p",
            run_id="attempt",
            attempt_id="attempt",
            attempt_dir=tmp_path,
            poll_seconds=0.01,
            timeout_seconds=2,
        )
    assert time.monotonic() - start < 12
    pid = int(pid_file.read_text())
    assert not is_pid_alive(pid) or is_pid_zombie(pid)


@pytest.mark.parametrize(
    "content,key,diagnostic",
    [
        (None, "loss", "PHASESWEEP_TRIAL_DIR"),
        ('{"m": {"score": 1}}', "m.loss", "'m' has 'score'"),
        ('{"loss": NaN}', "loss", "not a finite number"),
        ('{"loss": "1.25"}', "loss", "(str) is not a number"),
        ('{"loss": true}', "loss", "(bool) is not a number"),
    ],
)
def test_json_extractor_reports_missing_or_nonnumeric_values(tmp_path, content, key, diagnostic):
    """A failed JSON objective reports where the trainer or reading config needs correction."""
    target = tmp_path / "result.json"
    if content is not None:
        target.write_text(content)
    cfg = JsonExtractor(type="json", path=target.name, key=key)
    with pytest.raises(ExtractorError) as failure:
        run_extractor(make_trial_context(tmp_path), cfg)
    assert diagnostic in str(failure.value)


@pytest.mark.parametrize(
    "filename,cfg",
    [
        ("result.json", JsonExtractor(type="json", path="result.json", key="x")),
        (
            "result.json",
            JsonEnvelopeExtractor(
                type="json_envelope",
                objective_name="val_loss",
                split="validation",
                policy="final_checkpoint",
            ),
        ),
    ],
    ids=["json", "envelope"],
)
def test_file_extractors_report_invalid_utf8_as_trial_evidence_failure(tmp_path, filename, cfg):
    (tmp_path / filename).write_bytes(b"\xff\xfe")
    with pytest.raises(ExtractorError, match="not valid UTF-8"):
        run_extractor(make_trial_context(tmp_path), cfg)


def test_log_regex_matches_around_an_invalid_byte_and_digests_the_original_bytes(tmp_path):
    """The log reader replaces invalid bytes when matching and records the original bytes and reader revision."""
    content = b"\xff progress\nvalue=0.5 \xfe\n"
    (tmp_path / "stdout.log").write_bytes(content)
    cfg = LogRegexExtractor(
        type="log_regex", file="stdout.log", pattern=r"value=(?P<value>[0-9.]+)"
    )
    provenance: dict[str, object] = {}
    assert run_extractor(make_trial_context(tmp_path), cfg, provenance=provenance) == 0.5
    assert provenance["extractor"] == {
        "kind": "log_regex",
        "config_sha256": canonical_json_sha256(
            {**cfg.model_dump(mode="json"), "evaluation_revision": 4}
        ),
    }
    assert provenance["source"] == {
        "kind": "file",
        "path": "stdout.log",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "matched_line": 2,
        "match_count": 1,
    }


@pytest.fixture
def envelope_evidence():
    payload = {
        "schema_version": 1,
        "status": "complete",
        "generation_id": "generation-test",
        "attempt_id": "attempt-test",
        "overrides_sha256": "a" * 64,
        "objective": {"name": "val_loss", "split": "validation", "value": 0.25},
        "evaluation": {
            "policy": "final_checkpoint",
            "checkpoint": "final.pt",
            "step": 1000,
        },
    }
    cfg = JsonEnvelopeExtractor(
        type="json_envelope",
        path="result.json",
        objective_name="val_loss",
        split="validation",
        policy="final_checkpoint",
    )
    return payload, cfg


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("attempt_id",), "prior-attempt", "does not match attempt"),
        (("generation_id",), "prior-generation", "does not match generation"),
        (("overrides_sha256",), "b" * 64, "resolved overrides"),
        (("status",), "failed", "status='complete'"),
        (("objective", "name"), "train_loss", "objective 'val_loss'"),
        (("evaluation", "policy"), "last_periodic", "policy 'final_checkpoint'"),
        (("evaluation", "step"), 900, "step 1000"),
    ],
)
def test_json_envelope_rejects_mismatched_provenance(
    tmp_path, envelope_evidence, path, value, match
):
    payload, cfg = envelope_evidence
    target = payload
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    (tmp_path / "result.json").write_text(json.dumps(payload))
    cfg = cfg.model_copy(update={"checkpoint": "final.pt", "expected_step": 1000})

    with pytest.raises(ExtractorError, match=match):
        run_extractor(make_trial_context(tmp_path), cfg)


@pytest.mark.parametrize(
    ("select", "line", "expected", "match_count"),
    [
        ("last", "loss=9 loss=1\n", 1.0, 2),
        ("min", "loss=0.5, loss=bad loss=9 loss=1\n", 1.0, 2),
        ("max", "loss=1 loss=9\n", 9.0, 2),
        ("first", "loss=0.5, loss=1\n", 1.0, 1),
    ],
)
def test_log_regex_considers_every_numeric_match_per_line(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    select: str,
    line: str,
    expected: float,
    match_count: int,
) -> None:
    """One log line can contribute multiple numeric candidates."""
    raw = line.encode("utf-8")
    (tmp_path / "stdout.log").write_bytes(raw)
    cfg = LogRegexExtractor(type="log_regex", pattern=r"loss=(?P<value>[^\s]+)", select=select)

    provenance: dict = {}
    assert run_extractor(make_trial_context(tmp_path), cfg, provenance=provenance) == expected
    assert len(caplog.messages) == int(select in {"first", "min"})
    if caplog.messages:
        assert "capture '0.5,' on line 1" in caplog.messages[0]
    assert provenance["source"] == {
        "kind": "file",
        "path": "stdout.log",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "matched_line": 1,
        "match_count": match_count,
    }


@pytest.mark.parametrize(
    ("select", "text", "bad_line"),
    [
        ("min", "loss=nan\nloss=0.5\nloss=0.3\n", 1),
        ("min", "loss=0.5\nloss=0.3\nloss=nan\n", 3),
        ("min", "loss=0.5\nloss=inf\nloss=0.3\n", 2),
        ("max", "loss=nan\nloss=0.5\nloss=0.3\n", 1),
        ("max", "loss=0.5\nloss=0.3\nloss=nan\n", 3),
        ("max", "loss=0.5\nloss=-inf\n", 2),
    ],
)
def test_log_regex_min_max_fails_on_any_non_finite_match(
    tmp_path: Path, select: str, text: str, bad_line: int
) -> None:
    """A min or max over matches that include nan or inf fails naming the offending line."""
    (tmp_path / "stdout.log").write_text(text, encoding="utf-8")
    cfg = LogRegexExtractor(type="log_regex", pattern=r"loss=(?P<value>[^\s]+)", select=select)
    provenance: dict = {}
    with pytest.raises(
        ExtractorError,
        match=rf"non-finite match on line {bad_line}\b.*cannot score this trial",
    ):
        run_extractor(make_trial_context(tmp_path), cfg, provenance=provenance)
    assert "source" not in provenance


def test_log_regex_streams_carriage_return_progress_lines(tmp_path):
    """CR-only progress output must not be accumulated as one binary line."""
    raw = b"eval_loss=1.0\r" * 10_000
    (tmp_path / "stdout.log").write_bytes(raw)
    cfg = LogRegexExtractor(
        type="log_regex",
        file="stdout.log",
        pattern=r"eval_loss=(?P<value>[0-9.eE+-]+)",
        select="last",
    )

    provenance: dict = {}
    tracemalloc.start()
    try:
        value = run_extractor(make_trial_context(tmp_path), cfg, provenance=provenance)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert value == 1.0
    assert provenance["source"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert provenance["source"]["size_bytes"] == len(raw)
    assert provenance["source"]["matched_line"] == 10_000
    assert provenance["source"]["match_count"] == 10_000
    assert peak_bytes < len(raw) * 8


def test_log_regex_first_hashes_invalid_utf8_suffix_without_decoding_it(tmp_path):
    """First-match selection still hashes later bytes without validating them."""
    raw = b"eval_loss=1.0\n\xff"
    (tmp_path / "stdout.log").write_bytes(raw)
    cfg = LogRegexExtractor(
        type="log_regex",
        file="stdout.log",
        pattern=r"eval_loss=(?P<value>[0-9.eE+-]+)",
        select="first",
    )

    provenance: dict = {}
    assert run_extractor(make_trial_context(tmp_path), cfg, provenance=provenance) == 1.0
    assert provenance["source"]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert provenance["source"]["size_bytes"] == len(raw)


@pytest.mark.integration
def test_wandb_missing_run_worker_names_target_and_init_overrides(
    wandb_worker_sdk,
    tmp_path: Path,
) -> None:
    """A missing-run deadline crosses the supervised worker with concrete init advice."""
    wandb_worker_sdk("""
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                raise ValueError(f"Could not find run {path}")
    """)
    source = WandbExtractor(
        type="wandb",
        entity="entity",
        project="project",
        metric_key="loss",
        poll_seconds=0.01,
        timeout_seconds=_WORKER_POLL_BUDGET_SECONDS,
    )
    context = make_trial_context(tmp_path, wandb=source)
    with pytest.raises(ExtractorError) as refused:
        run_extractor(context, source)
    message = str(refused.value)
    assert f"No W&B run {context.attempt_id!r} was found in entity/project" in message
    assert "The trainer should call wandb.init() without its own project, entity or id" in message
    assert "Last observation: ValueError" not in message
    assert len(message.splitlines()) == 1
