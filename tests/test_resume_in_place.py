"""A rerun continues in its trial's directory, whose value files are the trial's result whichever attempt wrote them."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Experiment, Metric, Observation, Phase
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.evidence import _verify_winner_evidence
from phasesweep.engine.paths import _attempt_dir, _experiment_dir, _phase_dir, _trial_dir_for
from phasesweep.engine.selection import _ranked_code_sources
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    CODE_STATE_ATTR,
    EARLIER_ATTEMPT_RESULT_ATTR,
    FAILURE_REASON_ATTR,
    GENERATION_ID_ATTR,
    LEFT_NOTHING_TO_SCORE_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _parsed_trial_outcome,
)
from phasesweep.engine.trial import ExecutedTrial, extract_trial_result, result_verdict
from phasesweep.engine.trial_dirs import (
    TrialDirectory,
    _expected_trial_dir_name,
    _trial_dir_for_attempt,
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.evidence.baseline import (
    EVIDENCE_BASELINE_FILE,
    read_evidence_baseline,
    write_evidence_baseline,
)
from phasesweep.evidence.evaluation import (
    ExtractorError,
    NothingToScoreError,
    TrialContext,
    run_extractor,
)
from phasesweep.evidence.mlflow import observation_id
from phasesweep.evidence.models import (
    JsonEnvelopeExtractor,
    JsonEqualsGate,
    JsonExtractor,
    LogRegexExtractor,
    MlflowExtractor,
    RequiredFileGate,
)
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import (
    ProcessResult,
    read_attempt_lifecycle,
    write_attempt_lifecycle,
)
from phasesweep.runtime.terminal import PhaseWarning
from phasesweep.tracking import mlflow as mlflow_worker
from tests.conftest import (
    addressed_phase_study,
    await_later_tick,
    invoke_cli,
    make_experiment,
    make_trial_context,
    phase_trials,
    reaped_pid,
    run_log_text,
    trial_outcome,
    write_experiment_config,
    write_trainer,
)
from tests.recovery_helpers import runner_once, write_trial_identity
from tests.tracking_helpers import mlflow_binding, mlflow_run

_JSON_METRIC = Metric(extractor=JsonExtractor(type="json", path="r.json", key="loss"))


def _age(path: Path) -> None:
    """Date a file's modification time an hour back, as an earlier attempt's write would be.

    Its change time becomes the time of this call, which no call can set back.

    :param Path path: File to backdate.
    """
    earlier = path.stat().st_mtime_ns - 3_600_000_000_000
    os.utime(path, ns=(earlier, earlier))


def _resumed_context(
    tmp_path: Path, extractor: JsonExtractor | LogRegexExtractor | JsonEnvelopeExtractor
) -> tuple[Path, TrialContext]:
    """Record a reused directory's baseline over files an earlier attempt left.

    :param Path tmp_path: Scratch directory holding ``trial`` and ``attempt``; ``trial`` is
        already populated.
    :param JsonExtractor | LogRegexExtractor | JsonEnvelopeExtractor extractor: The metric
        extractor.
    :return tuple[Path, TrialContext]: The trial directory and the rerun's context.
    """
    experiment = make_experiment(persistent=tmp_path, metric=Metric(extractor=extractor))
    trial_dir, attempt_dir = tmp_path / "trial", tmp_path / "attempt"
    attempt_dir.mkdir()
    for path in trial_dir.rglob("*"):
        if path.is_file() and not path.is_symlink():
            _age(path)
    await_later_tick(trial_dir)
    write_evidence_baseline(experiment, experiment.phases[0], trial_dir, attempt_dir, reused=True)
    return trial_dir, dataclasses.replace(
        make_trial_context(tmp_path),
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        baseline=read_evidence_baseline(attempt_dir),
    )


def _read(
    ctx: TrialContext, extractor: JsonExtractor | LogRegexExtractor | JsonEnvelopeExtractor
) -> tuple[float, bool]:
    """Read a value as a fresh extraction of the attempt would.

    :param TrialContext ctx: The rerun's context.
    :param JsonExtractor | LogRegexExtractor | JsonEnvelopeExtractor extractor: The metric
        extractor.
    :return tuple[float, bool]: The value, and whether an earlier attempt wrote its file.
    """
    ctx = dataclasses.replace(ctx, earlier_files=[])
    return run_extractor(ctx, extractor), bool(ctx.earlier_files)


@pytest.mark.parametrize("touch_only", [False, True], ids=["rewrite", "touch"])
def test_an_untouched_value_file_scores_as_an_earlier_attempts(
    tmp_path: Path, touch_only: bool
) -> None:
    """An untouched or relinked result in a reused directory scores as an earlier attempt's, and an identical rewrite or a touch scores as the attempt's own.

    :param Path tmp_path: Scratch directory for the trial and attempt.
    :param bool touch_only: Update the file timestamps without writing its bytes.
    """
    (tmp_path / "trial").mkdir()
    result = tmp_path / "trial" / "r.json"
    result.write_text('{"loss": 0.1}', encoding="utf-8")
    trial_dir, ctx = _resumed_context(tmp_path, _JSON_METRIC.extractor)
    assert _read(ctx, _JSON_METRIC.extractor) == (0.1, True)

    os.link(result, trial_dir / "r.bak")
    result.unlink()
    os.link(trial_dir / "r.bak", result)
    assert _read(ctx, _JSON_METRIC.extractor) == (0.1, True)

    if touch_only:
        result.touch()
    else:
        result.write_text('{"loss": 0.1}', encoding="utf-8")
    assert _read(ctx, _JSON_METRIC.extractor) == (0.1, False)


@pytest.mark.parametrize(
    ("content", "unscored"),
    [(None, True), ('{"loss": 0.', True), ('{"typo": 0.1}', False), ('{"loss": NaN}', False)],
    ids=["missing", "truncated", "key-missing", "non-finite"],
)
def test_a_reused_directory_without_a_readable_value_leaves_nothing_to_score(
    tmp_path: Path, content: str | None, unscored: bool
) -> None:
    """A missing result or an earlier attempt's file that does not parse leaves nothing to score, while a file that parses fails as evidence in a reused directory, and every failure is ordinary in a fresh one."""
    (tmp_path / "trial").mkdir()
    if content is not None:
        (tmp_path / "trial" / "r.json").write_text(content, encoding="utf-8")
    _, ctx = _resumed_context(tmp_path, _JSON_METRIC.extractor)
    with pytest.raises(ExtractorError) as raised:
        _read(ctx, _JSON_METRIC.extractor)
    assert isinstance(raised.value, NothingToScoreError) is unscored
    fresh = dataclasses.replace(ctx, baseline=ctx.baseline._replace(reused=False))
    with pytest.raises(ExtractorError) as raised:
        _read(fresh, _JSON_METRIC.extractor)
    assert not isinstance(raised.value, NothingToScoreError)


def test_an_earlier_attempts_unreadable_envelope_leaves_nothing_to_score(tmp_path: Path) -> None:
    """A truncated result envelope an earlier attempt left in a reused directory leaves nothing to score, as a truncated JSON file does; the readable envelope naming that attempt scores as its, and the same truncated bytes written after launch fail as the attempt's own malformed envelope.

    :param Path tmp_path: Scratch directory for the trial and attempt.
    """
    extractor = _ENVELOPE_METRIC.extractor
    assert isinstance(extractor, JsonEnvelopeExtractor)
    envelope = json.dumps(
        {
            "schema_version": 1,
            "status": "complete",
            "generation_id": "generation-first",
            "attempt_id": "attempt-first",
            "overrides_sha256": "a" * 64,
            "objective": {"name": "loss", "split": "validation", "value": 0.5},
            "evaluation": {"policy": "synthetic", "checkpoint": "c", "step": 5},
        }
    )
    result = tmp_path / "trial" / extractor.path
    result.parent.mkdir()
    result.write_text(envelope[:40], encoding="utf-8")
    _, ctx = _resumed_context(tmp_path, extractor)
    ctx = dataclasses.replace(ctx, earlier_attempts=(("generation-first", "attempt-first"),))
    with pytest.raises(NothingToScoreError, match="Invalid JSON envelope"):
        _read(ctx, extractor)

    result.write_text(envelope, encoding="utf-8")
    _age(result)
    assert _read(ctx, extractor) == (0.5, True)

    result.write_text(envelope[:40], encoding="utf-8")
    with pytest.raises(ExtractorError, match="Invalid JSON envelope") as raised:
        _read(ctx, extractor)
    assert not isinstance(raised.value, NothingToScoreError)


@pytest.mark.parametrize("absent", ["gate", "constraint"])
@pytest.mark.parametrize(
    ("objective", "rewritten", "outcome"),
    [
        ("r.json", True, "failure"),
        ("r.json", False, "interrupted"),
        ("stdout.log", False, "failure"),
    ],
    ids=["own-file", "earlier-file", "own-stream"],
)
def test_a_rerun_that_wrote_its_objective_fails_for_other_missing_evidence(
    tmp_path: Path, objective: str, rewritten: bool, outcome: str, absent: str
) -> None:
    """A rerun whose objective is its own trained, so a gated file or a constraint's file it never wrote fails the trial as in a first attempt, even beside a gate met by an earlier attempt's file; a rerun that left the earlier attempt's objective as it was found its training finished and is owed a fresh directory."""
    extractor = (
        JsonExtractor(type="json", path="r.json", key="loss")
        if objective == "r.json"
        else LogRegexExtractor(
            type="log_regex", file="stdout.log", pattern=r"x=(?P<value>[0-9.]+)", select="last"
        )
    )
    (tmp_path / "trial").mkdir()
    for name in ("r.json", "meta.json"):
        (tmp_path / "trial" / name).write_text('{"loss": 0.1}', encoding="utf-8")
    trial_dir, ctx = _resumed_context(tmp_path, extractor)
    (ctx.attempt_dir / "stdout.log").write_text("x=0.1\n", encoding="utf-8")
    if rewritten:
        (trial_dir / "r.json").write_text('{"loss": 0.1}', encoding="utf-8")
    size = Constraint(
        name="size", max=1, extractor=JsonExtractor(type="json", path="size.json", key="size")
    )
    result = extract_trial_result(
        experiment=make_experiment(
            metric=Metric(extractor=extractor), constraints=[size] if absent == "constraint" else []
        ),
        executed=ExecutedTrial(ctx, ProcessResult(0, False, -1, 1.0)),
        gates=[
            JsonEqualsGate(type="json_equals", path="meta.json", key="loss", value=0.1),
            RequiredFileGate(type="required_file", path="final.pt"),
        ],
    )
    verdict = result_verdict(result)
    assert verdict is not None and verdict.outcome == outcome
    missing = "final.pt is missing" if absent == "gate" else "size.json"
    assert missing in str(verdict.cause)
    assert ("wrote no result there" in str(verdict.cause)) is (outcome == "interrupted")


def test_a_same_size_copy_preserving_mtime_is_fresh(tmp_path: Path) -> None:
    """Score a copy that changes only the recorded file's change time.

    :param Path tmp_path: Scratch directory for the trial and attempt.
    """
    result = tmp_path / "trial" / "r.json"
    result.parent.mkdir()
    result.write_text('{"loss": 0.1}', encoding="utf-8")
    _, ctx = _resumed_context(tmp_path, _JSON_METRIC.extractor)
    prior = result.stat()

    source = tmp_path / "source.json"
    source.write_text('{"loss": 0.2}', encoding="utf-8")
    os.utime(source, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    shutil.copy2(source, result)
    copied = result.stat()
    assert (copied.st_size, copied.st_mtime_ns) == (prior.st_size, prior.st_mtime_ns)
    assert run_extractor(ctx, _JSON_METRIC.extractor) == 0.2


def test_a_resumed_log_is_scored_from_every_line(tmp_path: Path) -> None:
    """A trainer log kept across attempts selects over the earlier attempt's lines too once the rerun appends, and scores as the earlier attempt's while untouched."""
    extractor = LogRegexExtractor(
        type="log_regex", file="train.log", pattern=r"x=(?P<value>[0-9.]+)", select="min"
    )
    (tmp_path / "trial").mkdir()
    log = tmp_path / "trial" / "train.log"
    log.write_text("x=0.5\nx=0.1\n", encoding="utf-8")
    _, ctx = _resumed_context(tmp_path, extractor)
    assert _read(ctx, extractor) == (0.1, True)

    with log.open("a", encoding="utf-8") as stream:
        stream.write("x=0.7\n")
    provenance: JsonObject = {}
    assert run_extractor(ctx, extractor, provenance=provenance) == 0.1
    assert provenance["source"] == {
        "kind": "file",
        "path": "train.log",
        "sha256": hashlib.sha256(b"x=0.5\nx=0.1\nx=0.7\n").hexdigest(),
        "size_bytes": 18,
        "matched_line": 2,
        "match_count": 3,
    }


def test_a_reread_refuses_a_file_a_retry_rewrote_in_its_launch_second(tmp_path: Path) -> None:
    """An earlier attempt's re-read refuses the file a retry rewrote even when the file's stamp predates the retry's recorded launch time, as on a filesystem with one-second timestamps; the retry scores it.

    :param Path tmp_path: Scratch directory for the experiment and trainer.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import json, os
        from pathlib import Path
        result = Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "r.json"
        result.write_text(json.dumps({"loss": 2 if result.exists() else 1}))
        """,
    )
    first = Phase(name="p", n_trials=1, gpu_policy="none")
    retried = first.model_copy(update={"n_trials": 2})
    typo = Metric(extractor=JsonExtractor(type="json", path="r.json", key="typo"))
    for phase in (first, retried):
        misread = make_experiment(persistent=tmp_path, trainer=trainer, metric=typo, phases=[phase])
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(misread)
    _, retry = addressed_phase_study(misread).get_trials()
    trial_dir = Path(retry.user_attrs[TRIAL_DIR_ATTR])
    record = (
        _attempt_dir(trial_dir.parent, retry.user_attrs[ATTEMPT_ID_ATTR]) / EVIDENCE_BASELINE_FILE
    )
    baseline = json.loads(record.read_text(encoding="utf-8"))
    # A one-second filesystem stamps a write in the retry's launch second before its launch time.
    baseline["launched_at"] = (trial_dir / "r.json").stat().st_ctime_ns / 1e9 + 0.5
    record.write_text(json.dumps(baseline), encoding="utf-8")

    corrected = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=_JSON_METRIC, phases=[retried]
    )
    assert run_experiment(corrected)["p"].metric == 2
    older, rerun = addressed_phase_study(corrected).get_trials()
    assert older.value is None
    assert "may come from a later attempt" in older.user_attrs[FAILURE_REASON_ATTR]
    assert rerun.value == 2


def _interrupt_first_attempt(
    tmp_path: Path, body: str, metric: Metric, *, observe: list[Observation] | None = None
) -> Experiment:
    """Run the trainer under a runner process, SIGKILL the runner once the first attempt is ready.

    The trainer touches ``tmp_path / "first"`` and then sleeps, so the next run's recovery
    stops it and its trial reruns.

    :param Path tmp_path: Scratch directory.
    :param str body: Trainer body; the first attempt touches the marker and sleeps.
    :param Metric metric: The experiment's metric.
    :param list[Observation] | None observe: Optional observations, defaults to None.
    :return Experiment: The persistent one-trial experiment, its first trial left RUNNING.
    """
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trainer(tmp_path / "trainer.py", body),
        metric=metric,
        observe=observe,
        n_trials=1,
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    with runner_once(config, tmp_path / "first"):
        pass
    return experiment


_FIRST_THEN = """
import json, os, sys, time
from pathlib import Path
trial = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
first = Path({first!r})
if not first.exists():
{first_body}
    first.touch()
    time.sleep(60)
{rerun_body}
"""


def _trainer(tmp_path: Path, first_body: str, rerun_body: str) -> str:
    """Return a trainer whose first attempt runs ``first_body`` and waits to be stopped.

    :param Path tmp_path: Scratch directory holding the marker.
    :param str first_body: Statements of the first attempt, indented by four spaces.
    :param str rerun_body: Statements of every later attempt, unindented.
    :return str: The trainer body.
    """
    return _FIRST_THEN.format(
        first=str(tmp_path / "first"), first_body=first_body, rerun_body=rerun_body
    )


_SKIPS_WHEN_DONE = """
with first.with_name("launches.txt").open("a") as launches:
    launches.write("launch\\n")
if (trial / "ckpt.txt").exists() and (trial / "ckpt.txt").read_text() == "5":
    sys.exit(0)
for step in range(5):
    (trial / "ckpt.txt").write_text(str(step + 1))
(trial / "r.json").write_text(json.dumps({"loss": 0.5}))
"""


@pytest.mark.integration
@pytest.mark.parametrize("fresh_rerun", ["trains", "writes nothing"])
def test_a_rerun_that_leaves_nothing_to_score_reruns_once_in_a_fresh_directory(
    tmp_path: Path, fresh_rerun: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A rerun in its trial's directory that exits 0 over the checkpoint an interrupted attempt left, with no result file, is interrupted and reruns from step 0 in a fresh directory; that rerun completes when it trains, and when it writes nothing either it fails like a first attempt and is not rerun again."""
    rerun_body = _SKIPS_WHEN_DONE if fresh_rerun == "trains" else "sys.exit(0)"
    experiment = _interrupt_first_attempt(
        tmp_path, _trainer(tmp_path, _CHECKPOINTING, rerun_body), _JSON_METRIC
    )
    caplog.clear()
    caplog.set_level("INFO", logger="phasesweep.report")

    if fresh_rerun == "trains":
        winner = run_experiment(experiment)["p"]
    else:
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment)

    first, in_place, fresh = phase_trials(experiment)
    assert in_place.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]
    assert in_place.user_attrs[LEFT_NOTHING_TO_SCORE_ATTR] is True
    outcome = _parsed_trial_outcome(in_place.user_attrs[TRIAL_OUTCOME_ATTR])
    assert outcome is not None and outcome.outcome == "interrupted"
    assert f"{first.user_attrs[TRIAL_DIR_ATTR]}/r.json" in str(outcome.cause)
    assert str(outcome.cause).endswith(
        "the trainer exited 0 in a directory an earlier attempt used and wrote no result there"
    )
    lines = [record.getMessage() for record in caplog.records if record.name == "phasesweep.report"]
    (interrupted_line,) = [
        line for line in lines if f"trial {in_place.number}  INTERRUPTED" in line
    ]
    assert f"reason: {str(outcome.cause).splitlines()[0]}" in interrupted_line
    (rerun_line,) = [line for line in lines if f"RERUN of trial {in_place.number}" in line]
    assert "reason:" not in rerun_line
    # A rerun names a source's directory only when it runs there.
    (fresh_start,) = [line for line in lines if f"trial {fresh.number}  RUNNING" in line]
    assert "'s directory" not in fresh_start
    # The restart is a phase warning of the rerunning trial, drawn in the phase column.
    (restart,) = [
        r.msg
        for r in caplog.records
        if isinstance(r.msg, PhaseWarning) and r.msg.text.startswith("reruns trial")
    ]
    assert str(restart) == (
        f"[p/trial_{fresh.number}] reruns trial {in_place.number} in a new directory: its trainer "
        "exited 0 there and wrote no result."
    )
    assert restart.render(100, color=False, phase_width=1)[0].startswith(
        f"p  warning: trial {fresh.number}: reruns trial {in_place.number} in a new directory"
    )
    assert fresh.user_attrs[RERUN_OF_ATTR] == in_place.number
    assert (
        Path(fresh.user_attrs[TRIAL_DIR_ATTR]).name
        == _trial_dir_for(
            experiment, "p", fresh.number, attempt_id=fresh.user_attrs[ATTEMPT_ID_ATTR]
        ).name
    )
    assert LEFT_NOTHING_TO_SCORE_ATTR not in fresh.user_attrs
    outcome = _parsed_trial_outcome(fresh.user_attrs[TRIAL_OUTCOME_ATTR])
    assert outcome is not None
    if fresh_rerun == "trains":
        assert outcome.outcome == "success"
        assert winner.trial_number == fresh.number and winner.metric == 0.5
        assert (Path(fresh.user_attrs[TRIAL_DIR_ATTR]) / "ckpt.txt").read_text() == "5"
        assert EARLIER_ATTEMPT_RESULT_ATTR not in fresh.user_attrs
    else:
        assert outcome.outcome == "failure"
        assert "JSON file not found" in str(outcome.cause)


_ENVELOPE_METRIC = Metric(
    name="loss",
    extractor=JsonEnvelopeExtractor(
        type="json_envelope", objective_name="loss", split="validation", policy="synthetic"
    ),
)
_REPORTS_ENVELOPE = """
    from phasesweep.reporting import report_objective
    report_objective(0.5, name="loss", split="validation", policy="synthetic", checkpoint="c", step=5)
"""


@pytest.mark.integration
@pytest.mark.parametrize("objective", ["json", "envelope"])
@pytest.mark.parametrize("killed_before_evaluation", [False, True], ids=["live", "recovered"])
def test_a_rerun_that_skips_finished_training_scores_the_earlier_attempts_result(
    tmp_path: Path, killed_before_evaluation: bool, objective: str
) -> None:
    """An attempt interrupted after writing its final checkpoint and result, a JSON file or a result envelope naming that attempt, leaves its trial's result: the rerun that exits 0 at once over that checkpoint completes with it, with one launch and no retraining, whether the run evaluates the rerun or recovery does after the runner died before evaluation; ``run`` and ``status --trials`` say an earlier attempt wrote it, and the next run replays the winner, verifying it."""
    if objective == "json":
        metric = _JSON_METRIC
        first_body = _CHECKPOINTING + '    (trial / "r.json").write_text(json.dumps({"loss": 0.5}))'
    else:
        metric, first_body = _ENVELOPE_METRIC, _CHECKPOINTING + _REPORTS_ENVELOPE
    experiment = _interrupt_first_attempt(
        tmp_path, _trainer(tmp_path, first_body, _SKIPS_WHEN_DONE), metric
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    if killed_before_evaluation:
        program = """
import os, signal, sys
from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
from phasesweep.engine import phase

def die(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)

phase.extract_trial_result = die
run_experiment(load_experiment(sys.argv[1]))
"""
        runner = subprocess.run(
            [sys.executable, "-c", program, str(config)],
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert runner.returncode == -signal.SIGKILL, runner.stderr.decode()
        assert phase_trials(experiment)[1].state == optuna.trial.TrialState.RUNNING

    winner = run_experiment(experiment)["p"]
    first, rerun = phase_trials(experiment)
    assert rerun.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]
    assert rerun.user_attrs[EARLIER_ATTEMPT_RESULT_ATTR] is True
    assert winner.trial_number == rerun.number and winner.metric == 0.5
    assert (tmp_path / "launches.txt").read_text() == "launch\n"
    _verify_winner_evidence(experiment, experiment.phases[0], winner)
    note = "scored from a result an earlier attempt of this trial wrote"
    (line,) = [
        line for line in run_log_text(experiment).splitlines() if "trial 1  COMPLETE" in line
    ]
    assert f"reason: {note}" in line
    shown = invoke_cli(["status", str(config), "--trials"])
    assert " ".join(shown.output.split()).count(note) == 1
    invoke_cli(["show-winners", str(config)])
    replayed = run_experiment(experiment)["p"]
    assert (replayed.trial_number, replayed.metric) == (rerun.number, 0.5)
    assert (tmp_path / "launches.txt").read_text() == "launch\n"


@pytest.mark.integration
def test_pruning_preserves_the_earlier_writer_of_a_reread_file(tmp_path: Path) -> None:
    """Changing keys in a retained result keeps its attribution without affecting other files."""
    first = '    (trial / "r.json").write_text(json.dumps({"loss": 2, "aux": 3}))'
    later = """
if not (trial / "r.json").exists():
    (trial / "r.json").write_text(json.dumps({"loss": 1, "aux": 1}))
(trial / "fresh.json").write_text(json.dumps({"aux": 1 if not (trial / "ckpt.txt").exists() else 3}))
"""
    experiment = _interrupt_first_attempt(
        tmp_path,
        _trainer(tmp_path, _CHECKPOINTING + first, later),
        _JSON_METRIC,
        observe=[
            Observation(
                name="fresh", extractor=JsonExtractor(type="json", path="fresh.json", key="aux")
            )
        ],
    )
    phase = experiment.phases[0].model_copy(update={"n_trials": 2})
    experiment = experiment.model_copy(update={"phases": [phase]})
    assert run_experiment(experiment)["p"].metric == 1
    _, resumed, _ = phase_trials(experiment)
    assert resumed.user_attrs[EARLIER_ATTEMPT_RESULT_ATTR] is True
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    invoke_cli(["prune", str(config), "--confirm"])
    assert not Path(resumed.user_attrs[TRIAL_DIR_ATTR]).exists()
    for path in ("r.json", "fresh.json"):
        metric = Metric(extractor=JsonExtractor(type="json", path=path, key="aux"))
        reading = experiment.model_copy(update={"metric": metric})
        assert run_experiment(reading)["p"].metric == 1
        rows = addressed_phase_study(reading).get_trials(deepcopy=False)
        scored = next(row for row in rows if row.value == 3)
        assert bool(scored.user_attrs.get(EARLIER_ATTEMPT_RESULT_ATTR)) == (path == "r.json")


@pytest.mark.integration
def test_log_regex_reads_only_the_reruns_own_stdout(tmp_path: Path) -> None:
    """A rerun's ``log_regex`` metric reads its own captured stdout, never what the interrupted attempt printed."""
    body = _trainer(tmp_path, '    print("x=0.1", flush=True)', 'print("x=0.7")')
    metric = Metric(
        extractor=LogRegexExtractor(
            type="log_regex", pattern=r"x=(?P<value>[0-9.]+)", select="first"
        )
    )
    experiment = _interrupt_first_attempt(tmp_path, body, metric)

    assert run_experiment(experiment)["p"].metric == 0.7
    first, rerun = phase_trials(experiment)
    phase_dir = _phase_dir(experiment, "p")
    for trial, printed in ((first, "x=0.1\n"), (rerun, "x=0.7\n")):
        attempt_dir = _attempt_dir(phase_dir, trial.user_attrs[ATTEMPT_ID_ATTR])
        assert (attempt_dir / "stdout.log").read_text() == printed


_CHECKPOINTING = """
    for step in range(5):
        (trial / "ckpt.txt").write_text(str(step + 1))
"""
_RESUMING = """
start = int((trial / "ckpt.txt").read_text()) if (trial / "ckpt.txt").exists() else 0
for step in range(start, 8):
    (trial / "ckpt.txt").write_text(str(step + 1))
(trial / "r.json").write_text(json.dumps({"loss": float(start)}))
"""


@pytest.mark.integration
def test_a_killed_runs_trial_resumes_its_checkpoint_in_the_next_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After a runner SIGKILL, the next run reruns the trial in its own directory without a checkpoint warning, the trainer resumes its checkpoint and rewrites the interrupted attempt's result, which scores as its own, and each attempt keeps its own records."""
    first_body = _CHECKPOINTING + '    (trial / "r.json").write_text(json.dumps({"loss": 9.0}))'
    experiment = _interrupt_first_attempt(
        tmp_path, _trainer(tmp_path, first_body, _RESUMING), _JSON_METRIC
    )

    caplog.set_level("INFO", logger="phasesweep.report")
    winner = run_experiment(experiment)["p"]
    assert not [message for message in caplog.messages if "overwrit" in message]
    # The line names the directory and leaves what the trainer does there to the trainer.
    (start,) = [message for message in caplog.messages if "trial 1  RUNNING" in message]
    assert start.endswith("in trial 0's directory")
    first, rerun = phase_trials(experiment)
    assert EARLIER_ATTEMPT_RESULT_ATTR not in rerun.user_attrs
    # The rerun started from step 5, the checkpoint the stopped attempt left.
    assert winner.metric == 5.0 and winner.trial_number == rerun.number == 1
    assert rerun.user_attrs[RERUN_OF_ATTR] == first.number == 0
    trial_dir = Path(first.user_attrs[TRIAL_DIR_ATTR])
    assert Path(rerun.user_attrs[TRIAL_DIR_ATTR]) == trial_dir
    assert winner.trial_dir == f"{trial_dir.parent.name}/{trial_dir.name}"
    assert (trial_dir / "ckpt.txt").read_text() == "8"
    first_attempt = _attempt_dir(trial_dir.parent, first.user_attrs[ATTEMPT_ID_ATTR])
    rerun_attempt = _attempt_dir(trial_dir.parent, rerun.user_attrs[ATTEMPT_ID_ATTR])
    assert first_attempt != rerun_attempt
    stopped = read_attempt_lifecycle(first_attempt, expected_attempt_id=first_attempt.name)
    assert stopped is not None and stopped.ended_by == "cancelled"
    finished = read_attempt_lifecycle(rerun_attempt, expected_attempt_id=rerun_attempt.name)
    assert finished is not None and (finished.ended_by, finished.return_code) == ("trainer", 0)
    # The trainer sees one command across the chain: the directory's opener's names.
    assert (first_attempt / "command.txt").read_text() == (
        rerun_attempt / "command.txt"
    ).read_text()


@pytest.mark.integration
@pytest.mark.parametrize("directory_recorded", [False, True])
def test_recovery_of_an_interrupted_directory_reset(
    tmp_path: Path, directory_recorded: bool
) -> None:
    """Recovery uses a restored checkpoint until the reset's own directory reaches the ledger."""
    experiment = _interrupt_first_attempt(
        tmp_path, _trainer(tmp_path, _CHECKPOINTING, _RESUMING), _JSON_METRIC
    )
    (first,) = phase_trials(experiment)
    directory = Path(first.user_attrs[TRIAL_DIR_ATTR])
    saved = directory.rename(directory.with_name("saved-directory"))
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    program = """
import os, signal, sys
from phasesweep import run_experiment
from phasesweep.config.io import load_experiment
from phasesweep.engine import phase

def interrupt_launch(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)

if sys.argv[2] == "True":
    phase.prepare_trainer_input = interrupt_launch
else:
    register = phase._register_active_attempt
    def interrupt_registration(*args, **kwargs):
        register(*args, **kwargs)
        interrupt_launch()
    phase._register_active_attempt = interrupt_registration
run_experiment(load_experiment(sys.argv[1]))
"""
    runner = subprocess.run(
        [sys.executable, "-c", program, str(config), str(directory_recorded)],
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert runner.returncode == -signal.SIGKILL, runner.stderr.decode()
    first, unlaunched = phase_trials(experiment)
    assert unlaunched.state == optuna.trial.TrialState.RUNNING
    assert unlaunched.user_attrs[RERUN_OF_ATTR] == first.number
    assert (TRIAL_DIR_ATTR in unlaunched.user_attrs) is directory_recorded
    saved.rename(directory)

    winner = run_experiment(experiment)["p"]
    _, settled, rerun = phase_trials(experiment)
    outcome = _parsed_trial_outcome(settled.user_attrs[TRIAL_OUTCOME_ATTR])
    assert outcome is not None and outcome.outcome == "interrupted"
    assert rerun.user_attrs[RERUN_OF_ATTR] == unlaunched.number
    opener = settled if directory_recorded else first
    assert rerun.user_attrs[TRIAL_DIR_ATTR] == opener.user_attrs[TRIAL_DIR_ATTR]
    assert winner.metric == (0.0 if directory_recorded else 5.0)
    assert winner.trial_number == rerun.number
    assert (directory / "ckpt.txt").read_text() == ("5" if directory_recorded else "8")
    _verify_winner_evidence(experiment, experiment.phases[0], winner)


@pytest.mark.parametrize("gate_requires_metric", [False, True], ids=["constraint", "gate-too"])
def test_a_rerun_can_use_a_constraint_logged_once_on_the_first_attempt(
    gate_requires_metric: bool,
) -> None:
    """A step-zero constraint, and a gate requiring the same metric, are met by the earlier attempt's run when the retry logs it no more."""
    binding = mlflow_binding()
    prior = {**binding, "attempt_id": "d" * 32, "run_id": "earlier"}
    objective = MlflowExtractor(type="mlflow", metric_key="loss", select="min")
    count = MlflowExtractor(type="mlflow", metric_key="n_params", select="last")
    runs = {
        binding["run_id"]: mlflow_run(binding, metrics={"loss": 0.4}),
        prior["run_id"]: mlflow_run(prior, status="FAILED", metrics={"loss": 0.05, "n_params": 42}),
    }
    histories = {
        (binding["run_id"], "loss"): [SimpleNamespace(value=0.4, step=7, timestamp=3)],
        (prior["run_id"], "loss"): [
            SimpleNamespace(value=0.2, step=2, timestamp=1),
            SimpleNamespace(value=0.05, step=8, timestamp=2),
        ],
        (prior["run_id"], "n_params"): [SimpleNamespace(value=42, step=0, timestamp=1)],
    }
    client = SimpleNamespace(
        get_run=runs.__getitem__, get_metric_history=lambda run, key: histories[run, key]
    )
    request = {
        "binding": binding,
        "earlier": [prior],
        "query": {
            "revision": 1,
            "objective": objective.model_dump(),
            "constraints": {"size": count.model_dump()},
            "selections": {observation_id(s): s.model_dump() for s in (objective, count)},
            "gates": [{"type": "mlflow_required", "metrics": ["n_params"]}]
            if gate_requires_metric
            else [],
        },
        "settings": {"timeout_seconds": 1, "poll_seconds": 0.01},
        "timeout_at": time.monotonic() + 1,
    }
    capture = mlflow_worker._capture(client, request)
    assert capture["observations"][observation_id(count)] == {
        "value": 42.0,
        "step": 0,
        "timestamp": 1,
    }
    assert capture["observations"][observation_id(objective)]["value"] == 0.2
    assert capture["objective_run_id"] == prior["run_id"]
    assert capture["earlier_bindings"] == [prior]


def _interrupted(
    number: int, trial_dir: Path, attempt_id: str, **attrs: object
) -> optuna.trial.FrozenTrial:
    """Return a finished interrupted trial that recorded its directory and attempt."""
    return optuna.trial.create_trial(
        state=optuna.trial.TrialState.FAIL,
        user_attrs={
            TRIAL_OUTCOME_ATTR: trial_outcome(number + 1, "interrupted"),
            TRIAL_DIR_ATTR: str(trial_dir),
            ATTEMPT_ID_ATTR: attempt_id,
            **attrs,
        },
    )


def _trials(*trials: optuna.trial.FrozenTrial) -> dict[int, optuna.trial.FrozenTrial]:
    """Number hand-built trials as a study would, in the order given."""
    for number, trial in enumerate(trials):
        trial.number = number
    return {trial.number: trial for trial in trials}


def _waiting_rerun(source: int) -> optuna.trial.FrozenTrial:
    """Return the WAITING rerun that recovery schedules for ``source``."""
    return optuna.trial.create_trial(
        state=optuna.trial.TrialState.WAITING, user_attrs={RERUN_OF_ATTR: source}
    )


def test_a_rerun_refuses_a_directory_whose_source_cleanup_is_unconfirmed(tmp_path: Path) -> None:
    """A rerun may enter its source's directory only once that attempt's cleanup is confirmed, so two processes never write one directory."""
    experiment = make_experiment(workdir=tmp_path / "runs")
    source_dir = _trial_dir_for(experiment, "p", 0, attempt_id="a0")
    source_attempt = _attempt_dir(source_dir.parent, "a0")
    source_attempt.mkdir(parents=True)
    write_attempt_lifecycle(source_attempt, attempt_id="a0", state="launching")
    write_trial_identity(source_attempt, attempt_id="a0", pid=reaped_pid(), starttime=1)
    trials = _trials(_interrupted(0, source_dir, "a0"), _waiting_rerun(0))

    with pytest.raises(ProcessCleanupUncertainError, match="does not say that its trainer"):
        _trial_dir_for_attempt(experiment, "p", trials, trials[1], attempt_id="a1")

    write_attempt_lifecycle(
        source_attempt,
        attempt_id="a0",
        state="exited",
        ended_by="cancelled",
        cleanup_confirmed=True,
        duration_seconds=1.0,
    )
    source_dir.mkdir()
    assert _trial_dir_for_attempt(
        experiment, "p", trials, trials[1], attempt_id="a1"
    ) == TrialDirectory(source_dir, 0, "a0")


@pytest.mark.integration
def test_a_reruns_rerun_names_the_trial_that_opened_its_directory(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After two killed runners, the third attempt runs in the directory the first opened, and its start line names that trial, not the rerun between them."""
    first, second = tmp_path / "first", tmp_path / "second"
    body = f"""
import json, os, time
from pathlib import Path
for marker in (Path({str(first)!r}), Path({str(second)!r})):
    if not marker.exists():
        marker.touch()
        time.sleep(60)
(Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "r.json").write_text(json.dumps({{"loss": 1.0}}))
"""
    experiment = _interrupt_first_attempt(tmp_path, body, _JSON_METRIC)
    with runner_once(tmp_path / "experiment.yaml", second):
        pass

    caplog.set_level("INFO", logger="phasesweep.report")
    assert run_experiment(experiment)["p"].trial_number == 2
    (start,) = [message for message in caplog.messages if "trial 2  RUNNING" in message]
    assert start.endswith("in trial 0's directory")


def test_parallel_reruns_each_use_their_own_sources_directory(tmp_path: Path) -> None:
    """Reruns of different sources each continue their own source's directory, and an interrupted rerun's rerun keeps the original and is bound to the trial that opened it."""
    experiment = make_experiment(workdir=tmp_path / "runs")
    dirs = {
        name: _trial_dir_for(experiment, "p", number, attempt_id=name)
        for number, name in ((0, "a0"), (1, "a1"))
    }
    for attempt_id in ("a0", "a1", "a2"):
        attempt_dir = _attempt_dir(dirs["a0"].parent, attempt_id)
        attempt_dir.mkdir(parents=True)
        write_attempt_lifecycle(attempt_dir, attempt_id=attempt_id, state="allocated")
    for directory in dirs.values():
        directory.mkdir()
    trials = _trials(
        _interrupted(0, dirs["a0"], "a0"),
        _interrupted(1, dirs["a1"], "a1"),
        _interrupted(2, dirs["a0"], "a2", **{RERUN_OF_ATTR: 0}),
        _waiting_rerun(1),
        _waiting_rerun(2),
    )

    third = _trial_dir_for_attempt(experiment, "p", trials, trials[3], attempt_id="a3")
    fourth = _trial_dir_for_attempt(experiment, "p", trials, trials[4], attempt_id="a4")
    assert third == TrialDirectory(dirs["a1"], 1, "a1")
    assert fourth == TrialDirectory(dirs["a0"], 0, "a0")
    assert _expected_trial_dir_name(trials, trials[4]) == dirs["a0"].name


def test_tracking_and_code_revision_ancestry_stop_at_the_directory_opener(tmp_path: Path) -> None:
    """A fresh directory cuts off earlier attempts in live and recorded continuations."""
    experiment = make_experiment(workdir=tmp_path / "runs")
    original = _trial_dir_for(experiment, "p", 0, attempt_id="a0")
    fresh = _trial_dir_for(experiment, "p", 1, attempt_id="a1")
    fresh.mkdir(parents=True)
    waiting = _attempt_dir(fresh.parent, "a2")
    waiting.mkdir(parents=True)
    write_attempt_lifecycle(waiting, attempt_id="a2", state="allocated")
    code = {"commit": "a" * 40, "tree": "1" * 64, "diff": None}
    trials = _trials(
        _interrupted(0, original, "a0", **{GENERATION_ID_ATTR: "g0", CODE_STATE_ATTR: code}),
        _interrupted(
            1, fresh, "a1", **{RERUN_OF_ATTR: 0, GENERATION_ID_ATTR: "g1", CODE_STATE_ATTR: code}
        ),
        _interrupted(2, fresh, "a2", **{RERUN_OF_ATTR: 1, GENERATION_ID_ATTR: "g2"}),
        _waiting_rerun(2),
        _waiting_rerun(3),
    )

    study = optuna.create_study()
    study.add_trials(trials.values())
    root = _experiment_dir(experiment)
    attempts = producing_attempts((study,), root=root)
    launches = directory_launches(attempts, root)
    assert not directory_history(
        launches, fresh, trials, trials[1], attempts, attempt_id="a1"
    ).earlier
    assert directory_history(
        launches, fresh, trials, trials[2], attempts, attempt_id="a2"
    ).earlier == (("g1", "a1"),)
    assert directory_history(launches, fresh, trials, trials[4], attempts).earlier == (
        ("g1", "a1"),
        ("g2", "a2"),
    )
    assert _ranked_code_sources(study, list(trials.values()), [trials[1], trials[2]], root) == {
        2: [code]
    }
    assert _trial_dir_for_attempt(
        experiment, "p", trials, trials[4], attempt_id="a4", recovered=frozenset({2})
    ) == TrialDirectory(fresh, 1, "a1")
