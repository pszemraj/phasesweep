"""A rerun continues in its trial's directory, whose value files are the trial's result whichever attempt wrote them."""

from __future__ import annotations

import dataclasses
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Experiment, Metric
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.paths import _attempt_dir, _experiment_dir
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    EARLIER_ATTEMPT_RESULT_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _parsed_trial_outcome,
)
from phasesweep.engine.trial_dirs import (
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.evidence.baseline import (
    read_evidence_baseline,
    write_evidence_baseline,
)
from phasesweep.evidence.evaluation import (
    ExtractorError,
    NothingToScoreError,
    TrialContext,
    run_extractor,
)
from phasesweep.evidence.models import (
    JsonEnvelopeExtractor,
    JsonExtractor,
    LogRegexExtractor,
)
from phasesweep.runtime.process import (
    read_attempt_lifecycle,
)
from tests.conftest import (
    addressed_phase_study,
    await_later_tick,
    invoke_cli,
    make_experiment,
    make_trial_context,
    phase_trials,
    write_experiment_config,
    write_trainer,
)
from tests.recovery_helpers import runner_once

_EXTRACTOR = JsonExtractor(type="json", path="r.json", key="loss")
_JSON_METRIC = Metric(extractor=_EXTRACTOR)


def _age(path: Path) -> None:
    """Date a file's modification time an hour back, as an earlier attempt's write would be."""
    earlier = path.stat().st_mtime_ns - 3_600_000_000_000
    os.utime(path, ns=(earlier, earlier))


def _resumed_context(
    tmp_path: Path, extractor: JsonExtractor | LogRegexExtractor
) -> tuple[Path, TrialContext]:
    """Return the ``trial`` directory an earlier attempt populated and the context of a rerun there."""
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


def test_only_a_file_the_rerun_wrote_scores_as_its_own(tmp_path: Path) -> None:
    """In a reused directory, an earlier attempt's result scores as that attempt's, also once it is linked again, and a copy that keeps its size and modification time scores as the rerun's."""
    (tmp_path / "trial").mkdir()
    result = tmp_path / "trial" / "r.json"
    result.write_text('{"loss": 0.1}', encoding="utf-8")
    trial_dir, ctx = _resumed_context(tmp_path, _EXTRACTOR)
    os.link(result, trial_dir / "r.bak")
    assert run_extractor(ctx, _EXTRACTOR) == 0.1
    assert ctx.earlier_files

    source = tmp_path / "source.json"
    source.write_text('{"loss": 0.2}', encoding="utf-8")
    os.utime(source, ns=(result.stat().st_atime_ns, result.stat().st_mtime_ns))
    (trial_dir / "r.bak").unlink()
    shutil.copy2(source, result)
    ctx = dataclasses.replace(ctx, earlier_files=[])
    assert run_extractor(ctx, _EXTRACTOR) == 0.2
    assert not ctx.earlier_files


@pytest.mark.parametrize(
    ("content", "unscored"),
    [('{"loss": 0.', True), ('{"typo": 0.1}', False)],
    ids=["truncated", "key-missing"],
)
def test_an_earlier_attempts_truncated_result_leaves_nothing_to_score(
    tmp_path: Path, content: str, unscored: bool
) -> None:
    """An earlier attempt's file that does not parse leaves nothing to score, while one that parses without the key fails as evidence."""
    (tmp_path / "trial").mkdir()
    (tmp_path / "trial" / "r.json").write_text(content, encoding="utf-8")
    _, ctx = _resumed_context(tmp_path, _EXTRACTOR)
    with pytest.raises(ExtractorError) as raised:
        run_extractor(ctx, _EXTRACTOR)
    assert isinstance(raised.value, NothingToScoreError) is unscored


def test_a_resumed_log_is_scored_from_every_line(tmp_path: Path) -> None:
    """A trainer log kept across attempts selects over the earlier attempt's lines too once the rerun appends."""
    extractor = LogRegexExtractor(
        type="log_regex", file="train.log", pattern=r"x=(?P<value>[0-9.]+)", select="min"
    )
    (tmp_path / "trial").mkdir()
    log = tmp_path / "trial" / "train.log"
    log.write_text("x=0.5\nx=0.1\n", encoding="utf-8")
    _, ctx = _resumed_context(tmp_path, extractor)

    with log.open("a", encoding="utf-8") as stream:
        stream.write("x=0.7\n")
    assert run_extractor(ctx, extractor) == 0.1


def _interrupt_first_attempt(
    tmp_path: Path, body: str, metric: Metric, *, constraints: list[Constraint] | None = None
) -> Experiment:
    """SIGKILL the runner once the trainer's first attempt touched ``tmp_path / "first"`` and sleeps, so the next run's recovery stops it and its trial reruns."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trainer(tmp_path / "trainer.py", body),
        metric=metric,
        constraints=constraints,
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
    """Return a trainer whose first attempt runs ``first_body``, indented by four spaces, and waits to be stopped, and whose later attempts run ``rerun_body``."""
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
    tmp_path: Path, fresh_rerun: str
) -> None:
    """A rerun that exits 0 over an interrupted attempt's checkpoint without a result reruns from step 0 in a fresh directory, where no earlier attempt counts as its own; that rerun completes when it trains, and when it writes nothing either it fails and is not rerun again."""
    rerun_body = _SKIPS_WHEN_DONE if fresh_rerun == "trains" else "sys.exit(0)"
    experiment = _interrupt_first_attempt(
        tmp_path, _trainer(tmp_path, _CHECKPOINTING, rerun_body), _JSON_METRIC
    )

    if fresh_rerun == "trains":
        assert run_experiment(experiment)["p"].metric == 0.5
    else:
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment)

    first, in_place, fresh = phase_trials(experiment)
    outcomes = [
        _parsed_trial_outcome(trial.user_attrs[TRIAL_OUTCOME_ATTR]) for trial in (in_place, fresh)
    ]
    assert [outcome.outcome for outcome in outcomes if outcome is not None] == [
        "interrupted",
        "success" if fresh_rerun == "trains" else "failure",
    ]
    assert fresh.user_attrs[RERUN_OF_ATTR] == in_place.number
    opened = Path(first.user_attrs[TRIAL_DIR_ATTR])
    assert Path(in_place.user_attrs[TRIAL_DIR_ATTR]) == opened
    assert Path(fresh.user_attrs[TRIAL_DIR_ATTR]) != opened
    root = _experiment_dir(experiment)
    trials = {trial.number: trial for trial in (first, in_place, fresh)}
    attempts = producing_attempts((addressed_phase_study(experiment),), root=root)
    launches = directory_launches(attempts, root)
    earlier = [
        [
            attempt_id
            for _, attempt_id in directory_history(
                launches, Path(trial.user_attrs[TRIAL_DIR_ATTR]), trials, trial, attempts
            ).earlier
        ]
        for trial in (in_place, fresh)
    ]
    assert first.user_attrs[ATTEMPT_ID_ATTR] in earlier[0]
    assert not {t.user_attrs[ATTEMPT_ID_ATTR] for t in (first, in_place)} & set(earlier[1])


@pytest.mark.integration
def test_a_rerun_that_only_evaluated_trains_again_for_what_its_loop_logs(tmp_path: Path) -> None:
    """A trial stopped in its final evaluation resumes there and writes its objective without entering its loop, so the value only the loop prints comes from one training in a fresh directory."""
    loop = """
if not (trial / "ckpt.txt").exists():
    print("tok/sec: 5000", flush=True)
(trial / "ckpt.txt").touch()
(trial / "r.json").write_text(json.dumps({"loss": 0.5}))
"""
    speed = Constraint(
        name="speed",
        min=1,
        extractor=LogRegexExtractor(type="log_regex", pattern=r"tok/sec: (?P<value>[0-9.]+)"),
    )
    body = _trainer(tmp_path, '    (trial / "ckpt.txt").touch()', loop)
    experiment = _interrupt_first_attempt(tmp_path, body, _JSON_METRIC, constraints=[speed])

    assert run_experiment(experiment)["p"].metric == 0.5
    first, evaluated, trained = phase_trials(experiment)
    assert evaluated.user_attrs[TRIAL_DIR_ATTR] == first.user_attrs[TRIAL_DIR_ATTR]
    assert trained.user_attrs[TRIAL_DIR_ATTR] != first.user_attrs[TRIAL_DIR_ATTR]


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
@pytest.mark.parametrize(
    ("objective", "killed_before_evaluation"),
    [("json", False), ("envelope", True)],
    ids=["json-live", "envelope-recovered"],
)
def test_a_rerun_that_skips_finished_training_scores_the_earlier_attempts_result(
    tmp_path: Path, killed_before_evaluation: bool, objective: str
) -> None:
    """An attempt interrupted after its final checkpoint and result leaves its trial's result: the rerun that exits 0 over that checkpoint completes with it unretrained, also when recovery evaluates the rerun, ``status --trials`` says an earlier attempt wrote it, and the next run replays the winner."""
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
    assert winner.trial_number == rerun.number and winner.metric == 0.5
    shown = invoke_cli(["status", str(config), "--trials"])
    note = "scored from a result an earlier attempt of this trial wrote"
    assert note in " ".join(shown.output.split())
    replayed = run_experiment(experiment)["p"]
    assert (replayed.trial_number, replayed.metric) == (rerun.number, 0.5)
    assert (tmp_path / "launches.txt").read_text() == "launch\n"


@pytest.mark.integration
def test_log_regex_reads_only_the_reruns_own_stdout(tmp_path: Path) -> None:
    """A rerun's ``log_regex`` metric never reads what the interrupted attempt printed."""
    body = _trainer(tmp_path, '    print("x=0.1", flush=True)', 'print("x=0.7")')
    metric = Metric(
        extractor=LogRegexExtractor(
            type="log_regex", pattern=r"x=(?P<value>[0-9.]+)", select="first"
        )
    )
    experiment = _interrupt_first_attempt(tmp_path, body, metric)

    assert run_experiment(experiment)["p"].metric == 0.7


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
def test_a_killed_runs_trial_resumes_its_checkpoint_in_the_next_run(tmp_path: Path) -> None:
    """After a runner SIGKILL, the next run stops the trainer and reruns the trial in its own directory with the same command, where the trainer resumes its checkpoint and the result it rewrites scores as its own."""
    first_body = _CHECKPOINTING + '    (trial / "r.json").write_text(json.dumps({"loss": 9.0}))'
    experiment = _interrupt_first_attempt(
        tmp_path, _trainer(tmp_path, first_body, _RESUMING), _JSON_METRIC
    )

    winner = run_experiment(experiment)["p"]
    first, rerun = phase_trials(experiment)
    assert EARLIER_ATTEMPT_RESULT_ATTR not in rerun.user_attrs
    # The rerun started from step 5, the checkpoint the stopped attempt left.
    assert winner.metric == 5.0 and winner.trial_number == rerun.number == 1
    assert rerun.user_attrs[RERUN_OF_ATTR] == first.number == 0
    trial_dir = Path(first.user_attrs[TRIAL_DIR_ATTR])
    assert Path(rerun.user_attrs[TRIAL_DIR_ATTR]) == trial_dir
    assert (trial_dir / "ckpt.txt").read_text() == "8"
    first_attempt = _attempt_dir(trial_dir.parent, first.user_attrs[ATTEMPT_ID_ATTR])
    rerun_attempt = _attempt_dir(trial_dir.parent, rerun.user_attrs[ATTEMPT_ID_ATTR])
    assert first_attempt != rerun_attempt
    stopped = read_attempt_lifecycle(first_attempt, expected_attempt_id=first_attempt.name)
    assert stopped is not None and stopped.ended_by == "cancelled"
    # The trainer sees one command across the chain: the directory's opener's names.
    assert (first_attempt / "command.txt").read_text() == (
        rerun_attempt / "command.txt"
    ).read_text()
