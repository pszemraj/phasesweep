"""A rerun continues in its trial's directory, whose value files are the trial's result whichever attempt wrote them."""

from __future__ import annotations

import csv
import dataclasses
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import CategoricalParam, Constraint, Experiment, Metric, Sampler
from phasesweep.config.search import FloatParam
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTrialsFailedError,
)
from phasesweep.engine.paths import _attempt_dir, _experiment_dir, _trials_csv_path
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.engine.read import read_result, read_trial_tables
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    EARLIER_ATTEMPT_RESULT_ATTR,
    LEFT_NOTHING_TO_SCORE_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _parsed_trial_outcome,
)
from phasesweep.engine.study_policy import _load_phase_policy_state
from phasesweep.engine.trial_dirs import (
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.evidence.baseline import (
    EvidenceBaseline,
    read_evidence_baseline,
    write_evidence_baseline,
)
from phasesweep.evidence.evaluation import (
    ExtractorError,
    NothingToScoreError,
    TrialContext,
    evaluate_gates,
    run_extractor,
)
from phasesweep.evidence.models import (
    ArtifactSizeGate,
    JsonEnvelopeExtractor,
    JsonExtractor,
    LogRegexExtractor,
    RequiredFileGate,
)
from phasesweep.runtime.json import JsonValue
from phasesweep.runtime.process import (
    read_attempt_lifecycle,
)
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    await_later_tick,
    count_launches,
    cut_trial_at_phase_deadline,
    held_run,
    invoke_cli,
    killed_while_training,
    make_experiment,
    make_trial_context,
    phase_trials,
    write_experiment_config,
    write_launching_trainer,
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


def test_a_stopped_attempts_result_file_without_a_line_end_is_scored(tmp_path: Path) -> None:
    """A result file the rerun left alone may end without a line end, which is no sign of a cut in a file the trainer wrote."""
    extractor = LogRegexExtractor(type="log_regex", file="result.txt", pattern=r"x=(?P<value>\S+)")
    (tmp_path / "trial").mkdir()
    (tmp_path / "trial" / "result.txt").write_text("x=0.5", encoding="utf-8")
    _, ctx = _resumed_context(tmp_path, extractor)
    assert run_extractor(ctx, extractor) == 0.5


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


@pytest.mark.parametrize(
    ("select", "logs", "value", "writer"),
    [
        # A trainer that resumed a finished checkpoint, and one that started over.
        ("last", ["x=0.5\nx=0.4\n", "", ""], 0.4, "a0"),
        ("last", ["x=0.1\n", "x=0.6\n", "x=0.7\n"], 0.7, None),
        ("min", ["x=0.1\nx=0.5\n", "x=0.2\n", "x=0.3\n"], 0.1, "a0"),
        ("first", ["", "x=0.6\n", "x=0.7\n"], 0.6, "a1"),
        # The attempt after a divergence trained on past it.
        ("min", ["x=0.1\nx=nan\n", "", "x=0.3\n"], 0.3, None),
        # A stopped attempt's last line can hold half of 0.05; the scores before it stand.
        ("min", ["x=0.5\nx=0.0", "", "x=0.3\n"], 0.3, None),
        ("last", ["x=0.5\nx=0.0", "", ""], 0.5, "a0"),
        ("last", ["", "", ""], None, None),
    ],
)
def test_log_regex_selects_over_the_logs_of_every_attempt(
    tmp_path: Path, select: str, logs: list[str], value: float | None, writer: str | None
) -> None:
    """``select`` applies to the logs of all attempts in the directory as one, and the evidence names an earlier attempt that printed the value."""
    extractor = LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>\S+)", select=select)
    ctx = _attempts_context(tmp_path, logs)
    provenance: dict = {}
    if value is None:
        with pytest.raises(NothingToScoreError):
            run_extractor(ctx, extractor)
        return
    assert run_extractor(ctx, extractor, provenance=provenance) == value
    assert provenance["source"].get("attempt_id") == writer
    assert ctx.earlier_files == ([] if writer is None else ["stdout.log"])


def test_json_and_size_readers_take_the_stream_an_earlier_attempt_printed(tmp_path: Path) -> None:
    """The JSON document on stdout is the newest attempt's that printed one, and a size gate asks for a minimum over every attempt's log."""
    ctx = _attempts_context(tmp_path, ['{"loss": 0.4}\n', '{"loss": 0.2}\n', ""])
    extractor = JsonExtractor(type="json", path="stdout.log", key="loss")
    provenance: dict = {}
    assert run_extractor(ctx, extractor, provenance=provenance) == 0.2
    assert provenance["source"]["attempt_id"] == "a1"
    gate = ArtifactSizeGate(type="artifact_size", source="file", path="stdout.log", min_bytes=28)
    (result,) = evaluate_gates(ctx, [gate])
    assert result.passed
    assert "28 bytes across attempts" in result.detail


@pytest.mark.parametrize(
    ("own", "bounds", "passed"),
    [
        ("", {"max_bytes": 0}, True),
        ("warning", {"max_bytes": 0}, False),
        ("warning", {"min_bytes": 10, "max_bytes": 10}, True),
    ],
)
def test_a_size_limit_judges_the_last_attempts_stream_alone(
    tmp_path: Path, own: str, bounds: dict[str, int], passed: bool
) -> None:
    """The traceback of an attempt that crashed counts toward ``min_bytes`` and not against ``max_bytes``, also in one gate."""
    ctx = _attempts_context(tmp_path, ["Traceback: out of memory", own])
    gate = ArtifactSizeGate(type="artifact_size", source="file", path="stdout.log", **bounds)
    (result,) = evaluate_gates(ctx, [gate])
    assert result.passed is passed
    if "min_bytes" in bounds:
        assert "31 bytes across attempts" in result.detail
        assert "7 bytes in this attempt" in result.detail


def _attempts_context(tmp_path: Path, logs: list[str]) -> TrialContext:
    """Return the context of the last of the attempts ``a0``, ``a1`` and so on, which trained in one directory and printed ``logs``."""
    (tmp_path / "trial").mkdir()
    for number, text in enumerate(logs):
        directory = tmp_path / "attempts" / f"a{number}"
        directory.mkdir(parents=True)
        (directory / "stdout.log").write_text(text, encoding="utf-8")
    return dataclasses.replace(
        make_trial_context(tmp_path),
        attempt_id=directory.name,
        trial_dir=tmp_path / "trial",
        attempt_dir=directory,
        baseline=EvidenceBaseline(True, {}, 1.0),
        earlier_attempts=tuple(("generation-test", f"a{n}") for n in range(len(logs) - 1)),
    )


def _interrupt_first_attempt(
    tmp_path: Path,
    body: str,
    metric: Metric,
    *,
    constraints: list[Constraint] | None = None,
    **phase: object,
) -> Experiment:
    """Stop the runner by SIGINT once the trainer's first attempt touched ``tmp_path / "first"`` and sleeps, so its trial reruns."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trainer(tmp_path / "trainer.py", body),
        metric=metric,
        constraints=constraints,
        **{"n_trials": 1, **phase},
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    with runner_once(config, tmp_path / "first", stop=signal.SIGINT):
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


_MEASURED_FIRST = """
import json, os, sys
from pathlib import Path
if os.environ["PHASESWEEP_TRIAL_ID"] == "0":
    (Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "r.json").write_text(json.dumps({"loss": 9.0}))
    sys.exit(0)
"""


@pytest.mark.integration
@pytest.mark.parametrize("fresh_rerun", ["trains", "writes nothing"])
def test_a_rerun_that_leaves_nothing_to_score_reruns_once_in_a_fresh_directory(
    tmp_path: Path, fresh_rerun: str
) -> None:
    """After another trial was measured, a rerun that exits 0 over an interrupted attempt's checkpoint without a result reruns from step 0 in a fresh directory, where no earlier attempt counts as its own; that rerun completes when it trains, and when it writes nothing either it fails and is not rerun again."""
    rerun_body = _SKIPS_WHEN_DONE if fresh_rerun == "trains" else "sys.exit(0)"
    body = _MEASURED_FIRST + _trainer(tmp_path, _CHECKPOINTING, rerun_body)
    experiment = _interrupt_first_attempt(tmp_path, body, _JSON_METRIC, n_trials=2)

    assert run_experiment(experiment)["p"].metric == (0.5 if fresh_rerun == "trains" else 9.0)

    _, first, in_place, fresh = phase_trials(experiment)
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
            )
        ]
        for trial in (in_place, fresh)
    ]
    assert first.user_attrs[ATTEMPT_ID_ATTR] in earlier[0]
    assert not {t.user_attrs[ATTEMPT_ID_ATTR] for t in (first, in_place)} & set(earlier[1])


@pytest.mark.integration
def test_a_rerun_its_study_did_not_count_takes_no_trial_of_a_raise(tmp_path: Path) -> None:
    """A rerun left nothing to score, so its study ran the value again without counting it. After a raise by one beside a metric that no trial has, one value trains again."""
    logs = _SKIPS_WHEN_DONE[: _SKIPS_WHEN_DONE.index("if (trial")]
    experiment = _interrupt_first_attempt(
        tmp_path,
        _MEASURED_FIRST + _trainer(tmp_path, _CHECKPOINTING, logs),
        _JSON_METRIC,
        n_trials=2,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    launches = tmp_path / "launches.txt"
    assert run_experiment(experiment)["p"].metric == 9.0
    assert count_launches(launches) == 2

    raised = experiment.phases[0].model_copy(update={"n_trials": 3})
    absent = Metric(extractor=_EXTRACTOR.model_copy(update={"key": "absent"}))
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment.model_copy(update={"metric": absent, "phases": [raised]}))

    assert count_launches(launches) == 3


@pytest.mark.integration
def test_a_raise_does_not_train_a_value_whose_uncounted_rerun_scores(tmp_path: Path) -> None:
    """The rerun of a stopped trial left out a required file, so its study launched the value again without counting it, and that launch crashed. Without the gate the rerun scores and takes the crash's trial, so the raise in the same edit has nothing to train, and the next one neither."""
    gate = RequiredFileGate(type="required_file", path="model.bin")
    rerun = """
with first.with_name("launches.txt").open("a+") as launches:
    launches.write("launch\\n")
    launches.seek(0)
    if len(launches.readlines()) == 2:
        sys.exit(1)
(trial / "r.json").write_text(json.dumps({"loss": 0.5}))
"""
    measured = _MEASURED_FIRST.replace(
        "    sys.exit(0)",
        '    (Path(os.environ["PHASESWEEP_TRIAL_DIR"]) / "model.bin").touch()\n    sys.exit(0)',
    )
    experiment = _interrupt_first_attempt(
        tmp_path,
        measured + _trainer(tmp_path, _CHECKPOINTING, rerun),
        _JSON_METRIC,
        n_trials=2,
        gates=[gate],
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    assert run_experiment(experiment)["p"].metric == 9.0
    assert count_launches(tmp_path / "launches.txt") == 2

    for n_trials in (3, 4):
        ungated = experiment.phases[0].model_copy(update={"n_trials": n_trials, "gates": []})
        winner = run_experiment(experiment.model_copy(update={"phases": [ungated]}))["p"]
        assert winner.metric == 0.5
    assert count_launches(tmp_path / "launches.txt") == 2


@pytest.mark.integration
def test_a_rerun_its_study_counted_keeps_its_trial_after_an_edit(tmp_path: Path) -> None:
    """The rerun of a stopped trial left out a required file before anything scored, so it counts, and two values crashed. A raise by three repeats all three outcomes. Without the gate the first value scores, and a raise by one in the same edit retries one crash."""
    rerun = """
with first.with_name("launches.txt").open("a+") as launches:
    launches.write("launch\\n")
    launches.seek(0)
    if len(launches.readlines()) in (2, 3, 4, 5):
        sys.exit(1)
(trial / "r.json").write_text(json.dumps({"loss": 0.5}))
"""
    experiment = _interrupt_first_attempt(
        tmp_path,
        _trainer(tmp_path, _CHECKPOINTING, rerun),
        _JSON_METRIC,
        n_trials=3,
        max_consecutive_failures=9,
        gates=[RequiredFileGate(type="required_file", path="model.bin")],
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 3])},
    )
    phase = experiment.phases[0]
    for n_trials in (3, 6):
        raised = phase.model_copy(update={"n_trials": n_trials})
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment.model_copy(update={"phases": [raised]}))
        assert count_launches(tmp_path / "launches.txt") == n_trials

    ungated = phase.model_copy(update={"n_trials": 7, "gates": []})
    run_experiment(experiment.model_copy(update={"phases": [ungated]}))
    assert count_launches(tmp_path / "launches.txt") == 7


@pytest.mark.integration
@pytest.mark.parametrize("edit", ["metric", "value-added", "gate-removed"])
@pytest.mark.parametrize("scored", [1, 3], ids=["after-a-score", "before-a-score"])
def test_an_edit_goes_on_from_the_newest_interrupted_attempt(
    tmp_path: Path, scored: int, edit: str
) -> None:
    """Ctrl-C stopped a trial at step 40. Its rerun trained to the end but left out a required file, so a fresh one started, which Ctrl-C stopped at step 70. After an edit the trial goes on in that directory from step 70, unless the edit lets the finished rerun score, also after a prune."""
    first, second = [launch for launch in (1, 2, 3, 4) if launch != scored][::2]
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        trial = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        checkpoint = trial / "checkpoint"
        start = int(checkpoint.read_text()) if checkpoint.exists() else 0
        with Path({str(tmp_path / "starts")!r}).open("a") as handle:
            handle.write(f"{{trial.name}} {{start}}\\n")
        if launch in ({first}, {second}):
            checkpoint.write_text("40" if launch == {first} else "70")
            Path({str(tmp_path / "started")!r}).touch()
            time.sleep(60)
        checkpoint.write_text("100")
        out.write_text(json.dumps({{"loss": 1 + launch, "loss2": 1 + launch}}))
        if launch == {scored} or launch > 4:
            (trial / "model.bin").touch()
        """,
    )

    def edited(values: list[JsonValue], key: str = "loss", *, gated: bool = True) -> Experiment:
        gate = RequiredFileGate(type="required_file", path="model.bin")
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            metric=Metric(extractor=_EXTRACTOR.model_copy(update={"key": key})),
            n_trials=len(values),
            sampler=Sampler(type="grid", seed=0),
            search_space={"x": CategoricalParam(type="categorical", choices=values)},
            gates=[gate] if gated else [],
        )

    config = write_experiment_config(tmp_path / "held.yaml", edited([1, 2]))
    for _ in range(2):
        with held_run(tmp_path, config):
            pass
        (tmp_path / "started").unlink()
    starts = (tmp_path / "starts").read_text().splitlines()
    assert [line.split()[1] for line in starts].count("40") == 1
    stopped = starts[second - 1].split()[0]

    if edit == "gate-removed":
        # Prune leaves the finished rerun, which no score replaced.
        prune_trial_directories(edited([1, 2]), planned=lambda _: None, deleted=lambda *_: None)
        ungated = edited([1, 2], gated=False)
        assert run_experiment(ungated)["p"].metric == min(scored, 1 + first) + 1
        for trial in addressed_phase_study(ungated).get_trials():
            assert Path(trial.user_attrs[TRIAL_DIR_ATTR], "checkpoint").read_text() == "100"
        assert count_launches(launches) == 4
        return
    after = edited([1, 2, 3]) if edit == "value-added" else edited([1, 2], "loss2")
    run_experiment(after)

    starts = (tmp_path / "starts").read_text().splitlines()[4:]
    assert f"{stopped} 70" in starts
    assert len(starts) == (2 if edit == "value-added" else 1)


def _grid_run(
    tmp_path: Path, trainer: Path, values: int, n_trials: int, key: str, **phase: object
) -> Experiment:
    """Return a persistent grid over ``x`` in 1..``values`` that reads ``key`` of the result file."""
    choices: list[JsonValue] = list(range(1, values + 1))
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=Metric(extractor=_EXTRACTOR.model_copy(update={"key": key})),
        n_trials=n_trials,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": CategoricalParam(type="categorical", choices=choices)},
        **phase,
    )


@pytest.mark.integration
@pytest.mark.parametrize("first", ["raise SystemExit(1)", "scores = {}"], ids=["crash", "no-score"])
def test_a_failure_its_retry_made_good_does_not_stop_the_phase(tmp_path: Path, first: str) -> None:
    """The second value fails and its retry scores. The limit is two failures in a row, and Ctrl-C stopped an added value. A corrected metric that only the third value lacks leaves one value without a score, so the run goes on with the stopped one, as the dry run says."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        scores = {{"loss": launch, "loss2": launch}}
        if launch == 2:
            {first}
        elif launch == 3:
            scores = {{"loss": launch}}
        elif launch == 5:
            Path({str(tmp_path / "started")!r}).touch()
            time.sleep(60)
        out.write_text(json.dumps(scores))
        """,
    )
    limit = {"max_consecutive_failures": 2}
    for n_trials in (3, 4):
        run_experiment(_grid_run(tmp_path, trainer, 3, n_trials, "loss", **limit))
    widened = _grid_run(tmp_path, trainer, 4, 5, "loss", **limit)
    with held_run(tmp_path, write_experiment_config(tmp_path / "held.yaml", widened)):
        assert count_launches(launches) == 5

    corrected = _grid_run(tmp_path, trainer, 4, 5, "loss2", **limit)
    config = write_experiment_config(tmp_path / "corrected.yaml", corrected)
    assert "would launch 0 to 1 trial" in invoke_cli(["run", "--dry-run", str(config)]).output
    assert run_experiment(corrected)["p"].metric == 1
    assert count_launches(launches) == 6


@pytest.mark.integration
def test_a_value_in_a_carried_partial_result_counts_with_its_last_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first value fails, its retry scores, and the phase deadline cuts the next retry, so the result is partial. Under a corrected metric both attempts at the first value have a score, and only the retry's counts, as without a deadline."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        scores = [{{"loss2": 0.1}}, {{}}, {{"loss": 4, "loss2": 4}}, {{"loss": 3, "loss2": 9}}]
        if launch == 5:
            Path({str(started)!r}).touch()
            time.sleep(60)
        out.write_text(json.dumps(scores[launch - 1]))
        """,
    )
    deadline = {"timeout_seconds_per_phase": 600, "allow_incomplete_on_timeout": True}
    run_experiment(_grid_run(tmp_path, trainer, 3, 3, "loss", **deadline))
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=4, started=started)
    partial = run_experiment(_grid_run(tmp_path, trainer, 3, 5, "loss", **deadline))["p"]
    assert killed_while_training(cut)
    assert partial.completion["finished_trials"] == 4

    corrected = run_experiment(_grid_run(tmp_path, trainer, 3, 5, "loss2", **deadline))["p"]
    assert corrected.metric == 4
    assert corrected.completion["finished_trials"] == 4
    assert count_launches(launches) == 5


@pytest.mark.integration
def test_a_partial_result_accepted_past_n_trials_stands_in_later_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two values crash twice and use up ``n_trials``. Two added values are owed their first trial beyond it, and the phase deadline cuts the second one. The partial result counts five of six trials, and the dry run and later runs, a corrected metric included, go on from it without a launch."""
    started = tmp_path / "started"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        if launch <= 4:
            raise SystemExit(1)
        if launch == 6:
            Path({str(started)!r}).touch()
            time.sleep(60)
        out.write_text(json.dumps({{"loss": launch, "loss2": launch}}))
        """,
    )
    with pytest.raises(PhaseTrialsFailedError):
        run_experiment(_grid_run(tmp_path, trainer, 2, 4, "loss"))
    deadline = {"timeout_seconds_per_phase": 600, "allow_incomplete_on_timeout": True}
    widened = _grid_run(tmp_path, trainer, 4, 4, "loss", **deadline)
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=5, started=started)
    partial = run_experiment(widened)["p"]
    assert killed_while_training(cut)
    completion = partial.completion
    assert (completion["finished_trials"], completion["requested_trials"]) == (5, 6)

    config = write_experiment_config(tmp_path / "experiment.yaml", widened)
    preview = invoke_cli(["run", str(config), "--dry-run"]).output
    assert "accepted a partial result at 5 of 6 trials" in preview
    for key in ("loss", "loss2"):
        again = run_experiment(_grid_run(tmp_path, trainer, 4, 4, key, **deadline))["p"]
        assert (again.params, again.completion["finished_trials"]) == (partial.params, 5)
        assert again.completion["incomplete"] is True
    assert count_launches(launches) == 6


@pytest.mark.integration
def test_a_failure_before_the_first_measurement_reruns_after_it(tmp_path: Path) -> None:
    """The first trial's rerun that exits 0 without a result fails while nothing was measured; the next trial's score shows that the settings work, so the failure gives its slot back and its configuration trains from step 0. The run summary and the counts by state, from which the MCP status takes its totals, then hold two finished trials and count the failure as interrupted."""
    body = _MEASURED_FIRST.replace('== "0"', '== "2"') + _trainer(
        tmp_path, _CHECKPOINTING, _SKIPS_WHEN_DONE
    )
    experiment = _interrupt_first_attempt(tmp_path, body, _JSON_METRIC, n_trials=2)

    ran = invoke_cli(["run", str(tmp_path / "experiment.yaml")]).output

    trials = phase_trials(experiment)
    outcomes = [_parsed_trial_outcome(trial.user_attrs[TRIAL_OUTCOME_ATTR]) for trial in trials]
    assert [outcome.outcome for outcome in outcomes if outcome is not None] == [
        "interrupted",
        "failure",
        "success",
        "success",
    ]
    assert trials[3].user_attrs[RERUN_OF_ATTR] == 1
    assert re.search(r"trial 2\s+COMPLETE[^\n]+ 1/2\b", ran)
    assert re.search(r"trial 3\s+COMPLETE[^\n]+ 2/2\b", ran)
    assert "1 phase, 2 trials, 0 from a previous run\n\n  p  2 complete\n" in ran
    (status,) = read_result(experiment)[0].phases
    assert status.stats.counts == {"INTERRUPTED": 2, "COMPLETE": 2}
    assert status.generation_trials == {"INTERRUPTED": 1, "COMPLETE": 2}
    (table,) = read_trial_tables(experiment).phases
    by_number = {row["trial"]: row["state"] for row in table.rows}
    assert by_number[1] == "INTERRUPTED"
    with _trials_csv_path(experiment, "p").open(encoding="utf-8", newline="") as snapshot:
        assert {row["number"]: row["state"] for row in csv.DictReader(snapshot)} == {
            str(number): state for number, state in by_number.items()
        }
    winner = run_experiment(experiment)["p"]
    assert (winner.trial_number, winner.metric) == (3, 0.5)
    assert len(phase_trials(experiment)) == 4


@pytest.mark.integration
@pytest.mark.parametrize("order", ["empty first", "measure first", "genuine failure"])
def test_parallel_empty_rerun_releases_only_its_own_abort(tmp_path: Path, order: str) -> None:
    """A sibling's measurement releases an empty checkpoint rerun and its abort but keeps any genuine stop."""
    values = [1, 2, 3] if order == "genuine failure" else [1, 2]
    trainer = write_trainer(
        tmp_path / "trainer.py",
        rf"""
        import argparse, json, re, time
        from pathlib import Path

        args = argparse.ArgumentParser()
        args.add_argument("--out", type=Path, required=True)
        args.add_argument("--x", type=int, required=True)
        trial = args.parse_args()
        root = Path(__file__).parent
        log = root / "runs" / "t" / "run.log"
        order = {order!r}
        checkpoint = trial.out.parent / "checkpoint"

        def wait_for(x, state):
            pattern = rf"\btrial \d+\s+{{state}}[^\n]+ x={{x}}\b"
            deadline = time.monotonic() + 10
            while not re.search(pattern, log.read_text(encoding="utf-8")):
                assert time.monotonic() < deadline
                time.sleep(0.02)

        if not (root / "resume").exists():
            if trial.x == 2:
                checkpoint.touch()
            (root / f"started-{{trial.x}}").touch()
            if len(list(root.glob("started-*"))) == {len(values)}:
                (root / "started").touch()
            time.sleep(60)
        (root / f"resumed-{{trial.x}}").touch()
        deadline = time.monotonic() + 10
        while len(list(root.glob("resumed-*"))) < {len(values)}:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        if checkpoint.exists():
            if order == "measure first":
                wait_for(1, "COMPLETE")
            raise SystemExit(0)
        if trial.x == 3:
            wait_for(2, "FAIL")
            raise SystemExit(1)
        if trial.x == 1 and order != "measure first":
            wait_for(3 if order == "genuine failure" else 2, "FAIL")
        trial.out.write_text(json.dumps({{"loss": 0.5 if trial.x == 2 else 9.0}}))
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=_JSON_METRIC,
        n_trials=len(values),
        n_jobs=len(values),
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        max_consecutive_failures=1,
        sampler={"type": "grid", "seed": 0},
        search_space={"x": CategoricalParam(type="categorical", choices=values)},
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    with runner_once(config, tmp_path / "started", stop=signal.SIGINT):
        pass
    (tmp_path / "resume").touch()

    if order == "genuine failure":
        with pytest.raises(PhaseTrialsFailedError, match="stopped after"):
            run_experiment(experiment)
        with pytest.raises(PhaseAbortRefusedError, match="stopped in an earlier run"):
            run_experiment(experiment, dry_run=True)
    else:
        assert run_experiment(experiment)["p"].metric == 0.5
        assert run_experiment(experiment)["p"].metric == 0.5

    trials = phase_trials(experiment)
    assert len(trials) == (6 if order == "genuine failure" else 5)
    (empty,) = [trial for trial in trials if trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR)]
    outcome = _parsed_trial_outcome(empty.user_attrs[TRIAL_OUTCOME_ATTR])
    assert outcome is not None
    assert outcome.outcome == ("interrupted" if order == "measure first" else "failure")
    assert (outcome.abort is not None) == (order != "measure first")
    by_number = {trial.number: trial for trial in trials}
    source = by_number[int(empty.user_attrs[RERUN_OF_ATTR])]
    assert empty.user_attrs[TRIAL_DIR_ATTR] == source.user_attrs[TRIAL_DIR_ATTR]
    if order == "genuine failure":
        policy = _load_phase_policy_state(addressed_phase_study(experiment), experiment)
        (crash,) = [
            trial.number for trial in trials if trial.params.get("x") == 3 and trial.number >= 3
        ]
        assert policy.streak == (crash,)
    else:
        assert trials[-1].user_attrs[RERUN_OF_ATTR] == empty.number
        assert trials[-1].user_attrs[TRIAL_DIR_ATTR] != empty.user_attrs[TRIAL_DIR_ATTR]


@pytest.mark.integration
def test_an_accepted_partial_result_carries_past_a_failure_its_measurement_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun left nothing to score, another trial was measured and the phase deadline cut the first one's fresh rerun. A changed goal keeps the partial result of one finished trial and launches nothing."""
    started = tmp_path / "started"
    rerun_body = f"""
if (trial / "ckpt.txt").exists():
    sys.exit(0)
{announce_start(started)}
time.sleep(60)
"""
    body = _MEASURED_FIRST.replace('== "0"', '== "2"')
    experiment = _interrupt_first_attempt(
        tmp_path,
        body + _trainer(tmp_path, _CHECKPOINTING, rerun_body),
        _JSON_METRIC,
        n_trials=2,
        allow_incomplete_on_timeout=True,
        timeout_seconds_per_phase=600,
    )
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=3, started=started)
    assert run_experiment(experiment)["p"].completion["finished_trials"] == 1
    assert killed_while_training(cut)

    maximize = _JSON_METRIC.model_copy(update={"goal": "maximize"})
    edited = experiment.model_copy(update={"metric": maximize})
    started.unlink()
    assert run_experiment(edited)["p"].completion["finished_trials"] == 1
    assert not started.exists()


@pytest.mark.integration
@pytest.mark.parametrize("n_trials", [1, 4])
def test_a_corrected_reading_reruns_only_the_trial_that_left_nothing(
    tmp_path: Path, n_trials: int
) -> None:
    """Under a mistyped result path every trial fails. The corrected path scores all but the first, whose rerun exited 0 over a finished checkpoint, and trains only that one, from step 0. With no other trial measured, the text names the ``n_trials`` that trains it, before and after the correction."""
    body = _trainer(tmp_path, _CHECKPOINTING, _SKIPS_WHEN_DONE)
    mistyped = Metric(extractor=_EXTRACTOR.model_copy(update={"path": "typo.json"}))
    experiment = _interrupt_first_attempt(
        tmp_path,
        body,
        mistyped,
        n_trials=n_trials,
        sampler=Sampler(type="tpe", seed=0),
        search_space={} if n_trials == 1 else {"x": FloatParam(type="float", low=0.0, high=1.0)},
    )
    corrected = experiment.model_copy(update={"metric": _JSON_METRIC})
    launches = tmp_path / "launches.txt"
    raise_named = "there is no result to read. phases[p].n_trials=2 runs the 1 missing result."

    with pytest.raises(NoFeasibleTrialError) as failed:
        run_experiment(experiment)
    assert (raise_named in str(failed.value)) == (n_trials == 1)
    assert len(launches.read_text().splitlines()) == n_trials

    if n_trials == 1:
        with pytest.raises(NoFeasibleTrialError, match=re.escape(raise_named)):
            run_experiment(corrected)
        raised = corrected.phases[0].model_copy(update={"n_trials": 2})
        corrected = corrected.model_copy(update={"phases": [raised]})
        plan = "would launch 1 trial, 1 of them a rerun"
    else:
        plan = "would launch 0 to 1 trial, depending on the re-read results"
    config = write_experiment_config(tmp_path / "corrected.yaml", corrected)
    assert plan in invoke_cli(["run", "--dry-run", str(config)]).output

    ran = invoke_cli(["run", str(config)]).output
    assert "  1 trial to run, 1 of them a rerun" in ran
    assert len(launches.read_text().splitlines()) == n_trials + 1
    trials = addressed_phase_study(corrected).get_trials(deepcopy=False)
    marked = trials[trials[-1].user_attrs[RERUN_OF_ATTR]]
    assert sum(trial.state.name == "COMPLETE" for trial in trials) == n_trials
    assert trials[-1].params == marked.params
    assert trials[-1].user_attrs[TRIAL_DIR_ATTR] != marked.user_attrs[TRIAL_DIR_ATTR]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("before", "after", "plan"),
    [
        ([1, 2], [1, 2], "would launch 0 to 1 trial, depending on the re-read results"),
        ([2], [2, 3], "would launch 1 to 2 trials, depending on the re-read results"),
    ],
    ids=["another-retry-measures", "a-new-value-measures"],
)
def test_the_dry_run_counts_the_retry_that_another_measurement_starts_over(
    tmp_path: Path, before: list[int], after: list[int], plan: str
) -> None:
    """Under a mistyped result path every trainer fails after its last checkpoint and every retry exits 0 over it. Under the corrected path the first measurement, of the other retry or of an added value, trains the value without a result again, and the dry run counts that launch."""
    launches, fixed = tmp_path / "launches.txt", tmp_path / "fixed"
    trainer = write_trainer(
        tmp_path,
        f"""
        import json, os, sys
        from pathlib import Path
        trial, fixed = Path(os.environ["PHASESWEEP_TRIAL_DIR"]), Path({str(fixed)!r}).exists()
        with open({str(launches)!r}, "a") as log:
            log.write("launch\\n")
        if (trial / "ckpt.txt").exists():
            sys.exit(0)
        (trial / "ckpt.txt").write_text("5")
        if fixed or "--x=2" not in sys.argv:
            (trial / "r.json").write_text(json.dumps({{"loss": 0.5}}))
        sys.exit(0 if fixed else 1)
        """,
    )

    def experiment(path: str, xs: list[int]) -> Experiment:
        """Search ``xs``, with a retry for each value of ``before``, and read ``path``."""
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            metric=Metric(extractor=_EXTRACTOR.model_copy(update={"path": path})),
            n_trials=len(xs) + len(before),
            sampler=Sampler(type="grid"),
            search_space={"x": CategoricalParam(type="categorical", choices=xs)},
        )

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment("typo.json", before))
    launched = count_launches(launches)
    assert launched == 2 * len(before)
    fixed.touch()
    corrected = experiment("r.json", after)
    config = write_experiment_config(tmp_path / "corrected.yaml", corrected)
    assert plan in invoke_cli(["run", "--dry-run", str(config)]).output

    run_experiment(corrected)
    assert count_launches(launches) - launched == len(after) - len(before) + 1


@pytest.mark.integration
def test_a_reading_never_trains_a_scored_trial_again_for_evidence_that_is_gone(
    tmp_path: Path,
) -> None:
    """A trial that was resumed and scored fails a reading whose file it no longer has, although the reading scores the other trial, and is not trained for it."""
    rerun_body = _SKIPS_WHEN_DONE.replace('"5"', '"never"') + (
        '(trial / "other.json").write_text(json.dumps({"loss": 0.7}))\n'
    )
    body = _trainer(tmp_path, _CHECKPOINTING, rerun_body)
    experiment = _interrupt_first_attempt(tmp_path, body, _JSON_METRIC, n_trials=2)
    assert run_experiment(experiment)["p"].metric == 0.5
    resumed = Path(phase_trials(experiment)[1].user_attrs[TRIAL_DIR_ATTR])
    (resumed / "other.json").unlink()

    other = Metric(extractor=_EXTRACTOR.model_copy(update={"path": "other.json"}))
    assert run_experiment(experiment.model_copy(update={"metric": other}))["p"].metric == 0.7
    assert len((tmp_path / "launches.txt").read_text().splitlines()) == 2


@pytest.mark.integration
def test_a_rerun_that_only_evaluated_reads_what_the_stopped_loop_printed(tmp_path: Path) -> None:
    """A trial stopped in its final evaluation resumes there and writes its objective without entering its loop, so the constraint only the loop prints is read from the stopped attempt's log, which the winner's evidence names and a replay verifies."""
    speed = Constraint(
        name="speed",
        min=1,
        extractor=LogRegexExtractor(type="log_regex", pattern=r"tok/sec: (?P<value>[0-9.]+)"),
    )
    body = _trainer(
        tmp_path,
        '    print("tok/sec: 5000", flush=True)',
        '(trial / "r.json").write_text(json.dumps({"loss": 0.5}))',
    )
    experiment = _interrupt_first_attempt(tmp_path, body, _JSON_METRIC, constraints=[speed])

    winner = run_experiment(experiment)["p"]
    first, _ = phase_trials(experiment)
    assert (winner.metric, winner.constraints) == (0.5, {"speed": 5000.0})
    assert winner.objective_provenance is not None
    (log,) = winner.objective_provenance["local_constraint_files"]
    assert log["attempt_id"] == first.user_attrs[ATTEMPT_ID_ATTR]
    assert run_experiment(experiment)["p"].trial_number == winner.trial_number


@pytest.mark.integration
def test_an_edited_trainer_keeps_the_best_score_printed_before_its_resume(tmp_path: Path) -> None:
    """``min`` still selects a stopped attempt's score after an edit to the trainer, since the rerun prints only what follows its checkpoint."""
    metric = Metric(
        extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>\S+)", select="min")
    )
    body = _trainer(tmp_path, '    print("x=0.1")', 'print("x=0.5")')
    experiment = _interrupt_first_attempt(tmp_path, body, metric)
    trainer = tmp_path / "trainer.py"
    trainer.write_text(trainer.read_text() + "# a comment\n")

    assert run_experiment(experiment)["p"].metric == 0.1


@pytest.mark.integration
@pytest.mark.parametrize("env", [{}, {"PYTHONUNBUFFERED": ""}], ids=["default", "configured"])
def test_a_score_a_stopped_trainer_printed_without_flushing_is_read(
    tmp_path: Path, env: dict[str, str]
) -> None:
    """A trainer stopped after a plain ``print`` of its score is not trained again, because its output is unbuffered unless the config's own ``PYTHONUNBUFFERED`` says otherwise."""
    metric = Metric(extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>\S+)"))
    body = _trainer(tmp_path, _CHECKPOINTING + '    print("x=0.1")', _SKIPS_WHEN_DONE)
    experiment = _interrupt_first_attempt(tmp_path, body, metric, env=env)
    if env:
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(experiment)
        return
    assert run_experiment(experiment)["p"].metric == 0.1
    assert (tmp_path / "launches.txt").read_text() == "launch\n"


@pytest.mark.integration
def test_settings_that_never_scored_do_not_train_an_interrupted_trial_again(tmp_path: Path) -> None:
    """While no trial has been measured, a rerun that finds nothing to score fails instead of training from step 0; the corrected pattern scores the trial from the log of the attempt that was stopped after printing it, and a retry asked for under the wrong one trains in a fresh directory."""
    skips = _SKIPS_WHEN_DONE.replace('(trial / "r.json")', '(trial / "unread.json")')
    body = _trainer(tmp_path, _CHECKPOINTING + '    print("x=0.1", flush=True)', skips)

    def metric(name: str) -> Metric:
        """Return a metric whose pattern looks for ``name``."""
        return Metric(
            extractor=LogRegexExtractor(type="log_regex", pattern=name + r"=(?P<value>[0-9.]+)")
        )

    grid = {
        "sampler": Sampler(type="grid"),
        "search_space": {"x": CategoricalParam(type="categorical", choices=[4])},
    }
    mistyped = _interrupt_first_attempt(tmp_path, body, metric("xx"), **grid)
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(mistyped)
    first, rerun = phase_trials(mistyped)
    outcome = _parsed_trial_outcome(rerun.user_attrs[TRIAL_OUTCOME_ATTR])
    assert outcome is not None and outcome.outcome == "failure"

    corrected = mistyped.model_copy(update={"metric": metric("x")})
    winner = run_experiment(corrected)["p"]
    assert winner.metric == 0.1 and winner.attempt_id == rerun.user_attrs[ATTEMPT_ID_ATTR]
    assert winner.objective_provenance is not None
    source = winner.objective_provenance["source"]
    assert source["attempt_id"] == first.user_attrs[ATTEMPT_ID_ATTR]
    assert (tmp_path / "launches.txt").read_text() == "launch\n"

    raised = mistyped.phases[0].model_copy(update={"n_trials": 2})
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(mistyped.model_copy(update={"phases": [raised]}))
    retry = addressed_phase_study(mistyped).get_trials(deepcopy=False)[-1]
    assert retry.user_attrs[TRIAL_DIR_ATTR] != first.user_attrs[TRIAL_DIR_ATTR]
    assert (tmp_path / "launches.txt").read_text() == "launch\n" * 2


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
@pytest.mark.parametrize(("crashed", "start"), [(False, 0), (True, 2)], ids=["refused", "crashed"])
def test_the_retry_of_a_fixed_trainer_starts_over_only_where_the_trainer_finished(
    tmp_path: Path, crashed: bool, start: int
) -> None:
    """The script is fixed and ``n_trials`` raised. The retry of a trainer that finished with a NaN trains from step 0 in a fresh directory, because its last checkpoint has no steps left; one that crashed continues its checkpoint."""
    bug = tmp_path / "bug"
    bug.touch()
    body = f"""
import json, os, sys
from pathlib import Path
trial, broken = Path(os.environ["PHASESWEEP_TRIAL_DIR"]), Path({str(bug)!r}).exists()
saved = trial / "ckpt.json"
start, loss = json.loads(saved.read_text()) if saved.exists() else (0, None)
for step in range(start, 4):
    if broken and {crashed} and step == 2:
        sys.exit(1)
    loss = float("nan") if broken else float(start)
    saved.write_text(json.dumps([step + 1, loss]))
(trial / "r.json").write_text(json.dumps({{"loss": loss}}))
"""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trainer(tmp_path / "trainer.py", body),
        metric=_JSON_METRIC,
        n_trials=1,
        search_space={},
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)
    bug.unlink()

    raised = experiment.phases[0].model_copy(update={"n_trials": 2})
    winner = run_experiment(experiment.model_copy(update={"phases": [raised]}))["p"]

    assert winner.metric == start
    first, retry = phase_trials(experiment)
    same = first.user_attrs[TRIAL_DIR_ATTR] == retry.user_attrs[TRIAL_DIR_ATTR]
    assert same is crashed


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
def test_an_interrupted_trial_resumes_its_checkpoint_in_the_next_run(tmp_path: Path) -> None:
    """After a Ctrl-C stopped the trainer, the next run reruns the trial in its own directory with the same command, where the trainer resumes its checkpoint and the result it rewrites scores as its own."""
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
