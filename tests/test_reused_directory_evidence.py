"""A finished attempt in a trial directory a later attempt reused reads the same after that launch and after a prune, a copy or a move."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Experiment, Metric, Observation
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import NoFeasibleTrialError, TrialEvidenceMissingError
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.evidence.models import (
    ArtifactSizeGate,
    Gate,
    JsonEqualsGate,
    JsonExtractor,
    JsonScalarBoundGate,
    LogRegexExtractor,
    RequiredFileGate,
)
from phasesweep.runtime.json import JsonObject
from tests.conftest import make_experiment, write_trainer

pytestmark = pytest.mark.integration

#: A first attempt writes the result, ``common.json`` and ``ckpt/``; every attempt rewrites
#: ``strict.json``, whose score only ``x=1`` or a rerun raises above 0.5, and ``model.bin``.
#: ``x=0`` loses on ``loss`` and wins on ``corrected``. Its input file names the trial
#: directory, so a launch after a move writes other bytes there.
_TRAINER = """
import json, sys
from pathlib import Path
import yaml
config = yaml.safe_load(Path(sys.argv[1]).read_text())
trial, x = Path(config["dir"]), config["x"]
rerun = (trial / "result.json").exists()
if not rerun:
    (trial / "result.json").write_text(json.dumps({"loss": 2 - x, "corrected": x}))
    (trial / "common.json").write_text(json.dumps({"ok": True}))
    (trial / "cost.json").write_text(json.dumps({"cost": x + 1}))
    (trial / "speed.json").write_text(json.dumps({"speed": 10 - x}))
    (trial / "ckpt").mkdir()
    (trial / "ckpt" / "m.bin").write_bytes(b"z" * 64)
(trial / "strict.json").write_text(json.dumps({"score": 0.9 if x == 1 or rerun else 0.45}))
(trial / "model.bin").write_bytes(b"w" * (200 if rerun else 100))
"""

_COMMON = JsonEqualsGate(type="json_equals", path="common.json", key="ok", value=True)


def _score(minimum: float) -> JsonScalarBoundGate:
    """Gate on ``strict.json``'s score.

    :param float minimum: The lowest score that passes.
    :return JsonScalarBoundGate: The gate.
    """
    return JsonScalarBoundGate(
        type="json_scalar_bound", path="strict.json", key="score", min=minimum
    )


def _experiment(
    root: Path,
    gates: Sequence[Gate],
    *,
    n_trials: int = 2,
    key: str = "loss",
) -> Experiment:
    """Build the two-cell grid over ``x`` under one reading, with the ledger in its tree.

    The trainer sits beside ``root``, so a copy or a move of ``root`` launches the same command.

    :param Path root: Directory holding the workdir.
    :param Sequence[Gate] gates: The phase's gates.
    :param int n_trials: The phase's target, defaults to 2.
    :param str key: The ``result.json`` key scored, defaults to ``loss``.
    :return Experiment: The experiment.
    """
    trainer = root.parent / "trainer.py"
    if not trainer.exists():
        write_trainer(trainer, _TRAINER)
    return make_experiment(
        persistent=root,
        storage="auto",
        trial_command=f"python {trainer} {{config_path}}",
        override_format="yaml_file",
        trainer_config={"dir": "{trial_dir}"},
        metric=Metric(extractor=JsonExtractor(type="json", path="result.json", key=key)),
        search_space={"x": IntParam(type="int", low=0, high=1)},
        sampler=Sampler(type="grid", seed=0),
        n_trials=n_trials,
        gates=list(gates),
    )


@pytest.mark.parametrize("first_read", ["at-training", "before-the-rerun", "after-the-rerun"])
def test_a_copy_keeps_the_files_a_reading_measured_in_a_reused_directory(
    tmp_path: Path, first_read: str
) -> None:
    """A new gate picks the same winner with the same measurements in a copy of the idle sweep."""
    project = tmp_path / "project"
    copied = tmp_path / "copy"

    def reading(root: Path, gates: Sequence[Gate], n_trials: int = 2) -> Experiment:
        cost = JsonExtractor(type="json", path="cost.json", key="cost")
        speed = JsonExtractor(type="json", path="speed.json", key="speed")
        return _experiment(root, gates, n_trials=n_trials, key="corrected").model_copy(
            update={
                "constraints": [Constraint(name="cost", max=2, extractor=cost)],
                "observe": [Observation(name="speed", extractor=speed)],
            }
        )

    strict = [_COMMON, _score(0.5)]
    if first_read != "at-training":
        run_experiment(_experiment(project, strict))
    if first_read == "after-the-rerun":
        run_experiment(reading(project, strict, n_trials=3))
    first = run_experiment(reading(project, [_COMMON]))["p"]
    assert first.params == {"x": 0}
    if first_read != "after-the-rerun":
        # Only the reading that measured the attempt knows the observation's file.
        run_experiment(_experiment(project, strict, n_trials=3))
    shutil.copytree(project, copied, symlinks=True)

    for root in (project, copied):
        gates = [_COMMON, RequiredFileGate(type="required_file", path="stdout.log")]
        winner = run_experiment(reading(root, gates))["p"]
        assert winner.params == first.params
        assert winner.metric == 0
        assert winner.constraints == {"cost": 1}
        assert winner.observed == {"speed": 10}


def test_a_copy_keeps_an_observation_file_even_when_the_reading_missed_its_key(
    tmp_path: Path,
) -> None:
    """An omitted observation on a measured attempt still has a file a later reading can use."""
    project = tmp_path / "project"
    copied = tmp_path / "copy"
    typo = JsonExtractor(type="json", path="speed.json", key="typo")
    observe = [Observation(name="speed", extractor=typo)]
    strict = [_score(0.5)]
    run_experiment(_experiment(project, strict).model_copy(update={"observe": observe}))
    run_experiment(_experiment(project, strict, n_trials=3).model_copy(update={"observe": observe}))
    first = run_experiment(
        _experiment(project, [], key="corrected").model_copy(update={"observe": observe})
    )["p"]
    assert first.params == {"x": 0}
    assert first.observed == {}
    shutil.copytree(project, copied, symlinks=True)

    speed = Metric(goal="maximize", extractor=typo.model_copy(update={"key": "speed"}))
    for root in (project, copied):
        winner = run_experiment(_experiment(root, []).model_copy(update={"metric": speed}))["p"]
        assert winner.params == first.params
        assert winner.metric == 10


@pytest.mark.parametrize("measured", ["before-the-rerun", "after-the-rerun"])
def test_prune_keeps_the_gate_file_another_reading_read_for_an_earlier_attempt(
    tmp_path: Path, measured: str
) -> None:
    """A reading that measured a trial's first attempt, before or after a rerun continued its directory without rewriting that reading's gate file, selects the same trial after prune deleted the directory as without the prune, and refuses it as a winner whose directory is gone rather than publish another."""

    def corrected(root: Path, *, prune: bool) -> Experiment:
        both = [_COMMON, _score(0.5)]
        run_experiment(_experiment(root, both))
        if measured == "before-the-rerun":
            run_experiment(_experiment(root, [_COMMON]))
        extended = _experiment(root, both, n_trials=3)
        run_experiment(extended)
        if measured == "after-the-rerun":
            run_experiment(_experiment(root, [_COMMON]))
        if prune:
            plan = prune_trial_directories(
                extended, planned=lambda plan: None, deleted=lambda path, size: None
            )
            assert [entry.params for entry in plan.deletions] == [{"x": 0}]
        return _experiment(root, [_COMMON], key="corrected")

    kept = run_experiment(corrected(tmp_path / "kept", prune=False))["p"]
    assert kept.params == {"x": 0}
    with pytest.raises(
        TrialEvidenceMissingError,
        match=f"would select trial {kept.trial_number}, whose directory .* no longer exists",
    ):
        run_experiment(corrected(tmp_path / "pruned", prune=True))


def test_a_rerun_keeps_the_gate_file_another_reading_read_for_the_attempt_it_continues(
    tmp_path: Path,
) -> None:
    """A rerun that rewrites a JSON gate file in its trial's directory leaves another reading's measurement of the trial's first attempt readable, so a later reading picks the same winner as without the rerun."""

    def winner(root: Path, *, rerun: bool) -> JsonObject:
        run_experiment(_experiment(root, [_score(0.5)]))
        run_experiment(_experiment(root, [_score(0.4)]))
        if rerun:
            run_experiment(_experiment(root, [_score(0.5)], n_trials=3))
        return run_experiment(_experiment(root, [_score(0.4)], key="corrected"))["p"].params

    control = winner(tmp_path / "control", rerun=False)
    assert winner(tmp_path / "rerun", rerun=True) == control == {"x": 0}


@pytest.mark.parametrize(
    ("gate", "copy"),
    [
        (RequiredFileGate(type="required_file", path="model.bin"), False),
        (
            ArtifactSizeGate(type="artifact_size", source="directory", path="ckpt", min_bytes=1),
            True,
        ),
    ],
    ids=["file-the-rerun-rewrote", "directory-after-a-copy"],
)
def test_an_artifact_gate_a_reading_passed_stands_for_an_attempt_whose_directory_was_reused(
    tmp_path: Path, gate: Gate, copy: bool
) -> None:
    """An artifact gate another reading passed for a trial's first attempt keeps that pass once a rerun continued its directory, whether the rerun rewrote the file under a reading that does not test it or a later copy of the project changed every stamp of a tree the rerun's reading stamped, so a later reading with that gate selects the trial it selects without the rerun."""
    project = tmp_path / "project"
    # The reading the rerun launches under stamps the tree only where the copy is to change it.
    launched = [gate, _score(0.5)] if copy else [_score(0.5)]
    run_experiment(_experiment(project, launched))
    run_experiment(_experiment(project, [gate]))
    run_experiment(_experiment(project, launched, n_trials=3))
    if copy:
        shutil.copytree(project, tmp_path / "copy", symlinks=True)
        project = tmp_path / "copy"

    winner = run_experiment(_experiment(project, [gate], key="corrected"))["p"]

    assert winner.params == {"x": 0}


def test_a_rerun_after_a_move_keeps_the_trainer_input_of_the_attempt_it_continues(
    tmp_path: Path,
) -> None:
    """A rerun after the project moved writes a trainer input naming the new trial directory over the input of the gate-failed attempt it continues, which no reading measured, so a later reading without the gate measures that attempt, verifies its input and selects it."""
    old, new = tmp_path / "old", tmp_path / "new"
    run_experiment(_experiment(old, [_score(0.5)]))
    old.rename(new)
    run_experiment(_experiment(new, [_score(0.5)], n_trials=3))

    assert run_experiment(_experiment(new, [], key="corrected"))["p"].params == {"x": 0}


def test_a_passed_json_gate_stands_when_another_gate_forced_a_retry(tmp_path: Path) -> None:
    """Removing the failed gate selects the first attempt's own log even after a copy or prune."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import json, os, sys
        from pathlib import Path
        x = int(sys.argv[1].split("=")[1])
        trial = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        retry = (trial / "strict.json").exists()
        if not retry:
            (trial / "common.json").write_text(json.dumps({"ok": x != 1, "margin": 0.0}))
        (trial / "strict.json").write_text(json.dumps({"score": int(x != 0 or retry)}))
        print("loss=", 2 if retry else 0 if x == 0 else 1)
        """,
    )

    def reading(root: Path, target: int, gates: list[Gate]) -> Experiment:
        return make_experiment(
            persistent=root,
            storage="auto",
            trial_command=f"python {trainer} {{overrides}}",
            metric=Metric(
                extractor=LogRegexExtractor(type="log_regex", pattern=r"loss= (?P<value>\d+)")
            ),
            search_space={"x": IntParam(type="int", low=0, high=2)},
            sampler=Sampler(type="grid", seed=0),
            n_trials=target,
            gates=gates,
        )

    original, copied, pruned = (tmp_path / name for name in ("original", "copied", "pruned"))
    margin = JsonEqualsGate(type="json_equals", path="common.json", key="margin", value=0.0)
    both = [_COMMON, margin, _score(0.5)]
    run_experiment(reading(original, 3, both))
    assert run_experiment(reading(original, 5, both))["p"].params == {"x": 2}
    shutil.copytree(original, copied)
    original.rename(pruned)
    plan = prune_trial_directories(
        reading(pruned, 5, both), planned=lambda plan: None, deleted=lambda path, size: None
    )
    assert [entry.params for entry in plan.deletions] == [{"x": 0}]
    # Both spellings of zero pass the same gate.
    kept = [_COMMON, margin.model_copy(update={"value": -0.0})]
    winner = run_experiment(reading(copied, 5, kept))["p"]
    assert (winner.params, winner.metric) == ({"x": 0}, 0)
    # The saved pass for a boolean cannot satisfy an integer comparison.
    with pytest.raises(NoFeasibleTrialError, match="No completed trials"):
        run_experiment(reading(copied, 5, [_COMMON.model_copy(update={"value": 1})]))
    with pytest.raises(TrialEvidenceMissingError, match="would select trial .* no longer exists"):
        run_experiment(reading(pruned, 5, kept))
