"""A finished attempt in a trial directory a later attempt reused reads the same after that launch and after a prune."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import TrialEvidenceMissingError
from phasesweep.engine.prune import prune_trial_directories
from phasesweep.evidence.models import JsonEqualsGate, JsonExtractor, JsonScalarBoundGate
from phasesweep.runtime.json import JsonObject
from tests.conftest import make_experiment, write_trainer

pytestmark = pytest.mark.integration

#: A first attempt writes the result and ``common.json``; every attempt rewrites ``strict.json``,
#: whose score only ``x=1`` or a rerun raises above 0.5. ``x=0`` loses on ``loss`` and wins on
#: ``corrected``.
_TRAINER = """
import argparse, json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--dir", required=True)
parser.add_argument("--x", type=int, required=True)
args, _ = parser.parse_known_args()
trial = Path(args.dir)
rerun = (trial / "result.json").exists()
if not rerun:
    (trial / "result.json").write_text(json.dumps({"loss": 2 - args.x, "corrected": args.x}))
    (trial / "common.json").write_text(json.dumps({"ok": True}))
(trial / "strict.json").write_text(json.dumps({"score": 0.9 if args.x == 1 or rerun else 0.45}))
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
    gates: Sequence[JsonEqualsGate | JsonScalarBoundGate],
    *,
    n_trials: int = 2,
    key: str = "loss",
) -> Experiment:
    """Build the two-cell grid over ``x`` under one reading.

    :param Path root: Directory holding the ledger, the workdir and the trainer.
    :param Sequence[JsonEqualsGate | JsonScalarBoundGate] gates: The phase's gates.
    :param int n_trials: The phase's target, defaults to 2.
    :param str key: The ``result.json`` key scored, defaults to ``loss``.
    :return Experiment: The experiment.
    """
    trainer = root / "trainer.py"
    if not trainer.exists():
        root.mkdir(parents=True, exist_ok=True)
        write_trainer(trainer, _TRAINER)
    return make_experiment(
        persistent=root,
        trial_command=f"python {trainer} --dir {{trial_dir}} {{overrides}}",
        metric=Metric(extractor=JsonExtractor(type="json", path="result.json", key=key)),
        search_space={"x": IntParam(type="int", low=0, high=1)},
        sampler=Sampler(type="grid", seed=0),
        n_trials=n_trials,
        gates=list(gates),
    )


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
        match=f"would select trial {kept.trial_number}, whose directory .* is gone",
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
