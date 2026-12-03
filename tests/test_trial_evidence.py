"""Selection and resume require the winning trials' local evidence."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import optuna
import pytest
import yaml

import phasesweep.engine.evidence as evidence_ops
from phasesweep import run_experiment
from phasesweep.config.models import Constraint, ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine.errors import TrialEvidenceMissingError
from phasesweep.engine.fingerprints import phase_study_name
from phasesweep.engine.ledger import _resolve_storage, validate_ledger
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_path,
    _generations_dir,
    _last_successful_generation_path,
    _phase_dir,
    _trial_dir_for,
)
from phasesweep.engine.read import inspect_status, read_result, read_status, read_trial_tables
from phasesweep.engine.selection import NoFeasibleTrialError, select_winner
from phasesweep.engine.state import (
    OBJECTIVE_PROVENANCE_ATTR,
    TRAINER_INPUT_ATTR,
    _trial_attempt_dir,
)
from phasesweep.errors import NEW_STUDY_STEP, OTHER_FORMAT_STEP, OperatorAction
from phasesweep.evidence.models import JsonExtractor, WandbExtractor, WandbSummaryRequiredGate
from phasesweep.formats import EVIDENCE_PROVENANCE_SCHEMA_VERSION
from tests.conftest import (
    cli_refusal_text,
    make_experiment,
    phase_study,
    phase_trials,
    write_constant_trainer,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id, winner_payload

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("mutation", ["changed", "deleted"])
def test_json_primary_external_trainer_inherits_replays_and_verifies_source(tmp_path, mutation):
    trainer = write_trainer(
        tmp_path,
        """
        import argparse, json
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out", required=True)
        parser.add_argument("--x", type=int)
        parser.add_argument("--y", type=int, default=0)
        args = parser.parse_args()
        Path(args.out).write_text(json.dumps({
            "eval": {"loss": (args.x - 2)**2 + args.y},
            "parameters": {"x": args.x, "y": args.y},
        }))
    """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key="eval.loss")),
        phases=[
            Phase(
                name="first",
                n_trials=2,
                sampler=Sampler(type="grid"),
                search_space={"x": {"type": "categorical", "choices": [1, 2]}},
            ),
            Phase(
                name="next",
                n_trials=2,
                inherits=["first"],
                sampler=Sampler(type="grid"),
                search_space={"y": {"type": "categorical", "choices": [0, 1]}},
            ),
        ],
    )
    winners = run_experiment(experiment)
    assert winners["first"].metric == winners["next"].metric == 0
    assert winners["next"].effective_overrides == {"x": 2, "y": 0}
    for output in _phase_dir(experiment, "next").glob("trial_*/r.json"):
        assert json.loads(output.read_text())["parameters"]["x"] == 2
    replay = run_experiment(experiment, from_phase="next")
    assert replay["first"].attempt_id == winners["first"].attempt_id
    assert replay["next"].attempt_id == winners["next"].attempt_id
    assert len(list((tmp_path / "runs" / "t").glob("*/trial_*"))) == 4
    winner = winners["first"]
    source = (
        _trial_dir_for(
            experiment,
            "first",
            winner.trial_number,
            attempt_id=winner.attempt_id,
        )
        / "r.json"
    )
    if mutation == "changed":
        source.write_text(source.read_text().replace('"loss": 0', '"loss": 9'))
    else:
        source.unlink()
    with pytest.raises(TrialEvidenceMissingError):
        run_experiment(experiment, from_phase="next")


@pytest.mark.parametrize("consumers", ["primary", "constraint", "gate", "combined"])
def test_wandb_supervised_capture_publication_inheritance_and_offline_replay(
    tmp_path,
    monkeypatch,
    wandb_worker_sdk,
    consumers,
):
    import sys

    calls_path = tmp_path / "remote-reads"
    wandb_worker_sdk(f"""
        from pathlib import Path
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                with Path({str(calls_path)!r}).open("a") as stream:
                    stream.write(path + "\\n")
                return type("Run", (), {{"state": "finished", "summary_metrics":
                    {{"eval/loss": 0.25, "memory": 3.0, "memory.max": 4.0, "complete": True,
                      "secret": "never persisted", "_step": 9}},
                    "history_keys": {{"lastStep": 9,
                        "keys": {{"eval/loss": {{"typeCounts": [{{"count": 2}}]}},
                                  "_step": {{"typeCounts": [{{"count": 2}}]}}}}}},
                    "load": lambda self, force=False: None,
                    "history": lambda self, keys, samples=500, pandas=True:
                        [{{"eval/loss": 0.25, "_step": 9}}]}})()
    """)
    trainer = write_trainer(
        tmp_path,
        """
        import argparse, json, os
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int)
        parser.add_argument("--y", type=int, default=0)
        parser.add_argument("--receipt", required=True)
        args = parser.parse_args()
        Path(args.receipt).write_text(json.dumps({
            "x": args.x,
            "identity": {name: os.environ.get(name) for name in
                ["WANDB_RUN_ID", "WANDB_ENTITY", "WANDB_PROJECT", "WANDB_RESUME", "WANDB_BASE_URL"]},
        }))
        print("x=0.5")
    """,
    )
    remote = WandbExtractor(
        type="wandb",
        base_url="https://example.test",
        entity="e",
        project="p",
        metric_key="eval/loss",
        poll_seconds=0.01,
        timeout_seconds=5,
    )
    constraints = (
        [
            Constraint(
                name="memory",
                extractor=remote.model_copy(
                    update={"metric_key": "memory.max", "merge_attempts": True}
                    if consumers == "constraint"
                    else {"metric_key": "memory"}
                ),
                max=5,
            )
        ]
        if consumers in {"constraint", "combined"}
        else []
    )
    gates = (
        [
            WandbSummaryRequiredGate(
                type="wandb_summary_required",
                base_url="https://example.test",
                entity="e",
                project="p",
                poll_seconds=0.01,
                timeout_seconds=5,
                keys=["complete"],
            )
        ]
        if consumers in {"gate", "combined"}
        else []
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{tmp_path / 'study.journal'}",
        trial_command=f"{sys.executable} {trainer} --receipt {{trial_dir}}/receipt.json {{overrides}}",
        metric=Metric(extractor=remote) if consumers in {"primary", "combined"} else None,
        constraints=constraints,
        execution=ExecutionContext(inherit_env="none"),
        phases=[
            Phase(
                name="first",
                n_trials=1,
                fixed_overrides={"x": 7},
                gates=gates,
                sampler=Sampler(type="random", seed=0),
            ),
            Phase(
                name="next",
                n_trials=1,
                inherits=["first"],
                gates=gates,
                sampler=Sampler(type="random", seed=0),
                search_space={"y": IntParam(type="int", low=0, high=9)},
            ),
        ],
    )
    # Ambient managed identity is normalized; no SDK/account authentication is needed by fixtures.
    monkeypatch.setenv("WANDB_RUN_ID", "ambient-old-run")
    monkeypatch.setenv("WANDB_PROJECT", "ambient-old-project")
    winners = run_experiment(experiment)
    assert set(winners["next"].params) == {"y"}
    assert winners["next"].effective_overrides == {"x": 7, "y": winners["next"].params["y"]}
    # One shared capture per trial, and one position read per accepted W&B objective.
    remote_reads = 4 if consumers in {"primary", "combined"} else 2
    assert len(calls_path.read_text().splitlines()) == remote_reads

    for phase in experiment.phases:
        winner = winners[phase.name]
        capture = winner.objective_provenance["remote_capture"]
        assert capture["run_id"] == winner.attempt_id
        assert capture["merged_keys"] == (["memory.max"] if consumers == "constraint" else [])
        assert "run_state" not in capture
        assert "secret" not in json.dumps(capture)
        if consumers == "constraint":
            assert winner.constraints == {"memory": 4.0}
        if consumers in {"primary", "combined"}:
            assert winner.objective_provenance["source"]["evaluation"] == {
                "progress": {"axis": "_step", "value": 9}
            }
        trial_dir = next(_phase_dir(experiment, phase.name).glob("trial_*"))
        receipt = json.loads((trial_dir / "receipt.json").read_text())
        assert receipt["x"] == 7
        assert receipt["identity"] == {
            "WANDB_RUN_ID": winner.attempt_id,
            "WANDB_ENTITY": "e",
            "WANDB_PROJECT": "p",
            "WANDB_RESUME": "never",
            "WANDB_BASE_URL": "https://example.test",
        }
        if consumers == "primary" and phase.name == "first":
            for fields, replacement in [
                (("source", "metric_key"), "wrong"),
                (("source", "evaluation", "progress", "axis"), "tokens"),
                (("remote_capture", "run_id"), "another-attempt"),
                (("remote_capture", "project"), "another-project"),
                (("remote_capture", "values", "eval/loss"), 9.0),
                (("remote_capture", "constraint_keys"), {"undeclared": "eval/loss"}),
            ]:
                altered = deepcopy(winner.objective_provenance)
                target = altered
                for field in fields[:-1]:
                    target = target[field]
                target[fields[-1]] = replacement
                with pytest.raises(TrialEvidenceMissingError):
                    evidence_ops._verify_winner_evidence(
                        experiment, phase, replace(winner, objective_provenance=altered)
                    )
        if consumers == "constraint" and phase.name == "first":
            altered = deepcopy(winner.objective_provenance)
            altered["remote_capture"]["merged_keys"] = []
            with pytest.raises(TrialEvidenceMissingError, match="W&B capture disagrees"):
                evidence_ops._verify_winner_evidence(
                    experiment, phase, replace(winner, objective_provenance=altered)
                )
    # Remote deletion and unavailable credentials/SDK cannot affect frozen reads/replay.
    wandb_worker_sdk("raise AssertionError('remote access after publication')")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setitem(sys.modules, "wandb.apis.public", None)
    assert len(read_result(experiment)[1]) == 2
    with monkeypatch.context() as replay_env:
        replay_env.setenv("WANDB_MODE", "offline")
        assert run_experiment(experiment)["next"].attempt_id == winners["next"].attempt_id
    assert len(calls_path.read_text().splitlines()) == remote_reads
    if consumers == "primary":
        from phasesweep.engine.state import TRIAL_TARGET_ATTR
        from phasesweep.errors import PhaseSweepError

        increased = experiment.model_copy(
            update={
                "phases": [
                    experiment.phases[0],
                    experiment.phases[1].model_copy(update={"n_trials": 2}),
                ]
            }
        )
        with pytest.raises(PhaseSweepError, match="optional SDK"):
            run_experiment(increased)
        study = phase_study(experiment, "next")
        assert study.user_attrs[TRIAL_TARGET_ATTR] == 1
        assert len(study.trials) == 1


# The constant objective of ``write_constant_trainer``, but trial 1 exits
# non-zero until a recovery marker file appears. Used to produce a *genuine*
# generation that crashed between a trial completing and anything being
# published.
_FLAKY_TRAINER = """
import argparse, sys
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--out")
parser.add_argument("--x", type=int, default=0)
parser.add_argument("--recovered", default="")
args, _ = parser.parse_known_args()
if "trial_00001" in Path(args.out).parent.name and not Path(args.recovered).exists():
    sys.exit(3)
print("x=0.5")
"""


def _evidence_experiment(
    tmp_path: Path,
    *,
    n_trials: int = 1,
    trainer_body: str | None = None,
    max_consecutive_failures: int = 3,
    fixed_overrides: dict[str, object] | None = None,
    override_format: str = "argparse",
    trainer_config: dict[str, object] | None = None,
) -> Experiment:
    """Build a one-phase experiment on journal storage with a seeded sampler.

    Persistent storage is what makes a top-up reselect an *existing* trial
    rather than starting over, which is the whole subject here. A
    ``trainer_config`` base applies to every format; ``yaml_file`` gets a
    default one.
    """
    # Every trial of the default constant trainer logs the same objective, so
    # the tie break (lowest draw position) makes trial 0 the winner however many
    # top-ups run, whatever the sampler draws.
    if trainer_body is None:
        trainer = write_constant_trainer(tmp_path)
    else:
        trainer = write_trainer(tmp_path / "trainer.py", trainer_body)
    if override_format == "yaml_file":
        trainer_input = "--config {config_path}"
        if trainer_config is None:
            trainer_config = {"model": {"depth": 4}, "output_dir": "{trial_dir}/outputs"}
    elif override_format == "json_file":
        trainer_input = "--input {overrides_path}"
    else:
        trainer_input = "{overrides}"
    return make_experiment(
        persistent=tmp_path,
        trial_command=f"python {trainer} --out {{trial_dir}}/r.json {trainer_input}",
        override_format=override_format,
        trainer_config=trainer_config,
        n_trials=n_trials,
        n_jobs=1,
        max_consecutive_failures=max_consecutive_failures,
        fixed_overrides=fixed_overrides or {},
    )


def _sole_trial_dir(experiment: Experiment) -> Path:
    """Return the single existing trial directory of phase ``p``."""
    directories = sorted(
        entry
        for entry in _phase_dir(experiment, "p").iterdir()
        if entry.is_dir() and entry.name.startswith("trial_")
    )
    assert len(directories) == 1, f"expected exactly one trial directory, got {directories}"
    return directories[0]


def _captured_stdout(experiment: Experiment, number: int = 0, phase_name: str = "p") -> Path:
    """Return the captured stdout of one trial, kept in its attempt directory.

    :param Experiment experiment: Experiment whose ledger is read.
    :param int number: Trial number within the phase.
    :param str phase_name: Phase holding the trial.
    :return Path: The ``stdout.log`` of the trial's attempt.
    """
    attempt_dir = _trial_attempt_dir(phase_trials(experiment, phase_name)[number])
    assert attempt_dir is not None
    return attempt_dir / "stdout.log"


_MARKED_TRAINER = """
import argparse
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--out")
parser.add_argument("--phase_marker", default="")
args, _ = parser.parse_known_args()
if args.phase_marker:
    Path(args.phase_marker).write_text("launched\\n")
print("x=0.5")
"""


def _from_phase_evidence_experiment(
    tmp_path: Path,
    *,
    resumed_trials: int = 1,
) -> tuple[Experiment, Path]:
    """Build a two-phase experiment whose resumed trainer leaves a marker."""
    marker = tmp_path / "resumed-trainer-ran"
    trainer = write_trainer(tmp_path / "from_phase_trainer.py", _MARKED_TRAINER)
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[
            Phase(name="p", n_trials=1, sampler=Sampler(type="random", seed=0)),
            Phase(
                name="q",
                n_trials=resumed_trials,
                sampler=Sampler(type="random", seed=1),
                fixed_overrides={"phase_marker": str(marker)},
                search_space={"lr": IntParam(type="int", low=1, high=9)},
            ),
        ],
    )
    return experiment, marker


def _pointer_bytes(experiment: Experiment) -> bytes:
    """Return the raw last-success pointer, the single publication event."""
    return _last_successful_generation_path(experiment).read_bytes()


@pytest.mark.parametrize(
    ("override_format", "filename"),
    [
        ("yaml_file", "trainer_config.yaml"),
        ("argparse", "overrides_resolved.json"),
        ("hydra", "overrides_resolved.json"),
        ("json_file", "overrides.json"),
    ],
)
def test_trial_records_the_exact_generated_trainer_input(
    tmp_path: Path,
    override_format: str,
    filename: str,
) -> None:
    """Every retained input mode persists a historical trainer-input record."""
    experiment = _evidence_experiment(tmp_path, override_format=override_format)
    run_experiment(experiment)
    input_path = _sole_trial_dir(experiment) / filename
    record = phase_trials(experiment)[0].user_attrs[TRAINER_INPUT_ATTR]

    assert record == {
        "schema_version": 1,
        "format": override_format,
        "filename": filename,
        "size_bytes": input_path.stat().st_size,
        "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize("override_format", ["argparse", "hydra"])
@pytest.mark.parametrize("has_base_config", [True, False], ids=["merged-base", "overrides-only"])
def test_cli_trainer_input_record_is_the_merged_trainer_config(
    tmp_path: Path,
    override_format: str,
    has_base_config: bool,
) -> None:
    """CLI input records bind the flat mapping, with and without a trainer-config base."""
    experiment = _evidence_experiment(
        tmp_path,
        override_format=override_format,
        trainer_config=(
            {"model": {"depth": 4}, "output_dir": "{trial_dir}/out"} if has_base_config else None
        ),
        fixed_overrides={"model.width": 64} if has_base_config else {"b.y": 2, "a": 1},
    )
    run_experiment(experiment)
    trial_dir = _sole_trial_dir(experiment)
    (trial,) = phase_trials(experiment)
    resolved = trial_dir / "overrides_resolved.json"

    if has_base_config:
        assert json.loads(resolved.read_text()) == {
            "model.depth": 4,
            "model.width": 64,
            "output_dir": f"{trial_dir}/out",
            "x": trial.params["x"],
        }
    else:
        expected = json.dumps({"b.y": 2, "a": 1, **trial.params}, indent=2, sort_keys=True) + "\n"
        assert resolved.read_text() == expected
    assert trial.user_attrs[TRAINER_INPUT_ATTR] == {
        "schema_version": 1,
        "format": override_format,
        "filename": "overrides_resolved.json",
        "size_bytes": resolved.stat().st_size,
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }


# --------------------------------------------------------------------------
# Launch preflight: a candidate whose evidence is gone stops the run before
# any new trial launches and before the publication pointer can advance.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("damage", "expected"),
    [
        pytest.param("directory", "would select trial 0, whose directory", id="winner-directory"),
        pytest.param(
            "overrides",
            "missing its 'overrides_resolved.json' audit artifact",
            id="resolved-overrides-only",
        ),
        pytest.param(
            "objective_source",
            "objective evidence in 'stdout.log', which is missing",
            id="objective-source-only",
        ),
        pytest.param(
            "attempt_directory", "has no evidence directory", id="whole-attempt-directory"
        ),
        pytest.param(
            "emptied",
            "has no attempt lifecycle record",
            id="same-named-empty-attempt-directory",
        ),
    ],
)
def test_topup_refuses_a_candidate_whose_evidence_left_the_tree(
    tmp_path: Path,
    damage: str,
    expected: str,
) -> None:
    """Missing candidate evidence fails the next top-up closed, before it launches.

    Each variant removes a different piece of the one completed trial's
    evidence: the whole trial directory (the winner's), the resolved-overrides audit artifact,
    the objective source the metric was extracted from, the whole attempt
    directory, and the attempt directory replaced by an empty one of the same
    name (which passes a bare existence check but lacks the current-format
    lifecycle record).
    """
    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    trial_dir = _sole_trial_dir(experiment)
    pointer_before = _pointer_bytes(experiment)

    if damage == "directory":
        shutil.rmtree(trial_dir)
    elif damage == "overrides":
        (trial_dir / "overrides_resolved.json").unlink()
    elif damage == "objective_source":
        _captured_stdout(experiment).unlink()
    elif damage == "attempt_directory":
        shutil.rmtree(_captured_stdout(experiment).parent)
    else:
        attempt_dir = _captured_stdout(experiment).parent
        shutil.rmtree(attempt_dir)
        attempt_dir.mkdir()

    topup = _evidence_experiment(tmp_path, n_trials=2)
    with pytest.raises(TrialEvidenceMissingError) as excinfo:
        run_experiment(topup)

    message = str(excinfo.value)
    assert expected in message
    assert "trial 0" in message
    # Fails before any new trial work: the study still holds only the trial
    # whose evidence was broken, and nothing published over the damaged tree.
    assert len(phase_trials(topup)) == 1
    assert _pointer_bytes(topup) == pointer_before


def test_reread_checks_losing_candidates_before_publication(tmp_path: Path) -> None:
    """A root's re-read verifies retained audit files before publishing its new selection."""
    experiment = _evidence_experiment(tmp_path, n_trials=2)
    assert run_experiment(experiment)["p"].trial_number == 0
    losing_trial = phase_trials(experiment)[1]
    attempt_dir = _trial_attempt_dir(losing_trial)
    assert attempt_dir is not None
    attempts_before = set(attempt_dir.parent.iterdir())
    command = attempt_dir / "command.txt"
    command_bytes = command.read_bytes()
    command.unlink()
    pointer_before = _pointer_bytes(experiment)
    reread = experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"goal": "maximize"})}
    )

    for dry_run in (False, True):
        with pytest.raises(
            TrialEvidenceMissingError,
            match=r"trial 1 .* is missing its 'command.txt' audit artifact",
        ):
            run_experiment(reread, dry_run=dry_run)

    assert _pointer_bytes(experiment) == pointer_before
    assert read_status(reread)["phases"][0]["trials"] == {"COMPLETE": 2}
    command.write_bytes(command_bytes)
    assert run_experiment(reread)["p"].trial_number == 0
    assert _pointer_bytes(experiment) != pointer_before
    assert set(attempt_dir.parent.iterdir()) == attempts_before


def _losing_trial_dir(experiment: Experiment, number: int) -> Path:
    """Return the trial directory one trial of phase ``p`` recorded."""
    (directory,) = _phase_dir(experiment, "p").glob(f"trial_{number:05d}__*")
    return directory


@pytest.mark.parametrize("prune", ["deleted", "dangling_link"])
def test_a_pruned_losing_trial_keeps_its_rank_in_every_command(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, prune: str
) -> None:
    """A loser whose directory is gone keeps its value and rank; nothing refuses, one note says so.

    The run, its dry run and both status reads judge it from one rule, and the top-up launches
    only its one new trial.
    """
    experiment = _evidence_experiment(tmp_path, n_trials=2)
    run_experiment(experiment)
    pruned = _losing_trial_dir(experiment, 1)
    shutil.rmtree(pruned)
    if prune == "dangling_link":
        pruned.symlink_to(tmp_path / "moved-away", target_is_directory=True)
    topup = _evidence_experiment(tmp_path, n_trials=3)
    note = "1 finished trial has no directory (trial 1); it ranks by its recorded value"

    run_experiment(topup, dry_run=True)
    inspection = inspect_status(topup, validate_ledger(topup))
    assert inspection.refusals == {}
    assert inspection.pruned == {"p": (1,)}
    (table,) = read_trial_tables(topup).phases
    assert (table.refusal, table.pruned) == (None, (1,))
    caplog.clear()
    winners = run_experiment(topup)

    assert caplog.text.count(note) == 1
    assert winners["p"].trial_number == 0
    trials = phase_trials(topup)
    assert [trial.number for trial in trials] == [0, 1, 2]
    assert trials[1].value == trials[0].value


def test_a_pruned_winner_refuses_every_command_with_its_path(tmp_path: Path) -> None:
    """The trial selection picks must keep its directory; the refusal's fix names that path."""
    experiment = _evidence_experiment(tmp_path, n_trials=2)
    run_experiment(experiment)
    pruned = _losing_trial_dir(experiment, 0)
    shutil.rmtree(pruned)
    pointer_before = _pointer_bytes(experiment)
    expected = f"phase 'p' would select trial 0, whose directory {str(pruned)!r} is gone"
    fix = f"Restore {pruned}, or rename phase 'p' to retrain its trials in a new study"

    for dry_run in (True, False):
        with pytest.raises(TrialEvidenceMissingError, match=re.escape(expected)) as excinfo:
            run_experiment(experiment, dry_run=dry_run)
        assert excinfo.value.remediation is not None
        assert excinfo.value.remediation.startswith(fix)
    refusal = inspect_status(experiment, validate_ledger(experiment)).refusals["p"]
    assert expected in str(refusal)
    (table,) = read_trial_tables(experiment).phases
    assert expected in str(table.refusal)
    assert len(phase_trials(experiment)) == 2
    assert _pointer_bytes(experiment) == pointer_before


@pytest.mark.parametrize(
    "damage",
    [
        "empty",
        "file_without_path",
        "file_without_digest",
        "file_with_parent_path",
        "file_with_absolute_path",
    ],
)
def test_present_incomplete_objective_provenance_blocks_selection(
    tmp_path: Path, damage: str
) -> None:
    """Partial current provenance records cannot publish."""
    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    trial = deepcopy(phase_trials(experiment)[0])
    record = json.loads(trial.user_attrs[OBJECTIVE_PROVENANCE_ATTR])
    if damage == "empty":
        record = {}
    elif damage == "file_without_path":
        record["source"].pop("path")
    elif damage == "file_without_digest":
        record["source"].pop("sha256")
    elif damage == "file_with_parent_path":
        record["source"]["path"] = "../not-a-trial-file"
    elif damage == "file_with_absolute_path":
        record["source"]["path"] = "/not-a-trial-file"
    trial.user_attrs[OBJECTIVE_PROVENANCE_ATTR] = json.dumps(record)
    study = optuna.create_study(direction="minimize")
    study.add_trial(trial)

    with pytest.raises(TrialEvidenceMissingError, match="objective_provenance"):
        evidence_ops._validate_selection_evidence(experiment, {"p": study})
    with pytest.raises(TrialEvidenceMissingError, match="objective_provenance"):
        selected = select_winner(study, experiment, phase_name="p")
        evidence_ops._verify_winner_evidence(experiment, experiment.phases[0], selected)


def test_provenance_in_another_format_names_both_and_routes_to_a_new_study(
    tmp_path: Path,
) -> None:
    """A well-formed record in another format is refused as that format, not as malformed."""
    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    trial = deepcopy(phase_trials(experiment)[0])
    record = json.loads(trial.user_attrs[OBJECTIVE_PROVENANCE_ATTR])
    record["schema_version"] = EVIDENCE_PROVENANCE_SCHEMA_VERSION - 1
    trial.user_attrs[OBJECTIVE_PROVENANCE_ATTR] = json.dumps(record)
    study = optuna.create_study(direction="minimize")
    study.add_trial(trial)

    with pytest.raises(TrialEvidenceMissingError) as excinfo:
        evidence_ops._validate_selection_evidence(experiment, {"p": study})

    message = str(excinfo.value)
    assert (
        f"uses format {EVIDENCE_PROVENANCE_SCHEMA_VERSION - 1}; "
        f"this PhaseSweep reads format {EVIDENCE_PROVENANCE_SCHEMA_VERSION}"
    ) in message
    assert "malformed" not in message
    assert excinfo.value.action is OperatorAction.FRESH_NAMESPACE
    # The record is a trial attribute, so the step must also leave an explicit ledger.
    assert excinfo.value.remediation == OTHER_FORMAT_STEP


def test_untouched_tree_still_publishes_a_clean_topup(tmp_path: Path) -> None:
    """Positive control: the guard costs an intact tree nothing."""
    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    first_generation = published_generation_id(experiment)

    topup = _evidence_experiment(tmp_path, n_trials=2)
    winners = run_experiment(topup)

    assert len(phase_trials(topup)) == 2
    second_generation = published_generation_id(topup)
    assert second_generation is not None
    assert second_generation != first_generation
    assert winners["p"].trial_number == 0
    assert read_status(topup)["publication_integrity"] == "ok"


def test_log_regex_evaluation_revision_change_blocks_study_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed evaluator revision refuses the resume and sends the reader to a new study."""
    import phasesweep.evidence.evaluation as evaluation_ops

    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    pointer_before = _pointer_bytes(experiment)
    monkeypatch.setattr(
        evaluation_ops,
        "LOG_REGEX_EVALUATION_REVISION",
        evaluation_ops.LOG_REGEX_EVALUATION_REVISION + 1,
    )

    with pytest.raises(
        TrialEvidenceMissingError,
        match="objective evidence no longer matches its configured extractor",
    ) as excinfo:
        run_experiment(_evidence_experiment(tmp_path, n_trials=2))

    assert excinfo.value.action is OperatorAction.FRESH_NAMESPACE
    assert cli_refusal_text(excinfo.value).endswith(f"\nfix: {NEW_STUDY_STEP}")
    assert len(phase_trials(experiment)) == 1
    assert _pointer_bytes(experiment) == pointer_before


@pytest.mark.parametrize(
    ("override_format", "filename", "damage"),
    [
        pytest.param("yaml_file", "trainer_config.yaml", "delete", id="yaml-delete"),
        pytest.param("yaml_file", "trainer_config.yaml", "alter", id="yaml-alter"),
        pytest.param("json_file", "overrides.json", "delete", id="json-delete"),
        pytest.param("json_file", "overrides.json", "alter", id="json-alter"),
    ],
)
def test_topup_refuses_damaged_generated_trainer_input(
    tmp_path: Path,
    override_format: str,
    filename: str,
    damage: str,
) -> None:
    """Every candidate retains the exact historical file its trainer consumed."""
    experiment = _evidence_experiment(tmp_path, override_format=override_format)
    run_experiment(experiment)
    pointer_before = _pointer_bytes(experiment)
    input_path = _sole_trial_dir(experiment) / filename

    if damage == "delete":
        input_path.unlink()
    else:
        original = input_path.read_bytes()
        input_path.write_bytes(b"!" + original[1:])
        assert input_path.stat().st_size == len(original)

    topup = _evidence_experiment(
        tmp_path,
        n_trials=2,
        override_format=override_format,
    )
    with pytest.raises(TrialEvidenceMissingError, match="trainer input"):
        run_experiment(topup)

    assert len(phase_trials(topup)) == 1
    assert _pointer_bytes(topup) == pointer_before


def test_carried_winner_requires_its_original_generated_input(tmp_path: Path) -> None:
    """A later generation cannot carry a winner whose trainer input disappeared."""
    experiment = _evidence_experiment(tmp_path, override_format="yaml_file")
    run_experiment(experiment)
    source_trial_dir = _sole_trial_dir(experiment)
    source_generation = published_generation_id(experiment)
    # The top-up trial ties trial 0, so the generation it publishes carries trial 0's winner.
    carrying = _evidence_experiment(tmp_path, n_trials=2, override_format="yaml_file")
    run_experiment(carrying)
    carrying_generation = published_generation_id(experiment)
    assert carrying_generation not in {None, source_generation}
    pointer_before = _pointer_bytes(experiment)
    (source_trial_dir / "trainer_config.yaml").unlink()

    with pytest.raises(TrialEvidenceMissingError, match="trainer_config.yaml"):
        run_experiment(carrying)

    assert published_generation_id(experiment) == carrying_generation
    assert _pointer_bytes(experiment) == pointer_before


# --------------------------------------------------------------------------
# Selection-time digest: only the trial that actually wins is re-hashed, so a
# same-length edit of its objective source is caught where it matters.
# --------------------------------------------------------------------------


def test_republishing_refuses_a_winner_whose_objective_bytes_changed(tmp_path: Path) -> None:
    """A length-preserving edit of the winner's source is caught at selection.

    Existence and recorded size still match, so nothing before the winner-only
    SHA-256 comparison can see this: the guard has to be the digest.
    """
    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    pointer_before = _pointer_bytes(experiment)
    source = _captured_stdout(experiment)
    original = source.read_bytes()
    source.write_bytes(b"y" + original[1:])
    assert source.stat().st_size == len(original)

    with pytest.raises(
        TrialEvidenceMissingError,
        match=f"now hashes to .* at {re.escape(repr(str(source)))}: its bytes have changed",
    ):
        run_experiment(_evidence_experiment(tmp_path))

    assert _pointer_bytes(experiment) == pointer_before


# --------------------------------------------------------------------------
# --from-phase preflight: skipped winners are verified against their source
# trial before downstream work can begin, without needing the prior ledger.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("damage", "expected"),
    [
        pytest.param("changed", "now hashes to .*: its bytes have changed", id="same-size-edit"),
        pytest.param(
            "missing", "objective evidence in 'stdout.log', which is missing", id="missing"
        ),
    ],
)
def test_from_phase_refuses_damaged_skipped_winner_before_downstream_launch(
    tmp_path: Path,
    damage: str,
    expected: str,
) -> None:
    """A carried winner's source must verify before the resumed phase can run."""
    original, marker = _from_phase_evidence_experiment(tmp_path)
    run_experiment(original)
    source_generation = published_generation_id(original)
    assert source_generation is not None
    # A second trial of q publishes a generation that carries p's winner.
    run_experiment(_from_phase_evidence_experiment(tmp_path, resumed_trials=2)[0])
    shutil.rmtree(_generations_dir(_experiment_dir(original)) / source_generation)
    marker.unlink()
    source = _captured_stdout(original)
    pointer_before = _pointer_bytes(original)
    if damage == "changed":
        original_bytes = source.read_bytes()
        source.write_bytes(b"y" + original_bytes[1:])
        assert source.stat().st_size == len(original_bytes)
    else:
        source.unlink()

    resumed, _ = _from_phase_evidence_experiment(tmp_path, resumed_trials=3)
    with pytest.raises(TrialEvidenceMissingError, match=expected):
        run_experiment(resumed, from_phase="q")

    assert len(phase_trials(resumed, "q")) == 2
    assert not marker.exists()
    assert _pointer_bytes(resumed) == pointer_before


def test_group_winner_verifies_every_member_evidence(tmp_path: Path) -> None:
    """A repeat group's winner stands on every member, not only the one that names it."""
    marker = tmp_path / "resumed-trainer-ran"
    trainer = write_trainer(tmp_path / "from_phase_trainer.py", _MARKED_TRAINER)

    def experiment(resumed_trials: int) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            phases=[
                Phase(
                    name="p",
                    n_trials=3,
                    sampler=Sampler(type="grid"),
                    repeats=Repeats(key="seed", values=[0, 1, 2]),
                ),
                Phase(
                    name="q",
                    n_trials=resumed_trials,
                    inherits=["p"],
                    sampler=Sampler(type="random", seed=1),
                    fixed_overrides={"phase_marker": str(marker)},
                    search_space={"lr": {"type": "int", "low": 1, "high": 9}},
                ),
            ],
        )

    original = experiment(1)
    winner = run_experiment(original)["p"]
    assert winner.trial_number == 2
    assert winner.generation_id is not None
    # A second trial of q publishes a generation that carries p's winner.
    carrying = experiment(2)
    run_experiment(carrying)
    shutil.rmtree(_generations_dir(_experiment_dir(original)) / winner.generation_id)
    marker.unlink()
    source = _captured_stdout(original)
    original_bytes = source.read_bytes()
    source.write_bytes(b"y" + original_bytes[1:])
    pointer_before = _pointer_bytes(original)

    with pytest.raises(
        TrialEvidenceMissingError,
        match=r"Skipped phase 'p' winner source phase 'p' trial 0 .*now hashes to .*: its bytes",
    ):
        run_experiment(experiment(3), from_phase="q")
    assert len(phase_trials(original, "q")) == 2
    assert not marker.exists()
    with pytest.raises(
        TrialEvidenceMissingError,
        match=r"Phase 'p' winner group member trial 0 .*now hashes to .*: its bytes",
    ):
        run_experiment(carrying)
    assert _pointer_bytes(original) == pointer_before

    source.write_bytes(original_bytes)
    assert run_experiment(experiment(3), from_phase="q")["p"].repeats == winner.repeats


def test_from_phase_keeps_a_skipped_winner_when_its_ledger_is_unavailable(
    tmp_path: Path,
) -> None:
    """Winner serialization supplies enough evidence identity to skip a missing study."""
    experiment, _marker = _from_phase_evidence_experiment(tmp_path)
    run_experiment(experiment)
    source_generation = published_generation_id(experiment)
    assert source_generation is not None
    # A second trial of q publishes a generation that carries p's winner.
    experiment, _marker = _from_phase_evidence_experiment(tmp_path, resumed_trials=2)
    run_experiment(experiment)
    shutil.rmtree(_generations_dir(_experiment_dir(experiment)) / source_generation)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    payload = winner_payload(experiment, generation_id)
    assert payload["trainer_input"] == phase_trials(experiment)[0].user_attrs[TRAINER_INPUT_ATTR]
    optuna.delete_study(
        study_name=phase_study_name(experiment, experiment.phases[0], {}),
        storage=_resolve_storage(experiment.storage),
    )

    resumed = run_experiment(experiment, from_phase="q")

    assert resumed["p"].trial_number == 0


@pytest.mark.parametrize(
    "damage", ["deleted_generation", "missing_winner", "edited_winner", "invalid_summary"]
)
def test_carried_result_ignores_older_publication_files(tmp_path: Path, damage: str) -> None:
    """Reading and republishing a carried result use its embedded winner and trial evidence."""
    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    source_generation = published_generation_id(experiment)
    assert source_generation is not None
    # Each top-up trial ties trial 0, so the generation it publishes carries trial 0's winner.
    run_experiment(_evidence_experiment(tmp_path, n_trials=2))
    carrying_generation = published_generation_id(experiment)
    assert carrying_generation != source_generation
    expected = read_result(experiment)[1]
    assert expected[0].source is not None
    assert expected[0].source.generation_id == source_generation
    source_dir = _generations_dir(_experiment_dir(experiment)) / source_generation
    source_winner = source_dir / "phases" / "p" / "winner.yaml"
    if damage == "deleted_generation":
        shutil.rmtree(source_dir)
    elif damage == "missing_winner":
        source_winner.unlink()
    elif damage == "edited_winner":
        source_winner.write_text("unrelated: result\n")
    else:
        (source_dir / "summary.yaml").write_text("[invalid YAML\n")

    status, winners = read_result(experiment)
    assert status["publication_integrity"] == "ok"
    assert winners == expected
    republished = run_experiment(_evidence_experiment(tmp_path, n_trials=3))["p"]
    assert republished.trial_number == expected[0].trial_number
    assert republished.generation_id == source_generation
    assert published_generation_id(experiment) not in {source_generation, carrying_generation}
    assert read_status(experiment)["publication_integrity"] == "ok"


def test_winner_carried_from_a_generation_that_crashed_before_publication_publishes(
    tmp_path: Path,
) -> None:
    """Completed trials from an unpublished generation can still supply the winner."""
    recovery_marker = tmp_path / "recovered.txt"
    crashing = _evidence_experiment(
        tmp_path,
        n_trials=2,
        trainer_body=_FLAKY_TRAINER,
        max_consecutive_failures=1,
        fixed_overrides={"recovered": str(recovery_marker)},
    )
    with pytest.raises(NoFeasibleTrialError, match="consecutive failed/infeasible trials"):
        run_experiment(crashing)

    crashed_generation = yaml.safe_load(_generation_path(crashing).read_text())["generation_id"]
    crashed_dir = _generations_dir(_experiment_dir(crashing)) / crashed_generation
    assert crashed_dir.is_dir()
    assert not (crashed_dir / "summary.yaml").exists()
    assert not (crashed_dir / "phases").exists()
    assert published_generation_id(crashing) is None

    recovery_marker.write_text("ok\n")
    recovering = _evidence_experiment(
        tmp_path,
        n_trials=3,
        trainer_body=_FLAKY_TRAINER,
        max_consecutive_failures=1,
        fixed_overrides={"recovered": str(recovery_marker)},
    )
    winners = run_experiment(recovering)

    assert winners["p"].trial_number == 0
    assert winners["p"].generation_id == crashed_generation
    published = published_generation_id(recovering)
    assert published is not None
    payload = winner_payload(recovering, published)
    assert payload["winner_source"]["generation_id"] == crashed_generation
    assert read_status(recovering)["publication_integrity"] == "ok"


@pytest.mark.parametrize("raw", ["", "{not json", "[]", 7])
def test_unreadable_objective_provenance_is_one_malformed_refusal(raw: object) -> None:
    """An empty, non-JSON, non-object or non-string provenance record is refused as malformed."""
    trial = optuna.trial.create_trial(state=optuna.trial.TrialState.COMPLETE, value=1.0)
    trial.set_user_attr(OBJECTIVE_PROVENANCE_ATTR, raw)

    with pytest.raises(
        TrialEvidenceMissingError, match=f"has malformed '{OBJECTIVE_PROVENANCE_ATTR}'"
    ):
        evidence_ops._trial_objective_provenance(trial)
