"""Selection and resume require the winning trials' local evidence."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from pathlib import Path

import optuna
import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine.errors import NoFeasibleTrialError, TrialEvidenceMissingError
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
from phasesweep.engine.read import inspect_status, read_result, read_trial_tables
from phasesweep.engine.state import (
    DURATION_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    OVERRIDES_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_INPUT_ATTR,
    _required_trial_dir,
    _trial_attempt_dir,
)
from phasesweep.evidence.models import (
    JsonExtractor,
    JsonScalarBoundGate,
    LogRegexExtractor,
    WandbExtractor,
    WandbSummaryRequiredGate,
)
from tests.conftest import (
    addressed_phase_study,
    make_experiment,
    phase_trials,
    read_status,
    write_constant_trainer,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id, winner_payload

pytestmark = pytest.mark.integration


def test_a_live_trial_journals_each_unchanged_launch_record_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trial's return code, duration and overrides are journaled once, not again with its result."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    written: list[str] = []
    real_set_user_attr = optuna.Trial.set_user_attr

    def counting(trial: optuna.Trial, key: str, value: object) -> None:
        written.append(key)
        real_set_user_attr(trial, key, value)

    monkeypatch.setattr(optuna.Trial, "set_user_attr", counting)
    run_experiment(experiment)

    keys = (RETURN_CODE_ATTR, DURATION_ATTR, OVERRIDES_ATTR)
    assert [written.count(key) for key in keys] == [1, 1, 1]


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


def test_wandb_supervised_capture_publication_inheritance_and_offline_replay(
    tmp_path, monkeypatch, wandb_worker_sdk
):
    """A real trainer and supervised reader publish captured W&B values that replay offline."""
    import sys

    wandb_worker_sdk("""
        class Api:
            def __init__(self, **kwargs): pass
            def run(self, path):
                return type("Run", (), {"state": "finished", "summary_metrics":
                    {"eval/loss": 0.25, "memory": 3.0, "complete": True, "private": "unused",
                     "_step": 9},
                    "history_keys": {"lastStep": 9, "keys": {
                        "eval/loss": {"typeCounts": [{"count": 2}]},
                        "_step": {"typeCounts": [{"count": 2}]} }},
                    "load": lambda self, force=False: None,
                    "history": lambda self, **kwargs: [{"eval/loss": 0.25, "_step": 9}]})()
    """)
    trainer = write_trainer(
        tmp_path,
        """
        import argparse, json, os
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, required=True)
        parser.add_argument("--receipt", type=Path, required=True)
        args = parser.parse_args()
        args.receipt.write_text(json.dumps([args.x, os.environ["WANDB_RUN_ID"],
                                           os.environ["WANDB_PROJECT"], os.environ["WANDB_RESUME"]]))
        """,
    )
    objective = WandbExtractor(
        type="wandb",
        entity="e",
        project="p",
        base_url="https://example.test",
        metric_key="eval/loss",
        poll_seconds=0.01,
        timeout_seconds=5,
    )
    gate = WandbSummaryRequiredGate(
        type="wandb_summary_required",
        entity="e",
        project="p",
        base_url="https://example.test",
        keys=["complete"],
        poll_seconds=0.01,
        timeout_seconds=5,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command=f"{sys.executable} {trainer} --receipt {{trial_dir}}/receipt.json {{overrides}}",
        metric=Metric(extractor=objective),
        constraints=[
            Constraint(
                name="memory",
                max=5,
                extractor=objective.model_copy(update={"metric_key": "memory"}),
            )
        ],
        execution=ExecutionContext(inherit_env="none"),
        phases=[
            Phase(
                name="first",
                n_trials=1,
                fixed_overrides={"x": 7},
                gates=[gate],
                sampler=Sampler(type="random", seed=0),
            ),
            Phase(
                name="next", n_trials=1, inherits=["first"], sampler=Sampler(type="random", seed=0)
            ),
        ],
    )
    monkeypatch.setenv("WANDB_RUN_ID", "ambient-old-run")
    monkeypatch.setenv("WANDB_PROJECT", "ambient-old-project")

    winners = run_experiment(experiment)

    for phase, winner in winners.items():
        assert winner.metric == 0.25 and winner.constraints == {"memory": 3.0}
        assert winner.effective_overrides == {"x": 7}
        capture = winner.objective_provenance["remote_capture"]
        assert capture["run_id"] == winner.attempt_id
        assert "private" not in json.dumps(capture)
        (directory,) = _phase_dir(experiment, phase).glob("trial_*")
        assert json.loads((directory / "receipt.json").read_text()) == [
            7,
            winner.attempt_id,
            "p",
            "never",
        ]

    wandb_worker_sdk("raise AssertionError('remote access after publication')")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setitem(sys.modules, "wandb.apis.public", None)
    assert len(read_result(experiment)[1]) == 2
    assert run_experiment(experiment)["next"].attempt_id == winners["next"].attempt_id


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


def _captured_stdout(experiment: Experiment) -> Path:
    """Return the captured stdout of one trial, kept in its attempt directory.

    :param Experiment experiment: Experiment whose ledger is read.
    :return Path: The ``stdout.log`` of the trial's attempt.
    """
    attempt_dir = _trial_attempt_dir(phase_trials(experiment, "p")[0], _experiment_dir(experiment))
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


# --------------------------------------------------------------------------
# Launch preflight: a candidate whose evidence is gone stops the run before
# any new trial launches and before the publication pointer can advance.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "damage,expected",
    [
        ("winner-directory", "would select trial 0, whose directory"),
        ("overrides", "missing its 'overrides_resolved.json' audit artifact"),
        ("objective", "objective evidence in 'stdout.log', which is missing"),
        ("empty-attempt", "has no attempt lifecycle record"),
    ],
)
def test_topup_refuses_a_candidate_whose_evidence_left_the_tree(
    tmp_path: Path, damage: str, expected: str
) -> None:
    """Top-up checks retained evidence before creating a trial or moving the publication."""
    experiment = _evidence_experiment(tmp_path)
    run_experiment(experiment)
    directory = _sole_trial_dir(experiment)
    objective = _captured_stdout(experiment)
    before = _pointer_bytes(experiment)
    if damage == "winner-directory":
        shutil.rmtree(directory)
    elif damage == "overrides":
        (directory / "overrides_resolved.json").unlink()
    elif damage == "objective":
        objective.unlink()
    else:
        shutil.rmtree(objective.parent)
        objective.parent.mkdir()

    topup = _evidence_experiment(tmp_path, n_trials=2)
    with pytest.raises(TrialEvidenceMissingError, match=re.escape(expected)):
        run_experiment(topup)
    assert len(phase_trials(topup)) == 1
    assert _pointer_bytes(topup) == before


def test_reread_checks_losing_candidates_before_publication(tmp_path: Path) -> None:
    """A root's re-read verifies retained audit files before publishing its new selection."""
    experiment = _evidence_experiment(tmp_path, n_trials=2)
    assert run_experiment(experiment)["p"].trial_number == 0
    losing_trial = phase_trials(experiment)[1]
    attempt_dir = _trial_attempt_dir(losing_trial, _experiment_dir(experiment))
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


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry_run", "run"])
def test_a_recorded_study_that_rereads_a_kept_trial_notes_its_pruned_trials_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, dry_run: bool
) -> None:
    """A study checked before any phase runs, then given a kept trial, notes its pruned trials once.

    The run and its dry run check the recorded study before any phase starts and again once it
    holds the trial another reading trained; the phase itself reports what has no directory.
    """
    experiment = _evidence_experiment(tmp_path, n_trials=2)
    run_experiment(experiment)
    shutil.rmtree(_losing_trial_dir(experiment, 1))
    topup = _evidence_experiment(tmp_path, n_trials=3)
    other_reading = topup.model_copy(
        update={"metric": topup.metric.model_copy(update={"goal": "maximize"})}
    )
    run_experiment(other_reading)
    note = "1 finished trial has no directory (trial 1); it ranks by its recorded value"
    caplog.set_level(logging.INFO, logger="phasesweep")
    caplog.clear()

    run_experiment(topup, dry_run=dry_run)

    assert caplog.text.count(note) == 1, caplog.text


def test_a_pruned_winner_refuses_every_command_with_its_path(tmp_path: Path) -> None:
    """The trial selection picks must keep its directory; the refusal's fix names that path."""
    experiment = _evidence_experiment(tmp_path, n_trials=2)
    run_experiment(experiment)
    pruned = _losing_trial_dir(experiment, 0)
    shutil.rmtree(pruned)
    pointer_before = _pointer_bytes(experiment)
    expected = f"phase 'p' would select trial 0, whose directory {str(pruned)!r} is gone"
    fix = (
        f"Restore {pruned} if it was moved. `prune` deletes for good: if an edited bound, "
        "constraint, metric or gate made this trial the selection, undo that edit. Otherwise "
        "rename phase 'p' to retrain its trials in a new study"
    )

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


def test_a_rerun_in_a_moved_tree_keeps_the_trainer_input_another_reading_verifies(
    tmp_path: Path,
) -> None:
    """A rerun after the project moved writes its trainer input, which names the new trial directory, over the input of an earlier attempt that another reading measured, and that reading still verifies the earlier attempt and runs again."""
    trainer = write_trainer(
        tmp_path / "train.py",
        """
        import json, sys
        from pathlib import Path
        import yaml
        config = yaml.safe_load(Path(sys.argv[1]).read_text())
        (Path(config["out_dir"]) / "metrics.json").write_text(json.dumps({"loss": config["x"]}))
        """,
    )

    def project(root: Path, **phase: object) -> Experiment:
        return make_experiment(
            persistent=root,
            trial_command=f"python {trainer} {{config_path}}",
            override_format="yaml_file",
            trainer_config={"out_dir": "{trial_dir}"},
            metric=Metric(extractor=JsonExtractor(type="json", path="metrics.json", key="loss")),
            search_space={"x": IntParam(type="int", low=1, high=2)},
            sampler=Sampler(type="grid", seed=0),
            **phase,
        )

    old, new = tmp_path / "a", tmp_path / "b"
    assert run_experiment(project(old, n_trials=2))["p"].params == {"x": 1}
    old.rename(new)
    moved = project(new, n_trials=2)
    root = _experiment_dir(moved)
    rows = addressed_phase_study(moved).get_trials(deepcopy=False)
    (loser,) = [row for row in rows if row.params == {"x": 2}]
    bound = JsonScalarBoundGate(type="json_scalar_bound", path="metrics.json", key="loss", max=1.5)
    gated = project(new, n_trials=3, gates=[bound])
    assert run_experiment(gated)["p"].params == {"x": 1}
    (rerun,) = [
        row
        for row in addressed_phase_study(gated).get_trials(deepcopy=False)
        if row.user_attrs.get(RERUN_OF_ATTR) is not None
    ]
    loser_dir = _required_trial_dir(loser, root)
    assert _required_trial_dir(rerun, root) == loser_dir
    written = (loser_dir / "trainer_config.yaml").read_bytes()
    assert hashlib.sha256(written).hexdigest() != loser.user_attrs[TRAINER_INPUT_ATTR]["sha256"]

    run_experiment(moved, dry_run=True)
    assert run_experiment(moved)["p"].params == {"x": 1}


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


@pytest.mark.parametrize("damage", ["alter", "delete"])
def test_republishing_verifies_a_winners_captured_constraint_stream(
    tmp_path: Path, damage: str
) -> None:
    """A winner with a JSON objective also depends on the captured log that supplied its constraint."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key="x")),
        constraints=[
            Constraint(
                name="level",
                max=1,
                extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>\S+)"),
            )
        ],
        n_trials=1,
    )
    run_experiment(experiment)
    pointer = _pointer_bytes(experiment)
    stream = _captured_stdout(experiment)
    if damage == "alter":
        stream.write_bytes(stream.read_bytes().replace(b"0.5", b"0.4"))
        reason = "now hashes to"
    else:
        stream.unlink()
        reason = "missing or unreadable"

    with pytest.raises(
        TrialEvidenceMissingError,
        match=rf"recorded its constraint evidence in 'stdout\.log'.*{reason}",
    ):
        run_experiment(experiment)

    provenance = json.loads(phase_trials(experiment)[0].user_attrs[OBJECTIVE_PROVENANCE_ATTR])
    assert [file["path"] for file in provenance["local_constraint_files"]] == ["stdout.log"]
    assert _pointer_bytes(experiment) == pointer


def test_republishing_refuses_a_winner_whose_constraint_file_changed(tmp_path: Path) -> None:
    """A length-preserving edit of a constraint's own file blocks republication.

    The edited file is a trial artifact, not a published one, so the publication pointer needs
    no re-anchoring; the recorded constraint digest is the only thing that can refuse it.
    """
    trainer = write_constant_trainer(tmp_path)

    def experiment() -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trial_command=f"python {trainer} --out {{trial_dir}}/r.json {{overrides}}",
            constraints=[
                Constraint(
                    name="level",
                    max=1,
                    extractor=JsonExtractor(type="json", path="r.json", key="x"),
                )
            ],
            n_trials=1,
            n_jobs=1,
        )

    run_experiment(experiment())
    provenance = json.loads(phase_trials(experiment())[0].user_attrs[OBJECTIVE_PROVENANCE_ATTR])
    assert [file["path"] for file in provenance["local_constraint_files"]] == ["r.json"]
    pointer_before = _pointer_bytes(experiment())
    constraint_file = _sole_trial_dir(experiment()) / "r.json"
    original = constraint_file.read_bytes()
    constraint_file.write_bytes(original.replace(b"0.5", b"0.4"))
    assert constraint_file.stat().st_size == len(original)

    with pytest.raises(
        TrialEvidenceMissingError,
        match=(
            f"constraint evidence in 'r.json' with sha256 .* now hashes to .* "
            f"at {re.escape(repr(str(constraint_file)))}: its bytes have changed"
        ),
    ):
        run_experiment(experiment())

    assert _pointer_bytes(experiment()) == pointer_before


# --------------------------------------------------------------------------
# --from-phase preflight: skipped winners are verified against their source
# trial before downstream work can begin, without needing the prior ledger.
# --------------------------------------------------------------------------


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


def test_winner_carried_from_a_generation_that_crashed_before_publication_publishes(
    tmp_path: Path,
) -> None:
    """Completed trials from an unpublished generation can still supply the winner."""
    recovery_marker = tmp_path / "recovered.txt"
    crashing = _evidence_experiment(
        tmp_path,
        n_trials=3,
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
        n_trials=4,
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
