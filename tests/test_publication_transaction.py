"""Publication as a transaction: the last-success pointer is the one commit, and an unusable publication is never read as absent."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import stat
from pathlib import Path

import pytest
import yaml

import phasesweep.engine.publication as publication_ops
from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import (
    PublicationAccessError,
    PublicationIntegrityError,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
    _generation_path,
    _generation_record_path,
    _generation_winner_path,
    _generations_dir,
    _last_successful_generation_path,
)
from phasesweep.engine.read import read_result
from phasesweep.engine.run import TerminalReport
from phasesweep.mcp.snapshots import capture_result_snapshot
from phasesweep.runtime import shutdown as runtime_shutdown
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from tests.conftest import (
    fail_pointer_commit,
    invoke_cli,
    lose_record_writes,
    make_experiment,
    read_status,
    requires_nonroot,
    write_constant_trainer,
    write_experiment_config,
    write_param_echo_trainer,
)
from tests.ledger_fixtures import golden_publication, published_generation_id


def _stored_experiment(tmp_path: Path, *, env: dict[str, str] | None = None) -> Experiment:
    """Build a one-trial experiment over a journal."""
    trainer = write_param_echo_trainer(tmp_path)
    return make_experiment(persistent=tmp_path, trainer=trainer, env=env, n_trials=1)


def _topped_up(experiment: Experiment) -> Experiment:
    """Return ``experiment`` with phase ``p`` asking for a second trial, so a run of it publishes."""
    return experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )


def _record_state(path: Path) -> object:
    """Read the ``state`` label of a generation record or of the current pointer."""
    return yaml.safe_load(path.read_text())["state"]


@pytest.mark.integration
def test_publication_commit_failure_keeps_prior_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure before the pointer commits leaves the prior publication authoritative and the failed generation readable by its id."""
    experiment = _stored_experiment(tmp_path)
    run_experiment(experiment)
    first = published_generation_id(experiment)
    captured: list[TerminalReport] = []
    fail_pointer_commit(monkeypatch, experiment)

    with pytest.raises(OSError, match="simulated pointer commit failure"):
        run_experiment(_topped_up(experiment), terminal_callback=captured.append)

    second = captured[0].generation_id
    assert second != first
    assert _record_state(_generation_record_path(experiment, second)) == "publication_failed"
    assert _record_state(_generation_path(experiment)) == "publication_failed"
    assert published_generation_id(experiment) == first
    _, (published,) = read_result(experiment)
    assert published.source is not None and published.source.generation_id == first
    status = read_status(experiment, generation_id=second)
    assert (status["is_published"], status["published_generation_id"]) == (False, first)
    assert status["phases"][0]["winner_present"] is True


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_shutdown_signal_during_publication_is_absorbed_until_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shutdown signal during the publication is delivered after the commit, and stops no later run in the same process."""
    experiment = _stored_experiment(tmp_path)

    original_validate = publication_ops._validate_generation

    def validate_then_signal(
        exp: Experiment, generation_id: str, *, anchor: publication_ops._PointerTarget | None = None
    ) -> publication_ops.ValidatedPublication:
        validated = original_validate(exp, generation_id, anchor=anchor)
        # Pointer reads pass an anchor; only the pre-commit check does not.
        if anchor is None:
            os.kill(os.getpid(), signal.SIGTERM)
        return validated

    monkeypatch.setattr(publication_ops, "_validate_generation", validate_then_signal)

    try:
        with pytest.raises(PhaseSweepShutdown) as exc_info:
            run_experiment(experiment)

        assert exc_info.value.signum == signal.SIGTERM
        assert exc_info.value.published_result_committed is True
        generation_id = published_generation_id(experiment)
        assert generation_id is not None
        assert _record_state(_generation_record_path(experiment, generation_id)) == "published"
        assert _record_state(_generation_path(experiment)) == "published"
        assert runtime_shutdown.service_pending_shutdown() is None

        monkeypatch.setattr(publication_ops, "_validate_generation", original_validate)
        run_experiment(experiment)
        assert published_generation_id(experiment) == generation_id
    finally:
        runtime_shutdown._deferred_shutdown_signum = None


@pytest.mark.integration
def test_next_publication_records_the_generation_whose_record_was_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose record write fails after the commit still succeeds, and the next publication writes that ``published`` record."""
    experiment = _stored_experiment(tmp_path)
    with monkeypatch.context() as crash:
        lose_record_writes(crash)
        run_experiment(experiment)
    first = published_generation_id(experiment)
    assert first is not None
    record = _generation_record_path(experiment, first)
    assert not record.exists()

    run_experiment(_topped_up(experiment))

    assert published_generation_id(experiment) != first
    assert _record_state(record) == "published"


def test_published_reads_consume_the_bytes_validation_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A winner swapped after validation read it never reaches the engine's reads, a frozen MCP snapshot or ``show-winners``."""
    experiment, generation_id = golden_publication(tmp_path)
    metric = experiment.metric.name
    winner_path = _generation_winner_path(experiment, generation_id, "p")
    validated_bytes = winner_path.read_bytes()
    swapped = yaml.safe_load(validated_bytes)
    validated_metric = swapped["metric"][metric]
    swapped["metric"][metric] = validated_metric + 1.0
    original_validate = publication_ops._validate_generation

    def validate_then_swap(
        exp: Experiment, generation_id: str, *, anchor: publication_ops._PointerTarget | None = None
    ) -> publication_ops.ValidatedPublication:
        winner_path.write_bytes(validated_bytes)
        validated = original_validate(exp, generation_id, anchor=anchor)
        winner_path.write_text(yaml.safe_dump(swapped, sort_keys=False))
        return validated

    monkeypatch.setattr(publication_ops, "_validate_generation", validate_then_swap)

    assert [view.metric for view in read_result(experiment)[1]] == [validated_metric]
    snapshot = capture_result_snapshot(experiment)
    assert [frozen["metric"] for frozen in snapshot["winners"]] == [validated_metric]
    config_path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    output = invoke_cli(["show-winners", str(config_path)]).output
    rendered = yaml.safe_load(output.split("=== p ===\n", 1)[1])
    assert rendered["metric"][metric] == validated_metric


def test_a_symlinked_experiment_directory_publishes_readably_and_still_refuses_links_below(
    tmp_path: Path,
) -> None:
    """An experiment directory linked to another disk reads back its publication; a link inside it is still refused."""
    experiment = make_experiment(
        workdir=tmp_path / "runs", trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    disk = tmp_path / "disk" / experiment.experiment
    disk.mkdir(parents=True)
    _experiment_dir(experiment).parent.mkdir()
    _experiment_dir(experiment).symlink_to(disk, target_is_directory=True)
    run_experiment(experiment)

    assert read_status(experiment)["publication_integrity"] == "ok"

    generations = _generations_dir(_experiment_dir(experiment))
    generations.rename(tmp_path / "moved-generations")
    generations.symlink_to(tmp_path / "moved-generations", target_is_directory=True)
    assert read_status(experiment)["publication_integrity"] == "failed"


@requires_nonroot
@pytest.mark.parametrize("damage", ["edited-winner", "unreadable-pointer"])
def test_memory_run_refuses_a_corrupt_publication_before_any_write(
    tmp_path: Path, damage: str
) -> None:
    """``storage: null`` has no ledger to check, yet a publication that is damaged, or that another user wrote, refuses a run, a dry run and a resume instead of being published past."""
    experiment = make_experiment(
        workdir=tmp_path / "runs", trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    pointer = _last_successful_generation_path(experiment)
    if damage == "edited-winner":
        winner = _generation_winner_path(experiment, generation_id, "p")
        winner.write_text(winner.read_text() + "# edited\n")
    else:
        pointer.chmod(0o000)
    error = PublicationIntegrityError if damage == "edited-winner" else PublicationAccessError
    later = Phase(
        name="q",
        inherits=["p"],
        n_trials=1,
        sampler=Sampler(type="random", seed=1),
        search_space={"b": IntParam(type="int", low=0, high=10)},
    )
    extended = experiment.model_copy(update={"phases": [*experiment.phases, later]})
    root = _experiment_dir(experiment)
    before = {path: path.lstat().st_mtime_ns for path in [root, *root.rglob("*")]}

    try:
        with pytest.raises(error):
            run_experiment(experiment)
        with pytest.raises(error):
            run_experiment(experiment, dry_run=True)
        with pytest.raises(error):
            run_experiment(extended, from_phase="q")
        assert {path: path.lstat().st_mtime_ns for path in [root, *root.rglob("*")]} == before
    finally:
        pointer.chmod(0o600)


@pytest.mark.integration
def test_generation_reproducibility_record_is_shareable_digests_only(tmp_path: Path) -> None:
    """The readable provenance record identifies the run and digests its config snapshot, and carries no config value."""
    experiment = _stored_experiment(tmp_path, env={"TRAINER_TOKEN": "s3cr3t-sentinel"})
    run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    generation_dir = _generation_dir(_experiment_dir(experiment), generation_id)
    raw = (generation_dir / "reproducibility.json").read_text()
    snapshot_path = generation_dir / "config.snapshot.yaml"

    record = json.loads(raw)
    assert (record["experiment"], record["generation_id"]) == ("t", generation_id)
    assert [item["name"] for item in record["phase_config_fingerprints"]] == ["p"]
    assert record["config_snapshot"]["sha256"] == (
        hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    )
    assert stat.S_IMODE(snapshot_path.stat().st_mode) == 0o600
    for value in ("s3cr3t-sentinel", "TRAINER_TOKEN", experiment.trial_command):
        assert value not in raw
