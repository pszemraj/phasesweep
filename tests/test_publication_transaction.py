"""Publication-transaction fault injection.

The last-success pointer is the single final authoritative commit: every
injected failure must leave either the previous publication authoritative or
a fully valid published generation -- never a pointer to a failed, missing,
or mismatched generation, a current pointer stuck at a non-terminal state, or
a committed success downgraded by later bookkeeping. The per-generation
lifecycle record is write-once and purely informational (written *after* the
pointer commits); pointer validation instead reads back the generation's own
immutable summary artifact, and terminal-state persistence failures must
never replace the primary exception.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import stat
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

import phasesweep.engine.generation as generation_ops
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
    _generation_summary_path,
    _generation_winner_path,
    _generations_dir,
    _last_successful_generation_path,
)
from phasesweep.engine.publication import (
    PublicationPointer,
    _resolve_publication_pointer,
    usable_publication,
)
from phasesweep.engine.read import read_result, read_status
from phasesweep.engine.resume import _load_winner
from phasesweep.engine.run import TerminalReport
from phasesweep.mcp.snapshots import capture_result_snapshot
from phasesweep.runtime import files as runtime_files
from phasesweep.runtime import shutdown as runtime_shutdown
from phasesweep.runtime.shutdown import PhaseSweepShutdown
from tests.conftest import (
    fail_pointer_commit,
    invoke_cli,
    lose_record_writes,
    make_experiment,
    patch_directory_fsync_failure,
    requires_nonroot,
    temporary_umask,
    write_constant_trainer,
    write_experiment_config,
    write_param_echo_trainer,
)
from tests.ledger_fixtures import (
    golden_publication,
    published_generation_id,
    reanchor_summary_pointer,
    reseal_winner,
)

# Provenance files frozen into every generation namespace at claim time.
_CONFIG_SNAPSHOT_NAME = "config.snapshot.yaml"
_REPRODUCIBILITY_NAME = "reproducibility.json"
_SENTINEL_SECRET = "s3cr3t-sentinel-must-not-be-published"


def _tamper_winner_artifact(path: Path) -> None:
    """Change a winner payload without updating its recorded manifest hash."""
    winner = yaml.safe_load(path.read_text())
    winner["metric"]["x"] = -999.0
    path.write_text(yaml.safe_dump(winner, sort_keys=False))


def _stored_experiment(tmp_path: Path, *, env: dict[str, str] | None = None):
    trainer = write_param_echo_trainer(tmp_path)
    return make_experiment(
        persistent=tmp_path, trainer=trainer, env=env, n_trials=1, fixed_overrides={"batch_size": 8}
    )


def _topped_up(experiment: Experiment) -> Experiment:
    """Return ``experiment`` with phase ``p`` asking for one more trial than its first run.

    A run of it launches a trial when the study holds one, and otherwise replays winners
    that differ from the one-trial publication, so either way it publishes.

    :param Experiment experiment: The one-trial experiment from :func:`_stored_experiment`.
    :return Experiment: The same experiment at ``n_trials=2``.
    """
    return experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )


def _provenance_paths(experiment, generation_id: str) -> tuple[Path, Path]:
    """Return one generation's ``(config.snapshot.yaml, reproducibility.json)`` paths."""
    generation_dir = _generation_dir(_experiment_dir(experiment), generation_id)
    return (
        generation_dir / _CONFIG_SNAPSHOT_NAME,
        generation_dir / _REPRODUCIBILITY_NAME,
    )


def _current_pointer_state(experiment) -> str | None:
    """Read the current-pointer file's own ``state`` label."""
    payload = yaml.safe_load(_generation_path(experiment).read_text())
    return payload.get("state") if isinstance(payload, dict) else None


def _record_state(experiment, generation_id: str) -> str | None:
    """Read one generation's immutable record ``state`` label."""
    payload = yaml.safe_load(_generation_record_path(experiment, generation_id).read_text())
    return payload.get("state") if isinstance(payload, dict) else None


# --------------------------------------------------------------------------
# Pre-commit validation failure (step 2): prior publication stays authoritative.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["missing", "wrong-owner", "symlink"])
def test_an_unusable_summary_is_refused_before_the_pointer_commits(
    tmp_path: Path, damage: str
) -> None:
    """A summary every pointer reader would refuse fails the pre-commit validation too."""
    experiment, generation_id = golden_publication(tmp_path)
    summary_path = _generation_summary_path(experiment, generation_id)
    if damage == "missing":
        summary_path.unlink()
    elif damage == "wrong-owner":
        summary = yaml.safe_load(summary_path.read_text())
        summary["experiment"] = "foreign"
        summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    else:
        elsewhere = tmp_path / "elsewhere.yaml"
        summary_path.rename(elsewhere)
        summary_path.symlink_to(elsewhere)

    with pytest.raises(PublicationIntegrityError, match="the summary is missing, unreadable"):
        publication_ops._validate_generation(experiment, generation_id)


def _fail_precommit_validation(monkeypatch: pytest.MonkeyPatch, experiment: Experiment) -> None:
    """Make the next publication's pre-commit validation raise ``RuntimeError``."""
    del experiment
    original = publication_ops._validate_generation

    def fail_validation(
        exp: Experiment, generation_id: str, *, anchor: publication_ops._PointerTarget | None = None
    ) -> publication_ops.ValidatedPublication:
        # Pointer reads pass an anchor; only the pre-commit check does not.
        if anchor is None:
            raise RuntimeError("simulated pre-commit validation failure")
        return original(exp, generation_id, anchor=anchor)

    monkeypatch.setattr(publication_ops, "_validate_generation", fail_validation)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("inject_failure", "error_type", "error_match"),
    [
        pytest.param(
            _fail_precommit_validation,
            RuntimeError,
            "simulated pre-commit validation failure",
            id="precommit-validation",
        ),
        # A failure writing the last-success pointer itself is the same failure shape as validation.
        pytest.param(
            fail_pointer_commit,
            OSError,
            "simulated pointer commit failure",
            id="pointer-commit",
        ),
    ],
)
def test_publication_commit_failure_keeps_prior_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inject_failure: Callable[[pytest.MonkeyPatch, Experiment], None],
    error_type: type[Exception],
    error_match: str,
) -> None:
    """A failure before the pointer commits leaves the prior publication authoritative."""
    experiment = _stored_experiment(tmp_path)
    run_experiment(experiment)
    first_generation = published_generation_id(experiment)
    assert first_generation is not None

    inject_failure(monkeypatch, experiment)

    captured: list[str] = []

    def capture(report: TerminalReport) -> None:
        captured.append(report.generation_id)

    with pytest.raises(error_type, match=error_match):
        run_experiment(_topped_up(experiment), terminal_callback=capture)

    assert len(captured) == 1
    second_generation = captured[0]
    assert second_generation != first_generation
    assert (
        yaml.safe_load(_generation_path(experiment).read_text())["generation_id"]
        == second_generation
    )

    # The failed generation's own record and current pointer both name the
    # specific publication_failed outcome, not a generic failure.
    assert _record_state(experiment, second_generation) == "publication_failed"
    assert _current_pointer_state(experiment) == "publication_failed"
    payload = yaml.safe_load(_generation_record_path(experiment, second_generation).read_text())
    assert payload["error_class"] == error_type.__name__

    # The prior publication is untouched: the pointer never advanced.
    assert published_generation_id(experiment) == first_generation
    _, (published,) = read_result(experiment)
    assert published is not None
    assert published.source is not None
    assert published.source.generation_id == first_generation

    # A pinned read of the failed generation is honest about its status.
    status = read_status(experiment, generation_id=second_generation)
    assert status["represented_generation_id"] == second_generation
    assert status["is_published"] is False
    assert status["published_generation_id"] == first_generation
    assert status["current_generation_id"] == second_generation
    # The generation's own (unpublished) winner is still readable pinned.
    assert status["phases"][0]["winner_present"] is True


# --------------------------------------------------------------------------
# Post-commit failures (steps 4 and 5): the run must still succeed.
# --------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("atomic_create_text", id="immutable-record-write"),
        pytest.param("current-pointer", id="current-pointer-write"),
    ],
)
def test_postcommit_write_failure_leaves_run_successful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: str,
) -> None:
    """Postcommit bookkeeping cannot downgrade an authoritative publication."""
    experiment = _stored_experiment(tmp_path)
    run_experiment(experiment)
    first_generation = published_generation_id(experiment)
    assert first_generation is not None
    record_write = fault == "atomic_create_text"

    if record_write:
        lose_record_writes(monkeypatch)
    else:
        original = generation_ops._write_generation_state

        def fail_current_pointer(*args: object, **kwargs: object) -> None:
            if kwargs.get("state") == "published" and kwargs.get("publish_current"):
                raise OSError("simulated current-pointer failure")
            original(*args, **kwargs)

        monkeypatch.setattr(generation_ops, "_write_generation_state", fail_current_pointer)

    with caplog.at_level(logging.ERROR, logger="phasesweep.engine.generation"):
        winners = run_experiment(_topped_up(experiment))

    assert set(winners) == {"p"}
    second_generation = published_generation_id(experiment)
    assert second_generation is not None
    assert second_generation != first_generation
    if record_write:
        assert any(
            r.name == "phasesweep.engine.generation"
            and "failed to write the immutable generation record" in r.message
            for r in caplog.records
        )
        assert not _generation_record_path(experiment, second_generation).is_file()
    else:
        assert _record_state(experiment, second_generation) == "published"
        assert any(
            "failed to refresh the current-generation pointer" in r.message for r in caplog.records
        )
        # The seeded second trial measures better, so the new publication selected its own winner.
        published_winner_path = _generation_winner_path(experiment, second_generation, "p")
        assert published_winner_path.is_file()
        _, (published,) = read_result(experiment)
        assert published is not None
        assert published.source is not None
        assert published.source.generation_id == second_generation


@pytest.mark.integration
def test_directory_fsync_failure_after_pointer_rename_still_publishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A directory-fsync failure after the pointer rename cannot fail the publication.

    ``os.replace`` is the commit; the directory fsync after it is durability
    bookkeeping. An fsync error must not surface as an exception from the
    pointer write, or the already-committed publication would be rewritten as
    ``publication_failed``.
    """
    experiment = _stored_experiment(tmp_path)
    pointer = _last_successful_generation_path(experiment)
    original_fsync_directory = runtime_files.fsync_directory
    committed_pointers: list[bytes] = []

    def fail_pointer_directory_fsync(path: Path) -> None:
        """Fail the directory flush only after the publication pointer has committed."""
        if path == pointer.parent and pointer.is_file() and not committed_pointers:
            committed_pointers.append(pointer.read_bytes())
            with monkeypatch.context() as fault:
                patch_directory_fsync_failure(fault, "simulated directory fsync failure")
                original_fsync_directory(path)
        else:
            original_fsync_directory(path)

    with monkeypatch.context() as publication_patch:
        publication_patch.setattr(runtime_files, "fsync_directory", fail_pointer_directory_fsync)
        winners = run_experiment(experiment)

    assert set(winners) == {"p"}
    assert committed_pointers == [pointer.read_bytes()]
    assert any(
        record.name == "phasesweep.runtime.files" and "Directory fsync failed" in record.message
        for record in caplog.records
    )
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    assert _record_state(experiment, generation_id) == "published"
    assert _current_pointer_state(experiment) == "published"
    assert run_experiment(experiment)["p"].metric == winners["p"].metric
    assert published_generation_id(experiment) == generation_id
    status, (published,) = read_result(experiment)
    assert status.publication.state == "ok"
    assert published is not None and published.metric == winners["p"].metric
    assert committed_pointers == [pointer.read_bytes()]


@pytest.mark.integration
@pytest.mark.signals_own_pid
def test_shutdown_signal_during_publication_is_absorbed_until_committed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shutdown signal racing the publication transaction loses to the commit.

    The signal lands mid-transaction (during pre-commit validation); the
    publication must still commit and the shutdown must be delivered at the
    next checkpoint — never rewritten into a ``failed``/``publication_failed``
    state for the committed generation.
    """
    experiment = _stored_experiment(tmp_path)

    original_validate = publication_ops._validate_generation

    def validate_then_signal(
        exp: Experiment, generation_id: str, *, anchor: publication_ops._PointerTarget | None = None
    ) -> publication_ops.ValidatedPublication:
        validated = original_validate(exp, generation_id, anchor=anchor)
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
        assert _record_state(experiment, generation_id) == "published"
        assert _current_pointer_state(experiment) == "published"
        assert runtime_shutdown.service_pending_shutdown() is None
    finally:
        runtime_shutdown._deferred_shutdown_signum = None


# --------------------------------------------------------------------------
# The immutable record is write-once.
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The pointer never stops naming a generation that has no record: it is the
# only durable proof of a commit whose controller died before the record write.
# --------------------------------------------------------------------------


def _publish_without_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Experiment, str]:
    """Commit a publication whose record write never happened, as after a post-commit crash.

    :param Path tmp_path: Per-test temporary directory.
    :param pytest.MonkeyPatch monkeypatch: Source of the crash patch, scoped to this call.
    :return tuple[Experiment, str]: The experiment and the generation the pointer now names.
    """
    experiment = _stored_experiment(tmp_path)
    with monkeypatch.context() as crash:
        lose_record_writes(crash)
        run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    assert not _generation_record_path(experiment, generation_id).exists()
    return experiment, generation_id


@pytest.mark.integration
def test_next_publication_records_the_generation_whose_record_was_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moving the pointer first writes the ``published`` record of the generation it leaves."""
    experiment, first_generation = _publish_without_record(tmp_path, monkeypatch)

    run_experiment(_topped_up(experiment))

    second_generation = published_generation_id(experiment)
    assert second_generation is not None
    assert second_generation != first_generation
    record = yaml.safe_load(_generation_record_path(experiment, first_generation).read_text())
    assert record["state"] == "published"
    assert record["generation_id"] == first_generation
    assert record["experiment"] == experiment.experiment
    # The original invocation's resume point is not recoverable.
    assert record["from_phase"] is None
    assert record["error_class"] is None
    assert _record_state(experiment, second_generation) == "published"


# --------------------------------------------------------------------------
# The generation manifest is validated as a complete
# result graph before the pointer may commit, and again on reads.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "error_match"),
    [
        pytest.param("kind", "unknown_source", "invalid winner_source kind", id="unknown-kind"),
        pytest.param("phase", "../other", "winner_source phase name", id="unsafe-phase"),
        pytest.param("phase", "other", "names phase 'other', expected 'p'", id="other-phase"),
        pytest.param(
            "trial_number",
            999,
            "winner_source that disagrees with its trial_number",
            id="trial-number",
        ),
        pytest.param("trial_number", True, "invalid winner_source trial_number", id="bool-trial"),
        pytest.param("trial_number", 0.0, "invalid winner_source trial_number", id="float-trial"),
        pytest.param("trial_number", "0", "invalid winner_source trial_number", id="string-trial"),
        pytest.param("study", 999, "missing [], unexpected ['study']", id="extra-key"),
        pytest.param(
            "phase_fingerprint",
            999,
            "has no valid phase_fingerprint",
            id="phase-fingerprint",
        ),
        # The hash-covered winner's two provenance copies must identify one attempt.
        pytest.param(
            "generation_id",
            "different-generation_id",
            "winner_source that disagrees with its generation_id",
            id="source-generation-id",
        ),
        pytest.param(
            "attempt_id",
            "different-attempt_id",
            "winner_source that disagrees with its attempt_id",
            id="source-attempt-id",
        ),
    ],
)
def test_manifest_rejects_malformed_reanchored_winner_provenance(
    tmp_path: Path, field: str, value: object, error_match: str
) -> None:
    """Each malformed field is refused by its own check, not by an earlier cross-check."""
    experiment, generation_id = golden_publication(tmp_path)
    winner = yaml.safe_load(_generation_winner_path(experiment, generation_id, "p").read_text())
    if field == "phase_fingerprint":
        winner[field] = value
    else:
        winner["winner_source"][field] = value
    reseal_winner(experiment, generation_id, winner)

    pointer = _resolve_publication_pointer(experiment)
    assert pointer.state == "failed"
    assert pointer.error is not None
    assert error_match in pointer.error
    assert read_status(experiment)["publication_integrity"] == "failed"
    assert read_result(experiment)[1] == []


@pytest.mark.parametrize(
    ("field", "error_match"),
    [
        pytest.param(
            "objective_provenance",
            "winner for phase 'p' has malformed 'phasesweep_objective_provenance' evidence "
            "(missing source)",
            id="objective-provenance",
        ),
        pytest.param(
            "trainer_env_digest",
            "winner for phase 'p' has no valid trainer_env_digest",
            id="trainer-env-digest",
        ),
        pytest.param(
            "metric",
            "winner for phase 'p' has no valid metric (metric is not a finite number)",
            id="non-finite-metric",
        ),
    ],
)
def test_manifest_rejects_a_malformed_reanchored_winner_record(
    tmp_path: Path, field: str, error_match: str
) -> None:
    """A winner field that readers take as typed is checked when the publication is validated.

    The summary's metric copy is changed with the winner's, so only the winner decoding can refuse
    a non-finite metric.
    """
    experiment, generation_id = golden_publication(tmp_path)
    winner = yaml.safe_load(_generation_winner_path(experiment, generation_id, "p").read_text())
    if field == "objective_provenance":
        del winner[field]["source"]
    elif field == "trainer_env_digest":
        winner[field] = "not-a-digest"
    else:
        winner["metric"][experiment.metric.name] = float("inf")
        summary_path = _generation_summary_path(experiment, generation_id)
        summary = yaml.safe_load(summary_path.read_text())
        summary["phases"][0]["metric"] = float("inf")
        summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    reseal_winner(experiment, generation_id, winner)

    pointer = _resolve_publication_pointer(experiment)
    assert pointer.state == "failed"
    assert pointer.error is not None
    assert error_match in pointer.error


def test_published_reads_consume_the_bytes_validation_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A winner swapped after validation read it never reaches a consumer.

    Each validation first restores the bytes the manifest hashed, then swaps
    the file once it returns, so a consumer that reopened the winner by path
    would see the swapped metric.
    """
    experiment, generation_id = golden_publication(tmp_path)
    winner_path = _generation_winner_path(experiment, generation_id, "p")
    validated_bytes = winner_path.read_bytes()
    swapped = yaml.safe_load(validated_bytes)
    validated_metric = swapped["metric"][experiment.metric.name]
    swapped["metric"][experiment.metric.name] = validated_metric + 1.0
    original_validate = publication_ops._validate_generation

    def validate_then_swap(
        exp: Experiment, generation_id: str, *, anchor: publication_ops._PointerTarget | None = None
    ) -> publication_ops.ValidatedPublication:
        winner_path.write_bytes(validated_bytes)
        validated = original_validate(exp, generation_id, anchor=anchor)
        winner_path.write_text(yaml.safe_dump(swapped, sort_keys=False))
        return validated

    monkeypatch.setattr(publication_ops, "_validate_generation", validate_then_swap)

    _, (winner,) = read_result(experiment)
    assert winner is not None
    assert winner.metric == validated_metric
    _status, winners = read_result(experiment)
    assert [view.metric for view in winners] == [validated_metric]
    snapshot = capture_result_snapshot(experiment)
    assert [frozen["metric"] for frozen in snapshot["winners"]] == [validated_metric]
    resumed = _load_winner(
        experiment,
        experiment.phases[0],
        {},
        publication=usable_publication(experiment),
    )
    assert resumed.metric == validated_metric
    config_path = tmp_path / "experiment.yaml"
    write_experiment_config(config_path, experiment)
    result = invoke_cli(["show-winners", str(config_path)])
    rendered = yaml.safe_load(result.output.split("=== p ===\n", 1)[1])
    assert rendered["metric"][experiment.metric.name] == validated_metric


# --------------------------------------------------------------------------
# Pointer validation keys on artifact identity, not record state.
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Publication integrity states: nothing published and a recorded publication
# that no longer validates are distinct facts.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "namespace", ["intact-current", "intact-orphaned", "dangling-generations", "never-published"]
)
def test_deleted_pointer_with_an_intact_namespace_reports_absent(
    tmp_path: Path, namespace: str
) -> None:
    """The pointer alone decides publication, even when generation files remain."""
    if namespace == "never-published":
        experiment = _stored_experiment(tmp_path)
    else:
        experiment, generation_id = golden_publication(tmp_path)
        assert read_result(experiment)[1] != []
        _last_successful_generation_path(experiment).unlink()
        if namespace != "intact-current":
            _generation_path(experiment).unlink()
        if namespace == "dangling-generations":
            generations = _generations_dir(_experiment_dir(experiment))
            generations.rename(generations.with_name("saved-generations"))
            generations.symlink_to("missing-generations", target_is_directory=True)
            assert generations.is_symlink() and not generations.exists()
        else:
            assert _generation_summary_path(experiment, generation_id).is_file()

    assert _resolve_publication_pointer(experiment) == PublicationPointer(
        state="absent", generation_id=None, error=None
    )
    status = read_status(experiment)
    assert status["publication_integrity"] == "absent"
    assert "publication_error" not in status
    assert status["published_generation_id"] is None
    assert status["is_published"] is False
    assert status["phases"][0]["winner_present"] is False
    assert read_result(experiment)[1] == []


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

    verdict = _resolve_publication_pointer(experiment)
    assert verdict.state == "ok", verdict.error
    assert read_status(experiment)["publication_integrity"] == "ok"

    generations = _generations_dir(_experiment_dir(experiment))
    generations.rename(tmp_path / "moved-generations")
    generations.symlink_to(tmp_path / "moved-generations", target_is_directory=True)
    verdict = _resolve_publication_pointer(experiment)
    assert verdict.state == "failed"
    assert verdict.error is not None and "the summary is missing, unreadable" in verdict.error


def _memory_publication(tmp_path: Path) -> tuple[Experiment, str]:
    """Publish one generation from a ``storage: null`` run.

    :param Path tmp_path: Per-test temporary directory.
    :return tuple[Experiment, str]: The in-memory experiment and its published generation id.
    """
    trainer = write_constant_trainer(tmp_path)
    experiment = make_experiment(workdir=tmp_path / "runs", trainer=trainer, n_trials=1)
    assert experiment.resolved_storage is None
    run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    return experiment, generation_id


def _assert_memory_launches_refuse_before_any_write(
    experiment: Experiment, error: type[Exception], match: str
) -> None:
    """Require a ``storage: null`` run, dry run, and resume to refuse without writing.

    :param Experiment experiment: In-memory experiment whose publication was made unusable.
    :param type[Exception] error: Refusal every launch must raise.
    :param str match: Pattern the refusal's message must contain.
    """
    root = _experiment_dir(experiment)
    pointer_path = _last_successful_generation_path(experiment)
    pointer_mode = stat.S_IMODE(pointer_path.lstat().st_mode)
    before = {path: path.lstat().st_mtime_ns for path in [root, *root.rglob("*")]}
    with pytest.raises(error, match=match):
        run_experiment(experiment)
    with pytest.raises(error, match=match):
        run_experiment(experiment, dry_run=True)
    with pytest.raises(error, match=match):
        run_experiment(_with_later_phase(experiment), from_phase="q")
    assert stat.S_IMODE(pointer_path.lstat().st_mode) == pointer_mode
    assert {path: path.lstat().st_mtime_ns for path in [root, *root.rglob("*")]} == before


@pytest.mark.parametrize("damage", ["edited_winner", "malformed_pointer"])
def test_memory_run_refuses_a_corrupt_publication_before_any_write(
    tmp_path: Path, damage: str
) -> None:
    """``storage: null`` has no ledger to check, yet a corrupt publication still blocks a rerun."""
    experiment, generation_id = _memory_publication(tmp_path)
    if damage == "edited_winner":
        _tamper_winner_artifact(_generation_winner_path(experiment, generation_id, "p"))
    else:
        _last_successful_generation_path(experiment).write_text("not a pointer\n")
    assert _resolve_publication_pointer(experiment).state == "failed"

    _assert_memory_launches_refuse_before_any_write(
        experiment, PublicationIntegrityError, "no longer validates"
    )


@requires_nonroot
@pytest.mark.parametrize("unreadable", ["winner", "pointer"])
def test_memory_run_refuses_an_unreadable_publication_before_any_write(
    tmp_path: Path, unreadable: str
) -> None:
    """``storage: null`` refuses a publication it may not read, rather than publishing past it."""
    experiment, generation_id = _memory_publication(tmp_path)
    path = (
        _generation_winner_path(experiment, generation_id, "p")
        if unreadable == "winner"
        else _last_successful_generation_path(experiment)
    )
    original_mode = stat.S_IMODE(path.stat().st_mode)
    path.chmod(0o000)
    try:
        assert _resolve_publication_pointer(experiment).state == "permission_denied"
        _assert_memory_launches_refuse_before_any_write(
            experiment, PublicationAccessError, "cannot be validated as the current user"
        )
    finally:
        path.chmod(original_mode)
    assert published_generation_id(experiment) == generation_id


def _with_later_phase(experiment: Experiment) -> Experiment:
    """Append a phase ``q`` after the published phase, so a resume can start from it."""
    later = Phase(
        name="q",
        inherits=["p"],
        n_trials=1,
        sampler=Sampler(type="random", seed=1),
        search_space={"b": IntParam(type="int", low=0, high=10)},
    )
    return experiment.model_copy(update={"phases": [*experiment.phases, later]})


@pytest.mark.parametrize("tamper", ["append", "rewrite"])
def test_summary_anchor_mismatch_fails_the_publication_and_refuses_a_resume(
    tmp_path: Path, tamper: str
) -> None:
    """A summary whose length or digest disagrees with its pointer fails, and a resume refuses it."""
    experiment, generation_id = golden_publication(tmp_path)
    summary_path = _generation_summary_path(experiment, generation_id)
    content = summary_path.read_bytes()
    summary_path.write_bytes(content + b"\n" if tamper == "append" else content[:-2] + b"#\n")
    match = "byte length or digest does not match the last-success pointer"

    verdict = _resolve_publication_pointer(experiment)
    assert verdict.state == "failed" and verdict.error is not None and match in verdict.error
    with pytest.raises(PublicationIntegrityError, match=match):
        usable_publication(experiment)


@pytest.mark.parametrize("damage", ["dangling_pointer", "malformed_pointer", "missing_summary"])
def test_unusable_publication_is_refused_for_resume_never_read_as_absent(
    tmp_path: Path, damage: str
) -> None:
    """A recorded publication that cannot be used refuses a resume instead of answering "no winner yet"."""
    experiment, generation_id = golden_publication(tmp_path)
    pointer_path = _last_successful_generation_path(experiment)
    if damage == "dangling_pointer":
        pointer_path.unlink()
        pointer_path.symlink_to("missing-target.yaml")
    elif damage == "malformed_pointer":
        pointer_path.write_text("not a pointer\n")
    else:
        _generation_summary_path(experiment, generation_id).unlink()
    assert _resolve_publication_pointer(experiment).state == "failed"

    with pytest.raises(PublicationIntegrityError):
        usable_publication(experiment)
    with pytest.raises(PublicationIntegrityError):
        run_experiment(_with_later_phase(experiment), from_phase="q", dry_run=True)


# --------------------------------------------------------------------------
# Identity fields (read_status): single-capture consistency.
# --------------------------------------------------------------------------


def test_read_status_single_captures_the_published_pointer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pointer swap mid-read cannot mix identities across one status object.

    Monkeypatches the published-pointer resolver to return a different id on
    each call. If ``read_status`` (or anything it calls) re-resolved the
    pointer per field, this would produce an internally inconsistent payload
    (e.g. ``published_generation_id`` naming one generation while
    ``winner_present``/``summary_present`` reflect another). Single capture
    means every field in one call is consistent with whichever id the *first*
    (and only) resolution returned.
    """
    experiment, real_generation = golden_publication(tmp_path)

    calls: list[int] = []

    def swapping_resolver(_experiment: object) -> PublicationPointer:
        calls.append(1)
        return PublicationPointer(
            state="ok",
            generation_id=real_generation if len(calls) == 1 else "generation-does-not-exist",
            error=None,
        )

    monkeypatch.setattr("phasesweep.engine.read._resolve_publication_pointer", swapping_resolver)

    status = read_status(experiment)

    assert len(calls) == 1
    assert status["published_generation_id"] == real_generation
    assert status["represented_generation_id"] == real_generation
    assert status["is_published"] is True
    assert status["summary_present"] is True
    assert status["phases"][0]["winner_present"] is True


# --------------------------------------------------------------------------
# Generation provenance: the configuration and identity that produced a
# published result are frozen into its namespace.
# --------------------------------------------------------------------------


@pytest.mark.integration
def test_generation_reproducibility_record_is_shareable_digests_only(tmp_path: Path) -> None:
    """The readable provenance record carries identity and digests, never config values."""
    experiment = _stored_experiment(tmp_path, env={"TRAINER_TOKEN": _SENTINEL_SECRET})
    experiment = experiment.model_copy(
        update={
            "phases": [
                *experiment.phases,
                Phase(
                    name="q",
                    n_trials=1,
                    sampler=Sampler(type="random", seed=1),
                    search_space={"y": IntParam(type="int", low=0, high=10)},
                ),
            ]
        }
    )
    with temporary_umask(0o022):
        run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    snapshot_path, repro_path = _provenance_paths(experiment, generation_id)

    # Ordinary umask-governed artifact: safe to read and share, unlike the snapshot.
    assert stat.S_IMODE(repro_path.stat().st_mode) == 0o644

    raw = repro_path.read_text()
    record = json.loads(raw)
    summary = yaml.safe_load(_generation_summary_path(experiment, generation_id).read_text())

    assert record["experiment"] == experiment.experiment
    assert record["generation_id"] == generation_id
    # A direct-caller run mints its own id; only a launcher-granted identity
    # records "caller".
    assert record["generation_id_source"] == "engine"
    assert record["phasesweep_version"] == summary["phasesweep_version"]
    assert record["config_fingerprint"] == summary["config_fingerprint"]
    assert record["provenance"] == experiment.provenance
    assert record["schema_versions"]["generation_summary"] == summary["schema_version"]
    phase_fingerprints = record["phase_config_fingerprints"]
    assert [item["name"] for item in phase_fingerprints] == [
        phase.name for phase in experiment.phases
    ]
    assert all(len(item["sha256"]) == 64 for item in phase_fingerprints), phase_fingerprints
    assert len({item["sha256"] for item in phase_fingerprints}) == len(experiment.phases)
    assert record["config_snapshot"] == {
        "path": _CONFIG_SNAPSHOT_NAME,
        "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
    }

    # Digests, never values: nothing from the snapshot's contents leaks here,
    # least of all a configured env secret.
    assert _SENTINEL_SECRET not in raw
    assert "TRAINER_TOKEN" not in raw
    assert experiment.trial_command not in raw


@pytest.mark.parametrize(
    ("filename", "mutate", "error_match"),
    [
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {**payload, "generation_id": "not-this-generation"},
            "reproducibility artifact names a different generation",
            id="reproducibility-names-another-generation",
        ),
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {
                **payload,
                "config_snapshot": {**payload["config_snapshot"], "sha256": "0" * 64},
            },
            "reproducibility artifact does not anchor the config snapshot it published",
            id="reproducibility-unanchors-the-snapshot",
        ),
        pytest.param(
            _CONFIG_SNAPSHOT_NAME,
            lambda payload: {**payload, "experiment": "some-other-experiment"},
            "config_snapshot artifact names a different experiment",
            id="snapshot-names-another-experiment",
        ),
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {
                key: value for key, value in payload.items() if key != "code_revision"
            },
            "reproducibility artifact has a malformed code_revision (the member is missing)",
            id="reproducibility-drops-the-code-revision",
        ),
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {**payload, "code_revision": "a" * 40},
            "reproducibility artifact has a malformed code_revision "
            "(it must hold exactly commit, tree and diff)",
            id="reproducibility-records-a-bare-commit",
        ),
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {**payload, "code_revision": {"commit": "a" * 40, "tree": "1" * 64}},
            "reproducibility artifact has a malformed code_revision "
            "(it must hold exactly commit, tree and diff)",
            id="reproducibility-omits-the-diff",
        ),
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {
                **payload,
                "code_revision": {"commit": "abc123", "tree": "1" * 64, "diff": None},
            },
            "reproducibility artifact has a malformed code_revision "
            "(commit must be a full lowercase hex git commit id)",
            id="reproducibility-records-a-short-commit",
        ),
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {
                **payload,
                "code_revision": {"commit": "a" * 40, "tree": "a" * 40, "diff": None},
            },
            "reproducibility artifact has a malformed code_revision "
            "(tree must be a lowercase hex SHA-256 digest)",
            id="reproducibility-records-a-git-tree-id-as-the-tree",
        ),
        pytest.param(
            _REPRODUCIBILITY_NAME,
            lambda payload: {
                **payload,
                "code_revision": {"commit": "a" * 40, "tree": "1" * 64, "diff": "no"},
            },
            "reproducibility artifact has a malformed code_revision "
            "(diff must be null or a lowercase hex SHA-256 digest)",
            id="reproducibility-records-a-diff-that-is-no-digest",
        ),
    ],
)
def test_rehashed_provenance_edit_still_fails_the_manifest_cross_checks(
    tmp_path: Path,
    filename: str,
    mutate,
    error_match: str,
) -> None:
    """Re-hashing an edited provenance file into the manifest does not launder it.

    Same escalation the winner artifacts get: an operator who updates the
    recorded hash after editing still trips the summary cross-checks, so the
    published record cannot be made to describe a different config or
    generation.
    """
    experiment, generation_id = golden_publication(tmp_path)

    target = _generation_dir(_experiment_dir(experiment), generation_id) / filename
    if filename == _REPRODUCIBILITY_NAME:
        target.write_text(json.dumps(mutate(json.loads(target.read_text()))))
    else:
        target.write_text(yaml.safe_dump(mutate(yaml.safe_load(target.read_text()))))

    summary_path = _generation_summary_path(experiment, generation_id)
    summary = yaml.safe_load(summary_path.read_text())
    entry = next(item for item in summary["artifacts"] if item.get("path") == filename)
    entry["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    # Re-anchored, so the pointer's byte anchors pass and the cross-check itself refuses it.
    reanchor_summary_pointer(_last_successful_generation_path(experiment), summary_path)

    pointer = _resolve_publication_pointer(experiment)
    assert pointer.state == "failed"
    assert pointer.error is not None
    assert error_match in pointer.error
    assert published_generation_id(experiment) is None
    assert read_result(experiment)[1] == []
