"""Breaking-format boundary coverage for artifact roots and local ledgers."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine import ledger as engine_ledger
from phasesweep.engine.artifact_roots import _artifact_root_binding_payload
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    IncompleteJournalRecordError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import (
    _resolve_storage,
    claim_ledger,
    open_phase_study,
    open_registry_study,
    repair_incomplete_journal_record,
    resolved_ledger_path,
    validate_ledger,
)
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import (
    _artifact_root_binding_path,
    _experiment_dir,
)
from phasesweep.engine.read import read_status
from phasesweep.engine.state import (
    ARTIFACT_ROOT_ATTR,
    STUDY_SCHEMA_ATTR,
)
from phasesweep.errors import (
    OTHER_FORMAT_STEP,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
)
from phasesweep.formats import STUDY_SCHEMA_VERSION
from phasesweep.mcp.recovery import (
    _load_recovery_studies,
)
from tests.conftest import (
    JOURNAL_CREATE_STUDY,
    add_synthetic_trial,
    cli_refusal_text,
    make_experiment,
    mark_current_format,
    phase_study,
    requires_nonroot,
    study_name,
    write_constant_trainer,
)
from tests.ledger_fixtures import (
    append_journal_tail,
    materialize,
)
from tests.recovery_helpers import load_only_recovery_needs


def _experiment(tmp_path: Path, *, storage: str | None) -> Experiment:
    """Build one real-trial experiment for format-boundary tests."""
    trainer = write_constant_trainer(tmp_path)
    return make_experiment(workdir=tmp_path / "runs", storage=storage, trainer=trainer, n_trials=1)


def _downgrade_binding(experiment: Experiment) -> None:
    """Rewrite an artifact-root binding as the previous format left it."""
    binding_path = _artifact_root_binding_path(experiment)
    binding = json.loads(binding_path.read_text())
    binding["schema_version"] -= 1
    binding_path.write_text(json.dumps(binding) + "\n")


def _downgrade_study_stamps(journal: Path) -> None:
    """Rewrite every study's schema stamp in a journal as the previous format left it."""
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    changed = False
    for record in records:
        attrs = record.get("user_attr", {})
        if STUDY_SCHEMA_ATTR in attrs:
            attrs[STUDY_SCHEMA_ATTR] = STUDY_SCHEMA_VERSION - 1
            changed = True
    assert changed
    journal.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.mark.integration
@pytest.mark.parametrize("storage_kind", ["explicit", "auto"])
def test_artifact_root_format_refusal_names_a_step_that_is_accepted(
    tmp_path: Path, storage_kind: str
) -> None:
    """One pass of the old-format fix line is a fresh start, whichever ledger the config names.

    An explicit ledger keeps the old studies when only the experiment name changes, so the
    line names a new ledger for a config that names one. Under ``storage: auto`` the ledger
    lives in the artifact root, so a new experiment name alone starts fresh.
    """
    explicit = storage_kind == "explicit"
    journal = tmp_path / "old.journal"
    old = _experiment(tmp_path, storage=f"journal:///{journal}" if explicit else "auto")
    run_experiment(old)
    _downgrade_binding(old)
    _downgrade_study_stamps(journal if explicit else _experiment_dir(old) / "study.journal")

    with pytest.raises(ArtifactRootConflictError, match="uses format") as refused:
        run_experiment(old)

    assert refused.value.remediation == OTHER_FORMAT_STEP
    if explicit:
        with pytest.raises(StudySchemaMismatchError, match="unsupported PhaseSweep study state"):
            run_experiment(old.model_copy(update={"experiment": "fresh"}))
    followed = {"experiment": "fresh"}
    if explicit:
        followed["storage"] = f"journal:///{tmp_path / 'fresh.journal'}"

    run_experiment(old.model_copy(update=followed))


@pytest.mark.parametrize(
    "schema_version, shown",
    [
        (2, "uses format 2"),
        (None, "has no format version"),
        (float(STUDY_SCHEMA_VERSION), f"uses format {float(STUDY_SCHEMA_VERSION)}"),
        (True, "uses format True"),
    ],
    ids=["old-version", "unmarked", "float-version", "bool-version"],
)
def test_unsupported_populated_ledger_is_refused_with_a_fresh_output_root(
    tmp_path: Path, schema_version: int | float | None, shown: str
) -> None:
    """An old populated ledger is refused naming its format and the one this PhaseSweep reads.

    Changing experiment/workdir cannot reinterpret it as fresh, so the fix line names a new ledger.
    """
    ledger = tmp_path / "old.journal"
    storage = f"journal:///{ledger}"
    old = optuna.create_study(
        study_name="old_experiment::removed_phase", storage=_resolve_storage(storage)
    )
    if schema_version is not None:
        old.set_user_attr(STUDY_SCHEMA_ATTR, schema_version)
    trial = old.ask()
    old.tell(trial, 1.0)
    ledger_before = {
        path.name: path.read_bytes()
        for path in sorted(tmp_path.glob(f"{ledger.name}*"))
        if path.is_file()
    }
    experiment = _experiment(tmp_path, storage=storage).model_copy(
        update={"experiment": "fresh_name", "workdir": str(tmp_path / "fresh-runs")}
    )

    with pytest.raises(
        StudySchemaMismatchError,
        match=(
            rf"'old_experiment::removed_phase' {shown}; "
            rf"this PhaseSweep reads format {STUDY_SCHEMA_VERSION}\."
        ),
    ) as excinfo:
        run_experiment(experiment)

    assert excinfo.value.action is OperatorAction.FRESH_NAMESPACE
    assert excinfo.value.remediation == OTHER_FORMAT_STEP
    assert not _experiment_dir(experiment).exists()
    assert {
        path.name: path.read_bytes()
        for path in sorted(tmp_path.glob(f"{ledger.name}*"))
        if path.is_file()
    } == ledger_before


def test_claim_ledger_creates_ledger_parent_but_validate_does_not(tmp_path: Path) -> None:
    """Claiming brings the ledger's directory into existence before it binds the tree.

    Every read path validates, so validating must never materialize a ledger
    directory. The claim is the first step that writes, and the directory is
    its first write: a path that cannot hold a ledger then fails before the
    tree names that ledger, while the path can still be corrected. Neither
    step creates the ledger file itself; the first live open does. The journal
    backend creates only that file, so a claim that skipped the directory
    would bind the tree to a ledger its first open cannot create.
    """
    missing = tmp_path / "not-created-by-a-read"
    ledger_file = missing / "study.journal"
    experiment = _experiment(tmp_path, storage=f"journal:///{ledger_file}")

    ledger = validate_ledger(experiment)

    assert resolved_ledger_path(experiment) == ledger_file
    assert not missing.exists()

    claimed = claim_ledger(ledger)

    assert missing.is_dir()
    assert _artifact_root_binding_path(experiment).is_file()
    assert not ledger_file.exists()

    open_phase_study(claimed, experiment.phases[0], study_name(experiment))

    assert ledger_file.is_file()


@pytest.mark.parametrize(
    "denial", ["injected", pytest.param("permissions", marks=requires_nonroot)]
)
def test_unwritable_ledger_directory_fails_before_the_tree_is_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, denial: str
) -> None:
    """A ledger directory that cannot be created leaves the tree unbound and correctable."""
    parent = tmp_path / "read-only" if denial == "permissions" else tmp_path
    missing = parent / "missing"
    experiment = _experiment(tmp_path, storage=f"journal:///{missing / 'study.journal'}")
    real_mkdir = Path.mkdir

    def refuse_ledger_directory(
        path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if path == missing:
            raise PermissionError(13, "Permission denied", str(path))
        real_mkdir(path, mode, parents, exist_ok)

    if denial == "permissions":
        parent.mkdir()
        parent.chmod(0o555)
    else:
        monkeypatch.setattr(Path, "mkdir", refuse_ledger_directory)

    try:
        with pytest.raises(PhaseSweepError, match="cannot be created") as refused:
            claim_ledger(validate_ledger(experiment))
    finally:
        if denial == "permissions":
            parent.chmod(0o755)

    assert type(refused.value) is PhaseSweepError
    assert refused.value.action is OperatorAction.RESTORE_TREE
    assert type(refused.value.__cause__) is PermissionError
    assert not _artifact_root_binding_path(experiment).exists()


def test_reopening_phase_studies_appends_no_journal_records(tmp_path: Path) -> None:
    """Only the first open of a phase study writes its ``CREATE_STUDY`` record.

    Optuna's journal appends a creation record on every create call and only then
    finds that the name exists, so opening an existing study through a
    ``load_if_exists`` create would grow the journal on every rerun. Reopening
    through the same handle and through a freshly claimed one must leave the
    journal's bytes unchanged.
    """
    journal = tmp_path / "study.journal"
    phases = [
        Phase(
            name=name,
            n_trials=1,
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=0, high=10)},
        )
        for name in ("first", "second")
    ]
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=f"journal:///{journal}",
        trainer=write_constant_trainer(tmp_path),
        phases=phases,
    )

    def created_studies() -> list[str]:
        records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
        return [r["study_name"] for r in records if r["op_code"] == JOURNAL_CREATE_STUDY]

    names = [study_name(experiment, phase.name) for phase in phases]
    claimed = claim_ledger(validate_ledger(experiment))
    for phase, name in zip(phases, names, strict=True):
        open_phase_study(claimed, phase, name)
    assert created_studies() == names
    opened = journal.read_bytes()

    for phase, name in zip(phases, names, strict=True):
        open_phase_study(claimed, phase, name)
    reclaimed = claim_ledger(validate_ledger(experiment))
    assert list(reclaimed.studies) == ["first", "second"]
    for phase, name in zip(phases, names, strict=True):
        open_phase_study(reclaimed, phase, name)

    assert created_studies() == names
    assert journal.read_bytes() == opened


def test_claim_ledger_writes_tree_binding_before_claiming_studies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash between the two claims leaves a bound tree and unclaimed studies.

    The tree records its ledger first and the studies record their root second.
    A process that dies in between leaves state the next run claims normally.
    The opposite order could leave a study pointing at a tree that does not
    name the same ledger, which no later run could tell apart from a conflict.
    """
    import phasesweep.engine.ledger as ledger_module

    storage = f"journal:///{tmp_path / 'study.journal'}"
    base = _experiment(tmp_path, storage=storage)
    experiment = base.model_copy(
        update={"phases": [base.phases[0], base.phases[0].model_copy(update={"name": "q"})]}
    )
    for phase in experiment.phases:
        optuna.create_study(
            study_name=study_name(experiment, phase.name), storage=_resolve_storage(storage)
        )

    class CrashBeforeStudyClaim(Exception):
        pass

    def crash(*_args: object, **_kwargs: object) -> None:
        assert _artifact_root_binding_path(experiment).is_file()
        raise CrashBeforeStudyClaim

    with monkeypatch.context() as patched:
        patched.setattr(ledger_module, "_claim_study_artifact_root", crash)
        with pytest.raises(CrashBeforeStudyClaim):
            claim_ledger(validate_ledger(experiment))

    binding = json.loads(_artifact_root_binding_path(experiment).read_text(encoding="utf-8"))
    assert binding == _artifact_root_binding_payload(experiment)
    for phase in experiment.phases:
        study = phase_study(experiment, phase.name)
        assert ARTIFACT_ROOT_ATTR not in study.user_attrs

    reclaimed = claim_ledger(validate_ledger(experiment))

    assert sorted(reclaimed.studies) == ["p", "q"]
    for (study,) in reclaimed.studies.values():
        assert study.user_attrs[ARTIFACT_ROOT_ATTR] == reclaimed.artifact_root


def _bound_tree_with_foreign_study(tmp_path: Path, *, foreign: bool = True) -> Experiment:
    """Build a bound current-format tree whose ledger may also hold unsupported state.

    The phase study is current-format and root-claimed, so every refusal these
    tests observe comes from the ledger-wide format scan and its handling, not
    from the phase study itself.

    :param Path tmp_path: Test-owned directory for the tree and the ledger.
    :param bool foreign: Add a populated, unmarked ``legacy::p`` study, which
        only a completed format scan can see.
    :return Experiment: Experiment whose tree is bound to that ledger.
    """
    storage = f"journal:///{tmp_path / 'current.journal'}"
    experiment = _experiment(tmp_path, storage=storage)
    study = optuna.create_study(
        study_name=study_name(experiment), storage=_resolve_storage(storage)
    )
    add_synthetic_trial(study, value=0.5, state=optuna.trial.TrialState.COMPLETE)
    study.set_user_attr(ARTIFACT_ROOT_ATTR, str(_experiment_dir(experiment).resolve()))
    mark_current_format(experiment, study)
    if foreign:
        other = optuna.create_study(study_name="legacy::p", storage=_resolve_storage(storage))
        add_synthetic_trial(other, value=0.5, state=optuna.trial.TrialState.COMPLETE)
    return experiment


def _scan_fails(monkeypatch: pytest.MonkeyPatch, *, times: int) -> list[str | None]:
    """Make the ledger-wide format scan fail as if the ledger were briefly locked.

    :param pytest.MonkeyPatch monkeypatch: Fixture that owns the patch.
    :param int times: Number of leading scans that fail before scans run for real.
    :return list[str | None]: Storage URL of every scan attempted, in order.
    """
    import phasesweep.engine.ledger as ledger_module

    real_scan = ledger_module._scan_ledger_format
    attempts: list[str | None] = []

    def flaky_scan(storage: str | None) -> None:
        attempts.append(storage)
        if len(attempts) <= times:
            raise StudyStorageUnavailableError("injected: the ledger was briefly locked")
        real_scan(storage)

    monkeypatch.setattr(ledger_module, "_scan_ledger_format", flaky_scan)
    return attempts


def test_inconclusive_scan_on_a_bound_tree_never_reports_unchecked_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status reports trial data unavailable rather than counts no scan checked.

    A bound tree tolerates an unreadable scan so publication data stays
    readable, but the ledger may hold unsupported state, and only a
    completed scan can tell. Counts read around that gap would present the
    ledger as current-format when nothing verified it.
    """
    experiment = _bound_tree_with_foreign_study(tmp_path)
    with pytest.raises(StudySchemaMismatchError, match="'legacy::p'"):
        read_status(experiment)
    _scan_fails(monkeypatch, times=1)

    status = read_status(experiment)

    phase = status["phases"][0]
    assert phase["trial_data_available"] is False
    assert phase["running_attempts"] is None
    assert not any(phase["trials"].values())


@pytest.mark.parametrize("second_scan", ["completes", "fails-again"])
def test_claim_rescans_an_unverified_ledger_before_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_scan: str
) -> None:
    """A run never proceeds on a ledger whose format scan did not complete.

    Claiming mutates the tree and studies, so the scan validation tolerated has
    to complete before discovery: the unsupported study then refuses the run,
    and a second unreadable scan stops it as unavailable storage. Nothing is
    written either way.
    """
    experiment = _bound_tree_with_foreign_study(tmp_path)
    ledger_file = tmp_path / "current.journal"
    before = ledger_file.read_bytes()
    scans = _scan_fails(monkeypatch, times=1 if second_scan == "completes" else 2)

    if second_scan == "completes":
        with pytest.raises(StudySchemaMismatchError, match="'legacy::p'"):
            run_experiment(experiment)
    else:
        with pytest.raises(ProcessCleanupUncertainError) as exc_info:
            run_experiment(experiment)
        assert isinstance(exc_info.value.__cause__, StudyStorageUnavailableError)

    assert len(scans) == 2
    assert ledger_file.read_bytes() == before


@pytest.mark.integration
def test_empty_unstamped_phase_study_can_resume_in_current_ledger(tmp_path: Path) -> None:
    """An interrupted new phase is stamped and resumed rather than classified as old state."""
    ledger = tmp_path / "current.journal"
    storage = f"journal:///{ledger}"
    experiment = _experiment(tmp_path, storage=storage)
    run_experiment(experiment)

    resumed_phase = experiment.phases[0].model_copy(update={"name": "q"})
    resumed = experiment.model_copy(update={"phases": [experiment.phases[0], resumed_phase]})
    interrupted = optuna.create_study(
        study_name=study_name(resumed, "q"), storage=_resolve_storage(resumed.resolved_storage)
    )
    assert interrupted.user_attrs.get(STUDY_SCHEMA_ATTR) is None

    run_experiment(resumed)

    study = phase_study(resumed, "q")
    assert type(study.user_attrs[STUDY_SCHEMA_ATTR]) is int
    assert study.user_attrs[STUDY_SCHEMA_ATTR] == STUDY_SCHEMA_VERSION
    assert len(study.trials) == 1


_PARTIAL_FINAL_RECORDS = {
    "torn": b'{"op_code": 5, "worker_id": "crashed',
    "undecodable": b"not a journal record\n",
}


@pytest.mark.parametrize("damage", sorted(_PARTIAL_FINAL_RECORDS))
def test_writers_repair_a_partial_final_journal_record(tmp_path: Path, damage: str) -> None:
    """Every path that may write repairs a bad last journal line before it proceeds.

    Reads skip that line as Optuna does, so the format scan passes. A write
    does not refuse on sight: under the shared journal inode lock it backs the
    damaged bytes up beside the journal and truncates back to the last
    complete record, for ``claim_ledger``, ``open_registry_study``, and a
    confirmed recovery alike. Unconfirmed inspection does not check the tail
    at all, so it neither raises nor changes a byte.
    """

    def freshly_damaged(label: str) -> tuple[Experiment, Path, bytes, bytes]:
        # Each writer gets its own copy of the fixture: a repair mutates the
        # journal it runs against, so the four scenarios cannot share one.
        materialized = materialize("current-journal", tmp_path / label, mode="tree")
        experiment = materialized.experiment
        journal = materialized.ledger_path
        complete, damaged = append_journal_tail(journal, _PARTIAL_FINAL_RECORDS[damage])
        return experiment, journal, complete, damaged

    def assert_repaired(journal: Path, complete: bytes, damaged: bytes) -> None:
        assert journal.read_bytes() == complete
        backups = sorted(journal.parent.glob(f"{journal.name}.*.bak"))
        assert len(backups) == 1
        assert backups[0].read_bytes() == damaged
        _assert_journal_unlocked(journal)

    experiment, journal, complete, damaged = freshly_damaged("claim")
    claim_ledger(validate_ledger(experiment))
    assert_repaired(journal, complete, damaged)

    experiment, journal, complete, damaged = freshly_damaged("registry")
    assert experiment.resolved_storage is not None
    assert open_registry_study(experiment.resolved_storage, study_name(experiment)) is not None
    assert_repaired(journal, complete, damaged)

    experiment, journal, complete, damaged = freshly_damaged("confirmed")
    with _experiment_lock(experiment):
        _load_recovery_studies(experiment, load_only_recovery_needs(), confirm=True)
    assert_repaired(journal, complete, damaged)

    experiment, journal, complete, damaged = freshly_damaged("inspect")
    _load_recovery_studies(experiment, load_only_recovery_needs(), confirm=False)
    assert journal.read_bytes() == damaged
    assert not list(journal.parent.glob(f"{journal.name}.*.bak"))


def test_repair_leaves_an_append_that_finished_while_it_awaited_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repair that finds the record complete once it holds the lock writes nothing.

    The scan before the lock may see a partial final line a concurrent append
    is still writing. The inode lock excludes every PhaseSweep writer, so if
    that append settles the journal back to fully complete before this
    repair's rescan runs under the lock, no offset from before the lock is
    ever used: nothing is truncated, and no backup is written.
    """
    materialized = materialize("current-journal", tmp_path, mode="tree")
    experiment = materialized.experiment
    journal = materialized.ledger_path
    complete, _ = append_journal_tail(journal, _PARTIAL_FINAL_RECORDS["torn"])

    real_acquire = engine_ledger._JournalLock.acquire

    def finish_append_then_acquire(lock: engine_ledger._JournalLock) -> bool:
        journal.write_bytes(complete)
        return real_acquire(lock)

    monkeypatch.setattr(engine_ledger._JournalLock, "acquire", finish_append_then_acquire)

    repair_incomplete_journal_record(validate_ledger(experiment))

    assert journal.read_bytes() == complete
    assert not list(journal.parent.glob(f"{journal.name}.*.bak"))


def _manual_lock_clock(
    monkeypatch: pytest.MonkeyPatch, on_pause: Callable[[], None] | None = None
) -> dict[str, float]:
    """Replace the repair's lock-wait clock with a manual one each pause advances."""
    clock = {"now": 0.0, "pauses": 0.0}

    def pause(seconds: float) -> None:
        clock["now"] += seconds
        clock["pauses"] += 1
        if on_pause is not None:
            on_pause()

    monkeypatch.setattr(
        engine_ledger, "time", SimpleNamespace(monotonic=lambda: clock["now"], sleep=pause)
    )
    return clock


def _assert_journal_unlocked(journal: Path) -> None:
    """Confirm another descriptor can acquire the journal inode immediately."""
    lock = engine_ledger._JournalLock(journal, timeout=0)
    try:
        assert lock.acquire()
        assert lock.held()
    finally:
        lock.release()
    assert not lock.held()


def _replace_locked_journal(journal: Path) -> engine_ledger._JournalLock:
    """Replace the journal pathname and hold the replacement's distinct inode."""
    replacement = journal.with_suffix(".replacement")
    replacement.write_bytes(journal.read_bytes())
    replacement.replace(journal)
    successor = engine_ledger._JournalLock(journal, timeout=0)
    successor.acquire()
    return successor


def test_repair_refuses_a_journal_lock_that_is_never_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repair refuses bounded contention without releasing the writer's inode lock."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    journal = materialized.ledger_path
    _, damaged = append_journal_tail(journal, _PARTIAL_FINAL_RECORDS["torn"])
    holder = engine_ledger._JournalLock(journal)
    holder.acquire()
    ledger = validate_ledger(materialized.experiment)
    clock = _manual_lock_clock(monkeypatch)

    raised: list[BaseException] = []

    def repair() -> None:
        try:
            repair_incomplete_journal_record(ledger)
        except BaseException as exc:  # handed to the assertions below
            raised.append(exc)

    worker = threading.Thread(target=repair, daemon=True)
    try:
        worker.start()
        worker.join(timeout=10.0)
        assert not worker.is_alive()
        assert clock["now"] == pytest.approx(engine_ledger._JOURNAL_LOCK_WAIT_SECONDS)
        assert len(raised) == 1
        assert isinstance(raised[0], IncompleteJournalRecordError)
        assert raised[0].action == OperatorAction.RETRY
        assert "Retry when the writer finishes" in str(raised[0])
        assert journal.read_bytes() == damaged
        assert holder.held()
        assert not list(journal.parent.glob(f"{journal.name}.*.bak"))
    finally:
        holder.release()
    _assert_journal_unlocked(journal)


@pytest.mark.parametrize("taken_over", ["before truncation", "after truncation"])
def test_repair_never_truncates_under_or_releases_a_lock_another_process_took_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, taken_over: str
) -> None:
    """Repair detects pathname replacement and never releases the successor's inode lock."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    journal = materialized.ledger_path
    complete, damaged = append_journal_tail(journal, _PARTIAL_FINAL_RECORDS["torn"])
    successor: list[engine_ledger._JournalLock] = []

    if taken_over == "before truncation":
        real_fsync_directory = engine_ledger.fsync_directory

        def fsync_then_take_over(path: Path) -> None:
            real_fsync_directory(path)
            successor.append(_replace_locked_journal(journal))

        monkeypatch.setattr(engine_ledger, "fsync_directory", fsync_then_take_over)
    else:
        real_truncate = engine_ledger._truncate_incomplete_journal_record

        def truncate_then_take_over(lock: engine_ledger._JournalLock) -> tuple[Path, int] | None:
            repaired = real_truncate(lock)
            successor.append(_replace_locked_journal(journal))
            return repaired

        monkeypatch.setattr(
            engine_ledger, "_truncate_incomplete_journal_record", truncate_then_take_over
        )

    try:
        with pytest.raises(IncompleteJournalRecordError, match="removed or replaced") as excinfo:
            repair_incomplete_journal_record(validate_ledger(materialized.experiment))
        assert excinfo.value.action == OperatorAction.RETRY
        rendered = cli_refusal_text(excinfo.value)
        assert "fix: retry once the reported blocker clears." in rendered
        assert "start a new run" not in rendered
        assert journal.read_bytes() == (damaged if taken_over == "before truncation" else complete)
        assert successor[0].held()
        with pytest.raises(IncompleteJournalRecordError, match="still held"):
            engine_ledger._JournalLock(journal, timeout=0).acquire()
        assert len(list(journal.parent.glob(f"{journal.name}.*.bak"))) == 1
    finally:
        for lock in successor:
            lock.release()
    _assert_journal_unlocked(journal)


@pytest.mark.integration
def test_journal_kernel_lock_is_released_when_its_owner_dies(tmp_path: Path) -> None:
    """A killed writer leaves repair free to acquire its journal without stale-lock cleanup."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    journal = materialized.ledger_path
    complete, _ = append_journal_tail(journal, _PARTIAL_FINAL_RECORDS["torn"])
    worker = (
        "import signal,sys; from pathlib import Path; "
        "from phasesweep.engine.ledger import _JournalLock; "
        "lock=_JournalLock(Path(sys.argv[1])); lock.acquire(); "
        "print('locked',flush=True); signal.pause()"
    )
    with subprocess.Popen(
        [sys.executable, "-c", worker, str(journal)], stdout=subprocess.PIPE, text=True
    ) as owner:
        try:
            assert owner.stdout is not None
            assert select.select([owner.stdout], [], [], 10.0)[0]
            assert owner.stdout.readline().strip() == "locked"
            with pytest.raises(IncompleteJournalRecordError, match="still held"):
                engine_ledger._JournalLock(journal, timeout=0).acquire()
            owner.kill()
            owner.wait(timeout=10.0)
            repair_incomplete_journal_record(validate_ledger(materialized.experiment))
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=10.0)
    assert journal.read_bytes() == complete
    _assert_journal_unlocked(journal)


def test_journal_hard_link_names_share_lock_and_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hard-linked journal names contend for the same inode lock."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    journal = materialized.ledger_path
    complete, damaged = append_journal_tail(journal, _PARTIAL_FINAL_RECORDS["torn"])
    alias = tmp_path / "other-name.journal"
    os.link(journal, alias)
    holder = engine_ledger._JournalLock(alias)
    holder.acquire()
    _manual_lock_clock(monkeypatch)
    try:
        with pytest.raises(IncompleteJournalRecordError, match="still held"):
            repair_incomplete_journal_record(validate_ledger(materialized.experiment))
        assert journal.read_bytes() == damaged
        assert not list(journal.parent.glob(f"{journal.name}.*.bak"))
    finally:
        holder.release()
    repair_incomplete_journal_record(validate_ledger(materialized.experiment))
    assert journal.read_bytes() == alias.read_bytes() == complete
    assert len(list(journal.parent.glob(f"{journal.name}.*.bak"))) == 1
    _assert_journal_unlocked(journal)


@requires_nonroot
@pytest.mark.parametrize("step", ["lock", "backup"])
def test_repair_that_cannot_write_beside_the_journal_leaves_it_unchanged(
    tmp_path: Path, step: str
) -> None:
    """Failure to open the journal for locking or create its backup preserves every byte."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    journal = materialized.ledger_path
    _, damaged = append_journal_tail(journal, _PARTIAL_FINAL_RECORDS["torn"])
    ledger = validate_ledger(materialized.experiment)
    lock = engine_ledger._JournalLock(journal)
    if step == "backup":
        lock.acquire()
    denied = journal if step == "lock" else journal.parent
    mode = denied.stat().st_mode
    denied.chmod(0o400 if step == "lock" else 0o555)
    try:
        with pytest.raises(IncompleteJournalRecordError) as excinfo:
            if step == "lock":
                repair_incomplete_journal_record(ledger)
            else:
                engine_ledger._truncate_incomplete_journal_record(lock)
    finally:
        denied.chmod(mode)
        lock.release()

    assert excinfo.value.action == OperatorAction.RESTORE_LEDGER
    assert "could not be repaired" in str(excinfo.value)
    assert journal.read_bytes() == damaged
    assert not list(journal.parent.glob(f"{journal.name}.*.bak"))
    _assert_journal_unlocked(journal)
