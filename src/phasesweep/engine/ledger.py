"""Optuna journal storage: format scans, read-only snapshots, repair, claims and live studies."""

from __future__ import annotations

import errno
import json
import logging
import os
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import IO

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import BaseJournalBackend
from optuna.storages.journal._file import BaseJournalFileLock

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import phase_draws
from phasesweep.engine.artifact_roots import (
    PlaceMatch,
    StudyRoot,
    _check_artifact_root_binding,
    _check_published_phase_studies,
    _check_study_artifact_root,
    _claim_study_artifact_root,
    _write_artifact_root_binding,
    moved_tree_notice,
    refuse_copy_sharing_original,
)
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    IncompleteJournalRecordError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.fingerprints import (
    record_trainer_move,
    trainer_directory,
    trainer_moved_notice,
)
from phasesweep.engine.optuna import (
    _build_sampler,
    _phase_namespace,
    _PhaseTrialStats,
    _study_phase,
    _trial_count_state,
    _TrialRef,
    published_history_issue,
    taken_rows,
)
from phasesweep.engine.paths import _artifact_root_identity, _experiment_dir
from phasesweep.engine.state import (
    ARTIFACT_ROOT_ATTR,
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    STUDY_SCHEMA_ATTR,
    _finished_trials,
    _interrupted_reruns,
    _study_schema_supported,
    _unique_trial_outcomes,
    directory_phase,
)
from phasesweep.errors import (
    FRESH_STUDY,
    OTHER_FORMAT_STEP,
    OperatorAction,
    PhaseSweepError,
    ProcessCleanupUncertainError,
    format_found,
    format_reads,
)
from phasesweep.formats import STUDY_SCHEMA_VERSION
from phasesweep.runtime.files import (
    journal_file_path,
    local_storage_url,
    try_flock,
    unlock_file,
    write_artifact_ignores,
)
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.shutdown import defer_shutdown_signals
from phasesweep.runtime.terminal import plural

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ValidatedLedger:
    """A ledger whose artifact-root ownership and format were checked without writes.

    It permits read-only snapshots and opening existing live studies; trial execution
    requires a :class:`ClaimedLedger`.
    """

    experiment: Experiment
    #: The journal URL, or ``None`` for an in-memory ledger.
    storage_url: str | None
    artifact_root: str
    #: The artifact root the tree's binding records, ``None`` while the tree is unbound; it
    #: differs from ``artifact_root`` after the tree was moved, until a write records the move.
    recorded_root: str | None
    #: Why a bound tree's format scan could not read the ledger, or ``None`` when it completed.
    format_scan_failure: StudyStorageUnavailableError | None
    #: The journal the format scan replayed, which a read reuses while the file is unchanged.
    journal: JournalCapture | None


@dataclass(frozen=True, slots=True)
class JournalCapture:
    """A journal's complete records, replayed once, and the file state they were read at."""

    #: ``(st_dev, st_ino, st_size, st_mtime_ns)`` taken before the read; any write changes it.
    stamp: tuple[int, int, int, int] | None
    storage: JournalStorage


@dataclass(frozen=True, slots=True)
class ClaimedLedger(ValidatedLedger):
    """A validated ledger whose tree and existing phase studies are bound to this config."""

    #: Every existing study of each configured phase, oldest first; a phase with none is omitted.
    studies: Mapping[str, tuple[optuna.Study, ...]]
    #: The storage every phase of an in-memory ledger shares, or ``None`` for a journal.
    memory_storage: optuna.storages.InMemoryStorage | None


def _resolve_storage(url: str) -> JournalStorage:
    """Construct live journal storage, locked by :class:`_JournalLock`.

    :param str url: Resolved journal URL.
    :return JournalStorage: Live storage.
    :raises ValueError: ``url`` selects an unsupported local storage backend.
    """
    path = journal_file_path(url)
    log.debug("Using JournalFileStorage at %s", path)
    from optuna.storages.journal import JournalFileBackend

    return JournalStorage(JournalFileBackend(str(path), lock_obj=_JournalLock(path)))


def _build_phase_study(
    experiment: Experiment,
    phase: Phase,
    storage: optuna.storages.BaseStorage | None,
    study_name: str,
) -> optuna.Study:
    """Load a phase's study, creating it only if absent.

    Journal storage appends a creation record even when ``create_study(load_if_exists=True)``
    finds the study, so an existing study is loaded first.

    :param Experiment experiment: Config supplying the metric direction and the bounds TPE's
        feasibility judges.
    :param Phase phase: Phase whose sampler and search space are used.
    :param optuna.storages.BaseStorage | None storage: Storage, or ``None`` for a fresh
        in-memory study.
    :param str study_name: The study's name.
    :return optuna.Study: The study.
    """
    # A fixed configuration never consults its sampler, so it gets no TPE or grid state.
    sampler = (
        _build_sampler(
            phase.sampler,
            phase.search_space,
            n_jobs=phase.n_jobs,
            repeats=phase.repeats,
            experiment=experiment,
        )
        if phase_draws(phase)
        else optuna.samplers.RandomSampler(seed=phase.sampler.seed)
    )
    pruner = optuna.pruners.NopPruner()
    if storage is not None:
        try:
            return optuna.load_study(
                study_name=study_name, storage=storage, sampler=sampler, pruner=pruner
            )
        except KeyError:
            pass
    return optuna.create_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        direction=experiment.metric.goal,
        load_if_exists=True,
    )


@dataclass
class _JournalSnapshot(BaseJournalBackend):
    """Replay captured journal records without rereading or writing the live file."""

    logs: list[JsonObject]

    def read_logs(self, log_number_from: int) -> Iterable[JsonObject]:
        """Return the captured records from one position.

        :param int log_number_from: First record to replay.
        :return Iterable[JsonObject]: The records.
        """
        return self.logs[log_number_from:]

    def append_logs(self, logs: list[JsonObject]) -> None:
        """Refuse a write.

        :param list[JsonObject] logs: Records the caller tried to append.
        :raises RuntimeError: Always.
        """
        raise RuntimeError("A journal snapshot is read-only.")


def _read_journal(path: Path) -> tuple[bytes, list[JsonObject], int] | None:
    """Read a journal as of one moment and decode its complete records.

    A final line without a newline, or a newline-terminated final line that is not JSON, is
    skipped, as Optuna's replay skips it.

    :param Path path: Journal file.
    :return tuple[bytes, list[JsonObject], int] | None: The bytes, their complete records and
        the offset just past the last of them, or ``None`` when no journal exists.
    :raises StudyStorageUnavailableError: The journal could not be read, shrank while it was
        read, or holds a malformed record before its last line.
    """
    try:
        with path.open("rb") as source:
            size = os.fstat(source.fileno()).st_size
            data = source.read(size)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise StudyStorageUnavailableError(
            f"Journal storage {path} could not be read: {exc}."
        ) from exc
    if len(data) != size:
        raise StudyStorageUnavailableError(f"Journal storage {path} shrank while it was read.")
    lines = data.split(b"\n")
    records: list[JsonObject] = []
    end = 0
    for index, line in enumerate(lines[:-1]):
        try:
            records.append(json.loads(line))
        except ValueError as exc:
            final = index == len(lines) - 2 and not lines[-1]
            if final and isinstance(exc, json.JSONDecodeError):
                break
            raise StudyStorageUnavailableError(
                f"Journal storage {path} holds a malformed record that other records follow."
            ) from exc
        end += len(line) + 1
    return data, records, end


def _journal_snapshot(
    storage_url: str, reuse: JournalCapture | None = None
) -> JournalCapture | None:
    """Replay a journal's complete records as read-only storage, or reuse an unchanged replay.

    :param str storage_url: Journal URL.
    :param JournalCapture | None reuse: An earlier replay of the same journal, returned as is
        while the file's identity, size and modification time are unchanged.
    :return JournalCapture | None: The snapshot, or ``None`` when no journal exists.
    :raises StudyStorageUnavailableError: The journal could not be read or replayed.
    """
    path = journal_file_path(storage_url)
    try:
        found = path.stat()
        stamp: tuple[int, int, int, int] | None = (
            found.st_dev,
            found.st_ino,
            found.st_size,
            found.st_mtime_ns,
        )
    except OSError:
        stamp = None
    if reuse is not None and stamp is not None and reuse.stamp == stamp:
        return reuse
    journal = _read_journal(path)
    if journal is None:
        return None
    try:
        return JournalCapture(stamp, JournalStorage(_JournalSnapshot(journal[1])))
    except Exception as exc:
        raise StudyStorageUnavailableError(
            f"Journal storage {path} could not be replayed."
        ) from exc


def _truncate_incomplete_journal_record(lock: _JournalLock) -> int | None:
    """Cut a journal's incomplete final record; the caller holds its lock.

    The cut is one ``ftruncate`` of the locked descriptor, fsynced before any append, so a
    kill at any point leaves either the damaged journal, which the next writer repairs again,
    or the repaired one.

    :param _JournalLock lock: The held journal lock.
    :return int | None: The number of bytes removed, or ``None`` when the final record had
        completed by the time the lock was taken.
    :raises IncompleteJournalRecordError: The truncation failed.
    :raises StudyStorageUnavailableError: The journal could not be read or holds a malformed
        record before its last.
    """
    path = lock.path
    journal = _read_journal(path)
    if journal is None or journal[2] == len(journal[0]):
        return None
    data, _records, end = journal
    handle = lock._handle
    assert handle is not None
    try:
        handle.truncate(end)
        os.fsync(handle.fileno())
    except OSError as exc:
        raise IncompleteJournalRecordError(
            f"Journal storage {path} ends with an incomplete record that could not be "
            f"repaired: {exc}"
        ) from exc
    return len(data) - end


#: Maximum wait for the journal lock during repair, in seconds.
_JOURNAL_LOCK_WAIT_SECONDS = 30.0


class _JournalLock(BaseJournalFileLock):
    """Flock the journal inode for every append and repair.

    The descriptor keeps ownership until release, including after the pathname is replaced.
    """

    def __init__(self, path: Path, *, timeout: float | None = None) -> None:
        """Name the journal and the acquisition deadline.

        :param Path path: Canonical journal path.
        :param float | None timeout: Wait budget in seconds, or ``None`` to wait without one.
        """
        self.path = path
        self._timeout = timeout
        self._handle: IO[str] | None = None

    def acquire(self) -> bool:
        """Lock the journal.

        :raises IncompleteJournalRecordError: The lock could not be taken, stayed held past
            the timeout, or the pathname was replaced while it was taken.
        :return bool: ``True`` once acquired.
        """
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        delay = 0.001
        handle: IO[str] | None = None
        try:
            with defer_shutdown_signals():
                handle = self.path.open("r+", encoding="utf-8")
            while True:
                with defer_shutdown_signals():
                    acquired = try_flock(handle)
                    if acquired:
                        self._handle = handle
                        if not self.held():
                            raise IncompleteJournalRecordError(
                                f"Journal storage {self.path} was removed or replaced while "
                                "its journal lock was being taken.",
                                action=OperatorAction.RETRY,
                            )
                if acquired:
                    return True
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise IncompleteJournalRecordError(
                        f"Journal storage {self.path} ends with an incomplete record, and "
                        f"its journal lock was still held after {self._timeout:g} seconds, "
                        "so the record was not repaired. Retry when the writer finishes.",
                        action=OperatorAction.RETRY,
                    )
                time.sleep(delay if remaining is None else min(delay, remaining))
                delay = min(delay * 2, 1.0)
        except BaseException as exc:
            with defer_shutdown_signals():
                self._handle = None
                if handle is not None:
                    unlock_file(handle)
            if isinstance(exc, OSError):
                raise IncompleteJournalRecordError(
                    f"Journal storage {self.path} could not be repaired or appended: "
                    f"its journal lock could not be taken: {exc}."
                ) from exc
            raise

    def held(self) -> bool:
        """Say whether the pathname still names the locked journal inode.

        :return bool: ``False`` when unheld, removed or replaced, including by a symlink.
        """
        if self._handle is None:
            return False
        try:
            current, held = self.path.lstat(), os.fstat(self._handle.fileno())
        except OSError:
            return False
        return (current.st_dev, current.st_ino) == (held.st_dev, held.st_ino)

    def release(self) -> None:
        """Close the held descriptor before servicing a deferred shutdown."""
        with defer_shutdown_signals():
            handle, self._handle = self._handle, None
            if handle is not None:
                unlock_file(handle)


def _repair_incomplete_journal_record(storage_url: str) -> None:
    """Cut a journal's incomplete final record, which a writer killed mid-append leaves, under the journal lock.

    :param str storage_url: Journal URL a caller is about to write through.
    :raises IncompleteJournalRecordError: The record could not be repaired, or the lock stayed
        held past its wait.
    :raises StudyStorageUnavailableError: The journal could not be read or holds a malformed
        record before its last.
    """
    path = journal_file_path(storage_url)
    journal = _read_journal(path)
    if journal is None or journal[2] == len(journal[0]):
        return
    log.warning(
        "Journal storage %s ends with an incomplete record; taking its journal lock to repair it.",
        path,
    )
    lock = _JournalLock(path, timeout=_JOURNAL_LOCK_WAIT_SECONDS)
    lock.acquire()
    try:
        dropped = _truncate_incomplete_journal_record(lock)
    finally:
        lock.release()
    if dropped is not None:
        log.warning(
            "Repaired journal storage %s: removed an incomplete final record of %d bytes.",
            path,
            dropped,
        )


def repair_incomplete_journal_record(ledger: ValidatedLedger) -> None:
    """Repair a crashed writer's incomplete final record before live mutation.

    The caller holds the experiment lock. A ledger whose format scan did not complete is left
    for the live openers to refuse.

    :param ValidatedLedger ledger: Handle from :func:`validate_ledger`.
    :raises IncompleteJournalRecordError: The record could not be repaired.
    :raises StudyStorageUnavailableError: The journal could not be read or replayed.
    """
    if ledger.storage_url is not None and ledger.format_scan_failure is None:
        _repair_incomplete_journal_record(ledger.storage_url)


def refuse_unsupported_schemas(studies: Iterable[tuple[str, object, bool]]) -> None:
    """Refuse PhaseSweep studies of another format.

    :param Iterable[tuple[str, object, bool]] studies: Each study's name, recorded schema
        version and whether it holds trials.
    :raises StudySchemaMismatchError: A populated study is unstamped, or a study carries
        another schema version.
    """
    unsupported = [
        (name, version)
        for name, version, has_trials in studies
        if not _study_schema_supported(version, has_trials)
    ]
    if unsupported:
        detail = ", ".join(f"{name!r} {format_found(version)}" for name, version in unsupported)
        raise StudySchemaMismatchError(
            f"The storage ledger holds unsupported PhaseSweep study state: {detail}; "
            f"{format_reads(STUDY_SCHEMA_VERSION)}.",
            remediation=OTHER_FORMAT_STEP,
        )


def _scan_ledger_format(storage_url: str) -> JournalCapture | None:
    """Refuse a journal holding any PhaseSweep study of another format, without writing.

    Every PhaseSweep-shaped study counts, including other experiments'.

    :param str storage_url: Journal URL.
    :raises StudyStorageUnavailableError: The journal could not be read or replayed.
    :raises StudySchemaMismatchError: A PhaseSweep study has another format.
    :return JournalCapture | None: The replay the scan checked, or ``None`` without a journal.
    """
    capture = _journal_snapshot(storage_url)
    if capture is None:
        return None
    snapshot = capture.storage
    refuse_unsupported_schemas(
        (
            study.study_name,
            study.user_attrs.get(STUDY_SCHEMA_ATTR),
            bool(snapshot.get_all_trials(study._study_id, deepcopy=False)),
        )
        for study in snapshot.get_all_studies()
        if "::" in study.study_name
    )
    return capture


def _load_snapshot_study(
    storage: optuna.storages.BaseStorage, study_name: str
) -> optuna.Study | None:
    """Load and schema-check a study.

    :param optuna.storages.BaseStorage storage: A captured ledger or a live study's storage.
    :param str study_name: Study to load.
    :return optuna.Study | None: The study, or ``None`` when the storage holds no such study.
    :raises StudyStorageUnavailableError: The study or its trials could not be read.
    :raises StudySchemaMismatchError: The study has another format.
    """
    try:
        try:
            study = optuna.load_study(study_name=study_name, storage=storage)
        except KeyError:
            return None
        trials = study.get_trials(deepcopy=False)
    except Exception as exc:
        raise StudyStorageUnavailableError(
            f"Study {study_name!r} could not be read from its storage."
        ) from exc
    refuse_unsupported_schemas(
        [(study.study_name, study.user_attrs.get(STUDY_SCHEMA_ATTR), bool(trials))]
    )
    return study


def _study_names_by_phase(
    storage: optuna.storages.BaseStorage, experiment_name: str
) -> dict[str, list[str]]:
    """List a storage's studies once and index the experiment's by phase, whatever values each was addressed by.

    :param optuna.storages.BaseStorage storage: A captured ledger or a live study's storage.
    :param str experiment_name: The experiment.
    :return dict[str, list[str]]: Each phase's study names, oldest first; configured or historical.
    :raises StudyStorageUnavailableError: The storage could not be listed.
    """
    try:
        summaries = sorted(storage.get_all_studies(), key=lambda study: study._study_id)
    except Exception as exc:
        raise StudyStorageUnavailableError(
            f"The studies of experiment {experiment_name!r} could not be listed from their storage."
        ) from exc
    names: dict[str, list[str]] = {}
    for summary in summaries:
        owner = _study_phase(summary.study_name)
        if owner is not None and owner[0] == experiment_name:
            names.setdefault(owner[1], []).append(summary.study_name)
    return names


def _phase_studies(
    storage: optuna.storages.BaseStorage,
    names: Iterable[str],
    *,
    addressed: optuna.Study | None = None,
) -> tuple[optuna.Study, ...]:
    """Load the named studies of one phase from one storage.

    :param optuna.storages.BaseStorage storage: A captured ledger or a live study's storage.
    :param Iterable[str] names: The phase's study names, from :func:`_study_names_by_phase`.
    :param optuna.Study | None addressed: A study of the phase already loaded from ``storage``,
        reused as is, defaults to None.
    :return tuple[optuna.Study, ...]: The studies, in ``names`` order.
    :raises StudyStorageUnavailableError: A study could not be read.
    :raises StudySchemaMismatchError: A study has another format.
    """
    studies: list[optuna.Study] = []
    for name in names:
        if addressed is not None and name == addressed.study_name:
            studies.append(addressed)
        elif (study := _load_snapshot_study(storage, name)) is not None:
            studies.append(study)
    return tuple(studies)


def phase_studies_for(study: optuna.Study) -> tuple[optuna.Study, ...]:
    """Load every study of a study's phase from the storage that holds it.

    :param optuna.Study study: A phase study, live or captured.
    :raises StudyStorageUnavailableError: The storage could not be read.
    :return tuple[optuna.Study, ...]: The phase's studies, ``study`` among them.
    """
    owner = _study_phase(study.study_name)
    if owner is None:
        return (study,)
    return studies_of_phase(study._storage, owner[0], owner[1], addressed=study)


def studies_of_phase(
    storage: optuna.storages.BaseStorage,
    experiment_name: str,
    phase_name: str,
    *,
    addressed: optuna.Study | None = None,
) -> tuple[optuna.Study, ...]:
    """Load every study of a phase from a storage as it is now.

    A run reads a parent's studies this way rather than from its claim-time snapshot, which
    misses a study the parent created in the same invocation.

    :param optuna.storages.BaseStorage storage: A captured ledger or a live study's storage.
    :param str experiment_name: The experiment.
    :param str phase_name: The phase, configured or historical.
    :param optuna.Study | None addressed: A study of the phase already loaded from ``storage``,
        reused as is, defaults to None.
    :raises StudyStorageUnavailableError: The storage could not be read.
    :raises StudySchemaMismatchError: A study has another format.
    :return tuple[optuna.Study, ...]: The phase's studies, oldest first.
    """
    names = _study_names_by_phase(storage, experiment_name).get(phase_name, ())
    return _phase_studies(storage, names, addressed=addressed)


def directory_phases(studies: Iterable[optuna.Study]) -> set[str]:
    """Name the phases whose directories the studies' rows recorded.

    A child phase can hold a row its parent trained, whose directory stays under the parent.

    :param Iterable[optuna.Study] studies: Phase studies.
    :return set[str]: The phase component of every recorded trial directory.
    """
    return {
        phase
        for study in studies
        for trial in study.get_trials(deepcopy=False)
        if (phase := directory_phase(trial)) is not None
    }


def parent_studies_for(studies: Sequence[optuna.Study]) -> tuple[optuna.Study, ...]:
    """Load the studies of the phases that trained the rows a phase's studies took from a parent's winner.

    :param Sequence[optuna.Study] studies: Studies of one phase, live or captured, the first in the storage that holds the parents.
    :raises StudyStorageUnavailableError: The storage could not be read.
    :return tuple[optuna.Study, ...]: Every study of each phase the rows' directories are under (:func:`directory_phases`) but their own, empty when no row was taken.
    """
    owner = _study_phase(studies[0].study_name) if studies else None
    if owner is None:
        return ()
    experiment_name, phase_name = owner
    foreign = sorted(directory_phases(studies) - {phase_name})
    if not foreign:
        return ()
    storage = studies[0]._storage
    names = _study_names_by_phase(storage, experiment_name)
    return tuple(
        other for name in foreign for other in _phase_studies(storage, names.get(name, ()))
    )


def producer_studies_for(
    study: optuna.Study, phase_studies: Sequence[optuna.Study] | None = None
) -> tuple[optuna.Study, ...]:
    """Load the studies that can hold the producing row of each attempt a study holds.

    Those are the studies of the study's phase and the parents' (:func:`parent_studies_for`), from
    the storage that holds it.

    :param optuna.Study study: A phase study, live or captured.
    :param Sequence[optuna.Study] | None phase_studies: The phase's studies, ``study`` among
        them, when the caller holds them, defaults to those stored beside ``study``.
    :raises StudyStorageUnavailableError: The storage could not be read.
    :return tuple[optuna.Study, ...]: The phase's studies, then the other phases' studies.
    """
    if phase_studies is not None:
        own = tuple(phase_studies)
    elif (owner := _study_phase(study.study_name)) is None:
        return (study,)
    else:
        own = studies_of_phase(study._storage, *owner, addressed=study)
    return (*own, *parent_studies_for(own))


def studies_taking_from(study: optuna.Study) -> list[optuna.Study]:
    """Load the studies of other phases that hold a row trained in the directories of a study's phase.

    They come from the ledger, not the config: a child phase left out of one run still holds its row when it is configured again.

    What such a study reads there must outlive a later launch in the directory, as what the
    phase's own studies read must.

    :param optuna.Study study: A study of the phase about to launch in one of its directories.
    :raises StudyStorageUnavailableError: The storage could not be read.
    :return list[optuna.Study]: Those with a row taken from the phase.
    """
    owner = _study_phase(study.study_name)
    if owner is None:
        return []
    experiment_name, phase_name = owner
    return [
        other
        for name, names in _study_names_by_phase(study._storage, experiment_name).items()
        if name != phase_name
        for other in _phase_studies(study._storage, names)
        if phase_name in taken_rows(other).values()
    ]


def _open_live(storage_url: str, captured: Sequence[optuna.Study]) -> list[optuna.Study]:
    """Open live the studies a complete snapshot of the same journal holds.

    Opening only studies a snapshot holds keeps Optuna from creating a journal or study.

    :param str storage_url: Journal URL.
    :param Sequence[optuna.Study] captured: Studies from a snapshot of that journal.
    :return list[optuna.Study]: The live studies, in the same order.
    :raises StudyStorageUnavailableError: The live replay lost a captured study or trial, or
        a captured trial changed its id, generation or attempt.
    """
    if not captured:
        return []
    path = journal_file_path(storage_url)
    storage = _resolve_storage(storage_url)
    opened: list[optuna.Study] = []
    for snapshot in captured:
        changed = (
            f"Journal storage {path} changed while study {snapshot.study_name!r} was being "
            "opened: {} no longer matches the snapshot read first."
        )
        try:
            live = optuna.load_study(study_name=snapshot.study_name, storage=storage)
        except KeyError as exc:
            raise StudyStorageUnavailableError(changed.format("the study")) from exc
        current = {trial.number: trial for trial in live.get_trials(deepcopy=False)}
        for trial in snapshot.get_trials(deepcopy=False):
            replayed = current.get(trial.number)
            if (
                replayed is None
                or replayed._trial_id != trial._trial_id
                or any(
                    trial.user_attrs.get(key) is not None
                    and replayed.user_attrs.get(key) != trial.user_attrs[key]
                    for key in (GENERATION_ID_ATTR, ATTEMPT_ID_ATTR)
                )
            ):
                raise StudyStorageUnavailableError(changed.format(f"trial {trial.number}"))
        opened.append(live)
    return opened


def open_existing_studies(ledger: ValidatedLedger) -> dict[str, tuple[optuna.Study, ...]]:
    """Open every existing study of the configured phases live, from one capture, creating nothing.

    The studies are writable and their artifact root is not checked; read-only callers use
    :func:`read_every_phase_study`.

    :param ValidatedLedger ledger: Handle from :func:`validate_ledger`.
    :return dict[str, tuple[optuna.Study, ...]]: Each phase's studies, oldest first, by phase
        name; a phase with none is absent.
    :raises StudyStorageUnavailableError: The format scan did not complete, or the journal
        could not be read or changed while it was opened.
    """
    if ledger.storage_url is None:
        return {}
    captured = read_every_phase_study(ledger, [phase.name for phase in ledger.experiment.phases])
    live = iter(_open_live(ledger.storage_url, [s for found in captured.values() for s in found]))
    return {name: tuple(next(live) for _ in found) for name, found in captured.items() if found}


def open_registry_study(locator: str, study_name: str) -> optuna.Study | None:
    """Scan, repair and open live the study a recovery-registry entry names, in the tree's journal.

    The caller holds the experiment lock and validated the tree's binding, which names this
    journal. A missing journal or study creates nothing.

    :param str locator: The journal the tree is bound to, as
        :func:`phasesweep.runtime.files.storage_locator` spells it.
    :param str study_name: Study the entry names.
    :return optuna.Study | None: The live study, or ``None`` when the journal holds none.
    :raises StudySchemaMismatchError: The ledger holds a PhaseSweep study of another format.
    :raises IncompleteJournalRecordError: The incomplete final record could not be repaired.
    :raises StudyStorageUnavailableError: The journal could not be read or changed while the
        study was opened.
    :raises ValueError: ``locator`` selects an unsupported local storage backend.
    """
    _scan_ledger_format(locator)
    _repair_incomplete_journal_record(locator)
    snapshot = _journal_snapshot(locator)
    study = None if snapshot is None else _load_snapshot_study(snapshot.storage, study_name)
    return None if study is None else _open_live(locator, [study])[0]


def log_storage_read_failure(
    ledger: ValidatedLedger, phase: Phase, exc: BaseException, *, logger: logging.Logger = log
) -> None:
    """Log a failed read of a phase's trial data, naming its direct cause when present.

    :param ValidatedLedger ledger: Handle whose storage could not be read.
    :param Phase phase: Phase whose trial data is unavailable.
    :param BaseException exc: The read failure.
    :param logging.Logger logger: Logger to write to, defaults to this module's.
    """
    cause = exc.__cause__ or exc
    logger.warning(
        "could not read trial data from storage %s for phase %s: %s: %s",
        ledger.storage_url,
        phase.name,
        type(cause).__name__,
        cause,
    )


def phase_trial_stats(
    study: optuna.Study | None,
    experiment: Experiment,
    studies: Sequence[optuna.Study],
    published: _TrialRef | None,
) -> _PhaseTrialStats:
    """Count a phase's addressed study by state and every study's producing rows by generation.

    :param optuna.Study | None study: The phase's addressed study, if it exists.
    :param Experiment experiment: Config whose bounds judge the measured trials.
    :param Sequence[optuna.Study] studies: Every study of the phase, from the same capture.
    :param _TrialRef | None published: Winner and count boundary to check in that capture.
    :return _PhaseTrialStats: Counts and RUNNING identities.
    """
    from phasesweep.engine.attempts import _stale_trial_settlement
    from phasesweep.engine.trial_dirs import producing_attempts

    trials = [] if study is None else study.get_trials(deepcopy=False)
    taken = {} if study is None else taken_rows(study)
    root = _experiment_dir(experiment)
    counts: dict[str, int] = {}
    generation_counts: dict[str, dict[str, int]] = {}
    running_attempts: list[_TrialRef] = []
    outcomes = {} if study is None else _unique_trial_outcomes(study.study_name, trials)
    for trial in trials:
        state = _trial_count_state(trial, experiment)
        counts[state] = counts.get(state, 0) + 1
        if trial.state.name != "RUNNING":
            continue
        generation_id = trial.user_attrs.get(GENERATION_ID_ATTR)
        attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
        try:
            settlement = _stale_trial_settlement(trial, outcomes.get(trial.number), root)
        except ProcessCleanupUncertainError:
            # Keep the RUNNING count. There is no recovery outcome to predict for this row.
            continue
        running_attempts.append(
            _TrialRef(
                trial_number=trial.number,
                generation_id=generation_id if isinstance(generation_id, str) else None,
                attempt_id=attempt_id if isinstance(attempt_id, str) else None,
                recovers_as=settlement.state,
            )
        )
    producers = producing_attempts(studies, root=root)
    owned = [owner.trial for owner in producers.values()]
    # A live allocation stamps its generation before its attempt ID.
    owned.extend(trial for trial in trials if ATTEMPT_ID_ATTR not in trial.user_attrs)
    for trial in owned:
        generation_id = trial.user_attrs.get(GENERATION_ID_ATTR)
        if isinstance(generation_id, str):
            state = _trial_count_state(trial, experiment)
            states = generation_counts.setdefault(generation_id, {})
            states[state] = states.get(state, 0) + 1
    return _PhaseTrialStats(
        counts,
        True,
        generation_counts,
        running_attempts,
        published_trial_available=published_history_issue(studies, published) is None,
        reruns=_interrupted_reruns(
            trials,
            producers=(
                producing_attempts((*studies, *parent_studies_for(studies)), root=root)
                if taken
                else producers
            ),
            root=root,
        ),
        taken=len(_finished_trials(trial for trial in trials if trial.number in taken)),
    )


def read_every_phase_study(
    ledger: ValidatedLedger,
    phase_names: Iterable[str],
    *,
    failures: dict[str, Exception] | None = None,
) -> dict[str, list[optuna.Study]]:
    """Read every study of each named phase from one capture, writing nothing.

    An in-memory ledger reaches only a :class:`ClaimedLedger`'s own storage.

    :param ValidatedLedger ledger: Handle from :func:`validate_ledger` or :func:`claim_ledger`.
    :param Iterable[str] phase_names: Phases, configured or historical.
    :param dict[str, Exception] | None failures: Collect unreadable phases instead of raising.
    :return dict[str, list[optuna.Study]]: Each phase's studies, oldest first.
    :raises StudyStorageUnavailableError: The format scan did not complete, or the journal could not be read.
    :raises StudySchemaMismatchError: A study has another format.
    """
    phases = tuple(phase_names)
    failure = ledger.format_scan_failure
    snapshot: optuna.storages.BaseStorage | None = None
    names: dict[str, list[str]] = {}
    try:
        if failure is not None:
            raise type(failure).rewrap(failure, str(failure)) from failure
        if ledger.storage_url is not None:
            capture = _journal_snapshot(ledger.storage_url, ledger.journal)
            snapshot = None if capture is None else capture.storage
        elif isinstance(ledger, ClaimedLedger):
            snapshot = ledger.memory_storage
        if snapshot is not None:
            names = _study_names_by_phase(snapshot, ledger.experiment.experiment)
    except StudySchemaMismatchError:
        raise
    except Exception as exc:
        if failures is None:
            raise
        # The stored scan failure carries the root cause a reader logs; the rewrap hides it.
        failures.update(dict.fromkeys(phases, failure or exc))
        snapshot = None
    result: dict[str, list[optuna.Study]] = {}
    for name in phases:
        try:
            result[name] = (
                [] if snapshot is None else list(_phase_studies(snapshot, names.get(name, ())))
            )
        except StudySchemaMismatchError:
            raise
        except Exception as exc:
            if failures is None:
                raise
            failures[name] = exc
            result[name] = []
    return result


def resolved_ledger_path(experiment: Experiment) -> Path | None:
    """Return an experiment's journal file.

    :param Experiment experiment: Experiment whose storage is named.
    :return Path | None: The journal file, or ``None`` for in-memory storage.
    """
    url = experiment.resolved_storage
    return None if url is None else journal_file_path(url)


def _journal_records_root(journal: JournalCapture | None, *roots: str | None) -> bool:
    """Say whether a replayed journal holds a study publishing into one of a tree's roots.

    A move is recorded on the studies before the binding (:func:`_record_roots`), so after an
    interrupted pass the tree's studies name the root it has now while its binding still names
    the earlier one; either root shows the journal is the tree's.

    :param JournalCapture | None journal: The format scan's replay, or ``None`` without a journal.
    :param str | None roots: The artifact root the tree's binding records and the one the
        config offers; ``None`` names no root.
    :return bool: Whether any study records one of ``roots`` as its artifact root.
    """
    named = tuple(root for root in roots if root is not None)
    return journal is not None and any(
        study.user_attrs.get(ARTIFACT_ROOT_ATTR) in named
        for study in journal.storage.get_all_studies()
    )


def _missing_tree_refusal(
    experiment: Experiment, journal: JournalCapture | None
) -> ArtifactRootConflictError | None:
    """Name the tree a journal describes at an artifact root that holds no binding.

    A tree is bound before any study (:func:`claim_ledger`), so trials in a study recording
    this root while the root holds no binding are a tree moved or deleted from it. Creating
    or binding the root then would leave an empty tree that every later command takes for
    the original of the moved one.

    :param Experiment experiment: Config offering the artifact root, which holds no binding.
    :param JournalCapture | None journal: The journal's replay, or ``None`` without a journal.
    :return ArtifactRootConflictError | None: The refusal, or ``None`` when no study recording
        this root holds a trial.
    """
    storage = experiment.resolved_storage
    if journal is None or storage is None:
        return None
    root = _artifact_root_identity(experiment)
    trials = sum(
        len(journal.storage.get_all_trials(study._study_id, deepcopy=False))
        for study in journal.storage.get_all_studies()
        if study.user_attrs.get(ARTIFACT_ROOT_ATTR) == root
    )
    if not trials:
        return None
    return ArtifactRootConflictError(
        f"Artifact tree {root} is missing, but its journal {journal_file_path(storage)} holds "
        f"{plural(trials, 'trial')} run in it.",
        action=OperatorAction.RESTORE_TREE,
        remediation=(
            "Move the tree back, or set `workdir` to the directory that holds it now; if it was "
            f"deleted, {FRESH_STUDY}."
        ),
    )


def refuse_missing_tree(experiment: Experiment) -> None:
    """Refuse, writing nothing, an artifact root holding no binding where its journal describes a tree.

    For a command that has not replayed the journal: the experiment lock before it creates
    the root, and a read before it concludes that nothing ran there. A journal that cannot be
    read is left to the ledger read, which refuses it with its own step.

    :param Experiment experiment: Config offering the artifact root, which holds no binding.
    :raises ArtifactRootConflictError: A study recording this root holds trials.
    """
    if experiment.resolved_storage is None:
        return
    try:
        journal = _journal_snapshot(experiment.resolved_storage)
    except StudyStorageUnavailableError:
        return
    refusal = _missing_tree_refusal(experiment, journal)
    if refusal is not None:
        raise refusal


def _unproven_place_match(
    match: PlaceMatch, recorded_root: str | None
) -> ArtifactRootConflictError:
    """Pick the refusal for a tree whose config names a journal holding none of its studies.

    What stands where the binding's journal lay is named, with the ``storage`` value that
    continues the sweep there, only when it is a journal holding a study that publishes into
    the recorded root. Anything else there, such as the journal of a new project created at a
    renamed project's old path, would bind the tree to another sweep's ledger once named.

    :param PlaceMatch match: The binding's match by place.
    :param str | None recorded_root: The artifact root the binding records.
    :return ArtifactRootConflictError: The refusal naming the tree's journal, or the storage
        refusal that names none.
    """
    if match.left_behind is not None and match.left_behind_refusal is not None:
        try:
            left_behind = _journal_snapshot(local_storage_url(match.left_behind))
        except StudyStorageUnavailableError:
            left_behind = None
        if _journal_records_root(left_behind, recorded_root):
            return match.left_behind_refusal
    return match.refusal


def validate_ledger(experiment: Experiment) -> ValidatedLedger:
    """Check artifact-root ownership, then the ledger's format, without writes.

    An unreadable ledger is fatal on an unbound tree; on a bound tree it is recorded on the
    handle so frozen publications stay readable. A binding the journal matched only by its
    place beside the recorded root stands only when the replayed journal holds a study
    publishing into that root or the tree's present one (:func:`_journal_records_root`); a
    journal that cannot be replayed proves nothing, so the binding's storage refusal stands
    (:func:`_unproven_place_match`). An unbound root whose journal holds trials run in it is
    a tree moved or deleted from there (:func:`_missing_tree_refusal`).

    :param Experiment experiment: Experiment whose tree and ledger must agree.
    :return ValidatedLedger: The handle.
    :raises ArtifactRootConflictError: The tree records another owner, is unreadable, holds
        unmarked PhaseSweep state, or is missing while its journal holds trials run in it.
    :raises StudySchemaMismatchError: The ledger holds a PhaseSweep study of another format.
    :raises StudyStorageUnavailableError: An unbound tree's ledger could not be read.
    """
    binding = _check_artifact_root_binding(experiment)
    recorded_root = binding.recorded_root
    ledger = ValidatedLedger(
        experiment=experiment,
        storage_url=experiment.resolved_storage,
        artifact_root=_artifact_root_identity(experiment),
        recorded_root=recorded_root,
        format_scan_failure=None,
        journal=None,
    )
    if ledger.storage_url is None:
        return ledger
    try:
        journal = _scan_ledger_format(ledger.storage_url)
    except StudyStorageUnavailableError as exc:
        if binding.by_place is not None:
            raise _unproven_place_match(binding.by_place, recorded_root) from exc
        if recorded_root is None:
            raise
        cause = exc.__cause__ or exc
        log.info(
            "format scan of storage %s did not complete; its trial data is reported "
            "unavailable and any claim rescans first: %s: %s",
            ledger.storage_url,
            type(cause).__name__,
            cause,
        )
        return replace(ledger, format_scan_failure=exc)
    if recorded_root is None and (missing := _missing_tree_refusal(experiment, journal)):
        raise missing
    if binding.by_place is not None and not _journal_records_root(
        journal, recorded_root, ledger.artifact_root
    ):
        raise _unproven_place_match(binding.by_place, recorded_root)
    return replace(ledger, journal=journal)


# mkdir fails with these when the configured path itself is unusable.
_UNUSABLE_PATH_ERRNOS = frozenset({errno.EEXIST, errno.ENOTDIR, errno.ENAMETOOLONG, errno.ELOOP})


def ensure_ledger_directory(journal: Path) -> None:
    """Create the directory a journal lives in, naming the setting to correct when it cannot be.

    :param Path journal: The journal file, as :func:`journal_file_path` resolves it.
    :raises PhaseSweepError: The directory could not be created.
    """
    directory = journal.parent
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        unusable_path = exc.errno in _UNUSABLE_PATH_ERRNOS
        raise PhaseSweepError(
            f"Storage ledger directory {directory} cannot be created: {exc}.",
            action=OperatorAction.FIX_CONFIG if unusable_path else OperatorAction.RESTORE_TREE,
            remediation="Correct `storage`, or `workdir` for `storage: auto`."
            if unusable_path
            else None,
        ) from exc


def claim_ledger(ledger: ValidatedLedger, *, from_phase: str | None = None) -> ClaimedLedger:
    """Check every phase's studies and the publication, then bind the tree and empty studies.

    The caller holds the experiment lock. Nothing is written until every check passes; the
    tree is bound before any study, so a crash cannot leave a study claiming an unbound tree.

    :param ValidatedLedger ledger: Handle from :func:`validate_ledger`.
    :param str | None from_phase: Resume point; earlier phases will not execute.
    :return ClaimedLedger: The bound handle, carrying every existing phase study.
    :raises IncompleteJournalRecordError: An incomplete final record could not be repaired.
    :raises StudyStorageUnavailableError: The ledger could not be read.
    :raises StudySchemaMismatchError: The ledger holds a PhaseSweep study of another format.
    :raises PublishedStudyMissingError: A phase to execute lost its published trial.
    :raises PublicationAccessError: The last publication cannot be read.
    :raises PublicationIntegrityError: The last publication no longer validates.
    :raises ArtifactRootConflictError: The tree is a copy sharing what it writes or signals
        with its standing original, a study is bound to another root, the tree's ownership
        changed after validation, or its ignore files could not be written.
    :raises PhaseSweepError: The ledger's directory could not be created.
    """
    refuse_copy_sharing_original(ledger.experiment, ledger.recorded_root)
    if ledger.format_scan_failure is not None:
        assert ledger.storage_url is not None
        journal = _scan_ledger_format(ledger.storage_url)
        ledger = replace(ledger, format_scan_failure=None, journal=journal)
    repair_incomplete_journal_record(ledger)
    experiment = ledger.experiment
    try:
        loaded = open_existing_studies(ledger)
    except Exception as exc:
        unavailable = StudyStorageUnavailableError.rewrap(
            exc, "Could not inspect persistent study storage."
        )
        raise unavailable from exc
    _check_published_phase_studies(experiment, loaded, from_phase=from_phase)
    roots = _study_roots(loaded, experiment, bound=ledger.recorded_root is not None)
    offered = _artifact_root_identity(experiment)
    recorded_root = _check_artifact_root_binding(experiment).recorded_root
    if recorded_root != ledger.recorded_root or offered != ledger.artifact_root:
        moved = "" if offered == ledger.artifact_root else f" at {offered!r}"
        raise ArtifactRootConflictError(
            f"Artifact root {ledger.artifact_root!r} changed while its ledger was being "
            f"claimed: validation found its binding {_binding_word(ledger.recorded_root)}, but "
            f"it is now {_binding_word(recorded_root)}{moved}. Another process modified this "
            "tree without the experiment lock; stop it and retry.",
            action=OperatorAction.INSPECT_LOGS,
        )
    if ledger.storage_url is not None:
        ensure_ledger_directory(journal_file_path(ledger.storage_url))
    try:
        # Only now is an existing root known to be this experiment's and not the user's own.
        write_artifact_ignores(_experiment_dir(experiment))
    except OSError as exc:
        raise ArtifactRootConflictError(
            f"Cannot write the ignore files of artifact root {offered!r}: {exc}.",
            action=OperatorAction.RESTORE_TREE,
        ) from exc
    if recorded_root is None:
        _write_artifact_root_binding(experiment)
    _record_roots(experiment, roots, recorded_root, trainer=trainer_directory(experiment))
    _record_trainer_moves(experiment, loaded)
    return ClaimedLedger(
        experiment=experiment,
        storage_url=ledger.storage_url,
        artifact_root=ledger.artifact_root,
        recorded_root=offered,
        format_scan_failure=None,
        journal=ledger.journal,
        studies=MappingProxyType(loaded),
        memory_storage=optuna.storages.InMemoryStorage() if ledger.storage_url is None else None,
    )


def _binding_word(recorded_root: str | None) -> str:
    """Describe what a tree's binding records, for the refusal of a tree changed mid-claim.

    :param str | None recorded_root: The root the binding records, or ``None`` when absent.
    :return str: ``absent`` or ``recording '<root>'``.
    """
    return "absent" if recorded_root is None else f"recording {recorded_root!r}"


def _study_roots(
    loaded: Mapping[str, Sequence[optuna.Study]], experiment: Experiment, *, bound: bool
) -> list[tuple[optuna.Study, StudyRoot]]:
    """Judge every loaded study's recorded root before anything is written.

    :param Mapping[str, Sequence[optuna.Study]] loaded: Each phase's live studies.
    :param Experiment experiment: Config supplying the artifact root.
    :param bool bound: Whether the tree holds its binding.
    :raises ArtifactRootConflictError: A study publishes into another tree.
    :return list[tuple[optuna.Study, StudyRoot]]: Each study with its verdict.
    """
    return [
        (study, _check_study_artifact_root(study, experiment, bound=bound))
        for studies in loaded.values()
        for study in studies
    ]


def moved_tree_roots(
    ledger: ValidatedLedger, loaded: Mapping[str, Sequence[optuna.Study]]
) -> list[tuple[optuna.Study, StudyRoot]] | None:
    """Judge every study's recorded root when the tree's binding names another place, writing nothing.

    A confirmed prune records the move from these verdicts (:func:`record_moves`) and its
    report only reads them, so both refuse the same trees.

    :param ValidatedLedger ledger: Handle from :func:`validate_ledger`.
    :param Mapping[str, Sequence[optuna.Study]] loaded: Each phase's studies.
    :raises ArtifactRootConflictError: A study publishes into another tree.
    :return list[tuple[optuna.Study, StudyRoot]] | None: Each study with its verdict, or
        ``None`` when the tree is where its binding says or holds no binding.
    """
    if ledger.recorded_root is None or ledger.recorded_root == ledger.artifact_root:
        return None
    return _study_roots(loaded, ledger.experiment, bound=True)


def _record_roots(
    experiment: Experiment,
    roots: Sequence[tuple[optuna.Study, StudyRoot]],
    recorded_root: str | None,
    *,
    trainer: Path | None,
) -> None:
    """Record where the tree is now on studies naming no root or an earlier one, then on its binding.

    A moved tree's binding is rewritten and the move said once. The binding goes last, so an
    interrupted pass leaves it naming the earlier root and the next write repeats the pass. A
    study whose trainer directory only a known trainer directory places keeps its earlier root
    (:func:`_claim_study_artifact_root`), which the next write that knows it records.

    :param Experiment experiment: Config supplying the artifact root.
    :param Sequence[tuple[optuna.Study, StudyRoot]] roots: Live studies with their verdicts.
    :param str | None recorded_root: The root the tree's binding recorded before this write.
    :param Path | None trainer: The directory the trainer runs in, or ``None`` when the command
        does not know it.
    """
    offered = _artifact_root_identity(experiment)
    for study, verdict in roots:
        if verdict != "bound":
            _claim_study_artifact_root(study, experiment, trainer=trainer)
    if recorded_root is not None and recorded_root != offered:
        _write_artifact_root_binding(experiment)
        log.warning("%s", moved_tree_notice(recorded_root, offered))


def _record_trainer_moves(
    experiment: Experiment, loaded: Mapping[str, Sequence[optuna.Study]]
) -> None:
    """Record the current trainer directory in every study whose recorded one moved, and say so once.

    An interrupted pass leaves the remaining studies naming the moved directory, which the next
    write records in turn.

    :param Experiment experiment: The current config.
    :param Mapping[str, Sequence[optuna.Study]] loaded: Each phase's live studies.
    """
    current = trainer_directory(experiment)
    moved = [
        directory
        for studies in loaded.values()
        for study in studies
        if (directory := record_trainer_move(study, experiment)) is not None
    ]
    # A directory named anew under its own path, such as after a case-only rename, did not move.
    if moved := [directory for directory in moved if directory != current]:
        log.warning("%s", trainer_moved_notice(moved[0], experiment))


def record_moves(ledger: ValidatedLedger) -> None:
    """Record where a moved tree now is, and a moved trainer directory ``execution.cwd`` names.

    For a command that launches no trainer: with ``execution.cwd`` unset, the directory it was
    started in says nothing about where the trainer runs, so the next run's claim records that
    move instead, and a study whose trainer directory only the trainer directory places keeps
    its earlier root for that claim too (:func:`_record_roots`). The caller holds the
    experiment lock.

    :param ValidatedLedger ledger: Handle from :func:`validate_ledger`.
    :raises ArtifactRootConflictError: The tree is a copy sharing what it writes or signals
        with its standing original, or a study publishes into another tree.
    :raises StudyStorageUnavailableError: The ledger could not be read.
    """
    refuse_copy_sharing_original(ledger.experiment, ledger.recorded_root)
    repair_incomplete_journal_record(ledger)
    loaded = open_existing_studies(ledger)
    roots = moved_tree_roots(ledger, loaded)
    trainer = ledger.experiment.execution.resolved_cwd()
    if roots is not None:
        _record_roots(ledger.experiment, roots, ledger.recorded_root, trainer=trainer)
    if trainer is not None:
        _record_trainer_moves(ledger.experiment, loaded)


def open_phase_study(ledger: ClaimedLedger, phase: Phase, study_name: str) -> optuna.Study:
    """Open or create a phase's live study on a claimed ledger, bound to its artifact root.

    :param ClaimedLedger ledger: Handle from :func:`claim_ledger`.
    :param Phase phase: Phase whose sampler and search space are used.
    :param str study_name: The study the phase addresses.
    :return optuna.Study: The live study.
    :raises ArtifactRootConflictError: The study is bound to another artifact root, or holds
        trials but records no root.
    """
    storage: optuna.storages.BaseStorage
    if ledger.memory_storage is not None:
        storage = ledger.memory_storage
    else:
        assert ledger.storage_url is not None
        storage = _resolve_storage(ledger.storage_url)
    study = _build_phase_study(ledger.experiment, phase, storage, study_name)
    if (
        ledger.memory_storage is None
        and _check_study_artifact_root(study, ledger.experiment, bound=True) != "bound"
    ):
        _claim_study_artifact_root(
            study, ledger.experiment, trainer=trainer_directory(ledger.experiment)
        )
    return study


@contextmanager
def _quiet_optuna_study_creation() -> Iterator[None]:
    """Hold Optuna's logging at WARNING or above, which hides its study-creation lines.

    :return Iterator[None]: The context.
    """
    previous = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(max(previous, optuna.logging.WARNING))
    try:
        yield
    finally:
        optuna.logging.set_verbosity(previous)


def copy_studies_for_recovery(studies: Iterable[optuna.Study]) -> list[optuna.Study]:
    """Copy a phase's studies into one in-memory storage.

    :param Iterable[optuna.Study] studies: Captured studies of the phase, oldest first.
    :return list[optuna.Study]: Writable copies keeping their names, directions, user attrs and
        trial numbers.
    """
    storage = optuna.storages.InMemoryStorage()
    copies = []
    with _quiet_optuna_study_creation():
        for study in studies:
            study_id = storage.create_new_study(study.directions, study.study_name)
            mirror = optuna.Study(study.study_name, storage)
            for key, value in study.user_attrs.items():
                storage.set_study_user_attr(study_id, key, value)
            mirror.add_trials(study.get_trials(deepcopy=False))
            copies.append(mirror)
    return copies


def open_preview_study(
    experiment: Experiment, phase: Phase, *, study_name: str | None = None
) -> optuna.Study:
    """Create a fresh in-memory study for a dry run.

    :param Experiment experiment: Config supplying the direction and experiment name.
    :param Phase phase: Phase whose sampler and search space are used.
    :param str | None study_name: The study's name, defaults to the phase namespace.
    :return optuna.Study: The study.
    """
    with _quiet_optuna_study_creation():
        return _build_phase_study(
            experiment,
            phase,
            None,
            study_name or _phase_namespace(experiment.experiment, phase.name),
        )
