"""Delete trial directories that no later run, rerun, retry, recovery or selection needs.

A trial directory holds the trainer's checkpoints and can be the largest thing a sweep writes.
Once a trial is measured and cannot win, and no row of any study of its phase owes work in its
directory, the directory is dead weight: the trial keeps its recorded value and rank without it
(invariant 37). Every rule here that says a directory is still needed is the run's own, read from
the ledger rather than from the current config's schedule, which an edit after the prune can
change: an interrupted draw no finished row measured
(:func:`phasesweep.engine.study_policy._scheduled_reruns`), a failure no rerun replaced
(:func:`phasesweep.engine.state._unreplaced_attempts`), the directory a launch continues (:func:`phasesweep.engine.trial_dirs._expected_trial_dir_name`), and
the trial selection picks (:func:`phasesweep.engine.selection.rank_study`).

A confirmed prune holds the experiment lock, copies the files a reading reads into the scoring
attempt's retained evidence, then renames the directory into ``<phase>/.pruning/`` and removes it.
The rename is the commit point: before it the trial is intact, after it every reader sees its
directory gone, and the next confirmed prune finishes removing what a stopped one left there.
"""

from __future__ import annotations

import contextlib
import os
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from stat import S_ISDIR, S_ISLNK

import optuna

from phasesweep.config.composition import parent_layer
from phasesweep.config.io import load_experiment_bytes
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.artifacts import read_yaml_or_none
from phasesweep.engine.evidence import (
    _preserve_shared_measurements,
    _shared_measurements,
    _SharedMeasurement,
)
from phasesweep.engine.generation import _recorded_generation
from phasesweep.engine.ledger import read_every_phase_study, resolved_ledger_path, validate_ledger
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.optuna import _trial_count_state, _trial_run_state
from phasesweep.engine.paths import (
    _attempt_dir,
    _experiment_dir,
    _generation_record_path,
    _generation_summary_path,
    _generations_dir,
    _parse_trial_dir_name,
    _phase_dir,
    _winner_paths,
)
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.publication import _read_pointer_target, _validate_generation
from phasesweep.engine.reread import takeable_attempts
from phasesweep.engine.selection import rank_study
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    _recorded_trial_dir,
    _unreplaced_attempts,
)
from phasesweep.engine.study_policy import _scheduled_reruns
from phasesweep.engine.trial_dirs import (
    DirectoryLaunch,
    ProducingAttempt,
    _expected_trial_dir_name,
    directory_launches,
    producing_attempts,
    started_launches,
)
from phasesweep.errors import STORAGE_NULL_KEEPS_NOTHING, OperatorAction, PhaseSweepError
from phasesweep.evidence.baseline import ReadPath, read_paths, walk_directory
from phasesweep.evidence.evaluation import (
    TrialPathError,
    resolve_evidence_file,
    retained_evidence_files,
    trial_file,
)
from phasesweep.runtime.files import entry_exists, file_sha256, fsync_directory
from phasesweep.runtime.json import JsonObject, json_object

#: Where a confirmed prune moves a trial directory before removing it, inside its phase directory.
PRUNING_DIR = ".pruning"


class PruneRefusedError(PhaseSweepError):
    """The experiment's records do not say which trial directories a later run needs."""

    default_action = OperatorAction.RESTORE_TREE


@dataclass(frozen=True)
class PruneEntry:
    """One trial directory and whether prune deletes it."""

    path: Path
    #: The number of the trial that opened the directory, from its name.
    trial: int
    #: Sum of allocated bytes of the directory entries, without following symlinks.
    size: int
    #: Why the directory is kept, or ``None`` when prune deletes it.
    kept: str | None
    #: The measured state and params of the trial a deleted directory scored, for the report.
    state: str = ""
    params: Mapping[str, object] = field(default_factory=dict)
    #: Measured files the ledger records for attempts that trained here.
    recorded: tuple[_SharedMeasurement, ...] = ()
    #: The last launch here if measured, whose current and producing value files are copied.
    last_measured: DirectoryLaunch | None = None


@dataclass(frozen=True)
class PhasePrune:
    """One phase's trial directories and the leftovers of a stopped prune."""

    phase: Phase
    entries: tuple[PruneEntry, ...]
    #: Directories a stopped prune moved into ``.pruning/`` and did not remove, with sizes.
    leftovers: tuple[tuple[Path, int], ...]


@dataclass(frozen=True)
class PrunePlan:
    """What prune deletes and keeps, phase by phase."""

    phases: tuple[PhasePrune, ...]

    @property
    def deletions(self) -> list[PruneEntry]:
        """List the directories to delete, in phase and trial order.

        :return list[PruneEntry]: The entries without a reason to keep them.
        """
        return [entry for phase in self.phases for entry in phase.entries if entry.kept is None]

    @property
    def deletion_size(self) -> int:
        """Sum the measured sizes of the directories and leftovers to delete.

        :return int: The sum of their sizes.
        """
        return sum(entry.size for entry in self.deletions) + sum(
            size for phase in self.phases for _, size in phase.leftovers
        )


def _refuse_unlisted(error: OSError) -> None:
    """Refuse the prune over a directory the walk could not list.

    An unlisted directory hides its size and any link it holds into a directory prune would
    delete, so the plan cannot be trusted.

    :param OSError error: The listing failure, naming the directory.
    :raises PruneRefusedError: The directory exists and could not be listed.
    """
    if isinstance(error, FileNotFoundError):
        return
    raise PruneRefusedError(
        f"Cannot list {error.filename}: {error.strerror}.",
        remediation="Restore access to that directory, then rerun prune.",
    ) from error


def _tree_size(path: Path, links: set[Path] | None = None) -> int:
    """Sum the allocated sizes of a directory tree's entries, without following symlinks.

    :param Path path: The directory, or a leftover entry of any kind.
    :param set[Path] | None links: Collect symlinks in a kept entry during the same walk.
    :raises PruneRefusedError: A directory in the tree could not be listed.
    :return int: Allocated bytes of the tree's entries; a vanished entry counts nothing.
    """
    try:
        status = path.lstat()
    except FileNotFoundError:
        return 0
    total = status.st_blocks * 512
    # ``os.walk`` follows a link given as its top, whatever ``followlinks`` says.
    if not S_ISDIR(status.st_mode):
        if links is not None and S_ISLNK(status.st_mode):
            links.add(path)
        return total
    for root, directories, files in os.walk(path, followlinks=False, onerror=_refuse_unlisted):
        for name in (*directories, *files):
            try:
                child = Path(root) / name
                status = child.lstat()
            except FileNotFoundError:
                continue
            total += status.st_blocks * 512
            if links is not None and S_ISLNK(status.st_mode):
                links.add(child)
    return total


def _recorded_winner_directories(
    experiment: Experiment, artifact_paths: dict[str, set[ReadPath]]
) -> dict[str, str]:
    """Name every trial directory a winner record of any generation names.

    :param Experiment experiment: Config locating the generations.
    :param dict[str, set[ReadPath]] artifact_paths: Collect paths tested by published file and directory gates, by phase.
    :raises PruneRefusedError: The winner scan is incomplete or a record cannot be read.
    :raises PublicationAccessError: Publication records are unreadable as this user.
    :raises PublicationIntegrityError: A generation with a summary or published state fails validation.
    :return dict[str, str]: The generation of the first record naming each directory, by name.
    """
    generations = _generations_dir(_experiment_dir(experiment))
    pointer = _read_pointer_target(experiment)
    generation_ids = {pointer.generation_id} if pointer is not None else set()
    try:
        paths = list(_winner_paths(generations / "*"))
        with contextlib.suppress(FileNotFoundError):
            generation_ids.update(path.name for path in generations.iterdir())
        for generation in sorted(generation_ids):
            anchor = (
                pointer if pointer is not None and pointer.generation_id == generation else None
            )
            # A summary lists winners even if their files no longer appear in the scan.
            if (
                anchor is not None
                or entry_exists(_generation_summary_path(experiment, generation))
                or _recorded_generation(_generation_record_path(experiment, generation)).state
                == "published"
            ):
                published = _validate_generation(experiment, generation, anchor=anchor)
                config = load_experiment_bytes(
                    published.config_snapshot, config_dir=generations / generation
                )
                for phase in config.phases:
                    artifact_paths.setdefault(phase.name, set()).update(
                        path
                        for path in read_paths(config, phase)
                        if path.kind in {"artifact", "tree"}
                    )
    except OSError as exc:
        raise PruneRefusedError(
            f"Cannot list historical winner records under {generations}: {exc}",
            remediation="Restore access to the generation and phase directories, then rerun prune.",
        ) from exc
    named: dict[str, str] = {}
    for generation, phase_name, path in paths:
        artifact_paths.setdefault(phase_name, set())
        record = read_yaml_or_none(path)
        repeats = record.get("repeats") if isinstance(record, dict) else None
        members = repeats.get("members") if isinstance(repeats, dict) else []
        directories = [
            item.get("trial_dir") if isinstance(item, dict) else None
            for item in (record, *(members if isinstance(members, list) else [None]))
        ]
        if not all(isinstance(name, str) for name in directories):
            raise PruneRefusedError(
                f"Winner record {path} cannot be read, so prune cannot tell which trial "
                "directory it names.",
                remediation=f"Restore {path}, then rerun prune.",
            )
        for reference in directories:
            assert isinstance(reference, str)
            # ``<phase>/<name>``; a name holds its attempt, so it is unique across phases.
            named.setdefault(Path(reference).name, generation)
    return named


def _owed_work(trial: optuna.trial.FrozenTrial, unmeasured: bool, unreplaced: bool) -> str | None:
    """Say what work a row still owes in its directory, from the ledger alone, whatever config a later run uses.

    :param optuna.trial.FrozenTrial trial: A row of a study of the phase.
    :param bool unmeasured: Whether it is interrupted and no finished row measured its draw
        (:func:`phasesweep.engine.study_policy._scheduled_reruns`), so a rerun resumes there.
    :param bool unreplaced: Whether no rerun names it. Such a failure is continued in place by a
        raised target's or a sibling reading's retry, or read there again by a corrected reading
        setting; a replaced one never is, since only a cell's latest failure is retried and its
        retry continues in the same directory.
    :return str | None: The reason its directory is kept, or ``None`` when the row is finished.
    """
    state = _trial_run_state(trial)
    if state == "COMPLETE":
        return None
    if state == "INTERRUPTED":
        return (
            "INTERRUPTED: its draw is unmeasured, and a rerun resumes there" if unmeasured else None
        )
    if state == "FAIL":
        return "FAIL: a retry or a corrected reading continues there" if unreplaced else None
    if state == "RUNNING":
        return "RUNNING: its run, or the next run's recovery, settles it there"
    if state == "WAITING":
        return "WAITING: a queued rerun continues it"
    return f"{state}: not finished"


@dataclass
class _LedgerRows:
    """What the rows of every study of the configured phases say about their trial directories.

    A phase can take an attempt another phase launched, so a directory is judged by every row
    that names it, whichever phase's study holds the row; a directory's name holds its attempt,
    so names are unique across phases.
    """

    #: The producing rows by attempt ID, from the same capture.
    attempts: Mapping[str, ProducingAttempt]
    #: Why each directory is kept, by name; the first reason found stands.
    kept: dict[str, str] = field(default_factory=dict)
    #: The rows that name each directory, by name.
    rows: dict[str, list[optuna.trial.FrozenTrial]] = field(default_factory=dict)
    #: Why no directory can be judged, if a row's directory record is unusable.
    unresolved: str | None = None

    def keep(self, name: str | None, reason: str) -> None:
        """Keep a directory for a reason unless an earlier reason keeps it.

        :param str | None name: The directory's name, or ``None`` when a launch opens a fresh one.
        :param str reason: Why it is kept.
        """
        if name is not None:
            self.kept.setdefault(name, reason)


def _read_rows(
    experiment: Experiment,
    studies: Mapping[str, Sequence[optuna.Study]],
    layers: Mapping[str, JsonObject | None],
) -> _LedgerRows:
    """Collect which directories each study's rows name, owe work in, select, or could take.

    :param Experiment experiment: Current config, whose phase targets and bounds apply.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every study of each configured phase
        from one ledger capture.
    :param Mapping[str, JsonObject | None] layers: Each phase's parent layer from its parents'
        latest winners, ``None`` where a parent has none (:func:`takeable_attempts`).
    :return _LedgerRows: The producing rows, the kept directories and the rows naming each
        directory.
    """
    pairs = [(phase, study) for phase in experiment.phases for study in studies[phase.name]]
    every = [study for _, study in pairs]
    found = _LedgerRows(producing_attempts(every))
    for phase, study in pairs:
        ranking = rank_study(study, experiment, phase)
        trials = ranking.trials
        numbered = {trial.number: trial for trial in trials}
        names: dict[int, str] = {}
        taken: set[int] = set()
        for trial in trials:
            try:
                recorded = _recorded_trial_dir(trial)
            except ValueError as exc:
                found.unresolved = f"study {study.study_name!r} trial {trial.number}: {exc}"
                return found
            if recorded is not None:
                names[trial.number] = recorded.name
                found.rows.setdefault(recorded.name, []).append(trial)
                if recorded.parent.name != phase.name:
                    taken.add(trial.number)
        label = "current winner" if ranking.groups is None else "member of the winning repeat group"
        for member, _ in ranking.members:
            # A winner taken from another phase's attempt names the phase it wins.
            owner = f" of phase {phase.name!r}" if member.number in taken else ""
            found.keep(names.get(member.number), label + owner)
        for number in () if ranking.groups is None else ranking.groups.incomplete_group:
            found.keep(names.get(number), "member of an incomplete repeat group")
        unmeasured = {trial.number for trial in _scheduled_reruns(trials, None)}
        unreplaced = {trial.number for trial in _unreplaced_attempts(trials, interrupted=False)}
        for trial in trials:
            reason = _owed_work(trial, trial.number in unmeasured, trial.number in unreplaced)
            if reason is None:
                continue
            found.keep(names.get(trial.number), reason)
            try:
                continued = _expected_trial_dir_name(numbered, trial, attempts=found.attempts)
            except PhaseSweepError as exc:
                found.unresolved = f"study {study.study_name!r} trial {trial.number}: {exc}"
                return found
            found.keep(continued, reason)
    # Taking an attempt on a later run only reads it, but it can win there, and a winner needs
    # its directory.
    for attempt_id, taker in takeable_attempts(experiment, every, layers).items():
        directory = _recorded_trial_dir(found.attempts[attempt_id].trial)
        if directory is not None:
            found.keep(directory.name, f"phase {taker!r} can take its result on its next run")
    return found


def _trial_directories(phase_dir: Path) -> Iterator[tuple[Path, int]]:
    """List the entries of a phase directory that a trial's attempt could have opened.

    :param Path phase_dir: The phase directory.
    :return Iterator[tuple[Path, int]]: Entries whose name a trial directory has, in name
        order, with the number of the trial their name says opened them.
    """
    try:
        entries = sorted(phase_dir.iterdir())
    except FileNotFoundError:
        return
    for path in entries:
        try:
            _, opener, _ = _parse_trial_dir_name(path.name)
        except ValueError:
            continue
        yield path, opener


def _phase_plan(
    experiment: Experiment,
    phase: Phase,
    found: _LedgerRows,
    measurements: Mapping[str, set[_SharedMeasurement]],
    winners: Mapping[str, str],
    kept_links: set[Path],
) -> PhasePrune:
    """Judge each trial directory of one phase.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param _LedgerRows found: What every configured phase's rows say about the directories.
    :param Mapping[str, set[_SharedMeasurement]] measurements: Measured files the ledger
        records, by directory name (:func:`_shared_measurements`).
    :param Mapping[str, str] winners: Generation of a winner record naming each directory.
    :param set[Path] kept_links: Links whose targets must survive deletions in every phase.
    :return PhasePrune: The phase's entries and leftovers.
    """
    phase_dir = _phase_dir(experiment, phase.name)
    launches_by_directory = directory_launches(found.attempts)
    entries: list[PruneEntry] = []
    for path, opener in _trial_directories(phase_dir):
        name = path.name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            # This reading holds no lock, so a confirmed prune may remove an entry it listed.
            continue
        rows = found.rows.get(name, [])
        if S_ISLNK(mode):
            kept: str | None = "a symlink, which prune never follows"
        elif name in found.kept:
            kept = found.kept[name]
        elif name in winners:
            kept = f"winner in generation {winners[name]}"
        elif found.unresolved is not None:
            kept = f"a trial's directory record is unusable ({found.unresolved})"
        elif not rows:
            kept = "no trial in the ledger names it"
        elif not S_ISDIR(mode):
            kept = "not a directory"
        else:
            kept = None
        size = _tree_size(path, kept_links if kept is not None else None)
        if kept is not None:
            entries.append(PruneEntry(path, opener, size, kept))
            continue
        complete = [row for row in rows if row.state == optuna.trial.TrialState.COMPLETE]
        shown = complete[-1] if complete else rows[-1]
        # Only the last attempt that trained here still owns its files; an earlier measured
        # attempt's files were saved in its records before the later one launched.
        launches = started_launches(launches_by_directory.get(name, ()))
        last = launches[-1] if launches else None
        measured = {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in complete}
        entries.append(
            PruneEntry(
                path,
                opener,
                size,
                None,
                state=_trial_count_state(shown, experiment),
                params=dict(shown.params),
                recorded=tuple(
                    sorted(
                        measurements.get(name, ()), key=lambda item: (item.attempt_id, item.path)
                    )
                ),
                last_measured=last if last is not None and last.attempt_id in measured else None,
            )
        )
    pruning = phase_dir / PRUNING_DIR
    leftovers: tuple[tuple[Path, int], ...] = ()
    # Absent, or removed by a confirmed prune that finished since this reading began.
    with contextlib.suppress(FileNotFoundError):
        if not S_ISDIR(pruning.lstat().st_mode):
            # A confirmed prune renames into it and removes what it holds: through a link that
            # would be another directory's entries.
            raise PruneRefusedError(
                f"{pruning} is not a directory, and prune moves each trial directory into a "
                "directory of that name before removing it.",
                remediation=f"Move {pruning} away, then rerun prune.",
            )
        staged: list[tuple[Path, int]] = []
        for path in sorted(pruning.iterdir()):
            # The recorded names already passed the trial-directory parser. An interrupted
            # prune leaves a directory whose live path was removed by the rename.
            if (
                path.name not in found.rows
                or not S_ISDIR(path.lstat().st_mode)
                or entry_exists(phase_dir / path.name)
            ):
                raise PruneRefusedError(
                    f"Prune found an unrecognized staging entry at {path}.",
                    remediation=f"Move {path} away, then rerun prune.",
                )
            staged.append((path, _tree_size(path)))
        leftovers = tuple(staged)
    return PhasePrune(phase, tuple(sorted(entries, key=lambda entry: entry.trial)), leftovers)


def _parent_layers(experiment: Experiment) -> dict[str, JsonObject | None]:
    """Return the parent layer each phase's next run starts from, as far as the winners say.

    :param Experiment experiment: Current config.
    :return dict[str, JsonObject | None]: Each phase's layer from its parents' latest winners,
        ``None`` where a parent has no winner yet.
    """
    from phasesweep.engine.publication import _resolve_publication_pointer
    from phasesweep.engine.read import _latest_parent_overrides

    winners = _latest_parent_overrides(experiment, _resolve_publication_pointer(experiment), None)
    return {
        phase.name: (
            json_object(parent_layer(phase, winners))
            if all(parent in winners for parent in phase.inherits)
            else None
        )
        for phase in experiment.phases
    }


def plan_prune(experiment: Experiment) -> PrunePlan:
    """Judge every trial directory of every configured phase from one lock-free ledger capture, writing nothing.

    :param Experiment experiment: Current config.
    :raises PruneRefusedError: The experiment keeps no ledger, the historical winner scan cannot
        complete, or a phase's ``.pruning`` is not a directory.
    :raises StudyStorageUnavailableError: The ledger could not be read completely.
    :return PrunePlan: Every phase's entries and leftovers.
    """
    if not experiment.persistent:
        raise PruneRefusedError(
            f"storage: null keeps no ledger ({STORAGE_NULL_KEEPS_NOTHING}), so prune cannot tell "
            "which trial directories a later run needs.",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                "Delete by hand the directories of trials that did not win; a `--from-phase` "
                "run reads each published winner's."
            ),
        )
    ledger = validate_ledger(experiment)
    studies = read_every_phase_study(ledger, [phase.name for phase in experiment.phases])
    artifact_paths = {
        phase.name: {
            path for path in read_paths(experiment, phase) if path.kind in {"artifact", "tree"}
        }
        for phase in experiment.phases
    }
    winners = _recorded_winner_directories(experiment, artifact_paths)
    found = _read_rows(experiment, studies, _parent_layers(experiment))
    measurements = _shared_measurements([s for every in studies.values() for s in every])
    kept_links: set[Path] = set()
    plan = PrunePlan(
        tuple(
            _phase_plan(experiment, phase, found, measurements, winners, kept_links)
            for phase in experiment.phases
        )
    )
    journal = resolved_ledger_path(experiment)
    removed = {entry.path.resolve() for entry in plan.deletions}
    removed.update(path.resolve() for phase in plan.phases for path, _ in phase.leftovers)
    if journal is not None and any(path in removed for path in (journal, *journal.parents)):
        raise PruneRefusedError(
            f"Prune would remove the study journal {journal}.",
            remediation="Keep the journal outside directories that prune removes.",
        )
    if not removed:
        return plan
    kept = {
        phase.phase.name: [entry.path for entry in phase.entries if entry.kept is not None]
        for phase in plan.phases
    }
    # A phase no config or winner record names any more, such as one removed before it
    # published, still has its trial directories on disk.
    with contextlib.suppress(FileNotFoundError):
        for entry in _experiment_dir(experiment).iterdir():
            if entry.is_dir() and not entry.is_symlink():
                artifact_paths.setdefault(entry.name, set())
    inspected_trees: set[Path] = set()
    for phase_name, readers in artifact_paths.items():
        if phase_name not in kept:
            # Removing a phase from the config leaves its trial directories on disk.
            kept[phase_name] = [
                path for path, _ in _trial_directories(_phase_dir(experiment, phase_name))
            ]
            for directory in kept[phase_name]:
                _tree_size(directory, kept_links)
        for directory in kept[phase_name]:
            for reader in readers:
                path = directory / reader.relative
                kept_links.add(path)
                if reader.kind != "tree" or path.is_symlink() or not path.is_dir():
                    continue
                tree = path.resolve()
                # The size scan skips linked directories. Only visit an externally reached
                # gate tree, and use the gate's own rule for which file links contribute.
                if tree in inspected_trees or (
                    not directory.is_symlink() and tree == directory.resolve() / reader.relative
                ):
                    continue
                walk_directory(tree, file_links=kept_links)
                inspected_trees.add(tree)
    # An intermediate symlink can itself be inside a deletion, even when the final
    # checkpoint is elsewhere. Inspect the links, without walking any linked directory.
    pending = {path: path for path in kept_links}
    inspected: set[Path] = set()
    while pending:
        target, origin = pending.popitem()
        if target in inspected or not target.exists():
            continue
        inspected.add(target)
        for component in (target, *target.parents):
            location = component.parent.resolve() / component.name
            if location in removed:
                raise PruneRefusedError(
                    f"A kept symlink used by {origin} depends on {location}, which prune would remove.",
                    remediation="Move the linked artifact outside the deletion and update the link.",
                )
            if location.is_symlink():
                pending.setdefault(location.parent / location.readlink(), origin)
    return plan


def _remove_tree(path: Path) -> None:
    """Remove a directory tree without following links.

    :param Path path: Directory tree to remove.
    """
    shutil.rmtree(path)


def _retain_results(
    experiment: Experiment,
    phase: Phase,
    entry: PruneEntry,
    producing_config: Callable[[str], Experiment],
) -> None:
    """Copy into the attempts' retained evidence what a later reading reads from a directory.

    :param Experiment experiment: Current config, whose readers name the files.
    :param Phase phase: The phase, whose gates name files too.
    :param PruneEntry entry: A directory to delete.
    :param Callable[[str], Experiment] producing_config: This prune's cached loader of a
        generation's config.
    :raises PhaseSweepError: A file the last attempt's reading reads could not be kept.
    :raises OSError: A file could not be read or copied.
    """
    _preserve_shared_measurements(entry.path, entry.recorded)
    launch = entry.last_measured
    if launch is None:
        return
    producing = producing_config(launch.generation)
    attempt_dir = _attempt_dir(entry.path.parent, launch.attempt_id)
    # Gates that test artifacts without reading a value from them stay with the directory. Any
    # configured phase can hold or take the attempt, and read it under its own gates.
    paths = read_paths(producing, producing.phase(phase.name)).union(
        *(read_paths(experiment, reader) for reader in experiment.phases)
    )
    values = {path.relative for path in paths if path.kind == "value"}
    for relative in sorted(values):
        try:
            source = trial_file(entry.path, attempt_dir, relative)
        except TrialPathError:
            continue
        if not source.is_file():
            continue
        digest = file_sha256(source)
        # A reader takes the one copy a path has, so another retained copy wins.
        if retained_evidence_files(attempt_dir, relative).keys() - {digest}:
            # The retained version is authoritative only while it is readable and intact.
            resolve_evidence_file(entry.path, attempt_dir, relative)
            continue
        measurement = _SharedMeasurement(launch.attempt_id, relative, digest, source.stat().st_size)
        _preserve_shared_measurements(entry.path, [measurement])
        if digest not in retained_evidence_files(attempt_dir, relative):
            raise PruneRefusedError(
                f"{source} changed while prune copied it, so trial {entry.trial}'s directory "
                "was kept.",
                action=OperatorAction.RETRY,
            )


def prune_trial_directories(
    experiment: Experiment,
    *,
    planned: Callable[[PrunePlan], None],
    deleted: Callable[[Path, int], None],
) -> PrunePlan:
    """Delete the directories :func:`plan_prune` finds again under the experiment lock.

    :param Experiment experiment: Current config.
    :param Callable[[PrunePlan], None] planned: Told the plan before anything is deleted.
    :param Callable[[Path, int], None] deleted: Told each removed path and its size, as it goes.
    :raises ExperimentLockBusyError: Another operation holds the experiment's lock.
    :raises PruneRefusedError: The plan cannot be computed, or a file could not be copied.
    :raises StudyStorageUnavailableError: The ledger could not be read completely.
    :return PrunePlan: The plan that was carried out.
    """
    with _experiment_lock(experiment):
        plan = plan_prune(experiment)
        planned(plan)
        for phase in plan.phases:
            for path, size in phase.leftovers:
                _remove_tree(path)
                deleted(path, size)
        producing_config = cache(partial(_load_generation_experiment, _experiment_dir(experiment)))
        for phase in plan.phases:
            pruning = _phase_dir(experiment, phase.phase.name) / PRUNING_DIR
            for entry in phase.entries:
                if entry.kept is not None:
                    continue
                _retain_results(experiment, phase.phase, entry, producing_config)
                pruning.mkdir(exist_ok=True)
                moved = pruning / entry.path.name
                entry.path.rename(moved)
                fsync_directory(entry.path.parent)
                fsync_directory(pruning)
                _remove_tree(moved)
                deleted(entry.path, entry.size)
            # Only an empty one goes: a leftover that could not be removed stays for the next pass.
            with contextlib.suppress(FileNotFoundError, OSError):
                pruning.rmdir()
    return plan
