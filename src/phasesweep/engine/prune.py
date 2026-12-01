"""Delete trial directories that no later run, rerun, retry, recovery or selection needs.

A trial directory holds the trainer's checkpoints and can be the largest thing a sweep writes.
Once a trial is measured and cannot win, and no row of any study of its phase owes work in its
directory, the directory is dead weight: the trial keeps its recorded value and rank without it
(invariant 37). Every rule here that says a directory is still needed is the run's own, read from
the ledger rather than from the current config's schedule, which an edit after the prune can
change: an interrupted draw no finished row measured
(:func:`phasesweep.engine.study_policy._rerun_sources`), a failure no rerun replaced
(:func:`phasesweep.engine.state._unreplaced_attempts`), the directory a launch continues (:func:`phasesweep.engine.trial_dirs._expected_trial_dir_name`), and
the trial selection picks (:func:`phasesweep.engine.selection.select_winner`).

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
from pathlib import Path
from stat import S_ISDIR, S_ISLNK

import optuna

from phasesweep.config.common import is_sha256_hex
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.artifacts import read_yaml_or_none
from phasesweep.engine.evidence import (
    _preserve_shared_measurements,
    _shared_measurements,
    _SharedMeasurement,
)
from phasesweep.engine.ledger import read_every_phase_study, validate_ledger
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.optuna import _trial_count_state, _trial_run_state
from phasesweep.engine.paths import (
    _attempt_dir,
    _experiment_dir,
    _generations_dir,
    _phase_dir,
    _valid_trial_dir_name,
)
from phasesweep.engine.repeats import evidence_members, repeat_axis
from phasesweep.engine.selection import NoFeasibleTrialError, _rank_groups, select_winner
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    WINNER_FILENAME,
    _recorded_trial_dir,
    _unreplaced_attempts,
)
from phasesweep.engine.study_policy import _rerun_sources
from phasesweep.engine.trial_dirs import (
    ProducingAttempt,
    _expected_trial_dir_name,
    directory_launches,
    producing_attempts,
)
from phasesweep.errors import STORAGE_NULL_KEEPS_NOTHING, OperatorAction, PhaseSweepError
from phasesweep.evidence.baseline import read_paths
from phasesweep.evidence.evaluation import (
    TrialPathError,
    retained_evidence_dir,
    retained_evidence_file,
    trial_file,
)
from phasesweep.runtime.files import file_sha256, fsync_directory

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
    #: Bytes the directory takes on disk, counted without following links.
    size: int
    #: Why the directory is kept, or ``None`` when prune deletes it.
    kept: str | None
    #: The measured state and params of the trial a deleted directory scored, for the report.
    state: str = ""
    params: Mapping[str, object] = field(default_factory=dict)
    #: Measured files the ledger records for attempts that trained here.
    recorded: tuple[_SharedMeasurement, ...] = ()
    #: The attempt that trained here last when it is a measured one, whose files a reading
    #: reads now are copied too.
    last_measured: str | None = None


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
    def freed(self) -> int:
        """Count the bytes deleting every directory and leftover frees.

        :return int: The sum of their sizes.
        """
        return sum(entry.size for entry in self.deletions) + sum(
            size for phase in self.phases for _, size in phase.leftovers
        )


def _tree_size(path: Path) -> int:
    """Measure the disk a directory tree takes, without following links.

    :param Path path: The directory, or a leftover entry of any kind.
    :return int: Allocated bytes of the tree's entries; a vanished entry counts nothing.
    """
    try:
        status = path.lstat()
    except FileNotFoundError:
        return 0
    total = status.st_blocks * 512
    # ``os.walk`` follows a link given as its top, whatever ``followlinks`` says.
    if not S_ISDIR(status.st_mode):
        return total
    for root, directories, files in os.walk(path, followlinks=False):
        for name in (*directories, *files):
            try:
                total += (Path(root) / name).lstat().st_blocks * 512
            except FileNotFoundError:
                continue
    return total


def _recorded_winner_directories(experiment: Experiment) -> dict[str, str]:
    """Name every trial directory a winner record of any generation names.

    :param Experiment experiment: Config locating the generations.
    :raises PruneRefusedError: A winner record cannot be read, so the directories it names are
        unknown.
    :return dict[str, str]: The generation of the first record naming each directory, by name.
    """
    named: dict[str, str] = {}
    for path in sorted(
        _generations_dir(_experiment_dir(experiment)).glob(f"*/phases/*/{WINNER_FILENAME}")
    ):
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
        generation = path.parents[2].name
        for name in directories:
            assert isinstance(name, str)
            named.setdefault(name, generation)
    return named


def _owed_work(trial: optuna.trial.FrozenTrial, unmeasured: bool, unreplaced: bool) -> str | None:
    """Say what work a row still owes in its directory, whatever config a later run uses.

    Both facts come from the ledger alone, never from the current schedule: what a run schedules
    turns on settings (``n_trials``, timeouts, ``allow_incomplete_on_timeout``, reading settings)
    the user can change after a prune, and a later run continues in place whatever any of them
    allows.

    :param optuna.trial.FrozenTrial trial: A row of a study of the phase.
    :param bool unmeasured: Whether it is interrupted and no finished row measured its draw
        (:func:`phasesweep.engine.study_policy._rerun_sources`), so a rerun resumes there.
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
class _PhaseRows:
    """What the rows of every study of one phase say about its trial directories."""

    #: Why each directory is kept, by name; the first reason found stands.
    kept: dict[str, str] = field(default_factory=dict)
    #: The rows that name each directory, by name.
    rows: dict[str, list[optuna.trial.FrozenTrial]] = field(default_factory=dict)
    #: Why no directory of the phase can be judged, if a row's directory record is unusable.
    unresolved: str | None = None

    def keep(self, name: str | None, reason: str) -> None:
        """Keep a directory for a reason unless an earlier reason keeps it.

        :param str | None name: The directory's name, or ``None`` when a launch opens a fresh one.
        :param str reason: Why it is kept.
        """
        if name is not None:
            self.kept.setdefault(name, reason)


def _read_rows(experiment: Experiment, phase: Phase, studies: Sequence[optuna.Study]) -> _PhaseRows:
    """Collect which directories each study's rows name, owe work in, or select.

    :param Experiment experiment: Current config, whose phase target and bounds apply.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the phase from one ledger capture.
    :return _PhaseRows: The kept directories and the rows naming each directory.
    """
    found = _PhaseRows()
    attempts: Mapping[str, ProducingAttempt] = producing_attempts(studies)
    axis = repeat_axis(phase)
    for study in studies:
        trials = study.get_trials(deepcopy=False)
        numbered = {trial.number: trial for trial in trials}
        names: dict[int, str] = {}
        for trial in trials:
            try:
                recorded = _recorded_trial_dir(trial)
            except ValueError as exc:
                found.unresolved = f"study {study.study_name!r} trial {trial.number}: {exc}"
                return found
            if recorded is not None:
                names[trial.number] = recorded.name
                found.rows.setdefault(recorded.name, []).append(trial)
        try:
            selected = select_winner(
                study, experiment, phase_name=phase.name, repeats=axis, emit_advisories=False
            )
        except NoFeasibleTrialError:
            selected = None
        if selected is not None:
            label = "current winner" if axis is None else "member of the winning repeat group"
            for member in evidence_members(selected):
                found.keep(member.trial_dir, label)
        if axis is not None:
            for number in _rank_groups(trials, experiment, axis).incomplete_group:
                found.keep(names.get(number), "member of an incomplete repeat group")
        unmeasured = {trial.number for trial in _rerun_sources(trials)}
        unreplaced = {trial.number for trial in _unreplaced_attempts(trials, interrupted=False)}
        for trial in trials:
            reason = _owed_work(trial, trial.number in unmeasured, trial.number in unreplaced)
            if reason is None:
                continue
            found.keep(names.get(trial.number), reason)
            try:
                continued = _expected_trial_dir_name(numbered, trial, attempts=attempts)
            except PhaseSweepError as exc:
                found.unresolved = f"study {study.study_name!r} trial {trial.number}: {exc}"
                return found
            found.keep(continued, reason)
    return found


def _last_measured_attempt(
    name: str, rows: Sequence[optuna.trial.FrozenTrial], attempts: Mapping[str, ProducingAttempt]
) -> str | None:
    """Return the attempt that trained last in a directory, when a row measured it.

    Only the last attempt's files are still its own; an earlier measured attempt's files were
    saved in its records before the later one launched, if their bytes still matched.

    :param str name: The directory's name.
    :param Sequence[optuna.trial.FrozenTrial] rows: The rows naming it.
    :param Mapping[str, ProducingAttempt] attempts: Producing rows of the phase.
    :return str | None: That attempt's ID, or ``None``.
    """
    launches = sorted(
        (
            item
            for item in directory_launches(attempts, directory=Path(name)).get(name, ())
            if item.may_have_started
        ),
        key=lambda item: item.order,
    )
    measured = {
        row.user_attrs.get(ATTEMPT_ID_ATTR)
        for row in rows
        if row.state == optuna.trial.TrialState.COMPLETE
    }
    if launches and launches[-1].attempt_id in measured:
        return launches[-1].attempt_id
    return None


def _trial_directories(phase_dir: Path) -> Iterator[Path]:
    """List the entries of a phase directory that a trial's attempt could have opened.

    :param Path phase_dir: The phase directory.
    :return Iterator[Path]: Entries whose name a trial directory has, in name order.
    """
    try:
        entries = sorted(phase_dir.iterdir())
    except FileNotFoundError:
        return
    for path in entries:
        try:
            _valid_trial_dir_name(path.name, label="trial directory")
        except ValueError:
            continue
        yield path


def _phase_plan(
    experiment: Experiment,
    phase: Phase,
    studies: Sequence[optuna.Study],
    winners: Mapping[str, str],
) -> PhasePrune:
    """Judge each trial directory of one phase.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the phase from one ledger capture.
    :param Mapping[str, str] winners: Generation of a winner record naming each directory.
    :return PhasePrune: The phase's entries and leftovers.
    """
    phase_dir = _phase_dir(experiment, phase.name)
    found = _read_rows(experiment, phase, studies)
    attempts = producing_attempts(studies)
    measurements = _shared_measurements(studies)
    entries: list[PruneEntry] = []
    for path in _trial_directories(phase_dir):
        name = path.name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            # This reading holds no lock, so a confirmed prune may remove an entry it listed.
            continue
        size = _tree_size(path)
        opener = int(name.removeprefix("trial_").partition("__")[0])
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
        if kept is not None:
            entries.append(PruneEntry(path, opener, size, kept))
            continue
        complete = [row for row in rows if row.state == optuna.trial.TrialState.COMPLETE]
        shown = complete[-1] if complete else rows[-1]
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
                last_measured=_last_measured_attempt(name, rows, attempts),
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
        leftovers = tuple((path, _tree_size(path)) for path in sorted(pruning.iterdir()))
    return PhasePrune(phase, tuple(sorted(entries, key=lambda entry: entry.trial)), leftovers)


def plan_prune(experiment: Experiment) -> PrunePlan:
    """Judge every trial directory of every configured phase from one ledger capture.

    Reads without the experiment lock, as ``status`` does, and writes nothing.

    :param Experiment experiment: Current config.
    :raises PruneRefusedError: The experiment keeps no ledger, a winner record is unreadable, or a
        phase's ``.pruning`` is not a directory.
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
    winners = _recorded_winner_directories(experiment)
    return PrunePlan(
        tuple(
            _phase_plan(experiment, phase, studies[phase.name], winners)
            for phase in experiment.phases
        )
    )


def _remove_tree(path: Path) -> None:
    """Remove a directory tree, or a single entry, without following links.

    :param Path path: Entry to remove.
    """
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _retain_results(experiment: Experiment, phase: Phase, entry: PruneEntry) -> None:
    """Copy into the attempts' retained evidence what a later reading reads from a directory.

    Each measured attempt's recorded objective and constraint files are kept when their bytes
    still match the record. The last attempt, when measured, also keeps every file the current
    metric, constraints, observations and JSON gates read, unless it already keeps another copy
    of that path, since a reader takes the one copy a path has.

    :param Experiment experiment: Current config, whose readers name the files.
    :param Phase phase: The phase, whose gates name files too.
    :param PruneEntry entry: A directory to delete.
    :raises PhaseSweepError: A file the last attempt's reading reads could not be kept.
    :raises OSError: A file could not be read or copied.
    """
    _preserve_shared_measurements(entry.path, entry.recorded)
    if entry.last_measured is None:
        return
    attempt_dir = _attempt_dir(entry.path.parent, entry.last_measured)
    # Gates that test artifacts without reading a value from them stay with the directory.
    values = {path.relative for path in read_paths(experiment, phase) if path.kind == "value"}
    for relative in sorted(values):
        try:
            source = trial_file(entry.path, attempt_dir, relative)
        except TrialPathError:
            continue
        if not source.is_file():
            continue
        digest = file_sha256(source)
        try:
            entries = retained_evidence_dir(attempt_dir, relative).iterdir()
            held = {item.name for item in entries if is_sha256_hex(item.name)}
        except FileNotFoundError:
            held = set()
        if held - {digest}:
            continue
        measurement = _SharedMeasurement(
            entry.last_measured, relative, digest, source.stat().st_size
        )
        _preserve_shared_measurements(entry.path, [measurement])
        if retained_evidence_file(attempt_dir, relative, digest=digest) is None:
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
    """Delete the directories :func:`plan_prune` finds, under the experiment lock.

    The plan is computed again under the lock. Leftovers of a stopped prune go first. Each
    directory's files are copied before it is renamed into ``.pruning/``, and only then removed.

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
        for phase in plan.phases:
            pruning = _phase_dir(experiment, phase.phase.name) / PRUNING_DIR
            for entry in phase.entries:
                if entry.kept is not None:
                    continue
                _retain_results(experiment, phase.phase, entry)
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
