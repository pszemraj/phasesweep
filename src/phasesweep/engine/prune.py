"""Delete trial directories that no later run, rerun, retry, recovery or selection needs.

A trial directory holds the trainer's checkpoints and can be the largest thing a sweep writes.
Once a trial is measured and cannot win, and no row of any study owes work in its directory, the
directory is dead weight: the trial keeps its recorded value and rank without it (invariant 37).
A child phase can hold a row its parent trained, whose directory stays under the parent, so every
phase's reasons to keep a directory are gathered, by ``<phase>/<name>``, before any phase's
directories are judged. Every rule here that says a directory is still needed is the run's own,
read from the ledger rather than from the current config's schedule, which an edit after the
prune can change: an interrupted draw no finished row measured
(:func:`phasesweep.engine.study_policy._scheduled_reruns`), a failure no rerun replaced
(:func:`phasesweep.engine.state._unreplaced_attempts`), the directories a launch can continue (:func:`phasesweep.engine.trial_dirs.resumable_directories`), and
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
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from stat import S_ISDIR, S_ISLNK
from typing import NamedTuple

import optuna
from pydantic import ValidationError

from phasesweep.config.io import describe_validation_error, load_experiment_bytes
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.adoption_plan import addressed_adoption
from phasesweep.engine.artifact_roots import refuse_copy_sharing_original
from phasesweep.engine.artifacts import read_yaml_or_none
from phasesweep.engine.bounds import selection_bounds
from phasesweep.engine.cleanup import project_stale_trials, unread_result_refusal
from phasesweep.engine.errors import PublicationIntegrityError, StudyFingerprintMismatchError
from phasesweep.engine.evidence import (
    _preserve_attempt_files,
    _preserve_shared_measurements,
    _shared_measurements,
    _SharedFiles,
    _SharedMeasurement,
)
from phasesweep.engine.fingerprints import (
    _recorded_inheritance,
    format_changed_keys,
    phase_study_name,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
)
from phasesweep.engine.generation import _recorded_generation
from phasesweep.engine.ledger import (
    moved_tree_roots,
    read_every_phase_study,
    record_moves,
    resolved_ledger_path,
    validate_ledger,
)
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.optuna import _trial_count_state, _trial_run_state, taken_rows
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_record_path,
    _generation_reproducibility_path,
    _generation_summary_path,
    _generations_dir,
    _parse_trial_dir_name,
    _phase_dir,
    _reference_phase,
    _trial_dir_reference,
    _winner_paths,
)
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.publication import (
    _read_pointer_target,
    _validate_generation,
    winner_trial_dirs,
)
from phasesweep.engine.read import (
    _identity_judge,
    _read_generation_selection,
    addressed_study_names,
)
from phasesweep.engine.selection import StudyRanking, rank_study
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    _finished_trials,
    _recorded_identity,
    _recorded_trial_dir,
    _unreplaced_attempts,
)
from phasesweep.engine.study_policy import (
    _accepted_trial_target,
    _scheduled_reruns,
    validate_adopted_environment,
)
from phasesweep.engine.trial_dirs import (
    DirectoryLaunch,
    ProducingAttempt,
    directory_launches,
    next_launch_after,
    producing_attempts,
    resumable_directories,
    started_launches,
)
from phasesweep.errors import STORAGE_NULL_KEEPS_NOTHING, OperatorAction, PhaseSweepError
from phasesweep.evidence.baseline import (
    EvidenceBaseline,
    ReadPath,
    read_paths,
    trial_read_paths,
    walk_directory,
)
from phasesweep.runtime.files import entry_exists, fsync_directory
from phasesweep.runtime.json import json_text
from phasesweep.runtime.terminal import plural

#: Where a confirmed prune moves a trial directory before removing it, inside its phase directory.
PRUNING_DIR = ".pruning"


class PruneRefusedError(PhaseSweepError):
    """The experiment's records do not say which trial directories a later run needs."""

    default_action = OperatorAction.RESTORE_TREE


class PruneReadingChangedError(PruneRefusedError):
    """Only the next run of the config says which finished trials it reads, and how.

    The config reads them differently from the reading that scored them, or a parent winner that
    run selects first chooses the study a phase reads. Its step is to run the config first, so the
    CLI follows it with the exact run command.
    """


class MeasuredLaunch(NamedTuple):
    """A measured attempt that trained in a directory prune deletes, and what it read there."""

    launch: DirectoryLaunch
    #: What the next launch in the directory recorded, which decides which files are still the
    #: attempt's (:func:`phasesweep.engine.trial_dirs.next_launch_after`).
    next_launch: EvidenceBaseline | str | None
    #: Value files a reading of the phase reads: those of every saved config, whose observations
    #: no ledger record names, and those of the JSON gates the attempt passed in recorded studies.
    read_values: frozenset[str]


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
    #: That trial's number, which differs from ``trial`` after a rerun in the directory.
    scored: int | None = None
    #: Measured files the ledger records for attempts that trained here.
    recorded: tuple[_SharedMeasurement, ...] = ()
    #: The measured launches here in launch order, whose value files are copied.
    measured: tuple[MeasuredLaunch, ...] = ()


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


def _tree_size(path: Path, links: set[Path] | None = None, *, trial_root: bool = False) -> int:
    """Sum the allocated sizes of a directory tree's entries, skipping nested symlinks.

    A file hard-linked under several names in the tree occupies its blocks once, so it counts once.

    :param Path path: The directory, or a leftover entry of any kind.
    :param set[Path] | None links: Collect symlinks in a kept entry during the same walk.
    :param bool trial_root: Inspect a ledger-owned directory even if its root was moved
        behind a symlink, defaults to False.
    :raises PruneRefusedError: A directory in the tree could not be listed.
    :return int: Allocated bytes of the tree's distinct inodes; a vanished entry counts nothing.
    """
    try:
        status = path.lstat()
    except FileNotFoundError:
        return 0
    total = status.st_blocks * 512
    seen = {(status.st_dev, status.st_ino)}
    if not S_ISDIR(status.st_mode):
        if links is not None and S_ISLNK(status.st_mode):
            links.add(path)
        # os.walk follows the top link regardless of followlinks.
        if not (trial_root and S_ISLNK(status.st_mode) and path.is_dir()):
            return total
    for root, directories, files in os.walk(path, followlinks=False, onerror=_refuse_unlisted):
        for name in (*directories, *files):
            try:
                child = Path(root) / name
                status = child.lstat()
            except FileNotFoundError:
                continue
            if (status.st_dev, status.st_ino) not in seen:
                seen.add((status.st_dev, status.st_ino))
                total += status.st_blocks * 512
            if links is not None and S_ISLNK(status.st_mode):
                links.add(child)
    return total


def _recorded_winner_directories(
    experiment: Experiment, configs: list[Experiment]
) -> dict[str, str]:
    """Name every trial directory a winner record of any generation names.

    :param Experiment experiment: Config locating the generations.
    :param list[Experiment] configs: Collect generation configs, including interrupted readings.
    :raises PruneRefusedError: The winner scan is incomplete, a record cannot be read, an earlier
        generation with a summary or published state fails validation, or a generation's config
        snapshot does not validate as this version's config.
    :raises PublicationAccessError: Publication records are unreadable as this user.
    :raises PublicationIntegrityError: The last-success pointer's generation fails validation.
    :return dict[str, str]: The generation of the first record naming each directory, by its
        ``<phase>/<name>`` reference (:func:`phasesweep.engine.paths._trial_dir_reference`).
    """
    root = _experiment_dir(experiment)
    generations = _generations_dir(root)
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
                try:
                    published = _validate_generation(experiment, generation, anchor=anchor)
                except PublicationIntegrityError as exc:
                    if anchor is not None:
                        raise
                    # Re-reads of the trials this generation ran load its config snapshot and
                    # reproducibility record; only its publication records name winners.
                    raise PruneRefusedError(
                        str(exc),
                        remediation=(
                            "Restore it, or move summary.yaml, generation.yaml and phases/ out of "
                            f"{generations / generation}, keeping config.snapshot.yaml and "
                            "reproducibility.json, and rerun prune; trial directories only its "
                            "winners named become deletable."
                        ),
                    ) from exc
                try:
                    config = load_experiment_bytes(
                        published.config_snapshot, config_dir=root.parent.parent
                    )
                except ValidationError as exc:
                    raise PruneRefusedError(
                        f"Generation {generation!r} config snapshot does not load as this "
                        f"phasesweep's config:\n{describe_validation_error(exc, hints=False)}",
                        remediation=(
                            "Run prune with the phasesweep version recorded in "
                            f"{_generation_record_path(experiment, generation)}."
                        ),
                    ) from exc
                configs.append(config)
            elif entry_exists(_generation_reproducibility_path(root, generation)):
                # A reading can commit trials before it saves a single winner.
                configs.append(_load_generation_experiment(root, generation))
    except OSError as exc:
        raise PruneRefusedError(
            f"Cannot list historical winner records under {generations}: {exc}",
            remediation="Restore access to the generation and phase directories, then rerun prune.",
        ) from exc
    named: dict[str, str] = {}
    for generation, _, path in paths:
        try:
            directories = winner_trial_dirs(read_yaml_or_none(path))
        except ValueError as exc:
            raise PruneRefusedError(
                f"Winner record {path} cannot be read, so prune cannot tell which trial "
                f"directory it names ({exc}).",
                remediation=(
                    "Restore it, or move it out of the experiment directory and rerun prune; "
                    "trial directories only it named become deletable."
                ),
            ) from exc
        for reference in directories:
            named.setdefault(reference, generation)
    return named


def _owed_work(trial: optuna.trial.FrozenTrial, unmeasured: bool, unreplaced: bool) -> str | None:
    """Say what work a row still owes in its directory, from the ledger alone, whatever config a later run uses.

    :param optuna.trial.FrozenTrial trial: A row of a study of the phase.
    :param bool unmeasured: Whether it is interrupted and no finished row measured its draw
        (:func:`phasesweep.engine.study_policy._scheduled_reruns`), so its rerun uses that directory.
    :param bool unreplaced: Whether no rerun names it. Such a failure is continued in place by a
        raised target's or a sibling reading's retry, or read there again by a corrected reading
        setting. Only a cell's latest failure is retried, and the directory its retry continues can
        be an earlier attempt's (:func:`phasesweep.engine.trial_dirs.resumable_directories`).
    :return str | None: The reason its directory is kept, or ``None`` when the row is finished.
    """
    state = _trial_run_state(trial)
    if state == "COMPLETE":
        return None
    if state == "INTERRUPTED":
        return (
            "INTERRUPTED: its draw is unmeasured, and its rerun uses this directory"
            if unmeasured
            else None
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
    """What the rows of every study of one phase say about the trial directories they name.

    Directories are named by their ``<phase>/<name>`` reference
    (:func:`phasesweep.engine.paths._trial_dir_reference`): a row the phase took from its parent's
    winner names a directory under the parent.
    """

    #: The phase's producing rows by attempt ID, from the same capture.
    attempts: Mapping[str, ProducingAttempt]
    #: Why each directory is kept, by reference; the first reason found stands.
    kept: dict[str, str] = field(default_factory=dict)
    #: The rows that name each directory, by reference.
    rows: dict[str, list[optuna.trial.FrozenTrial]] = field(default_factory=dict)
    #: Why no directory of the phase can be judged, if a row's directory record is unusable.
    unresolved: str | None = None

    def record(self, trial: optuna.trial.FrozenTrial) -> str | None:
        """Index a trial under its original directory, which may belong to a parent.

        :param optuna.trial.FrozenTrial trial: A row of this phase's study.
        :raises ValueError: The recorded directory is unusable.
        :return str | None: Its directory reference, or None for a row with no directory.
        """
        directory = _recorded_trial_dir(trial)
        if directory is None:
            return None
        reference = _trial_dir_reference(directory)
        self.rows.setdefault(reference, []).append(trial)
        return reference

    def keep(self, reference: str | None, reason: str) -> None:
        """Keep a directory for a reason unless an earlier reason keeps it.

        :param str | None reference: The directory's reference, or ``None`` when a launch opens a
            fresh one.
        :param str reason: Why it is kept.
        """
        if reference is not None:
            self.kept.setdefault(reference, reason)

    def keep_selection(
        self,
        ranking: StudyRanking,
        names: Mapping[int, str],
        label: str,
        group_label: str = "member of the winning repeat group",
    ) -> None:
        """Protect a study's selected trials and any repeat group still awaiting members.

        :param StudyRanking ranking: Recorded or projected selection.
        :param Mapping[int, str] names: Directory references by trial number in this ranking.
        :param str label: Reason to keep a single winner.
        :param str group_label: Reason to keep a selected repeat group's members, defaults to
            the winning group's.
        """
        if ranking.groups is not None:
            label = group_label
            for number in ranking.groups.incomplete_group:
                self.keep(names.get(number), "member of an incomplete repeat group")
        for member, _ in ranking.members:
            self.keep(names.get(member.number), label)


def _read_rows(
    experiment: Experiment,
    phase: Phase,
    studies: Sequence[optuna.Study],
    recovered: Sequence[optuna.Study],
    configs: Sequence[Experiment],
    adopted: Sequence[optuna.Study] = (),
) -> _PhaseRows:
    """Collect which directories each study's rows name, owe work in, or select.

    :param Experiment experiment: Current config, whose phase target and bounds apply.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the phase from one ledger capture.
    :param Sequence[optuna.Study] recovered: The same studies, in the same order, as the next
        run's recovery leaves them, which its selection reads.
    :param Sequence[Experiment] configs: Recorded configurations containing this phase.
    :param Sequence[optuna.Study] adopted: The addressed study at each point where the next run
        can check the trial it would select while carrying recorded trials, the whole walk last
        (``AdoptionPlan.checked``), defaults to none.
    :return _PhaseRows: The producing rows, the kept directories and the rows naming each
        directory.
    """
    found = _PhaseRows(producing_attempts(studies, root=_experiment_dir(experiment)))
    # A study records its reading, but bounds and the repeat reducer belong to a generation.
    # Apply the current ranking rules to the requested reading and protect each sibling's
    # selections under its own rules. If only the goal differs, the requested reading
    # carries the sibling's scores as recorded, so the current config ranks them too.
    # Any other sibling's scores are ones the requested reading re-reads, and plan_prune
    # refuses until a run has.
    settings_now = reading_settings(experiment, phase)
    current = json_text(settings_now)
    siblings: dict[str, dict[str, Experiment]] = {}
    saved_targets: dict[str, int] = {}
    for config in configs:
        saved_phase = config.phase(phase.name)
        settings = json_text(reading_settings(config, saved_phase))
        if settings != current:
            saved_targets[settings] = max(saved_targets.get(settings, 0), saved_phase.n_trials)
            bounds = selection_bounds(config.metric, config.constraints)
            reducer = None if saved_phase.repeats is None else saved_phase.repeats.reduce
            siblings.setdefault(settings, {})[json_text((bounds, reducer))] = config
    readings = [recorded_reading(study) for study in studies]
    # Several measured studies share the current reading once an inherited value has changed,
    # and only one of them is the current one, so each winner is named by its study instead.
    one_current = (
        sum(
            (reading is None or json_text(reading) == current)
            and any(
                trial.state == optuna.trial.TrialState.COMPLETE
                for trial in study.get_trials(deepcopy=False)
            )
            for study, reading in zip(studies, readings, strict=True)
        )
        <= 1
    )
    for study, settled, reading in zip(studies, recovered, readings, strict=True):
        key = current if reading is None else json_text(reading)
        # An interrupted re-read can commit rows before claiming a generation.
        # A shorter snapshot cannot supply the bounds for an interrupted extension.
        rank_with: tuple[Experiment, ...]
        if key == current:
            rank_with = (experiment,)
        elif key in siblings and saved_targets[key] >= _accepted_trial_target(study):
            carried = same_extraction(reading, settings_now)
            rank_with = (*((experiment,) if carried else ()), *siblings[key].values())
        else:
            rank_with = ()
        trials = study.get_trials(deepcopy=False)
        numbered = {trial.number: trial for trial in trials}
        names: dict[int, str] = {}
        for trial in trials:
            try:
                reference = found.record(trial)
            except ValueError as exc:
                found.unresolved = f"study {study.study_name!r} trial {trial.number}: {exc}"
                return found
            if reference is not None:
                names[trial.number] = reference
                if not rank_with and trial.state == optuna.trial.TrialState.COMPLETE:
                    found.keep(reference, "an interrupted reading has no saved bounds")
        for config in rank_with:
            ranking = rank_study(settled, config, config.phase(phase.name))
            if key == current:
                label = "current winner" if one_current else f"winner of study {study.study_name}"
            elif config is experiment:
                label = "winner under the current config"
            else:
                label = "winner of another reading"
            found.keep_selection(ranking, names, label)
        unmeasured = {trial.number for trial in _scheduled_reruns(trials, None)}
        unreplaced = {trial.number for trial in _unreplaced_attempts(trials, interrupted=False)}
        for trial in trials:
            reason = _owed_work(trial, trial.number in unmeasured, trial.number in unreplaced)
            if reason is None:
                continue
            found.keep(names.get(trial.number), reason)
            try:
                for resumable in resumable_directories(
                    phase.name, numbered, trial, attempts=found.attempts
                ):
                    found.keep(_trial_dir_reference(resumable), reason)
            except PhaseSweepError as exc:
                found.unresolved = f"study {study.study_name!r} trial {trial.number}: {exc}"
                return found
    # The run refuses at any check whose selection has no directory, even one a trial it carries
    # later would overtake. It checks after the trials it carries between two launch batches,
    # wherever those batches fall, so the leader after every carried trial is kept, the final
    # one first.
    for index, study in enumerate(reversed(adopted)):
        ranking = rank_study(study, experiment, phase)
        # The projection renumbers the rows it takes from each source study.
        names = {
            row.number: _trial_dir_reference(directory)
            for row in ranking.trials
            if (directory := _recorded_trial_dir(row)) is not None
        }
        if taken := taken_rows(study):
            # The run can take a newer winner of the parent in place of these rows, which leaves
            # the best of the phase's own trials to select.
            found.keep_selection(
                rank_study(study, experiment, phase, without=taken),
                names,
                "winner if the parent's next result replaces the one taken from it",
            )
        if index == 0:
            found.keep_selection(ranking, names, "winner after carrying recorded trials")
            continue
        found.keep_selection(
            ranking,
            names,
            "leads part-way through carrying recorded trials",
            "member of a repeat group that leads part-way through carrying recorded trials",
        )
    return found


def _kept_directories(rows: Mapping[str, _PhaseRows]) -> dict[str, str]:
    """Merge every phase's reasons to keep a directory, wherever the directory lives.

    A directory's own phase's reason stands; a reason from another phase, whose study holds a row
    taken from the directory's phase, says which phase needs it.

    :param Mapping[str, _PhaseRows] rows: What each phase's rows say, by phase name.
    :return dict[str, str]: Why each directory is kept, by ``<phase>/<name>`` reference.
    """
    kept: dict[str, str] = {}
    for holder, found in rows.items():
        for reference, reason in found.kept.items():
            if _reference_phase(reference) == holder:
                kept[reference] = reason
            else:
                kept.setdefault(reference, f"for phase {holder}: {reason}")
    return kept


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
    measurements: Mapping[str, _SharedFiles],
    rows: Mapping[str, _PhaseRows],
    winners: Mapping[str, str],
    kept_links: set[Path],
    configs: Sequence[Experiment],
) -> PhasePrune:
    """Judge each trial directory of one phase.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param Mapping[str, _SharedFiles] measurements: What every phase read from each directory.
    :param Mapping[str, _PhaseRows] rows: What the rows of every phase that can need a directory say (:func:`_read_rows`), this phase's among them, so a directory another phase's study needs is kept.
    :param Mapping[str, str] winners: Generation of a winner record naming each directory, by its
        ``<phase>/<name>`` reference.
    :param set[Path] kept_links: Links whose targets must survive deletions in every phase.
    :param Sequence[Experiment] configs: Recorded configurations containing this phase.
    :return PhasePrune: The phase's entries and leftovers.
    """
    phase_dir = _phase_dir(experiment, phase.name)
    found = rows[phase.name]
    kept_for = _kept_directories(rows)
    launches_by_directory = directory_launches(found.attempts, _experiment_dir(experiment))
    saved_values = {
        path.relative
        for config in (experiment, *configs)
        for path in read_paths(config, config.phase(phase.name))
        if path.kind == "value"
    }
    entries: list[PruneEntry] = []
    for path, opener in _trial_directories(phase_dir):
        name = path.name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            # This reading holds no lock, so a confirmed prune may remove an entry it listed.
            continue
        reference = _trial_dir_reference(path)
        named = found.rows.get(reference, [])
        if S_ISLNK(mode):
            kept: str | None = "a symlink, which prune never deletes"
        elif reference in kept_for:
            kept = kept_for[reference]
        elif reference in winners:
            kept = f"winner in generation {winners[reference]}"
        elif found.unresolved is not None:
            kept = f"a trial's directory record is unusable ({found.unresolved})"
        elif not named:
            kept = "no trial in the ledger names it"
        elif not S_ISDIR(mode):
            kept = "not a directory"
        else:
            kept = None
        size = _tree_size(path, kept_links if kept is not None else None, trial_root=bool(named))
        if kept is not None:
            entries.append(PruneEntry(path, opener, size, kept))
            continue
        complete = [row for row in named if row.state == optuna.trial.TrialState.COMPLETE]
        shown = complete[-1] if complete else named[-1]
        shared = measurements.get(reference, _SharedFiles())
        measured = {row.user_attrs.get(ATTEMPT_ID_ATTR) for row in complete}
        # A later launch here may have rewritten an earlier measured attempt's files, so each
        # attempt keeps those its re-read would still take as its own.
        retained = tuple(
            MeasuredLaunch(
                launch,
                next_launch_after(launches_by_directory, path, found.attempts, launch.attempt_id),
                frozenset(saved_values.union(shared.gate_values.get(launch.attempt_id, ()))),
            )
            for launch in started_launches(launches_by_directory.get(name, ()))
            if launch.attempt_id in measured
        )
        entries.append(
            PruneEntry(
                path,
                opener,
                size,
                None,
                state=_trial_count_state(shown, experiment),
                params=dict(shown.params),
                scored=shown.number,
                recorded=tuple(
                    sorted(shared.measurements, key=lambda item: (item.attempt_id, item.path))
                ),
                measured=retained,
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
                _trial_dir_reference(phase_dir / path.name) not in found.rows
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


def _recovered_studies(
    experiment: Experiment, studies: Mapping[str, Sequence[optuna.Study]], *, active: bool
) -> dict[str, Sequence[optuna.Study]]:
    """Settle each configured phase's stale rows in memory, as the next run's recovery does before it selects.

    The dry run plans from the same projection. A row its run left RUNNING can hold a draw
    position the next run adopts past, so judging the capture as it stands would cut the
    carried trials short at that row.

    :param Experiment experiment: Current config, naming the artifact root of the attempt records.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every study of each phase from the
        prune's ledger capture.
    :param bool active: Whether another operation holds the experiment's lock, which then reads
        any finished trainer's result itself.
    :raises PruneReadingChangedError: A trainer finished and no run has read its result, so
        only that run knows the score that may win.
    :raises PhaseSweepError: The same, while the active operation has yet to read it.
    :raises ProcessCleanupUncertainError: A stale trial's lifecycle record is unreadable.
    :return dict[str, Sequence[optuna.Study]]: Every phase's studies, the configured phases'
        with their stale rows settled.
    """
    recovered = dict(studies)
    for phase in experiment.phases:
        projection = project_stale_trials(experiment, phase.name, studies[phase.name])
        if projection.evidence_pending and active:
            raise unread_result_refusal(
                phase.name, command="prune", unable="cannot tell which trial the next run selects"
            )
        if projection.evidence_pending:
            raise PruneReadingChangedError(
                f"Phase {phase.name!r} has a trial whose training finished and whose result no "
                "run has read yet, so prune cannot tell which trial the next run selects.",
                remediation="Run this config first, then prune.",
            )
        recovered[phase.name] = projection.studies
    return recovered


def _project_carried_readings(
    experiment: Experiment, studies: Mapping[str, Sequence[optuna.Study]]
) -> dict[str, tuple[optuna.Study, ...]]:
    """Project the trials the next run carries, before its first launch and between launches.

    A target change can carry only part of a source study, and several source studies can
    supply the same projection. The rows carried by each point where the run checks its
    selection decide which trial it selects there.

    :param Experiment experiment: Current config.
    :param Mapping[str, Sequence[optuna.Study]] studies: Every study of each phase as the next
        run's recovery leaves it (:func:`_recovered_studies`).
    :raises StudyFingerprintMismatchError: The run needed before pruning would mix trainer
        environments.
    :raises PruneReadingChangedError: A phase would re-read a trial whose score is unknown,
        before or after a launch, carries trials only if its launches do not trip the failure
        streak first, or its study depends on a parent winner the next run selects first while
        another study of the phase holds finished trials or the addressed one would re-read.
    :return dict[str, tuple[optuna.Study, ...]]: Phases with adopted rows whose scores are
        known, with the projected study at each of those checks, the whole walk last.
    """
    names, unresolved = addressed_study_names(experiment, studies)
    carried: dict[str, tuple[optuna.Study, ...]] = {}
    for phase in experiment.phases:
        name = names.get(phase.name)
        phase_studies = studies.get(phase.name, ())
        projected = None
        if name is not None:
            # The run refuses a mismatched training identity, so it re-reads nothing.
            with contextlib.suppress(StudyFingerprintMismatchError):
                projected = addressed_adoption(experiment, phase, name, phase_studies)
        # The run also adopts between launches, so a re-read anywhere in it is pending.
        rereads = 0 if projected is None else projected.plan.whole_run.rereads
        if parents := unresolved.get(phase.name, ()):
            # As status and the dry run say, those parents' next winners choose the study this
            # phase reads. Prune judges only the addressed study and the studies sharing its
            # address, which it adopts from.
            elsewhere = any(
                _finished_trials(study.get_trials(deepcopy=False))
                and (
                    (record := _recorded_identity(study)) is None
                    or phase_study_name(experiment, phase, _recorded_inheritance(record)) != name
                )
                for study in phase_studies
            )
            if elsewhere or rereads:
                raise PruneReadingChangedError(
                    f"The next run selects {'a winner' if len(parents) == 1 else 'winners'} for "
                    f"{' and '.join(repr(parent) for parent in parents)} first, and that decides "
                    f"which study of phase {phase.name!r} it reads, so prune cannot tell which "
                    "trial directories that phase needs.",
                    remediation="Run this config first, then prune.",
                )
        if projected is None:
            continue
        if not rereads and not projected.plan.launch_dependent:
            if projected.plan.whole_run.total:
                # The run checks its selection before its first launch and again after carrying
                # rows between launches, so the study at each check is judged.
                carried[phase.name] = projected.plan.checked
            continue
        # Only a prune that needs a run first depends on that run's environment checks.
        validate_adopted_environment(experiment, phase, projected.plan)
        if not rereads:
            raise PruneReadingChangedError(
                f"Phase {phase.name!r} carries some finished trials only if its new trials "
                "do not first trip max_consecutive_failures, so prune cannot tell which "
                "trial the next run selects.",
                remediation="Run this config first, then prune.",
            )
        changes = format_changed_keys(projected.changes) or "reading settings"
        raise PruneReadingChangedError(
            f"The reading settings of phase {phase.name!r} changed since "
            f"{plural(rereads, 'finished trial')} {'was' if rereads == 1 else 'were'} scored "
            f"({changes}), so prune cannot tell which trial the next run selects.",
            remediation="Run this config first, which re-reads them without retraining, then prune.",
        )
    return carried


def plan_prune(experiment: Experiment, *, active: bool = False) -> PrunePlan:
    """Judge every trial directory of every configured phase from one lock-free ledger capture, writing nothing.

    :param Experiment experiment: Current config.
    :param bool active: Whether another operation holds the experiment's lock, as a preview
        probes it, defaults to False. That run may be the one a refusal would ask for, so every
        refusal that waits on a run then says to prune again after it.
    :raises PruneRefusedError: The experiment keeps no ledger, the historical winner scan cannot
        complete, a phase's ``.pruning`` is not a directory, a kept link depends on a stopped
        prune's leftover, a deletion holds the study journal, or with ``active`` the next run
        must re-read finished trials or select a parent winner first.
    :raises PruneReadingChangedError: Without ``active``, the next run of this config re-reads
        finished trials, or reads a finished trainer's result first.
    :raises StudyFingerprintMismatchError: Without ``active``, the run needed before pruning
        would mix trainer environments.
    :raises PhaseSweepError: With ``active``, the active operation has yet to read a finished
        trainer's result.
    :raises ArtifactRootConflictError: The tree is a copy sharing what it writes or signals with
        its standing original, or a copied tree's study publishes into another tree, as a
        confirmed prune refuses them.
    :raises ProcessCleanupUncertainError: A stale trial's lifecycle record is unreadable.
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
    # A confirmed prune first records a moved tree (:func:`record_moves`), refusing a copy that
    # shares what it writes or signals with its original and a study that publishes into
    # another tree; the report refuses alike, writing nothing, rather than print a `--confirm`
    # command that then fails.
    refuse_copy_sharing_original(experiment, ledger.recorded_root)
    configs = [experiment]
    winners = _recorded_winner_directories(experiment, configs)
    artifact_paths: dict[str, set[ReadPath]] = {}
    by_phase: dict[str, list[Experiment]] = {}
    for config in configs:
        for phase in config.phases:
            by_phase.setdefault(phase.name, []).append(config)
            artifact_paths.setdefault(phase.name, set()).update(
                path for path in read_paths(config, phase) if path.kind in {"artifact", "tree"}
            )
    # A take or re-read can commit before the run saves a generation's config.
    studies = read_every_phase_study(ledger, by_phase, include_unlisted=True)
    moved_tree_roots(ledger, studies)
    # Prune starts no trainer, so it judges the studies as status does, in the trainer
    # directory they record rather than the one prune was started in.
    judge = _identity_judge(experiment, _read_generation_selection(experiment).latest_id, studies)
    # What the next run selects is judged after its recovery; which directories rows name and
    # owe work in is read from the rows as recorded.
    recovered = _recovered_studies(experiment, studies, active=active)
    try:
        carried = _project_carried_readings(judge, recovered)
    except (PruneReadingChangedError, StudyFingerprintMismatchError) as exc:
        if not active:
            raise
        # A run of this config started now is refused while one holds the lock, and the one in
        # progress may be the run that re-reads or selects first.
        raise PruneRefusedError(
            str(exc),
            action=OperatorAction.RETRY,
            remediation="Run prune again once the active run ends.",
        ) from exc
    for phase_name, readings in studies.items():
        for study in readings:
            paths = trial_read_paths(recorded_gates(recorded_reading(study)))
            artifact_paths.setdefault(phase_name, set()).update(
                path for path in paths if path.kind in {"artifact", "tree"}
            )
    # A child's study can select a row whose directory is under its parent, so every phase's
    # reasons are read before any phase's directories are judged.
    rows = {
        phase.name: _read_rows(
            experiment,
            phase,
            studies[phase.name],
            recovered[phase.name],
            by_phase[phase.name],
            carried.get(phase.name, ()),
        )
        for phase in experiment.phases
    }
    # Removed phases keep their trials, including ones trained in another phase's directory.
    # Without the child's config we cannot tell which of those rows it will select.
    for name in sorted(studies.keys() - rows.keys()):
        rows[name] = _PhaseRows(attempts={})
        for study in studies[name]:
            for trial in study.get_trials(deepcopy=False):
                rows[name].keep(rows[name].record(trial), "phase omitted from the config")
    # A child can add a gate on a file its parent never read, then stop selecting the row.
    measurements = _shared_measurements(
        study for readings in studies.values() for study in readings
    )
    kept_links: set[Path] = set()
    phases = tuple(
        _phase_plan(
            experiment,
            phase,
            measurements,
            rows,
            winners,
            kept_links,
            by_phase[phase.name],
        )
        for phase in experiment.phases
    )
    plan = PrunePlan(_keep_linked_directories(experiment, phases, artifact_paths, kept_links, rows))
    journal = resolved_ledger_path(experiment)
    removed = {entry.path.resolve() for entry in plan.deletions}
    removed.update(path.resolve() for phase in plan.phases for path, _ in phase.leftovers)
    if journal is not None and any(path in removed for path in (journal, *journal.parents)):
        raise PruneRefusedError(
            f"Prune would remove the study journal {journal}.",
            remediation="Keep the journal outside directories that prune removes.",
        )
    return plan


def _gate_links(
    directory: Path, readers: Iterable[ReadPath], links: set[Path], inspected_trees: set[Path]
) -> None:
    """Collect the paths a kept directory's artifact gates test, and the file links of a gate tree it reaches elsewhere.

    :param Path directory: A kept trial directory.
    :param Iterable[ReadPath] readers: The ``artifact`` and ``tree`` gates of every phase reading this directory.
    :param set[Path] links: Collects the gate paths and the file links found.
    :param set[Path] inspected_trees: Gate trees already walked, shared across directories.
    """
    for reader in readers:
        path = directory / reader.relative
        links.add(path)
        if reader.kind != "tree" or not path.is_dir():
            continue
        tree = path.resolve()
        # The size scan skips linked directories. Only visit an externally reached
        # gate tree, and use the gate's own rule for which file links contribute.
        if tree in inspected_trees or (
            not directory.is_symlink() and tree == directory.resolve() / reader.relative
        ):
            continue
        walk_directory(tree, file_links=links)
        inspected_trees.add(tree)


def _keep_linked_directories(
    experiment: Experiment,
    phases: tuple[PhasePrune, ...],
    artifact_paths: dict[str, set[ReadPath]],
    kept_links: set[Path],
    rows: Mapping[str, _PhaseRows],
) -> tuple[PhasePrune, ...]:
    """Keep each directory a kept link points into, until no kept link reaches a deletion.

    A directory kept for a link has links and gate paths of its own, which count in turn. Each link
    is followed through every symlink on its path without walking a linked directory, since an
    intermediate link can sit inside a deletion even when the final checkpoint is elsewhere.

    :param Experiment experiment: Current config.
    :param tuple[PhasePrune, ...] phases: Every configured phase's judged entries and leftovers.
    :param dict[str, set[ReadPath]] artifact_paths: Gate paths by phase, including removed phases.
    :param set[Path] kept_links: Links found in kept directories while their sizes were measured.
    :param Mapping[str, _PhaseRows] rows: Directories each phase reads, including removed phases and taken rows.
    :raises PruneRefusedError: A kept link depends on a stopped prune's leftover, which cannot
        be kept, or a directory could not be listed.
    :return tuple[PhasePrune, ...]: The phases, each linked-into directory kept with the link
        that reaches it.
    """
    deletions = {
        entry.path.resolve(): entry
        for phase in phases
        for entry in phase.entries
        if entry.kept is None
    }
    leftovers = {path.resolve() for phase in phases for path, _ in phase.leftovers}
    if not deletions and not leftovers:
        return phases
    experiment_dir = _experiment_dir(experiment)
    kept = {
        phase.phase.name: [entry.path for entry in phase.entries if entry.kept is not None]
        for phase in phases
    }
    inspected_trees: set[Path] = set()
    with contextlib.suppress(FileNotFoundError):
        for entry in experiment_dir.iterdir():
            if entry.is_dir():
                artifact_paths.setdefault(entry.name, set())
    # A child can gate a taken row after the take. Follow its gates only in the
    # directories it reads, including ones a kept link reaches later in the walk.
    inherited: dict[str, set[ReadPath]] = {}
    for holder, found in rows.items():
        for reference in found.rows:
            if _reference_phase(reference) != holder:
                inherited.setdefault(reference, set()).update(artifact_paths[holder])

    def readers(directory: Path) -> set[ReadPath]:
        """Collect the gate paths of every phase that reads a trial directory.

        :param Path directory: A trial directory.
        :return set[ReadPath]: Its own phase's gate paths, and those of phases that took its trial.
        """
        return artifact_paths[directory.parent.name].union(
            inherited.get(_trial_dir_reference(directory), ())
        )

    for phase_name in artifact_paths:
        if phase_name not in kept:
            recorded = rows.get(phase_name)
            kept[phase_name] = [
                path for path, _ in _trial_directories(_phase_dir(experiment, phase_name))
            ]
            for directory in kept[phase_name]:
                root = recorded is not None and _trial_dir_reference(directory) in recorded.rows
                _tree_size(directory, kept_links, trial_root=root)
        for directory in kept[phase_name]:
            _gate_links(directory, readers(directory), kept_links, inspected_trees)
    reasons: dict[Path, str] = {}
    # In path order, so that the same tree always reports the same link as the reason.
    pending = {path: path for path in sorted(kept_links)}
    inspected: set[Path] = set()
    while pending:
        target, origin = pending.popitem()
        if target in inspected or not target.exists():
            continue
        inspected.add(target)
        for component in (target, *target.parents):
            location = component.parent.resolve() / component.name
            if location in leftovers:
                raise PruneRefusedError(
                    f"A kept link at {origin} depends on {location}, which a stopped prune moved "
                    f"into {PRUNING_DIR}/ to remove.",
                    remediation=f"Move the linked file out of {location} and update the link.",
                )
            if location in deletions:
                linked = deletions.pop(location)
                shown = (
                    origin.relative_to(experiment_dir)
                    if origin.is_relative_to(experiment_dir)
                    else origin
                )
                reasons[linked.path] = f"{shown} links into it"
                links: set[Path] = set()
                _tree_size(linked.path, links)
                _gate_links(linked.path, readers(linked.path), links, inspected_trees)
                pending.update((link, link) for link in sorted(links) if link not in pending)
            if location.is_symlink():
                pending.setdefault(location.parent / location.readlink(), origin)
    return tuple(
        replace(
            phase,
            entries=tuple(
                PruneEntry(entry.path, entry.trial, entry.size, reasons[entry.path])
                if entry.path in reasons
                else entry
                for entry in phase.entries
            ),
        )
        for phase in phases
    )


def _remove_tree(path: Path) -> None:
    """Remove a directory tree without following links.

    :param Path path: Directory tree to remove.
    """
    shutil.rmtree(path)


def _retain_results(
    phase: Phase,
    entry: PruneEntry,
    producing_config: Callable[[str], Experiment],
) -> None:
    """Copy into the attempts' retained evidence what a later reading reads from a directory.

    :param Phase phase: The phase, whose name locates it in the producing config.
    :param PruneEntry entry: A directory to delete, with the value files its phase's readings read.
    :param Callable[[str], Experiment] producing_config: This prune's cached loader of a
        generation's config.
    :raises PhaseSweepError: A file a measured attempt's reading reads could not be kept.
    :raises OSError: A file could not be read or copied.
    """
    _preserve_shared_measurements(entry.path, entry.recorded)
    for measured in entry.measured:
        launch = measured.launch
        producing = producing_config(launch.generation)
        # Gates that test artifacts without reading a value from them stay with the directory.
        paths = read_paths(producing, producing.phase(phase.name))
        values = {path.relative for path in paths if path.kind == "value"}
        values.update(measured.read_values)
        values.update(
            item.path
            for item in entry.recorded
            if item.attempt_id == launch.attempt_id and not item.trainer_input
        )
        changed = _preserve_attempt_files(
            entry.path, launch.attempt_id, values, measured.next_launch
        )
        if changed:
            raise PruneRefusedError(
                f"{changed[0]} changed while prune copied it, so trial {entry.trial}'s directory "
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

    Like a run, it first records where a moved tree now is, and a moved trainer directory only
    when ``execution.cwd`` names it, since prune starts no trainer (:func:`record_moves`).

    :param Experiment experiment: Current config.
    :param Callable[[PrunePlan], None] planned: Told the plan before anything is deleted.
    :param Callable[[Path, int], None] deleted: Told each removed path and its size, as it goes.
    :raises ExperimentLockBusyError: Another operation holds the experiment's lock.
    :raises ArtifactRootConflictError: A study publishes into another tree.
    :raises PruneRefusedError: The plan cannot be computed, or a file could not be copied.
    :raises StudyFingerprintMismatchError: The run needed before pruning would mix trainer
        environments.
    :raises StudyStorageUnavailableError: The ledger could not be read completely.
    :return PrunePlan: The plan that was carried out.
    """
    with _experiment_lock(experiment):
        record_moves(validate_ledger(experiment))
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
                _retain_results(phase.phase, entry, producing_config)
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
