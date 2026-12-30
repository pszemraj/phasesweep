"""Delete trial directories that no later run, rerun, retry, recovery or selection needs.

A trial directory holds the trainer's checkpoints and can be the largest thing a sweep writes.
Once a trial is measured and cannot win, and no row of any study owes work in its directory, the
directory is dead weight: the trial keeps its recorded value and rank without it (invariant 37).
While a phase has no winner, a trial outside the bounds can still win once a bound is corrected,
in any phase, since the bounds are the experiment's.
A child phase can hold a row its parent trained, whose directory stays under the parent, so every
phase's reasons to keep a directory are gathered, by ``<phase>/<name>``, before any phase's
directories are judged. Whatever the reason, a kept directory then keeps what it needs in turn
(:func:`_keep_reached`). Every rule here that says a directory is still needed is the run's own,
read from the ledger rather than from the current config's schedule, which an edit after the
prune can change: an interrupted draw no finished row measured
(:func:`phasesweep.engine.study_policy._scheduled_reruns`), a failure no rerun replaced
(:func:`phasesweep.engine.state._unreplaced_attempts`), a refused result whose draw has no score, the directory a launch continues (:func:`phasesweep.engine.trial_dirs._rerun_directory_sources`), and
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
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from stat import S_ISDIR, S_ISLNK

import optuna
from pydantic import ValidationError

from phasesweep.config.composition import effective_inherited, parent_layer, winner_overrides
from phasesweep.config.io import describe_validation_error, load_experiment_bytes
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import SearchParam, distinct_trials
from phasesweep.engine.adoption_plan import plan_adoption
from phasesweep.engine.artifact_roots import refuse_copy_sharing_original
from phasesweep.engine.artifacts import read_yaml_or_none
from phasesweep.engine.attempts import recorded_artifact_gates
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
    _identity_payload,
    _recorded_inheritance,
    addressed_by,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
    study_address,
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
from phasesweep.engine.optuna import (
    DrawHistory,
    _trial_count_state,
    _trial_run_state,
    study_named,
)
from phasesweep.engine.paths import (
    _attempt_dir,
    _experiment_dir,
    _generation_record_path,
    _generation_reproducibility_path,
    _generation_summary_path,
    _generations_dir,
    _parse_trial_dir_name,
    _phase_dir,
    _trial_dir_reference,
    _winner_paths,
)
from phasesweep.engine.preview import StudyAddresses
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.publication import (
    ValidatedPublication,
    _read_pointer_target,
    _validate_generation,
    winner_trial_dirs,
)
from phasesweep.engine.read import (
    _identity_judge,
    _read_generation_selection,
    study_addresses,
)
from phasesweep.engine.reread import kept_attempts, next_slot, reusable_studies
from phasesweep.engine.selection import (
    StudyRanking,
    _only_taken_is_left,
    rank_study,
    retries_ended,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_TARGET_ATTR,
    _finished_trials,
    _recorded_identity,
    _recorded_trial_dir,
    _required_trial_dir,
    _trainer_seconds,
    _unreplaced_attempts,
)
from phasesweep.engine.study_policy import (
    _load_phase_policy_state,
    _scheduled_reruns,
    _standing_abort,
    _tripped_streak,
)
from phasesweep.engine.taking import (
    NOTHING_LENT,
    _attempt_id,
    attempt_readings,
    gate_measurements,
    lend,
    possible_takes,
)
from phasesweep.engine.trainings import (
    ExperimentAttempt,
    may_draw,
)
from phasesweep.engine.trial_dirs import (
    ProducingAttempt,
    _rerun_directory_sources,
    producing_attempts,
)
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.evidence.baseline import (
    ReadPath,
    artifact_path,
    read_paths,
    trial_read_paths,
    walk_directory,
)
from phasesweep.evidence.evaluation import TrialContext, evaluate_gates
from phasesweep.evidence.models import ArtifactSizeGate
from phasesweep.runtime.files import entry_exists, fsync_directory
from phasesweep.runtime.json import JsonObject, json_text
from phasesweep.runtime.terminal import plural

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
    #: That trial's number, which differs from ``trial`` after a rerun in the directory.
    scored: int | None = None
    #: Measured files the ledger records for the attempt that finished here.
    recorded: tuple[_SharedMeasurement, ...] = ()
    #: The finished trainer whose value files are copied, even if its reading failed.
    measured: ProducingAttempt | None = None
    #: Value files a reading of the phase reads: those of every saved config, whose observations
    #: no ledger record names, and those of the JSON gates the attempt passed in recorded studies.
    read_values: frozenset[str] = frozenset()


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
    raise PruneRefusedError(f"Cannot list {error.filename}: {error.strerror}.") from error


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
    experiment: Experiment, configs: list[Experiment], current: ValidatedPublication | None
) -> dict[str, str]:
    """Name every trial directory a winner record of any generation names.

    :param Experiment experiment: Config locating the generations.
    :param list[Experiment] configs: Collect generation configs, including interrupted readings.
    :param ValidatedPublication | None current: The validated last success, if available.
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
    # Status tolerates a damaged publication. Without a validated copy, check the pointer
    # directly so a named generation that fails validation still refuses the prune.
    pointer = current or _read_pointer_target(experiment)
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
                    published = (
                        anchor
                        if isinstance(anchor, ValidatedPublication)
                        else _validate_generation(experiment, generation, anchor=anchor)
                    )
                except PublicationIntegrityError as exc:
                    if anchor is not None:
                        raise
                    raise PruneRefusedError(str(exc)) from exc
                try:
                    config = load_experiment_bytes(
                        published.config_snapshot, config_dir=root.parent.parent
                    )
                except ValidationError as exc:
                    raise PruneRefusedError(
                        f"Generation {generation!r} config snapshot does not load as this "
                        f"phasesweep's config:\n{describe_validation_error(exc, hints=False)}"
                    ) from exc
                configs.append(config)
            elif entry_exists(_generation_reproducibility_path(root, generation)):
                # A reading can commit trials before it saves a single winner.
                configs.append(_load_generation_experiment(root, generation))
    except OSError as exc:
        raise PruneRefusedError(
            f"Cannot list historical winner records under {generations}: {exc}"
        ) from exc
    named: dict[str, str] = {}
    for generation, _, path in paths:
        try:
            directories = winner_trial_dirs(read_yaml_or_none(path))
        except ValueError as exc:
            raise PruneRefusedError(
                f"Winner record {path} cannot be read, so prune cannot tell which trial "
                f"directory it names ({exc})."
            ) from exc
        for reference in directories:
            named.setdefault(reference, generation)
    return named


def _owed_work(trial: optuna.trial.FrozenTrial, unmeasured: bool, unreplaced: bool) -> str | None:
    """Say what work a row still owes in its directory, from the ledger alone, whatever config a later run uses.

    :param optuna.trial.FrozenTrial trial: A row of a study of the phase.
    :param bool unmeasured: Whether it is interrupted and no finished row measured its draw
        (:func:`phasesweep.engine.study_policy._scheduled_reruns`), so its rerun uses that directory.
    :param bool unreplaced: Whether the study the next run reads has no score for its attempt and
        nothing replaced it: no rerun or, once its trainer finished, no score of its draw. A crash
        is continued in place by the retry of its cell's latest failure. A finished trainer's result
        is read there again by a corrected setting, also when a retry in a fresh directory failed.
    :return str | None: The reason its directory is kept, or ``None`` when the row is finished.
    """
    state = _trial_run_state(trial)
    if state == "COMPLETE":
        return None
    if state == "INTERRUPTED":
        return "INTERRUPTED: its rerun continues here" if unmeasured else None
    if state == "FAIL":
        if unreplaced and _trainer_seconds(trial) is not None:
            return "FAIL: corrected settings can read its result"
        return "FAIL: a retry or a corrected reading continues there" if unreplaced else None
    return "RUNNING" if state == "RUNNING" else "WAITING: a queued rerun continues it"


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
    #: The directories of trials outside the current bounds, by reference.
    infeasible: set[str] = field(default_factory=set)
    #: Whether the study the next run reads waits for a bound that gives it a winner.
    awaits_bound: bool = False
    #: Whether a row's directory record cannot be read, so no directory of the phase can be judged.
    unresolved: bool = False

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

    def keep_selection(self, ranking: StudyRanking, names: Mapping[int, str], label: str) -> None:
        """Protect a study's selected trials and any repeat group still awaiting members.

        A group short of a result keeps its members outside the bounds too: a run trains the rest
        first and can only then select the group, under a bound corrected since.

        :param StudyRanking ranking: The study's selection.
        :param Mapping[int, str] names: Directory references by trial number in this ranking.
        :param str label: Reason to keep a single winner.
        """
        if ranking.groups is not None:
            label = "member of the winning repeat group"
            awaited = set(ranking.groups.incomplete_group)
            for members in ranking.groups.standing.values():
                measured = {
                    trial.number
                    for trial in members
                    if trial.state == optuna.trial.TrialState.COMPLETE
                }
                if len(measured) < len(ranking.groups.axis.values):
                    awaited |= measured
            for number in sorted(awaited):
                self.keep(names.get(number), "member of an incomplete repeat group")
        for member, _ in ranking.members:
            self.keep(names.get(member.number), label)


def _awaits_corrected_bound(
    study: optuna.Study, experiment: Experiment, phase: Phase, ranking: StudyRanking
) -> bool:
    """Say whether a phase has no winner that a corrected bound could give it from its measured trials.

    Prune then keeps their directories, so that the winner has its checkpoint. A phase stopped by its
    failure limit publishes no winner either, even if one of its trials ranks. An interrupted
    phase, or one stopped on an error, goes on whatever the bounds, so it keeps its best trial only.

    :param optuna.Study study: The study the next run reads, as its recovery leaves it.
    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param StudyRanking ranking: The study's selection.
    :return bool: Whether nothing ranks or a failure streak stops the phase.
    """
    if not ranking.members:
        return True
    abort, retired = _standing_abort(phase, study, _load_phase_policy_state(study, experiment))
    return (
        abort is not None
        and not retired
        and _tripped_streak(abort) is not None
        and not retries_ended(study, experiment, phase, standing_abort=abort)
    )


def _read_rows(
    experiment: Experiment,
    phase: Phase,
    studies: Sequence[optuna.Study],
    recovered: Sequence[optuna.Study],
    configs: Sequence[Experiment],
    *,
    addressed: str | None,
    saved_name: str | None = None,
) -> _PhaseRows:
    """Collect which directories each study's rows name, owe work in, or select.

    :param Experiment experiment: Current config, whose phase target and bounds apply.
    :param Phase phase: The phase.
    :param Sequence[optuna.Study] studies: Every study of the phase from one ledger capture.
    :param Sequence[optuna.Study] recovered: The same studies, in the same order, as the next
        run's recovery leaves them, which its selection reads.
    :param Sequence[Experiment] configs: Recorded configurations containing this phase.
    :param str | None addressed: The study the next run reads, or ``None`` when no parent value
        settles it.
    :param str | None saved_name: The phase's name in earlier configs, defaulting to its current name.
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
    name = saved_name or phase.name
    for config in configs:
        saved_phase = config.phase(name)
        settings = json_text(reading_settings(config, saved_phase))
        if settings != current:
            saved_targets[settings] = max(saved_targets.get(settings, 0), saved_phase.n_trials)
            bounds = selection_bounds(config.metric, config.constraints)
            reducer = None if saved_phase.repeats is None else saved_phase.repeats.reduce
            siblings.setdefault(settings, {})[json_text((bounds, reducer))] = config
    readings = [recorded_reading(study) for study in studies]
    scored: set[object] = set()
    # The first reason recorded for a directory stands, so the study the next run reads speaks first.
    for study, settled, reading in sorted(
        zip(studies, recovered, readings, strict=True),
        key=lambda each: each[0].study_name != addressed,
    ):
        key = current if reading is None else json_text(reading)
        # An interrupted re-read can commit rows before claiming a generation.
        # A snapshot with a lower target cannot supply the bounds for an interrupted extension.
        trials = study.get_trials(deepcopy=False)
        target = study.user_attrs.get(TRIAL_TARGET_ATTR)
        rank_with: tuple[Experiment, ...]
        if key == current:
            rank_with = (experiment,)
        elif key in siblings and isinstance(target, int) and saved_targets[key] >= target:
            carried = same_extraction(reading, settings_now)
            rank_with = (*((experiment,) if carried else ()), *siblings[key].values())
        else:
            rank_with = ()
        numbered = {trial.number: trial for trial in trials}
        names: dict[int, str] = {}
        for trial in trials:
            try:
                reference = found.record(trial)
            except ValueError:
                found.unresolved = True
                return found
            if reference is not None:
                names[trial.number] = reference
                if not rank_with and trial.state == optuna.trial.TrialState.COMPLETE:
                    found.keep(reference, "an interrupted reading has no saved bounds")
        outside = {
            names[trial.number]
            for trial in trials
            if trial.number in names and _trial_count_state(trial, experiment) == "INFEASIBLE"
        }
        if key == current:
            found.infeasible |= outside
        for config in rank_with:
            ranking = rank_study(
                settled, config, phase if config is experiment else config.phase(name)
            )
            if study.study_name == addressed:
                label = "current winner"
                found.awaits_bound = bool(outside) and _awaits_corrected_bound(
                    settled, experiment, phase, ranking
                )
            elif key != current and config is experiment:
                label = "winner under the current config"
            else:
                # Another reading, or the current one under other inherited values.
                label = "winner under other settings"
            found.keep_selection(ranking, names, label)
        judged = settled.get_trials(deepcopy=False)
        if _only_taken_is_left(settled, phase):
            # Nothing ranks until a trainer of the phase's own finishes, and the taken trial can win then.
            for trial in judged:
                if trial.state == optuna.trial.TrialState.COMPLETE:
                    found.keep(names.get(trial.number), "taken; ranks once its own trial finishes")
        draws = DrawHistory(trials)
        unmeasured = {trial.number for trial in _scheduled_reruns(draws, None)}
        if study.study_name == addressed:
            scored = {
                trial.user_attrs.get(ATTEMPT_ID_ATTR)
                for trial in trials
                if trial.state == optuna.trial.TrialState.COMPLETE
            }
        standing = {trial.number for trial in _unreplaced_attempts(trials, interrupted=False)}
        unreplaced = {
            trial.number
            for trial in trials
            if (
                trial.number in standing
                or (
                    _trainer_seconds(trial) is not None
                    and draws.positions[trial.number] not in draws.measured
                )
            )
            and trial.user_attrs.get(ATTEMPT_ID_ATTR) not in scored
        }
        for trial in trials:
            reason = _owed_work(trial, trial.number in unmeasured, trial.number in unreplaced)
            if reason is None:
                continue
            found.keep(names.get(trial.number), reason)
            try:
                for source in _rerun_directory_sources(numbered, trial, attempts=found.attempts):
                    found.keep(_trial_dir_reference(_required_trial_dir(source)), reason)
            except PhaseSweepError:
                found.unresolved = True
                return found
    return found


def _kept_directories(rows: Mapping[str, _PhaseRows], winners: Mapping[str, str]) -> dict[str, str]:
    """Merge every phase's reasons to keep a directory, wherever the directory lives.

    A directory's own phase's reason stands; a reason from another phase says which phase
    has taken or can still take the trial.

    :param Mapping[str, _PhaseRows] rows: What each phase's rows say, by phase name.
    :param Mapping[str, str] winners: Generation naming each winning directory, used when no row protects it.
    :return dict[str, str]: Why each directory is kept, by ``<phase>/<name>`` reference.
    """
    kept: dict[str, str] = {}
    for holder, found in rows.items():
        for reference, reason in found.kept.items():
            if reference.startswith(f"{holder}/"):
                kept[reference] = reason
            else:
                kept.setdefault(reference, f"for phase {holder}: {reason}")
    for reference, generation in winners.items():
        kept.setdefault(reference, f"winner in generation {generation}")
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


def _list_directories(
    experiment: Experiment,
    rows: Mapping[str, _PhaseRows],
    kept: dict[str, str],
    successors: Mapping[str, str],
) -> dict[str, list[tuple[Path, int]]]:
    """List every configured phase's trial directories, and keep each one on disk that prune cannot judge by its trials.

    :param Experiment experiment: Current config.
    :param Mapping[str, _PhaseRows] rows: What each phase's rows say, by phase name.
    :param dict[str, str] kept: Why each directory is kept, by reference, extended in place.
    :param Mapping[str, str] successors: Current phase reporting each directory under a former name.
    :return dict[str, list[tuple[Path, int]]]: Each configured phase's entries (:func:`_trial_directories`).
    """
    listed: dict[str, list[tuple[Path, int]]] = {phase.name: [] for phase in experiment.phases}
    try:
        phase_dirs = [path for path in _experiment_dir(experiment).iterdir() if path.is_dir()]
    except FileNotFoundError:
        return listed
    for phase_dir in phase_dirs:
        for path, opener in _trial_directories(phase_dir):
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                # This reading holds no lock, so a confirmed prune may remove an entry it listed.
                continue
            reference = _trial_dir_reference(path)
            name = successors.get(reference, phase_dir.name)
            if name in listed:
                listed[name].append((path, opener))
            if S_ISLNK(mode):
                kept[reference] = "a symlink, which prune never deletes"
            elif reference in kept:
                continue
            elif name not in listed:
                kept[reference] = "phase omitted from the config"
            elif rows[name].unresolved:
                kept[reference] = "unreadable directory record"
            elif reference not in rows[name].rows:
                kept[reference] = "no trial in the ledger names it"
            elif not S_ISDIR(mode):
                kept[reference] = "not a directory"
    return listed


def _stopped_prune(phase_dir: Path, found: _PhaseRows) -> tuple[tuple[Path, int], ...]:
    """List what a stopped prune moved into a phase's ``.pruning/`` and did not remove.

    :param Path phase_dir: The phase directory.
    :param _PhaseRows found: This phase's rows and their directory references.
    :raises PruneRefusedError: ``.pruning`` is not a directory, or holds something no prune moved there.
    :return tuple[tuple[Path, int], ...]: The leftovers with their sizes, by name.
    """
    pruning = phase_dir / PRUNING_DIR
    # Absent, or removed by a confirmed prune that finished since this reading began.
    with contextlib.suppress(FileNotFoundError):
        if not S_ISDIR(pruning.lstat().st_mode):
            # A confirmed prune renames into it and removes what it holds: through a link that
            # would be another directory's entries.
            raise PruneRefusedError(
                f"{pruning} is not a directory, and prune moves each trial directory into a "
                "directory of that name before removing it."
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
                raise PruneRefusedError(f"Prune found an unrecognized staging entry at {path}.")
            staged.append((path, _tree_size(path)))
        return tuple(staged)
    return ()


def _phase_plan(
    experiment: Experiment,
    phase: Phase,
    measurements: Mapping[str, _SharedFiles],
    found: _PhaseRows,
    launched: Mapping[str, ProducingAttempt],
    listed: Sequence[tuple[Path, int]],
    kept: Mapping[str, str],
    kept_sizes: Mapping[str, int],
    leftovers: tuple[tuple[Path, int], ...],
    saved_values: frozenset[str],
) -> PhasePrune:
    """Describe each trial directory of one phase, once every directory to keep is known.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param Mapping[str, _SharedFiles] measurements: What every phase read from each directory.
    :param _PhaseRows found: This phase's rows and their directory references.
    :param Mapping[str, ProducingAttempt] launched: Every configured phase's attempts by ID. One that another name launched here is among them, as after a rename.
    :param Sequence[tuple[Path, int]] listed: The phase's trial directories (:func:`_list_directories`).
    :param Mapping[str, str] kept: Why each directory of any phase is kept, by reference.
    :param Mapping[str, int] kept_sizes: The size of each kept directory (:func:`_keep_reached`).
    :param tuple[tuple[Path, int], ...] leftovers: What a stopped prune left (:func:`_stopped_prune`).
    :param frozenset[str] saved_values: Every value file a phase reads.
    :return PhasePrune: The phase's entries and leftovers.
    """
    entries: list[PruneEntry] = []
    for path, opener in listed:
        reference = _trial_dir_reference(path)
        if (reason := kept.get(reference)) is not None:
            entries.append(PruneEntry(path, opener, kept_sizes[reference], reason))
            continue
        named = found.rows[reference]
        complete = [row for row in named if row.state == optuna.trial.TrialState.COMPLETE]
        shown = complete[-1] if complete else named[-1]
        shared = measurements.get(reference, _SharedFiles())
        # A corrected reading can measure a finished attempt that failed its first gates.
        attempts = [row.user_attrs.get(ATTEMPT_ID_ATTR) for row in reversed(named)]
        measured = next(
            (
                launched[each]
                for each in attempts
                if each in shared.gate_values and each in launched
            ),
            None,
        )
        entries.append(
            PruneEntry(
                path,
                opener,
                _tree_size(path),
                None,
                state=_trial_count_state(shown, experiment),
                params=dict(shown.params),
                scored=shown.number,
                recorded=tuple(
                    sorted(shared.measurements, key=lambda item: (item.attempt_id, item.path))
                ),
                measured=measured,
                read_values=saved_values.union(*shared.gate_values.values()),
            )
        )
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
    :raises PhaseSweepError: A trainer finished and no run has read its result, so only that run
        knows the score that may win.
    :raises ProcessCleanupUncertainError: A stale trial's lifecycle record is unreadable.
    :return dict[str, Sequence[optuna.Study]]: Every phase's studies, the configured phases'
        with their stale rows settled.
    """
    recovered = dict(studies)
    for phase in experiment.phases:
        projection = project_stale_trials(experiment, phase.name, studies[phase.name])
        if projection.evidence_pending:
            raise unread_result_refusal(
                phase.name, "prune cannot tell which trial the next run selects", active=active
            )
        recovered[phase.name] = projection.studies
    return recovered


def _refuse_unplaced_trials(experiment: Experiment, replayed: StudyAddresses) -> None:
    """Refuse while the next run still has finished trials to bring into the study it reads.

    A changed reading starts a new study, as does another parent whose winner gives the trainer
    the input it already had, and the run's own walk decides which draw each finished trial
    fills there, beside the results a child takes from its parent's next winner. The
    directories the winner needs follow from that placement, so prune waits for the run to make it.

    :param Experiment experiment: Current config.
    :param StudyAddresses replayed: The next run's study addresses and parent selections.
    :raises PruneRefusedError: A phase would re-read finished trials or carry their scores,
        before or after a launch, or its study depends on a parent winner the next run selects
        first while another study of the phase holds finished trials.
    """
    lineage = replayed.captured.lineage
    for phase in experiment.phases:
        address = replayed.addresses.get(phase.name)
        phase_studies = lineage.own(phase)
        projected = None
        if address is not None:
            # The run refuses a mismatched training identity, so it reuses nothing.
            # The shell that starts that run may set other variables than this one.
            with contextlib.suppress(StudyFingerprintMismatchError):
                study = study_named(phase_studies, address.name)
                others, _ = reusable_studies(
                    experiment, phase, address.inherited, study, phase_studies, any_shell=True
                )
                projected = plan_adoption(
                    experiment,
                    phase,
                    address.inherited,
                    study,
                    others,
                    study_name=address.name,
                    lending=NOTHING_LENT,
                )
        # The run also adopts between launches, so a trial it reuses anywhere counts. The changed
        # settings name what needs a re-read when anything does.
        adopted = None if projected is None else projected.whole_run
        reused = 0 if adopted is None else adopted.rereads or adopted.carried
        if parents := replayed.unresolved.get(phase.name, ()):
            # As status and the dry run say, those parents' next winners choose the study this
            # phase reads. Prune judges only the addressed study and the studies sharing its
            # address, which it adopts from.
            elsewhere = any(
                _finished_trials(study.get_trials(deepcopy=False))
                and (
                    (record := _recorded_identity(study)) is None
                    or address is None
                    or not addressed_by(
                        address.name,
                        study_address(experiment, phase, _recorded_inheritance(record)),
                    )
                )
                for study in phase_studies
            )
            if elsewhere or reused:
                raise PruneRefusedError(
                    f"Phase {phase.name!r} depends on the "
                    f"{'winner' if len(parents) == 1 else 'winners'} the next run selects for "
                    f"{' and '.join(map(repr, parents))}, so prune cannot tell which of its "
                    "trials that run selects."
                )
        if adopted is None or not reused:
            continue
        trials = plural(reused, "finished trial")
        changes = adopted.reading_changes(reading_settings(experiment, phase)).text
        raise PruneRefusedError(
            f"The reading settings of phase {phase.name!r} changed since {trials} "
            f"{'was' if reused == 1 else 'were'} scored ({changes}), so prune cannot tell which "
            "trial the next run selects."
            if changes
            else f"The next run can move {trials} of phase {phase.name!r} to a new study, so prune "
            "cannot tell which trial it selects."
        )


def _keep_pending_takes(
    experiment: Experiment,
    replayed: StudyAddresses,
    rows: Mapping[str, _PhaseRows],
) -> None:
    """Keep the producing directories of attempts a phase can still take, under a raised target included.

    :param Experiment experiment: The current config, judged in the recorded trainer directory.
    :param StudyAddresses replayed: The studies and parent selections the next run would use.
    :param Mapping[str, _PhaseRows] rows: The evidence each phase protects.
    """
    payloads: dict[str, JsonObject] = {}
    exports: dict[str, JsonObject] = {}
    # The searched parameter each mark stands for a value of.
    marks: dict[str, SearchParam] = {}
    pool = replayed.captured
    lineage = pool.lineage
    above: dict[str, set[str]] = {}
    for phase in experiment.phases:
        above[phase.name] = set(phase.inherits).union(*(above[name] for name in phase.inherits))
        layer = parent_layer(phase, exports)
        payloads[phase.name] = _identity_payload(experiment, phase, layer)
        if (winner := replayed.winners.get(phase.name)) is not None:
            exports[phase.name] = winner.effective_overrides
            if winner.placeholder_keys:
                # A value the phase only passes on keeps the mark of the phase that selects it.
                selected = {key: f"<{key} selected by {phase.name}>" for key in phase.search_space}
                marks.update((mark, phase.search_space[key]) for key, mark in selected.items())
                exports[phase.name] = winner_overrides(
                    phase, layer, phase.fixed_overrides, selected
                )
        address = replayed.addresses.get(phase.name)
        siblings = lineage.own(phase)
        if address is None or phase.name in replayed.unresolved:
            # Where every value a phase above leaves open reaches this phase, a trial that phase
            # draws too fits only at the input of its next winner, where every attempt is kept
            # (:func:`_keep_reached`). Where this phase or one between them sets such a value, a
            # trial that loses there may be the one drawn here.
            reaching = effective_inherited(phase, layer)
            deciding = [
                name
                for name in above[phase.name]
                if (open_keys := replayed.winners[name].placeholder_keys)
                and all(reaching.get(key) == exports[name][key] for key in open_keys)
            ]
            owners = [
                attempt.owner
                for attempt, _ in possible_takes(
                    experiment, phase, layer, pool.attempts, lineage, marks
                )
                if all(
                    may_draw(payloads[name], experiment.phase(name), attempt.trained, marks) is None
                    for name in deciding
                )
            ]
        else:
            inherited = address.inherited
            study = study_named(siblings, address.name)
            _, environment = reusable_studies(
                experiment, phase, inherited, study, siblings, any_shell=True
            )
            lending = lend(experiment, phase, inherited, pool, environment)
            if distinct_trials(phase) is None:
                # A seeded draw can need an unread gate on another phase's checkpoint. Keep the
                # directory when that gate needs artifacts that won't be copied by prune.
                artifact_gates = any(path.kind != "value" for path in trial_read_paths(phase.gates))
                planned = {
                    _attempt_id(attempt.owner.trial)
                    for attempt, _ in possible_takes(
                        experiment, phase, inherited, pool.attempts, lineage, marks
                    )
                }
                lending = lending._replace(
                    attempts=[
                        each
                        for each in lending.attempts
                        if _attempt_id(each.owner.trial) in planned
                        or (artifact_gates and each.recorded is None)
                    ]
                )
            if study is None:
                owners = [attempt.owner for attempt in lending.attempts]
            else:
                offered = kept_attempts(experiment, phase, study, (), lending)
                owners = [candidate.owner for candidate in offered]
                if (
                    next_slot(study, experiment, phase) is None
                    and rank_study(study, experiment, phase).members
                ):
                    # A raise makes room only for inputs the phase has not measured. One without a winner goes on after the edit its error names.
                    trials = study.get_trials(deepcopy=False)
                    measured = [
                        row.params
                        for row in trials
                        if row.state == optuna.trial.TrialState.COMPLETE
                    ]
                    owners = [owner for owner in owners if owner.trial.params not in measured]
        for owner in owners:
            if (directory := _recorded_trial_dir(owner.trial)) is not None:
                rows[phase.name].keep(_trial_dir_reference(directory), "can still take this trial")


def _keep_changed_artifacts(
    listed: Mapping[str, Sequence[tuple[Path, int]]],
    kept: dict[str, str],
    attempts: Sequence[ExperimentAttempt],
    studies: Sequence[optuna.Study],
    saved_values: frozenset[str],
) -> None:
    """Keep a directory if deleting it would change a gate's verdict on a new reading.

    :param Mapping listed: Trial directories in the current tree.
    :param dict kept: Reasons to keep directories, keyed by trial directory reference.
    :param Sequence attempts: Attempts made in this experiment.
    :param Sequence studies: Studies that checked the artifacts, including borrowers.
    :param frozenset saved_values: Files prune will retain for later readings.
    """
    directories = {
        _trial_dir_reference(path): path for entries in listed.values() for path, _ in entries
    }
    owners = {_attempt_id(each.owner.trial): each.owner for each in attempts if each.finished}
    readings = attempt_readings(studies, set(owners))
    for attempt_id, rows in readings.items():
        owner = owners[attempt_id]
        trial = owner.trial
        reference = _trial_dir_reference(_required_trial_dir(trial))
        directory = directories.get(reference)
        if reference in kept or directory is None:
            continue
        verdicts = recorded_artifact_gates(gate_measurements(owner, rows))
        for (gate, _), recorded in verdicts.items():
            path = artifact_path(gate)
            assert path is not None
            # A retained value file is tested again. Only a gate without its bytes
            # will fall back to the old verdict once prune deletes the directory.
            tree = isinstance(gate, ArtifactSizeGate) and gate.source == "directory"
            if not tree and path in saved_values and (directory / path).is_file():
                continue
            ctx = TrialContext(
                phase=owner.phase,
                trial_id=trial.number,
                generation_id=trial.user_attrs[GENERATION_ID_ATTR],
                attempt_id=attempt_id,
                overrides_sha256=trial.user_attrs[TRAINER_INPUT_ATTR]["sha256"],
                trial_dir=directory,
                attempt_dir=_attempt_dir(directory.parent, attempt_id),
            )
            if evaluate_gates(ctx, [gate])[0].passed != recorded.passed:
                change = "passed but now fails" if recorded.passed else "failed but now passes"
                kept[reference] = f"{gate.type} on {path} {change}"
                break


def plan_prune(experiment: Experiment, *, active: bool = False) -> PrunePlan:
    """Judge every trial directory of every configured phase from one lock-free ledger capture, writing nothing.

    :param Experiment experiment: Current config.
    :param bool active: Whether another operation holds the experiment's lock, as a preview
        probes it, defaults to False. That run may settle what a refusal waits on, so the refusal
        then asks for the same command again.
    :raises PruneRefusedError: The experiment keeps no ledger, the historical winner scan cannot
        complete, a phase's ``.pruning`` is not a directory, a kept link depends on a stopped
        prune's leftover, a deletion holds the study journal, or the next run re-reads finished
        trials, carries their scores or selects a parent winner first.
    :raises PhaseSweepError: No run has read a finished trainer's result yet.
    :raises ArtifactRootConflictError: The tree is a copy sharing what it writes or signals with
        its standing original, or a copied tree's study publishes into another tree, as a
        confirmed prune refuses them.
    :raises ProcessCleanupUncertainError: A stale trial's lifecycle record is unreadable.
    :raises StudyStorageUnavailableError: The ledger could not be read completely.
    :return PrunePlan: Every phase's entries and leftovers.
    """
    if not experiment.persistent:
        raise PruneRefusedError(
            "storage: null records no trials, so prune cannot tell which directories a later run "
            "needs.",
            action=OperatorAction.FIX_CONFIG,
        )
    ledger = validate_ledger(experiment)
    # A confirmed prune first records a moved tree (:func:`record_moves`), refusing a copy that
    # shares what it writes or signals with its original and a study that publishes into
    # another tree; the report refuses alike, writing nothing, rather than print a `--confirm`
    # command that then fails.
    refuse_copy_sharing_original(experiment, ledger.recorded_root)
    configs = [experiment]
    selection = _read_generation_selection(experiment)
    winners = _recorded_winner_directories(experiment, configs, selection.publication.validated)
    gate_paths: set[ReadPath] = set()
    by_phase: dict[str, list[Experiment]] = {}
    for config in configs:
        for phase in config.phases:
            by_phase.setdefault(phase.name, []).append(config)
            gate_paths |= read_paths(config, phase)
    # A take or re-read can commit before the run saves a generation's config.
    studies = read_every_phase_study(ledger, by_phase, include_unlisted=True)
    moved_tree_roots(ledger, studies)
    # Prune starts no trainer, so it judges the studies as status does, in the trainer
    # directory they record rather than the one prune was started in.
    judge = _identity_judge(experiment, selection.latest_id, studies)
    # What the next run selects is judged after its recovery; which directories rows name and
    # owe work in is read from the rows as recorded.
    recovered = _recovered_studies(experiment, studies, active=active)
    try:
        replayed = study_addresses(judge, recovered, selection=selection)
        _refuse_unplaced_trials(judge, replayed)
    except (PruneRefusedError, StudyFingerprintMismatchError) as exc:
        if not active:
            raise
        # The run in progress may be the one that re-reads or selects first.
        raise PruneRefusedError(str(exc), action=OperatorAction.RETRY) from exc
    gated_studies = []
    for readings in studies.values():
        for study in readings:
            if paths := trial_read_paths(recorded_gates(recorded_reading(study))):
                gated_studies.append(study)
                gate_paths |= paths
    # A child's study can select a row whose directory is under its parent, so every phase's
    # reasons are read before any phase's directories are judged.
    rows = {
        phase.name: _read_rows(
            experiment,
            phase,
            studies[phase.name],
            recovered[phase.name],
            by_phase[phase.name],
            addressed=address.name if (address := replayed.addresses.get(phase.name)) else None,
        )
        for phase in experiment.phases
    }
    _keep_pending_takes(judge, replayed, rows)
    # Only a successor that actually holds the directory can judge it. A loan
    # alone says nothing about what a removed phase would select.
    pool = replayed.captured
    lineage = pool.lineage
    successors: dict[str, str] = {}
    former = {
        phase.name: {study.study_name for study in lineage.former(phase)}
        for phase in experiment.phases
    }
    for name in sorted(studies.keys() - rows.keys()):
        rows[name] = _PhaseRows(producing_attempts(studies[name], root=_experiment_dir(experiment)))
        for phase in experiment.phases:
            # The successor ranks the continued reading. A different reading that
            # stopped before publication can still own a winner under the old name.
            previous = [
                study
                for study in studies[name]
                if study.study_name in former[phase.name]
                and recorded_reading(study) != reading_settings(experiment, phase)
            ]
            if previous:
                saved = _read_rows(
                    experiment,
                    phase,
                    previous,
                    previous,
                    by_phase.get(name, ()),
                    addressed=None,
                    saved_name=name,
                )
                rows[name].kept.update(saved.kept)
        for study in studies[name]:
            current = [key for key, past in former.items() if study.study_name in past]
            for trial in study.get_trials(deepcopy=False):
                reference = rows[name].record(trial)
                if reference is None:
                    continue
                for key in current:
                    if reference.startswith(f"{name}/") and reference in rows[key].rows:
                        successors.setdefault(reference, key)
                        break
                else:
                    rows[name].keep(reference, "phase omitted from the config")
    # The bounds are the experiment's, so the one corrected for a phase that waits for it judges
    # the trials of every phase again, and a parent with a winner can select another of its own.
    if any(found.awaits_bound for found in rows.values()):
        for found in rows.values():
            for reference in found.infeasible:
                found.keep(reference, "INFEASIBLE: a corrected bound judges it again")
    measurements = _shared_measurements(
        study for readings in studies.values() for study in readings
    )
    # A phase that takes a trial reads its own gates' files in the directory of the phase that trained it.
    saved_values = frozenset(path.relative for path in gate_paths if path.kind == "value")
    kept = _kept_directories(rows, winners)
    listed = _list_directories(experiment, rows, kept, successors)
    if gated_studies:
        _keep_changed_artifacts(listed, kept, pool.attempts, gated_studies, saved_values)
    leftovers = {
        phase.name: _stopped_prune(_phase_dir(experiment, phase.name), rows[phase.name])
        for phase in experiment.phases
    }
    for name in sorted({ref.partition("/")[0] for ref in successors}):
        directory = _phase_dir(experiment, name)
        for path, size in _stopped_prune(directory, rows[name]):
            if owner := successors.get(_trial_dir_reference(directory / path.name)):
                leftovers[owner] += ((path, size),)
    kept_sizes = _keep_reached(experiment, kept, rows, listed, leftovers, pool.attempts, gate_paths)
    launched = {key: each for found in rows.values() for key, each in found.attempts.items()}
    plan = PrunePlan(
        tuple(
            _phase_plan(
                experiment,
                phase,
                measurements,
                rows[phase.name],
                launched,
                listed[phase.name],
                kept,
                kept_sizes,
                leftovers[phase.name],
                saved_values,
            )
            for phase in experiment.phases
        )
    )
    journal = resolved_ledger_path(experiment)
    removed = {entry.path.resolve() for entry in plan.deletions}
    removed.update(path.resolve() for phase in plan.phases for path, _ in phase.leftovers)
    if journal is not None and any(path in removed for path in (journal, *journal.parents)):
        raise PruneRefusedError(f"Prune would remove the study journal {journal}.")
    return plan


def _gate_links(
    directory: Path, readers: Iterable[ReadPath], links: set[Path], inspected_trees: set[Path]
) -> None:
    """Collect the paths a kept directory's artifact gates test, and the file links of a gate tree it reaches elsewhere.

    :param Path directory: A kept trial directory.
    :param Iterable[ReadPath] readers: The ``artifact`` and ``tree`` gates of every phase, since any phase can have taken the directory's trial.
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


def _link_route(link: Path, followed: set[Path]) -> Iterator[Path]:
    """Name every path a link needs in order to be read, following each symlink on the way.

    No linked directory is walked. An intermediate link can sit inside a trial directory even when the final checkpoint is elsewhere.

    :param Path link: A symlink, or a path that may lead through one.
    :param set[Path] followed: Paths already followed, extended in place.
    :return Iterator[Path]: The paths, each with its parent resolved. A broken link needs none.
    """
    pending = [link]
    while pending:
        target = pending.pop()
        if target in followed or not target.exists():
            continue
        followed.add(target)
        for component in (target, *target.parents):
            location = component.parent.resolve() / component.name
            yield location
            if location.is_symlink():
                pending.append(location.parent / location.readlink())


def _keep_reached(
    experiment: Experiment,
    kept: dict[str, str],
    rows: Mapping[str, _PhaseRows],
    listed: Mapping[str, Sequence[tuple[Path, int]]],
    leftovers: Mapping[str, Sequence[tuple[Path, int]]],
    attempts: Sequence[ExperimentAttempt],
    gate_paths: Iterable[ReadPath],
) -> dict[str, int]:
    """Keep every directory a kept one needs, whatever keeps that one, until none adds another.

    A phase that draws a kept attempt's input takes whichever attempt there passes the phase's own gates, and each may have saved other files. So a kept retry does not stand for the attempt it replaced, neither for a phase in the config nor for one added later, and every finished attempt at the input stays. A link in a kept directory can also hold its checkpoint in another one.

    :param Experiment experiment: Current config.
    :param dict[str, str] kept: Why each directory is kept, by reference, extended in place.
    :param Mapping[str, _PhaseRows] rows: What each phase's rows say, whose directories are read even when moved behind a symlink.
    :param Mapping[str, Sequence[tuple[Path, int]]] listed: Every configured phase's trial directories.
    :param Mapping[str, Sequence[tuple[Path, int]]] leftovers: What a stopped prune left, by phase name, which cannot be kept.
    :param Sequence[ExperimentAttempt] attempts: Every settled attempt of the experiment.
    :param Iterable[ReadPath] gate_paths: What the readers and gates of every phase read.
    :raises PruneRefusedError: A kept link depends on a leftover, or a directory could not be listed.
    :return dict[str, int]: The size of each kept directory, measured by the walk that finds its links.
    """
    inputs: dict[str, list[str]] = {}
    finished: dict[str, list[str]] = {}
    for attempt in attempts:
        if (directory := _recorded_trial_dir(attempt.owner.trial)) is not None:
            reference = _trial_dir_reference(directory)
            inputs.setdefault(reference, []).append(attempt.trained.key)
            if attempt.finished:
                finished.setdefault(attempt.trained.key, []).append(reference)
    root = _experiment_dir(experiment)
    references = {
        path.resolve(): _trial_dir_reference(path) for paths in listed.values() for path, _ in paths
    }
    removed = {path.resolve() for paths in leftovers.values() for path, _ in paths}
    named = {reference for found in rows.values() for reference in found.rows}
    gates = [path for path in gate_paths if path.kind in {"artifact", "tree"}]
    sizes: dict[str, int] = {}
    inspected_trees: set[Path] = set()
    followed: set[Path] = set()
    # In name order, so that the same tree always reports the same reasons.
    pending = sorted(kept)

    def keep(reference: str, reason: str) -> None:
        """Keep a directory that nothing kept so far, and visit it in turn."""
        if reference not in kept:
            kept[reference] = reason
            pending.append(reference)

    # The loop also visits what it appends.
    for reference in pending:
        for key in inputs.get(reference, ()):
            for same in finished.get(key, ()):
                keep(same, f"same input as {reference.partition('__')[0]}, which is kept")
        links: set[Path] = set()
        sizes[reference] = _tree_size(root / reference, links, trial_root=reference in named)
        _gate_links(root / reference, gates, links, inspected_trees)
        for link in sorted(links):
            shown = link.relative_to(root) if link.is_relative_to(root) else link
            for location in _link_route(link, followed):
                if location in removed:
                    raise PruneRefusedError(
                        f"A kept link at {link} depends on {location}, which a stopped prune "
                        f"moved into {PRUNING_DIR}/ to remove."
                    )
                if location in references:
                    keep(references[location], f"{shown} links into it")
    return sizes


def _remove_tree(path: Path) -> None:
    """Remove a directory tree without following links.

    :param Path path: Directory tree to remove.
    """
    shutil.rmtree(path)


def _retain_results(
    entry: PruneEntry,
    producing_config: Callable[[str], Experiment],
) -> None:
    """Copy into the attempt's retained evidence what a later reading reads from a directory.

    :param PruneEntry entry: A directory to delete, with the value files its phase's readings read.
    :param Callable[[str], Experiment] producing_config: This prune's cached loader of a
        generation's config.
    :raises PhaseSweepError: A file a measured attempt's reading reads could not be kept.
    :raises OSError: A file could not be read or copied.
    """
    _preserve_shared_measurements(entry.path, entry.recorded)
    if entry.measured is None:
        return
    attempt = entry.measured.trial.user_attrs
    producing = producing_config(attempt[GENERATION_ID_ATTR])
    # Gates that test artifacts without reading a value from them stay with the directory.
    paths = read_paths(producing, producing.phase(entry.measured.phase))
    values = {path.relative for path in paths if path.kind == "value"}
    values.update(entry.read_values)
    values.update(item.path for item in entry.recorded if not item.trainer_input)
    changed = _preserve_attempt_files(entry.path, attempt[ATTEMPT_ID_ATTR], values)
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
    :raises StudyStorageUnavailableError: The ledger could not be read completely.
    :return PrunePlan: The plan that was carried out.
    """
    with _experiment_lock(experiment):
        record_moves(validate_ledger(experiment))
        plan = plan_prune(experiment)
        planned(plan)
        staging: set[Path] = set()
        for phase in plan.phases:
            for path, size in phase.leftovers:
                staging.add(path.parent)
                _remove_tree(path)
                deleted(path, size)
        producing_config = cache(partial(_load_generation_experiment, _experiment_dir(experiment)))
        for phase in plan.phases:
            for entry in phase.entries:
                if entry.kept is not None:
                    continue
                _retain_results(entry, producing_config)
                pruning = entry.path.parent / PRUNING_DIR
                staging.add(pruning)
                pruning.mkdir(exist_ok=True)
                moved = pruning / entry.path.name
                entry.path.rename(moved)
                fsync_directory(entry.path.parent)
                fsync_directory(pruning)
                _remove_tree(moved)
                deleted(entry.path, entry.size)
        for pruning in staging:
            # Only an empty one goes: a leftover that could not be removed stays for the next pass.
            with contextlib.suppress(FileNotFoundError, OSError):
                pruning.rmdir()
    return plan
