"""Choose an attempt's training directory and track which attempts trained there."""

from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cache
from pathlib import Path
from stat import S_ISLNK
from typing import NamedTuple

from optuna import Study
from optuna.trial import FrozenTrial

from phasesweep.config.models import Experiment
from phasesweep.engine.attempts import _attempt_process_resolution
from phasesweep.engine.errors import WinnerIntegrityError
from phasesweep.engine.fingerprints import _recorded_inheritance, addressed_by, study_address
from phasesweep.engine.optuna import _study_phase, taken_from
from phasesweep.engine.paths import (
    _attempt_dir,
    _experiment_dir,
    _parse_trial_dir_name,
    _trial_dir_for,
    _trial_dir_name,
)
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.repeats import evidence_members
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TrainerLaunch,
    Winner,
    _recorded_identity,
    _recorded_trial_dir,
    _required_trial_dir,
    _trainer_seconds,
    _trial_attempt_dir,
    _trial_lifecycle,
)
from phasesweep.errors import OperatorAction, PhaseSweepError, ProcessCleanupUncertainError
from phasesweep.evidence.baseline import read_evidence_baseline
from phasesweep.runtime.files import broken_symlink_detail


class ProducingAttempt(NamedTuple):
    """The study and row that allocated an attempt, rather than a copy of that row."""

    study: Study
    trial: FrozenTrial
    #: Numbered rows of the producing study, shared by all its attempts.
    rows: Mapping[int, FrozenTrial]

    @property
    def phase(self) -> str:
        """Return the phase that launched the attempt, whose frozen gates are its own."""
        named = _study_phase(self.study.study_name)
        assert named is not None  # Only a phase study holds attempts.
        return named[1]


def numbered_trials(trials: Iterable[FrozenTrial]) -> dict[int, FrozenTrial]:
    """Index a study's trials by their number.

    :param Iterable[FrozenTrial] trials: The rows in trial-number order.
    :return dict[int, FrozenTrial]: The indexed rows in the same order.
    """
    return {trial.number: trial for trial in trials}


def producing_attempts(
    studies: Sequence[Study],
    *,
    root: Path | None = None,
    study_rows: Mapping[Study, Mapping[int, FrozenTrial]] | None = None,
) -> dict[str, ProducingAttempt]:
    """Resolve physical attempts by ID, each owned by the study that launched it.

    A row taken from another phase, which the taking run may share a generation with, never
    produces.

    :param Sequence[Study] studies: Studies from one ledger or live run. Directory history needs every phase that could continue a checkpoint.
    :param Path | None root: The artifact root where the tree is now, whose frozen generations
        tell apart studies sharing an attempt; without it they are read where each attempt's
        directory was recorded, defaults to None.
    :param Mapping[Study, Mapping[int, FrozenTrial]] | None study_rows: Numbered rows already read for each supplied study.
    :return dict[str, ProducingAttempt]: Unambiguous producing rows by attempt ID.
    """
    from phasesweep.engine.study_policy import _allocated_generations

    numbered = {
        study.study_name: (
            numbered_trials(study.get_trials(deepcopy=False))
            if study_rows is None
            else study_rows[study]
        )
        for study in studies
    }
    rows = {
        study.study_name: {
            attempt_id: trial
            for trial in numbered[study.study_name].values()
            if isinstance(attempt_id := trial.user_attrs.get(ATTEMPT_ID_ATTR), str)
        }
        for study in studies
    }
    owners: dict[str, list[ProducingAttempt]] = defaultdict(list)
    configs = cache(_load_generation_experiment)
    generations = {study.study_name: set(_allocated_generations(study)) for study in studies}
    have_allocations = any(generations.values())
    for study in studies:
        for attempt_id, trial in rows[study.study_name].items():
            generation = trial.user_attrs.get(GENERATION_ID_ATTR)
            # An adopting study keeps the attempt ID but never copies its allocation context.
            if (
                have_allocations
                and isinstance(generation, str)
                and generation not in generations[study.study_name]
            ) or taken_from(trial) is not None:
                continue
            owners[attempt_id].append(ProducingAttempt(study, trial, numbered[study.study_name]))
    for attempt_id, matches in owners.items():
        if len(matches) > 1:
            # Where contexts cannot tell, the frozen generation's study address does.
            launched = [
                item
                for item in matches
                if _generation_addresses(item.study, item.trial, configs, root)
            ]
            if launched:
                owners[attempt_id] = launched
    return {attempt_id: matches[0] for attempt_id, matches in owners.items() if len(matches) == 1}


def _generation_addresses(
    study: Study,
    trial: FrozenTrial,
    configs: Callable[[Path, str], Experiment],
    root: Path | None,
) -> bool:
    """Check whether retained launch settings identify a producing row.

    :param Study study: Possible launching study.
    :param FrozenTrial trial: Row with a physical attempt identity.
    :param Callable[[Path, str], Experiment] configs: Cached generation config loader, by
        artifact root and generation, reused across their trials.
    :param Path | None root: The artifact root where the tree is now, or ``None`` to read it
        where the attempt's directory was recorded.
    :return bool: Whether the generation's configuration names this study.
    """
    generation = trial.user_attrs.get(GENERATION_ID_ATTR)
    identity = _recorded_identity(study)
    if not isinstance(generation, str) or identity is None:
        return False
    try:
        directory = _recorded_trial_dir(trial, root)
    except ValueError:
        return False
    if directory is None:
        return False
    try:
        producing = configs(directory.parent.parent, generation)
    except WinnerIntegrityError:
        return False
    return any(
        addressed_by(
            study.study_name, study_address(producing, phase, _recorded_inheritance(identity))
        )
        for phase in producing.phases
        if _study_phase(study.study_name) == (producing.experiment, phase.name)
    )


class DirectoryLaunch(NamedTuple):
    """A directory's recorded attempt and what is known about its start."""

    attempt_id: str
    generation: str
    order: float
    may_have_started: bool


def directory_launches(
    attempts: Mapping[str, ProducingAttempt], root: Path, *, directory: Path | None = None
) -> dict[str, list[DirectoryLaunch]]:
    """Index the physical launches sharing each training directory, opener first.

    :param Mapping[str, ProducingAttempt] attempts: Producing rows across the experiment's studies.
    :param Path root: The artifact root where the tree is now, which holds the launch records.
    :param Path | None directory: When supplied, inspect only this directory's launches.
    :return dict[str, list[DirectoryLaunch]]: Launch records indexed by training directory name.
    """
    launches: dict[str, list[DirectoryLaunch]] = defaultdict(list)
    for identity, producing in attempts.items():
        row = producing.trial
        gen = row.user_attrs.get(GENERATION_ID_ATTR)
        try:
            path = _recorded_trial_dir(row, root)
            opener = None if path is None else _parse_trial_dir_name(path.name)[2]
        except ValueError:
            continue
        if path is None or not isinstance(gen, str) or (directory and path.name != directory.name):
            continue
        may_have_started = not TrainerLaunch(row, root).never_started
        order = float("-inf")
        if identity != opener:
            launched_at = None
            with contextlib.suppress(ValueError):
                launched_at = read_evidence_baseline(
                    _attempt_dir(path.parent, identity)
                ).launched_at
            start = row.datetime_start
            order = launched_at or (0.0 if start is None else start.timestamp())
        launches[path.name].append(DirectoryLaunch(identity, gen, order, may_have_started))
    return launches


def started_trainers(
    attempts: Mapping[str, ProducingAttempt], launches: Iterable[DirectoryLaunch]
) -> list[FrozenTrial]:
    """Find every trial that may have trained in a directory, in launch order.

    :param Mapping[str, ProducingAttempt] attempts: Physical attempts across the experiment.
    :param Iterable[DirectoryLaunch] launches: One directory's physical launch records.
    :return list[FrozenTrial]: Producing rows of the trainers that may have started.
    """
    return [
        attempts[item.attempt_id].trial
        for item in sorted(launches, key=lambda item: item.order)
        if item.may_have_started
    ]


def removed_directory_notes(winner: Winner, root: Path) -> tuple[str, ...]:
    """Say which of the trials a winner stands on have no directory any more.

    Prune deletes the directories of trials that had not won, and a corrected goal or bound can
    make one of them the winner. Its score is recorded, so only its checkpoint is lost.

    :param Winner winner: A selected or published winner.
    :param Path root: The artifact root where the tree is now.
    :raises PhaseSweepError: A trial directory's path could not be inspected.
    :return tuple[str, ...]: One sentence per such trial, in trial order.
    """
    return tuple(
        f"Trial {member.trial_number}'s directory {Path(member.trial_dir).name} was pruned or "
        "removed, so its checkpoint is gone."
        for member in sorted(evidence_members(winner), key=lambda member: member.trial_number)
        if _unavailable_trial_directory(root / member.trial_dir) is not None
    )


def continuing_reruns(
    studies: Sequence[Study],
    trials: Mapping[int, FrozenTrial],
    reruns: Sequence[int],
    root: Path,
    *,
    continues: Callable[[FrozenTrial], bool],
) -> list[int]:
    """Find the reruns that launch where an earlier attempt trained.

    :param Sequence[Study] studies: Every study of the experiment.
    :param Mapping[int, FrozenTrial] trials: The rerunning study's trials by number.
    :param Sequence[int] reruns: Trial numbers of reruns about to launch.
    :param Path root: The artifact root where the tree is now.
    :param Callable[[FrozenTrial], bool] continues: Whether the launch can continue what an earlier
        attempt trained; its directory stays unused otherwise.
    :return list[int]: The reruns that continue an earlier attempt's directory.
    """
    attempts = producing_attempts(studies, root=root)
    launches = directory_launches(attempts, root)
    continuing: list[int] = []
    for number in reruns:
        try:
            sources = list(
                _rerun_directory_sources(
                    trials, trials[number], attempts=attempts, continues=continues
                )
            )
        except PhaseSweepError:
            # Its launch refuses the unresolved directory.
            continue
        if not sources:
            continue
        name = _required_trial_dir(sources[0]).name
        started = started_trainers(attempts, launches.get(name, ()))
        if started and all(not _finished_there(row) and continues(row) for row in started):
            continuing.append(number)
    return continuing


def directory_history(
    launches: Mapping[str, Sequence[DirectoryLaunch]],
    directory: Path,
    trials: Mapping[int, FrozenTrial],
    trial: FrozenTrial,
    attempts: Mapping[str, ProducingAttempt],
    *,
    attempt_id: str | None = None,
) -> tuple[tuple[str, str], ...]:
    """Resolve the attempts before one in a trainer directory, ancestors or ones that may have started.

    :param Mapping[str, Sequence[DirectoryLaunch]] launches: Physical launches by directory name.
    :param Path directory: Trainer directory whose history is being read.
    :param Mapping[int, FrozenTrial] trials: The supplied trial's study rows by number.
    :param FrozenTrial trial: Trial whose rerun lineage identifies its directory ancestors.
    :param Mapping[str, ProducingAttempt] attempts: Producing trials to follow for copied rows.
    :param str | None attempt_id: A finished attempt, which no launch follows, or None before a new launch.
    :raises ProcessCleanupUncertainError: A rerun source or its recorded directory is invalid.
    :return tuple[tuple[str, str], ...]: Their ``(generation_id, attempt_id)``, oldest first.
    """
    candidates = launches.get(directory.name, ())
    known_earlier = {
        identity
        for source in _rerun_directory_sources(
            trials, trial, attempts=attempts, directory=directory
        )
        if isinstance(source.user_attrs.get(GENERATION_ID_ATTR), str)
        and isinstance(identity := source.user_attrs.get(ATTEMPT_ID_ATTR), str)
    }
    earlier = (
        launch
        for launch in candidates
        if launch.attempt_id != attempt_id
        and (launch.attempt_id in known_earlier or launch.may_have_started)
    )
    return tuple(
        (launch.generation, launch.attempt_id)
        for launch in sorted(earlier, key=lambda launch: launch.order)
    )


def _rerun_chain(
    trials: Mapping[int, FrozenTrial],
    trial: FrozenTrial,
    *,
    attempts: Mapping[str, ProducingAttempt] | None = None,
) -> Iterator[FrozenTrial]:
    """Walk a draw from its latest trial to its first, including directory restarts.

    A result taken from another phase stands in the chain as this study's row, so the attempts before it there are none of this draw's. Only a walk that starts at the taken row follows them.

    :param Mapping[int, FrozenTrial] trials: The study's trials by number.
    :param FrozenTrial trial: The first trial to yield.
    :param Mapping[str, ProducingAttempt] | None attempts: Producers to follow for aliases.
    :raises ProcessCleanupUncertainError: A rerun link does not name an earlier draw ancestor.
    :return Iterator[FrozenTrial]: Trials in newest-to-oldest order.
    """
    current = trial
    seen: set[str] = set()
    while True:
        identity = current.user_attrs.get(ATTEMPT_ID_ATTR)
        if attempts is not None and isinstance(identity, str):
            if identity in seen:
                raise ProcessCleanupUncertainError(
                    f"Trial {current.number} has a damaged record: its reruns name attempt "
                    f"{identity!r} twice.",
                    action=OperatorAction.RESTORE_LEDGER,
                )
            seen.add(identity)
            owner = attempts.get(identity)
            if owner is not None and (
                current is trial or taken_from(current) is None or not _finished_there(current)
            ):
                trials, current = owner.rows, owner.trial
        source_number = current.user_attrs.get(RERUN_OF_ATTR)
        source = trials.get(source_number) if type(source_number) is int else None
        if source_number is not None and (source is None or source.number >= current.number):
            raise ProcessCleanupUncertainError(
                f"Trial {current.number} has a damaged record: its {RERUN_OF_ATTR} is "
                f"{source_number!r}, which is not an earlier trial.",
                action=OperatorAction.RESTORE_LEDGER,
            )
        yield current
        if source is None:
            return
        current = source


def retry_sources(
    trials: Mapping[int, FrozenTrial],
    source: FrozenTrial,
    *,
    attempts: Mapping[str, ProducingAttempt] | None = None,
) -> Iterator[FrozenTrial]:
    """Yield the draw's unfinished launches across changes of trainer environment.

    :param Mapping[int, FrozenTrial] trials: The study's trials by number.
    :param FrozenTrial source: The latest launch of the draw.
    :param Mapping[str, ProducingAttempt] | None attempts: Producers to follow for aliases.
    :return Iterator[FrozenTrial]: Possible checkpoint sources, newest first.
    """
    for row in _rerun_chain(trials, source, attempts=attempts):
        if _finished_there(row):
            return
        if TRIAL_DIR_ATTR in row.user_attrs:
            yield row


def _rerun_directory_sources(
    trials: Mapping[int, FrozenTrial],
    trial: FrozenTrial,
    *,
    attempts: Mapping[str, ProducingAttempt] | None = None,
    directory: Path | None = None,
    continues: Callable[[FrozenTrial], bool] | None = None,
) -> Iterator[FrozenTrial]:
    """Yield earlier attempts in the same directory back to its opener, stopping at one whose trainer finished.

    :param Mapping[int, FrozenTrial] trials: The study's trials by number.
    :param FrozenTrial trial: A trial about to launch or one that recorded its directory.
    :param Mapping[str, ProducingAttempt] | None attempts: Producers to follow for aliases.
    :param Path | None directory: Directory selected for launch, if already known.
    :param Callable[[FrozenTrial], bool] | None continues: Select a compatible source before launch.
    :raises ProcessCleanupUncertainError: A source is invalid or its recorded directory is malformed.
    :return Iterator[FrozenTrial]: Directory sources, from the most recent to the opener.
    """
    if continues is not None:
        # Without a match the latest directory supplies the restart reason.
        selected = next(filter(continues, retry_sources(trials, trial)), None)
        if selected is not None:
            directory = _required_trial_dir(selected)
    for index, current in enumerate(_rerun_chain(trials, trial, attempts=attempts)):
        if index and _finished_there(current):
            return
        try:
            recorded = _recorded_trial_dir(current)
        except ValueError as exc:
            raise _unusable_directory_error(current, exc) from exc
        if recorded is None:
            continue
        if directory is None:
            directory = recorded
        if recorded.name != directory.name:
            continue
        if index:
            yield current
        if recorded.name == _own_directory_name(current):
            return


def _finished_there(source: FrozenTrial) -> bool:
    """Say whether a rerun's source trained to the end in its directory, so its rerun opens a fresh one.

    Its last checkpoint has no steps left, so a trainer that loaded it would repeat the result
    that was refused, whatever was fixed since.

    :param FrozenTrial source: A trial that a rerun names.
    :return bool: Whether its trainer finished, interrupted for leaving nothing to score or not.
    """
    return _trainer_seconds(source) is not None


def _own_directory_name(trial: FrozenTrial) -> str | None:
    """Return the name a trial would record if it opened its own directory.

    :param FrozenTrial trial: The trial whose name to derive.
    :return str | None: The name for the trial's recorded attempt, if any.
    """
    attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
    if not isinstance(attempt_id, str) or not attempt_id:
        return None
    return _trial_dir_name(trial.number, attempt_id)


def _unusable_directory_error(owner: FrozenTrial, exc: ValueError) -> ProcessCleanupUncertainError:
    """Refuse a rerun whose source recorded a directory it cannot be found by.

    :param FrozenTrial owner: The trial whose recorded directory is unusable.
    :param ValueError exc: Why it is unusable.
    :return ProcessCleanupUncertainError: Error routed to restoring the ledger.
    """
    return ProcessCleanupUncertainError(
        f"Trial {owner.number} has a damaged record: its {TRIAL_DIR_ATTR} cannot be used: {exc}.",
        action=OperatorAction.RESTORE_LEDGER,
    )


class TrialDirectory(NamedTuple):
    """A trial directory and the attempt that opened it, whose names the trainer sees."""

    path: Path
    opener_number: int
    opener_attempt_id: str
    restart_reason: str | None = None


def _expected_trial_dir_name(
    trials: Mapping[int, FrozenTrial],
    trial: FrozenTrial,
    *,
    attempts: Mapping[str, ProducingAttempt] | None = None,
) -> str | None:
    """Return the directory name a launched trial must have recorded.

    :param Mapping[int, FrozenTrial] trials: The study's trials by number.
    :param FrozenTrial trial: A launched trial.
    :param Mapping[str, ProducingAttempt] | None attempts: Producers for copied rows.
    :return str | None: The name :func:`_trial_dir_for` builds for the trial that opened its
        directory, or ``None`` when that trial records no attempt.
    """
    sources = list(_rerun_directory_sources(trials, trial, attempts=attempts))
    return (
        _own_directory_name(sources[-1])
        if sources
        else _own_directory_name(next(_rerun_chain(trials, trial, attempts=attempts)))
    )


def _trial_dir_for_attempt(
    experiment: Experiment,
    phase_name: str,
    trials: Mapping[int, FrozenTrial],
    trial: FrozenTrial,
    *,
    attempt_id: str,
    continues: Callable[[FrozenTrial], bool],
    recovered: frozenset[int] = frozenset(),
    attempts: Mapping[str, ProducingAttempt] | None = None,
) -> TrialDirectory:
    """Under the experiment lock, reuse an available training directory once its last attempt is provably gone, or open a fresh one.

    :param Experiment experiment: Configuration naming the phase directory.
    :param str phase_name: Phase the attempt runs in.
    :param Mapping[int, FrozenTrial] trials: The study's trials by number.
    :param FrozenTrial trial: The trial about to launch.
    :param str attempt_id: The new attempt, which names a directory it opens itself.
    :param Callable[[FrozenTrial], bool] continues: Whether a source's environment matches.
    :param frozenset[int] recovered: Trial numbers whose cleanup recovery recorded, from
        :func:`phasesweep.engine.attempts._cleanup_recovered_trial_numbers`.
    :param Mapping[str, ProducingAttempt] | None attempts: Producers across the phase's
        studies, which may supply a continuation's physical opener, defaults to None.
    :raises ProcessCleanupUncertainError: The directory's last attempt may still be running,
        or the recorded directory is unusable.
    :raises PhaseSweepError: The directory path could not be inspected.
    :return TrialDirectory: The directory, rebuilt in the current tree, with
        the trial number and attempt that opened it and why it started fresh, if applicable.
    """
    sources = list(_rerun_directory_sources(trials, trial, continues=continues))
    if not sources:
        path = _trial_dir_for(experiment, phase_name, trial.number, attempt_id=attempt_id)
        number = trial.user_attrs.get(RERUN_OF_ATTR)
        rerun_of = trials.get(number) if type(number) is int else None
        restart = (
            "its trainer finished there without a result that counts"
            if rerun_of is not None and _finished_there(rerun_of)
            else None
        )
        return TrialDirectory(path, trial.number, attempt_id, restart)
    root = _experiment_dir(experiment)
    source = sources[0]
    # Without this study's cleanup record, as for an attempt another study launched, the
    # lifecycle decides, so two live processes never write one directory.
    if source.number not in recovered:
        source_dir = _trial_attempt_dir(source, root)
        try:
            lifecycle = _trial_lifecycle(source, root)
        except ValueError:
            lifecycle = None
        # Recovery's own rule for an attempt that needs no signal: a process identity is
        # one it would have to inspect or clean first.
        if source_dir is None or _attempt_process_resolution(source_dir, lifecycle) == "identity":
            raise ProcessCleanupUncertainError(
                f"Trial {source.number} of phase {phase_name!r}: its attempt record"
                f"{'' if source_dir is None else f' {source_dir}'} does not say that its trainer "
                "ended, so its directory cannot be used again.",
                action=OperatorAction.INSPECT_LOGS,
            )
    opener = sources[-1]
    if attempts is not None and _required_trial_dir(source).name != _own_directory_name(opener):
        opener = list(
            _rerun_directory_sources(
                trials, trial, attempts=attempts, directory=_required_trial_dir(source)
            )
        )[-1]
    try:
        path = _required_trial_dir(opener, root)
        name = path.name
        _, _, opener_attempt = _parse_trial_dir_name(name)
        if name != _own_directory_name(opener):
            raise ValueError(f"{name!r} does not name the trial and attempt that opened it")
    except ValueError as exc:
        raise _unusable_directory_error(opener, exc) from exc
    unavailable = _unavailable_trial_directory(path)
    if unavailable is None:
        return TrialDirectory(path, opener.number, opener_attempt)
    return fresh_trial_directory(experiment, phase_name, trial, attempt_id, unavailable)


def fresh_trial_directory(
    experiment: Experiment, phase_name: str, trial: FrozenTrial, attempt_id: str, reason: str
) -> TrialDirectory:
    """Open a fresh directory under the rerun's own names, where it starts at step 0.

    A rerun that cannot continue its trial's directory leaves it alone; later reruns continue
    the new one.

    :param Experiment experiment: Configuration naming the phase directory.
    :param str phase_name: Phase the attempt runs in.
    :param FrozenTrial trial: The rerun about to launch.
    :param str attempt_id: The new attempt, which names the directory.
    :param str reason: Why the rerun cannot continue the earlier directory.
    :return TrialDirectory: The fresh directory, opened by this trial and attempt.
    """
    path = _trial_dir_for(experiment, phase_name, trial.number, attempt_id=attempt_id)
    return TrialDirectory(path, trial.number, attempt_id, reason)


def _unavailable_trial_directory(trial_dir: Path) -> str | None:
    """Describe why a missing directory or unusable link would require a fresh directory.

    :param Path trial_dir: Directory to continue if available.
    :raises PhaseSweepError: The directory path could not be inspected.
    :return str | None: The missing directory or the unusable symlink and its target, if any.
    """
    try:
        is_link = S_ISLNK(trial_dir.lstat().st_mode)
    except FileNotFoundError:
        return f"{trial_dir} is missing"
    except OSError as exc:
        raise PhaseSweepError(
            f"The previous trial directory {trial_dir} could not be inspected: {exc}.",
            action=OperatorAction.RESTORE_TREE,
        ) from exc
    if is_link:
        return broken_symlink_detail(trial_dir.parent, trial_dir.name, require_directory=True)
    return None
