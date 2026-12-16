"""Artifact-root ownership and published-study binding."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Literal, NamedTuple

import optuna

from phasesweep.config.models import Experiment
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    PublishedStudyMissingError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.fingerprints import anchor_trainer_directory
from phasesweep.engine.optuna import published_history_issue
from phasesweep.engine.paths import (
    ARTIFACT_ROOT_BINDING_FILENAME,
    _artifact_root_binding_path,
    _artifact_root_identity,
    _experiment_dir,
    _generation_path,
)
from phasesweep.engine.publication import published_trial_ref, usable_publication
from phasesweep.engine.state import ARTIFACT_ROOT_ATTR
from phasesweep.errors import (
    FRESH_STUDY,
    OTHER_FORMAT_STEP,
    OperatorAction,
    restore_or_new_study,
)
from phasesweep.formats import ARTIFACT_ROOT_BINDING_SCHEMA_VERSION
from phasesweep.runtime.files import (
    atomic_write_text,
    entry_exists,
    journal_file_path,
    local_storage_url,
    storage_locator,
)
from phasesweep.runtime.json import (
    JsonObject,
    RecordFormatError,
    json_text,
    strict_json_loads,
    versioned_object,
)
from phasesweep.runtime.terminal import plural

log = logging.getLogger(__name__)

#: The step for a copy whose original still stands: the copy's records are that sweep's.
_CONTINUE_ORIGINAL_STEP = f"Continue that sweep from its own project, or {FRESH_STUDY}."


def ledger_in_tree(experiment: Experiment) -> bool:
    """Say whether the experiment's journal lies inside its artifact tree, and so moves with it.

    :param Experiment experiment: Experiment whose storage and tree are compared.
    :return bool: Whether the journal file is under the resolved artifact root.
    """
    storage = experiment.resolved_storage
    return storage is not None and journal_file_path(storage).is_relative_to(
        _artifact_root_identity(experiment)
    )


def _ledger_locator(experiment: Experiment) -> str | None:
    """Spell the ledger as the binding records it: by its place in the tree when it is inside.

    A journal inside the tree moves with it, so its place there is what stays the same; a
    journal outside it stays where it is, so its absolute locator is.

    :param Experiment experiment: Experiment whose ledger is named.
    :return str | None: The spelling, or ``None`` for in-memory storage.
    """
    storage = experiment.resolved_storage
    if storage is None:
        return None
    if ledger_in_tree(experiment):
        journal = journal_file_path(storage)
        return f"tree:{journal.relative_to(_artifact_root_identity(experiment)).as_posix()}"
    return storage_locator(storage)


def _storage_key(locator: str | None) -> str | None:
    """Hash a ledger's spelling as the binding stores it.

    :param str | None locator: The spelling (:func:`_ledger_locator`), or ``None``.
    :return str | None: Its SHA-256, or ``None`` for in-memory storage.
    """
    return None if locator is None else hashlib.sha256(locator.encode("utf-8")).hexdigest()


def _journal_beside(experiment: Experiment, recorded_root: str, stored_key: object) -> Path | None:
    """Find where a binding's journal lay beside its recorded root, as this config's lies now.

    A journal outside the tree is spelled by its absolute place, so moving a project that holds
    both the tree and a journal beside it changes that spelling. The journal's place relative to
    the tree now, applied to the recorded root, gives the place it had there. The stored key
    spelling that place shows only that the tree was created with a journal there, not that the
    journal the config names now is that one: :func:`_check_artifact_root_binding` decides.

    :param Experiment experiment: Config presenting the tree.
    :param str recorded_root: The root the binding records, other than the one offered.
    :param object stored_key: The binding's ``storage_key``.
    :return Path | None: That place, when the stored key spells it; else ``None``.
    """
    storage = experiment.resolved_storage
    if storage is None or ledger_in_tree(experiment):
        return None
    journal = journal_file_path(storage)
    # A walk up the parents, since Python 3.11's relative_to cannot step out of the tree.
    shared = next(
        (
            (up, ancestor)
            for up, ancestor in enumerate(Path(_artifact_root_identity(experiment)).parents, 1)
            if journal.is_relative_to(ancestor)
        ),
        None,
    )
    recorded = Path(recorded_root)
    if shared is None or shared[0] > len(recorded.parents):
        return None
    up, ancestor = shared
    beside = recorded.parents[up - 1] / journal.relative_to(ancestor)
    return beside if stored_key == _storage_key(local_storage_url(beside)) else None


def _artifact_root_binding_payload(experiment: Experiment) -> JsonObject:
    """Build the ownership record an artifact root holds for this config.

    :param Experiment experiment: Experiment whose artifact root is bound.
    :return JsonObject: The record; ``artifact_root`` is where the tree is now, and
        ``storage_key`` is the SHA-256 of the ledger's spelling (:func:`_ledger_locator`), or
        ``None`` for in-memory storage.
    """
    return {
        "schema_version": ARTIFACT_ROOT_BINDING_SCHEMA_VERSION,
        "experiment": experiment.experiment,
        "artifact_root": _artifact_root_identity(experiment),
        "storage_key": _storage_key(_ledger_locator(experiment)),
    }


def _root_durable_state_entry(experiment: Experiment) -> str | None:
    """Return the first PhaseSweep state entry in an unbound root, ignoring operator files.

    :param Experiment experiment: Experiment whose artifact root is inspected.
    :raises ArtifactRootConflictError: The artifact root cannot be enumerated.
    :return str | None: The entry name, or ``None``.
    """
    root = _experiment_dir(experiment)
    if not root.is_dir():
        return None
    binding_name = _artifact_root_binding_path(experiment).name
    durable_names = {
        "attempts",
        "generation.yaml",
        "generations",
        "last_successful_generation.yaml",
        "study.journal",
        *(phase.name.casefold() for phase in experiment.phases),
    }
    staging_prefix = f".{binding_name}."
    try:
        for path in root.iterdir():
            name = path.name
            if name in {"run.log", binding_name}:
                continue
            if (
                name.startswith(staging_prefix)
                and name.endswith(".tmp")
                and path.is_file()
                and not path.is_symlink()
            ):
                token = name[len(staging_prefix) : -len(".tmp")]
                if len(token) == 16 and all(character in "0123456789abcdef" for character in token):
                    continue
            # These entries share a namespace on case-insensitive filesystems.
            if name.casefold() in durable_names:
                return name
        return None
    except OSError as exc:
        raise ArtifactRootConflictError(
            f"Cannot inspect artifact root {_artifact_root_identity(experiment)!r}: {exc}.",
            action=OperatorAction.RESTORE_TREE,
        ) from exc


def _binding_mismatch(
    path: Path,
    raw: JsonObject,
    expected: Mapping[str, object],
    experiment: Experiment,
    *,
    beside: Path | None = None,
) -> ArtifactRootConflictError:
    """Name which recorded field of an artifact root's binding differs.

    The config's ``storage`` line is unchanged when a tree left its journal beside the recorded
    root (:func:`_journal_beside`), so restoring it is no step: a copy is sent back to its
    standing original, and a tree moved away from that journal is given the ``storage`` value
    that names it.

    :param Path path: Binding file that was read.
    :param JsonObject raw: The parsed binding.
    :param Mapping[str, object] expected: The binding this config would write.
    :param Experiment experiment: Config whose experiment and storage are checked.
    :param Path | None beside: The journal standing where the binding's journal lay beside its
        recorded root, which the caller found to hold the tree's studies, defaults to None.
    :return ArtifactRootConflictError: The refusal, with the step that fits its cause.
    """
    root = expected["artifact_root"]
    causes: list[str] = []
    names: list[str] = []
    if raw.get("experiment") != expected["experiment"]:
        causes.append(f"for experiment {raw.get('experiment')!r}, not {experiment.experiment!r}")
        names.append("`experiment`")
    if raw.get("storage_key") != expected["storage_key"]:
        causes.append("with a different storage ledger than this config names")
        names.append("`storage`")
    if not causes:
        return ArtifactRootConflictError(
            f"Artifact-root binding {path} is malformed: it records fields this PhaseSweep "
            "does not write.",
            action=OperatorAction.RESTORE_TREE,
        )
    recorded = raw.get("artifact_root")
    if names == ["`storage`"] and beside is not None and isinstance(recorded, str):
        if _tree_still_at(recorded, str(root)):
            return ArtifactRootConflictError(
                f"Artifact root {root!r} is a copy of {recorded!r}, which still stands with its "
                f"storage ledger {beside}.",
                action=OperatorAction.FIX_CONFIG,
                remediation=_CONTINUE_ORIGINAL_STEP,
            )
        return ArtifactRootConflictError(
            f"Artifact root {root!r} was moved away from its storage ledger {beside}.",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                f"Set `storage: journal:///{beside}` to continue its sweep, or {FRESH_STUDY}."
            ),
        )
    return ArtifactRootConflictError(
        f"Artifact root {root!r} was created {', and '.join(causes)}.",
        action=OperatorAction.FIX_CONFIG,
        remediation=restore_or_new_study(f"the {' and '.join(names)} this tree was created with"),
    )


def _artifact_access_refusal(error: PermissionError, fallback: Path) -> ArtifactRootConflictError:
    """Explain how to restore access to a path the artifact tree needs.

    :param PermissionError error: OS refusal, which normally names the path.
    :param Path fallback: Path to report if the refusal names none.
    :return ArtifactRootConflictError: Refusal carrying the restore-permissions action.
    """
    return ArtifactRootConflictError(
        f"The current user cannot access {error.filename or fallback} (permission denied).",
        action=OperatorAction.RESTORE_TREE,
    )


def _artifact_path_mode(path: Path) -> int:
    """Read a path's mode without treating denied access as a missing entry.

    :param Path path: Path to inspect, following symlinks.
    :raises ArtifactRootConflictError: The current user cannot access the path.
    :return int: The mode from stat, or zero when no entry exists at the path.
    """
    try:
        return path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return 0
    except PermissionError as exc:
        raise _artifact_access_refusal(exc, path) from exc


def study_started(experiment: Experiment) -> bool:
    """Say whether the configured artifact root holds evidence of a started study.

    :param Experiment experiment: Config locating the tree and its journal.
    :raises ArtifactRootConflictError: Access to the tree or the journal is denied.
    :return bool: Whether the root is a directory holding its binding, a current-generation
        pointer or the journal.
    """
    storage = experiment.resolved_storage
    return S_ISDIR(_artifact_path_mode(_experiment_dir(experiment))) and any(
        S_ISREG(_artifact_path_mode(path))
        for path in (
            _artifact_root_binding_path(experiment),
            _generation_path(experiment),
            *(() if storage is None else (journal_file_path(storage),)),
        )
    )


def absent_tree_journal(experiment: Experiment) -> Path | None:
    """Name the journal a tree's records show existed, when it is no longer there.

    The ledger claim creates the journal's directory before it binds the tree, and a run opens
    its first study, which creates the journal, before it claims a generation. So the directory
    of the journal a tree's binding names existed, and with a current-generation pointer so did
    the journal: either gone, as when it lies on a drive that is not mounted, puts the tree's
    trials out of reach rather than shows there are none. A bound tree without a generation
    whose journal file alone is missing is a run stopped before its first study, which the next
    run continues. A binding naming another journal is refused with its own step
    (:func:`_check_artifact_root_binding`).

    :param Experiment experiment: Config whose tree and journal are checked.
    :return Path | None: The journal, or ``None`` when it stands, the tree names another journal
        or none, or a path cannot be inspected.
    """
    storage = experiment.resolved_storage
    if storage is None:
        return None
    try:
        binding = _read_artifact_root_binding(
            _artifact_root_binding_path(experiment), record="Artifact root"
        )
        if binding.get("storage_key") != _storage_key(_ledger_locator(experiment)):
            return None
        journal = journal_file_path(storage)
        shown = journal if entry_exists(_generation_path(experiment)) else journal.parent
        return None if entry_exists(shown) else journal
    except (OSError, ValueError):
        # The read that needs an unreadable binding or path refuses it with its own step.
        return None


def _read_artifact_root_binding(path: Path, *, record: str) -> JsonObject:
    """Read the binding's format before interpreting any fields or generation pointers.

    :param Path path: The binding file.
    :param str record: Operator- or agent-visible name for the artifact root.
    :raises OSError: The binding cannot be read.
    :raises RecordFormatError: The root uses another format.
    :raises ValueError: The binding is malformed.
    :return JsonObject: The binding in the supported format.
    """
    return versioned_object(
        strict_json_loads(path.read_text(encoding="utf-8")),
        record=record,
        version=ARTIFACT_ROOT_BINDING_SCHEMA_VERSION,
    )


class BindingCheck(NamedTuple):
    """What a tree's binding records, as :func:`_check_artifact_root_binding` judged it."""

    #: The artifact root the binding records, or ``None`` when it records nothing yet.
    recorded_root: str | None
    #: Set when only the place of the journal the config names matched the binding.
    by_place: PlaceMatch | None


class PlaceMatch(NamedTuple):
    """A binding matched only by where its journal lay beside the recorded root.

    The match stands when the journal the config names holds a study publishing into the
    recorded root or the tree's present one, which the caller that replays journals decides
    (:func:`phasesweep.engine.ledger.validate_ledger`).
    """

    #: The storage refusal for a journal that holds none of the tree's studies.
    refusal: ArtifactRootConflictError
    #: What stands where the binding's journal lay, or ``None`` when that place is vacated.
    left_behind: Path | None
    #: The refusal naming ``left_behind``, for when that journal is the one holding the studies.
    left_behind_refusal: ArtifactRootConflictError | None


def _check_artifact_root_binding(experiment: Experiment) -> BindingCheck:
    """Check a tree's experiment and ledger ownership from its binding, reading no ledger.

    The binding records where the tree was when it was last written. A different place is a
    tree that was moved or renamed with its contents, or copied: what it holds is the same
    experiment's, so only the experiment and the ledger are compared. A journal beside the tree
    is spelled by its absolute place, which a project moved whole changes, so the binding also
    matches a journal lying where it lay relative to the recorded root (:func:`_journal_beside`).
    The place shows nothing about whose journal it is: a tree moved alone into another project
    finds that project's journal there. So the match is returned unconfirmed, and
    :func:`phasesweep.engine.ledger.validate_ledger`, which every command's ledger read passes
    through, accepts it only when the journal it replays holds a study publishing into the
    recorded root, or into the present one after an interrupted move pass. Whether anything
    stands at the old place decides nothing: a new project created at a renamed project's old
    path puts another sweep's journal there.

    :param Experiment experiment: Config whose experiment and storage must agree.
    :return BindingCheck: The recorded root and, for a match by place, the refusals it
        stands under.
    :raises ArtifactRootConflictError: The binding is unreadable, malformed or names another
        owner, or the root holds unmarked PhaseSweep state.
    """
    path = _artifact_root_binding_path(experiment)
    expected = _artifact_root_binding_payload(experiment)
    try:
        raw = _read_artifact_root_binding(
            path, record=f"Artifact root {expected['artifact_root']!r}"
        )
    except FileNotFoundError:
        durable_entry = _root_durable_state_entry(experiment)
        if durable_entry is not None:
            raise ArtifactRootConflictError(
                f"Artifact root {expected['artifact_root']!r} contains unmarked "
                f"PhaseSweep state entry {durable_entry!r} but no supported format marker.",
            ) from None
        return BindingCheck(None, None)
    except PermissionError as exc:
        raise _artifact_access_refusal(exc, path) from exc
    except RecordFormatError as exc:
        raise ArtifactRootConflictError(f"{exc}.", remediation=OTHER_FORMAT_STEP) from exc
    except (OSError, ValueError) as exc:
        raise ArtifactRootConflictError(
            f"Artifact-root binding {path} is unreadable or malformed: {exc}.",
            action=OperatorAction.RESTORE_TREE,
        ) from exc
    recorded = raw.get("artifact_root")
    stored_key = raw.get("storage_key")
    beside = (
        _journal_beside(experiment, recorded, stored_key)
        if isinstance(recorded, str)
        and recorded != expected["artifact_root"]
        and stored_key != expected["storage_key"]
        else None
    )
    by_place = None
    if beside is not None:
        standing = beside if _artifact_path_mode(beside) else None
        by_place = PlaceMatch(
            _binding_mismatch(path, raw, expected, experiment),
            standing,
            None
            if standing is None
            else _binding_mismatch(path, raw, expected, experiment, beside=standing),
        )
        expected = expected | {"storage_key": stored_key}
    if not isinstance(recorded, str) or raw | {"artifact_root": expected["artifact_root"]} != (
        expected
    ):
        raise _binding_mismatch(path, raw, expected, experiment)
    return BindingCheck(recorded, by_place)


def _write_artifact_root_binding(experiment: Experiment) -> None:
    """Write the ownership record, naming where the tree is now.

    :param Experiment experiment: Experiment whose artifact root is claimed.
    :raises ArtifactRootConflictError: The record could not be written.
    """
    expected = _artifact_root_binding_payload(experiment)
    try:
        atomic_write_text(_artifact_root_binding_path(experiment), json_text(expected))
    except OSError as exc:
        raise ArtifactRootConflictError(
            f"Could not bind artifact root {expected['artifact_root']!r} to "
            f"its storage ledger: {exc}.",
            action=OperatorAction.RESTORE_TREE,
        ) from exc


def _claim_study_artifact_root(
    study: optuna.Study, experiment: Experiment, *, trainer: Path | None
) -> None:
    """Record the artifact root an already-checked study publishes into.

    The root anchors the study's relative trainer-directory name, so a name that means a
    directory only beside the earlier root is named for the new one first
    (:func:`phasesweep.engine.fingerprints.anchor_trainer_directory`). A study whose name the
    command cannot place without knowing the trainer directory keeps its earlier root, which
    readers take as a moved tree, as after an interrupted move pass; the next command that
    knows the trainer directory records it.

    :param optuna.Study study: Phase study that :func:`_check_study_artifact_root`
        just reported as claimable or moved.
    :param Experiment experiment: Config whose resolved artifact root the study publishes into.
    :param Path | None trainer: The directory the trainer runs in, or ``None`` for a command
        that starts no trainer with ``execution.cwd`` unset.
    """
    if not anchor_trainer_directory(study, experiment, trainer):
        return
    offered = _artifact_root_identity(experiment)
    study.set_user_attr(ARTIFACT_ROOT_ATTR, offered)
    log.info("Bound study %s to artifact root %s", study.study_name, offered)


#: How a study's recorded root relates to the tree a config presents: none recorded yet
#: (``"claim"``), that tree (``"bound"``), or where that tree was before it moved (``"moved"``).
StudyRoot = Literal["claim", "bound", "moved"]


def _tree_still_at(root: str, offered: str) -> bool:
    """Say whether another artifact tree still holds its binding at a recorded root.

    :param str root: Recorded artifact root.
    :param str offered: Current artifact root, whose old spelling can still resolve after a rename.
    :return bool: Whether a different tree's binding is there, or the place cannot be inspected.
    """
    try:
        return entry_exists(Path(root) / ARTIFACT_ROOT_BINDING_FILENAME) and not Path(
            root
        ).samefile(offered)
    except OSError:
        return True


def _sweep_running_in(root: str) -> bool:
    """Say whether a sweep, or a trainer it started, runs in the tree at a recorded root.

    A run holds the tree's experiment lock; a trainer whose controller died holds only the
    sweep's marker, which records the root (:func:`phasesweep.engine.locking.sweep_marker_held`).

    :param str root: Recorded artifact root, where another tree still stands.
    :raises UnsafeLockPathError: The lock directory holding the sweep markers is unusable.
    :return bool: Whether its lock or a marker recording it is held, or a lock or marker
        cannot be probed.
    """
    # The lock module imports the ledger module, which imports this one.
    from phasesweep.engine.locking import experiment_lock_held, sweep_marker_held

    try:
        return experiment_lock_held(Path(root)) or sweep_marker_held(root)
    except OSError:
        return True


def _holds_mlflow_runs(experiment: Experiment) -> bool:
    """Say whether the tree records the MLflow experiment its runs are in.

    The record is written before the tree's first MLflow run is created, so a tree without it
    names no run, whatever its config says now.

    :param Experiment experiment: Config presenting the tree.
    :return bool: Whether the source record is there, or its place cannot be inspected.
    """
    # The tracking session module reads trees through the engine, which imports this one.
    from phasesweep.tracking.session import SOURCE_FILE, tracking_root

    try:
        return entry_exists(tracking_root(experiment) / SOURCE_FILE)
    except OSError:
        return True


def refuse_copy_sharing_original(experiment: Experiment, recorded_root: str | None) -> None:
    """Refuse to write to or recover in a copy of a tree that shares what it writes or signals.

    A copy becomes a sweep of its own only when nothing it writes or signals is shared with
    its original, which still stands at the recorded root. While a sweep, or a trainer it
    started, runs there, the copy's attempt records, and any ledger, may name those trainers
    as the copy's own interrupted attempts, which recovering them would stop. A copy taken
    while the original was idle is refused too, since telling the two apart needs every
    copied study and the attempt registry read before the claim. A copy holding MLflow records
    names its original's runs, which any delivery from it would retag and end, so it is
    refused for as long as the original stands, running or idle. The copy carries its
    original's binding until a write records its own, so the binding names the original
    whatever studies the config loads, or with no ledger at all. That write passes this
    refusal and moves the binding last (:func:`phasesweep.engine.ledger._record_roots`), so
    once the binding names the copy, its records name neither the original's trainers nor its
    runs. To fork once that sweep stops, the copy needs its own lock, no MLflow records and
    either no ledger or one inside it. An outside journal, the original's explicit one or a
    copy of the one beside its tree, holds the original's studies, so the copy is refused for
    as long as the original stands. A config whose phases load none of those studies would
    still write its own into that journal.

    :param Experiment experiment: Config presenting the tree.
    :param str | None recorded_root: The root the tree's binding records, from
        :func:`_check_artifact_root_binding`.
    :raises ArtifactRootConflictError: A tree still stands at the recorded root, and a sweep or
        one of its trainers runs there, or this copy holds MLflow records naming its runs, or
        its journal lies outside it, or both trees name the same experiment lock.
    :raises UnsafeLockPathError: The lock directory holding the sweep markers is unusable.
    """
    offered = _artifact_root_identity(experiment)
    if (
        recorded_root is None
        or recorded_root == offered
        or not _tree_still_at(recorded_root, offered)
    ):
        return
    from phasesweep.engine.locking import EXPERIMENT_LOCK_FILENAME

    holds_runs = _holds_mlflow_runs(experiment)
    can_fork = not holds_runs and (
        experiment.resolved_storage is None or ledger_in_tree(experiment)
    )
    if can_fork:
        # Once we take a shared inode's lock, the second probe sees our own lock as a
        # running original. Waiting cannot make that copy independent.
        try:
            shared_lock = (Path(offered) / EXPERIMENT_LOCK_FILENAME).samefile(
                Path(recorded_root) / EXPERIMENT_LOCK_FILENAME
            )
        except OSError:
            shared_lock = False
        if shared_lock:
            raise ArtifactRootConflictError(
                f"Artifact roots {offered!r} and {recorded_root!r} use the same experiment lock.",
                action=OperatorAction.FIX_CONFIG,
                remediation=(
                    "Continue from the original project, or copy the whole idle project "
                    "without hard links and rerun in that copy."
                ),
                copy_shares="lock",
            )
    if _sweep_running_in(recorded_root):
        message = (
            f"A sweep, or a trainer it started, is running in artifact root {recorded_root!r}, "
            "which this tree was copied from, so this copy's records may name that sweep's "
            "running trainers."
        )
        if can_fork:
            raise ArtifactRootConflictError(
                message,
                action=OperatorAction.RETRY,
                remediation=(
                    f"Rerun here once that sweep and its trainers have stopped, or {FRESH_STUDY}."
                ),
                copy_shares="trainers",
            )
        raise ArtifactRootConflictError(
            message,
            action=OperatorAction.FIX_CONFIG,
            remediation=_CONTINUE_ORIGINAL_STEP,
            copy_shares="mlflow_runs" if holds_runs else "journal",
        )
    if holds_runs:
        raise ArtifactRootConflictError(
            f"Artifact root {offered!r} is a copy of {recorded_root!r}, which still stands, and "
            "its MLflow records name that tree's runs, which a write here would retag.",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                f"Continue that sweep from its own project, or {FRESH_STUDY}; for this copy to "
                "replace it, move that tree away first."
            ),
            copy_shares="mlflow_runs",
        )
    if experiment.resolved_storage is not None and not ledger_in_tree(experiment):
        raise ArtifactRootConflictError(
            f"Artifact root {offered!r} is a copy of {recorded_root!r}, which still stands, and "
            "its journal lies outside the copy, so the studies in it are that tree's.",
            action=OperatorAction.FIX_CONFIG,
            remediation=_CONTINUE_ORIGINAL_STEP,
            copy_shares="journal",
        )


def _check_study_artifact_root(
    study: optuna.Study, experiment: Experiment, *, bound: bool
) -> StudyRoot:
    """Refuse a study that publishes into another tree, or holds trials but records no root.

    A study records the root it publishes into. A different one is this tree before a move,
    or a copy taken over as a sweep of its own, when the ledger lies inside the tree, which
    only this tree reaches; a copy whose original's sweep is running, or whose journal lies
    outside it while its original stands, was refused already
    (:func:`refuse_copy_sharing_original`). A different root is also a move when the tree
    presenting the study is bound and no tree is left at the recorded root. Otherwise two
    trees claim one ledger. A bound tree is then a copy whose original moved away and
    recorded its new root, or a project sharing an explicit journal with another that
    recorded this study first; restoring this config would still run the trainer from here,
    so the step is to continue from that sweep's own project. An unbound one is a config
    whose ``workdir`` or ``experiment`` changed, so the step restores them.

    :param optuna.Study study: Phase study whose recorded root is checked.
    :param Experiment experiment: Config supplying the artifact root.
    :param bool bound: Whether the tree presenting the study holds its binding.
    :return StudyRoot: How the recorded root relates to this config's tree.
    :raises ArtifactRootConflictError: The study records another tree's root, or holds trials
        but records no root.
    """
    if ARTIFACT_ROOT_ATTR not in study.user_attrs:
        trial_count = len(study.get_trials(deepcopy=False))
        if trial_count:
            raise ArtifactRootConflictError(
                f"Study {study.study_name!r} holds {plural(trial_count, 'trial')} but records no "
                "artifact root, which is unsupported PhaseSweep state.",
            )
        return "claim"
    offered = _artifact_root_identity(experiment)
    recorded = study.user_attrs[ARTIFACT_ROOT_ATTR]
    if recorded == offered:
        return "bound"
    if isinstance(recorded, str) and (
        ledger_in_tree(experiment) or (bound and not _tree_still_at(recorded, offered))
    ):
        return "moved"
    raise ArtifactRootConflictError(
        f"Study {study.study_name!r} publishes into artifact root {recorded!r}, but this "
        f"config offers {offered!r}.",
        action=OperatorAction.FIX_CONFIG,
        remediation=_CONTINUE_ORIGINAL_STEP
        if bound
        else restore_or_new_study(
            "the `workdir` and `experiment` that give the recorded artifact root"
        ),
        copy_shares="journal" if bound else None,
    )


def moved_tree_notice(recorded: str, offered: str) -> str:
    """Say once that a moved tree's records now name where it is.

    :param str recorded: The root the tree's binding recorded.
    :param str offered: Where the tree is now.
    :return str: The one-line notice.
    """
    return f"Artifact tree moved from {recorded} to {offered}; its records now name the new place."


def _check_published_phase_studies(
    experiment: Experiment,
    loaded: Mapping[str, Sequence[optuna.Study]],
    *,
    from_phase: str | None = None,
) -> None:
    """Refuse an unusable publication, then require the published history of phases that would run.

    :param Experiment experiment: Experiment whose current publication is checked.
    :param Mapping[str, Sequence[optuna.Study]] loaded: Every persistent study of each phase.
    :param str | None from_phase: Resume point; earlier phases only load winners.
    :raises PublishedStudyMissingError: A reached published trial or its history is missing.
    :raises PublicationAccessError: The last publication cannot be read.
    :raises PublicationIntegrityError: The last publication no longer validates.
    :raises StudyStorageUnavailableError: A published study's trials cannot be read.
    """
    validated = usable_publication(experiment)
    if not experiment.persistent or validated is None:
        return
    for _index, phase in experiment.phases_from(from_phase):
        phase_name = phase.name
        if (winner := validated.winners.get(phase_name)) is None:
            continue
        try:
            missing = published_history_issue(
                loaded.get(phase_name, ()), published_trial_ref(winner)
            )
        except Exception as exc:
            raise StudyStorageUnavailableError.rewrap(
                exc,
                f"Could not inspect persistent study storage for published phase {phase_name!r}.",
            ) from exc
        if missing is None:
            continue
        raise PublishedStudyMissingError(
            f"Published generation {validated.generation_id!r} records a selected trial for "
            f"phase {phase_name!r}, but its persistent study {missing}."
        )
