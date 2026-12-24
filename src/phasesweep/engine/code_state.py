"""The trainer code each trial launched under, read from git, and the warnings when it changes.

PhaseSweep reads only the git work tree that contains the trainer's working directory, with
read-only git commands, and records per trial launch the commit, a digest of the commit's file
listing and a digest of ``git diff`` against it. Both digests leave out the sweep config the run
was launched from, so a commit or edit that only touches that config is the same code. Untracked
files are not in the state; a digest recorded at every launch, with a state or without, covers
those that can hold trainer code. Each distinct uncommitted diff is saved once as an owner-only
patch under ``<artifact root>/code``; the patch never leaves the machine through a tracker or MCP.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from threading import Lock
from typing import TypedDict

import optuna

import phasesweep.engine.fingerprints as fingerprint_ops
import phasesweep.engine.paths as path_ops
from phasesweep.config.common import is_sha256_hex
from phasesweep.config.models import Experiment
from phasesweep.engine.state import CODE_STATE_ATTR, TRAINER_FILES_ATTR
from phasesweep.runtime.files import private_atomic_create_text
from phasesweep.runtime.terminal import Fact, PhaseWarning, display_path, numbered, plural

log = logging.getLogger("phasesweep.engine.code_state")

#: Directory under the artifact root holding one ``<diff digest>.patch`` per distinct diff.
PATCH_DIRNAME = "code"
_GIT_COMMAND_TIMEOUT_SECONDS = 10
# SHA-1 repositories name commits with 40 hex digits and SHA-256 repositories with 64.
_GIT_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# ``git rev-parse --local-env-vars``: a git hook exports these for its own repository.
_GIT_REPOSITORY_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
        "GIT_OBJECT_DIRECTORY",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_GRAFT_FILE",
        "GIT_INDEX_FILE",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_REPLACE_REF_BASE",
        "GIT_PREFIX",
        "GIT_SHALLOW_FILE",
        "GIT_COMMON_DIR",
    }
)
# Characters of a commit or digest that a summary line shows.
_SHORT = 12


class CodeState(TypedDict):
    """The trainer code one trial launched under.

    ``tree`` digests the commit's file listing and ``diff`` the uncommitted changes to tracked
    files (``None`` for a clean tree), both without the sweep config; together they identify the
    code, so two commits that differ only in the config are the same state.
    """

    commit: str
    tree: str
    diff: str | None


class CodeStateGroup(CodeState):
    """One distinct code state and the trials that ran under it, ascending."""

    trials: list[int]


def _git_stdout(cwd: Path, *args: str) -> str | None:
    """Run one read-only git command in ``cwd`` and return its standard output.

    Standard input is closed because the caller may be a stdio server whose input is a protocol.

    :param Path cwd: Directory to run git in.
    :param str args: Git subcommand and its arguments.
    :return str | None: Standard output, or ``None`` when git fails, times out or exits nonzero.
    """
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env={
                **{k: v for k, v in os.environ.items() if k not in _GIT_REPOSITORY_ENV},
                "GIT_OPTIONAL_LOCKS": "0",
            },
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_GIT_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


_NO_GIT = "no `git` program on PATH"


def _git_missing() -> bool:
    """Say whether the controller's ``PATH`` holds no git program, as distinct from no work tree.

    :return bool: Whether a git command cannot start at all.
    """
    return shutil.which("git") is None


def patch_dir(experiment: Experiment) -> Path:
    """Return the directory holding an experiment's saved patches.

    :param Experiment experiment: The experiment.
    :return Path: ``<artifact root>/code``.
    """
    return path_ops._experiment_dir(experiment) / PATCH_DIRNAME


def patch_path(experiment: Experiment, digest: str) -> Path:
    """Return where the patch of the uncommitted diff with this digest is saved.

    :param Experiment experiment: The experiment.
    :param str digest: The diff digest a code state recorded.
    :return Path: ``<artifact root>/code/<digest>.patch``.
    """
    return patch_dir(experiment) / f"{digest}.patch"


def _work_tree_top(cwd: Path) -> Path | None:
    """Return the top of the git work tree that contains ``cwd``.

    :param Path cwd: Effective trainer working directory.
    :return Path | None: The resolved top, or ``None`` outside a work tree or when git fails.
    """
    top = _git_stdout(cwd, "rev-parse", "--show-toplevel")
    return None if top is None else Path(top.removesuffix("\n")).resolve()


def _excluded_path(top: Path, config_file: Path | None) -> str | None:
    """Return the sweep config's path relative to the top of the work tree.

    :param Path top: Top of the work tree.
    :param Path | None config_file: The sweep config, or ``None``.
    :return str | None: The POSIX path, or ``None`` when there is none or it is outside the tree.
    """
    try:
        return None if config_file is None else config_file.resolve().relative_to(top).as_posix()
    except ValueError:
        return None


class CodeStateReader:
    """Read the trainer's code state for one invocation, once per trial launch.

    The file listing of a commit cannot change, so it is digested once per commit an
    invocation sees; the commit and the uncommitted diff are read again at every launch, so an
    edit or a commit between two trials is caught. Parallel launches share the work-tree
    setup and the digests of file listings, then read their diffs independently.
    """

    def __init__(self, experiment: Experiment, config_file: Path | None) -> None:
        """Hold what a read needs; no git command runs until :meth:`read`.

        :param Experiment experiment: The experiment whose trainer directory is read.
        :param Path | None config_file: The sweep config left out of both digests, or ``None``.
        """
        self.cwd = fingerprint_ops.trainer_directory(experiment)
        self.experiment = experiment
        self._config_file = config_file
        # The work tree's top cannot move under a running invocation, so the first read that
        # finds it fixes the config's excluded path.
        self._top: Path | None = None
        self._excluded: str | None = None
        self._trees: dict[str, str] = {}
        self._lock = Lock()
        # A session that cannot read the state says so once, not at every launch.
        self._unrecorded_warned = False

    def read(self) -> tuple[CodeState, str] | None:
        """Read the commit, the digest of its files and the uncommitted diff.

        :return tuple[CodeState, str] | None: The state and the diff text, empty for a clean
            tree, or ``None`` outside a work tree or when git fails.
        """
        head = _git_stdout(self.cwd, "rev-parse", "HEAD")
        commit = None if head is None else head.strip()
        if commit is None or _GIT_COMMIT_PATTERN.fullmatch(commit) is None:
            return None
        with self._lock:
            if self._top is None:
                top = _work_tree_top(self.cwd)
                if top is None:
                    return None
                self._excluded = _excluded_path(top, self._config_file)
                self._top = top
            excluded = self._excluded
            tree = self._trees.get(commit)
            if tree is None:
                # --full-tree lists the whole repository, not only the part below cwd.
                listing = _git_stdout(self.cwd, "ls-tree", "-r", "--full-tree", "-z", commit)
                if listing is None:
                    return None
                files = [
                    entry
                    for entry in listing.split("\0")
                    if entry and entry.partition("\t")[2] != excluded
                ]
                tree = hashlib.sha256("\0".join(files).encode()).hexdigest()
                self._trees[commit] = tree
        # An exclude pathspec needs an include beside it; literal keeps glob characters in the
        # config's name from excluding other files.
        pathspec = ("--", ":(top)") + (
            () if excluded is None else (f":(top,literal,exclude){excluded}",)
        )
        # Against the commit just read, so a commit made between the two calls cannot pair one
        # commit with another's diff. The flags keep configured diff drivers, text conversions
        # and colors out, and --no-relative keeps diff.relative from narrowing it to cwd.
        diff = _git_stdout(
            self.cwd,
            "diff",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--no-relative",
            commit,
            *pathspec,
        )
        if diff is None:
            return None
        digest = hashlib.sha256(diff.encode()).hexdigest() if diff else None
        return {"commit": commit, "tree": tree, "diff": digest}, diff

    def trainer_files(self) -> str:
        """Digest the stamps of the files the trial command names and of the work tree's untracked Python files.

        :return str: The digest; outside a git work tree it covers the named files alone.
        """
        untracked = _git_stdout(
            self.cwd, "ls-files", "--others", "--exclude-standard", "-z", "--", ":(top)*.py"
        )
        words = re.split(r"[\s'\"=;&|()]+", self.experiment.trial_command)
        stamps = []
        for name in sorted({*(untracked or "").split("\0"), *words}):
            try:
                info = (self.cwd / name).stat()
            except (OSError, ValueError):
                continue
            if stat.S_ISREG(info.st_mode):
                stamps.append((name, info.st_size, info.st_mtime_ns))
        return hashlib.sha256(repr(stamps).encode("utf-8", "surrogateescape")).hexdigest()

    def claim_unrecorded_warning(self) -> bool:
        """Claim the invocation's warning about a trial with no code state.

        :return bool: Whether this caller is the first to claim the warning.
        """
        with self._lock:
            if self._unrecorded_warned:
                return False
            self._unrecorded_warned = True
            return True

    def capture(self) -> CodeState | None:
        """Read the code state and save its diff once, owner-only, under its digest.

        A patch that cannot be written warns and leaves the state recorded, because the state
        alone still tells two launches apart.

        :return CodeState | None: The state, or ``None`` outside a work tree or when git fails.
        """
        read = self.read()
        if read is None:
            return None
        state, diff = read
        if (
            state["diff"] is not None
            and not (path := patch_path(self.experiment, state["diff"])).exists()
        ):
            try:
                private_atomic_create_text(path, diff)
            except FileExistsError:
                pass
            except OSError as exc:
                log.warning("Could not save the uncommitted changes to %s: %s", path, exc)
        return state


def checked_code_state(value: object) -> CodeState:
    """Validate a recorded code state.

    :param object value: The decoded record.
    :raises ValueError: It is not a mapping of exactly commit, tree and diff in their forms.
    :return CodeState: The state.
    """
    fields = value if isinstance(value, dict) else {}
    commit, tree, diff = (fields.get(key) for key in ("commit", "tree", "diff"))
    if (
        set(fields) != {"commit", "tree", "diff"}
        or not isinstance(commit, str)
        or _GIT_COMMIT_PATTERN.fullmatch(commit) is None
        or not is_sha256_hex(tree)
        or not (diff is None or is_sha256_hex(diff))
    ):
        raise ValueError("code state is damaged")
    return {"commit": commit, "tree": tree, "diff": diff}


def trial_code_state(trial: optuna.trial.FrozenTrial | optuna.Trial) -> CodeState | None:
    """Read the code state a trial recorded at launch.

    :param optuna.trial.FrozenTrial | optuna.Trial trial: The trial.
    :return CodeState | None: Its state, or ``None`` when it recorded none.
    """
    try:
        return checked_code_state(trial.user_attrs.get(CODE_STATE_ATTR))
    except ValueError:
        return None


def same_code(first: CodeState, second: CodeState) -> bool:
    """Say whether two states are the same trainer code, whatever their commits.

    :param CodeState first: One state.
    :param CodeState second: The other.
    :return bool: Whether their file and diff digests agree.
    """
    return (first["tree"], first["diff"]) == (second["tree"], second["diff"])


def trial_code_identity(trial: optuna.trial.FrozenTrial | optuna.Trial) -> str:
    """Identify the code a launched trial ran by its code state, if git gave one, and its trainer files.

    :param optuna.trial.FrozenTrial | optuna.Trial trial: The trial.
    :return str: Equal for two trials that ran the same code.
    """
    state = trial_code_state(trial)
    shown = "no git" if state is None else f"{state['tree']}:{state['diff']}"
    return f"{shown}:{trial.user_attrs.get(TRAINER_FILES_ATTR)}"


def group_code_states(members: Iterable[tuple[int, CodeState]]) -> list[CodeStateGroup]:
    """Group trials by the code they ran under, each group named by its first trial's commit.

    :param Iterable[tuple[int, CodeState]] members: Trial numbers with a state each; a trial
        may appear under several states.
    :return list[CodeStateGroup]: The distinct states, ordered by their first trial.
    """
    groups: dict[tuple[str, str | None], CodeStateGroup] = {}
    for number, state in sorted(members, key=lambda member: member[0]):
        group = groups.setdefault(
            (state["tree"], state["diff"]),
            {"commit": state["commit"], "tree": state["tree"], "diff": state["diff"], "trials": []},
        )
        if number not in group["trials"]:
            group["trials"].append(number)
    return list(groups.values())


def study_code_states(trials: Iterable[optuna.trial.FrozenTrial]) -> list[CodeStateGroup]:
    """Group a study's trials by the code state each recorded at launch.

    :param Iterable[optuna.trial.FrozenTrial] trials: The study's trials.
    :return list[CodeStateGroup]: The distinct states, ordered by their first trial.
    """
    return group_code_states(
        (trial.number, state) for trial in trials if (state := trial_code_state(trial)) is not None
    )


def code_states_text(groups: Sequence[CodeStateGroup]) -> str:
    """Name each code state by its short commit and diff digest, with the trials under it.

    :param Sequence[CodeStateGroup] groups: The distinct states, at least one.
    :return str: For example ``commit 1a2b3c4d5e6f (trials 0-2); commit 1a2b3c4d5e6f with
        uncommitted changes 9f8e7d6c5b4a (trial 3)``.
    """
    return "; ".join(
        f"{_state_label(group)} ({numbered('trial', group['trials'], ranges=True)})"
        for group in groups
    )


def code_states_note(groups: Sequence[CodeStateGroup], experiment: Experiment) -> str:
    """Say which trials ran under which code state, and where the patches are.

    :param Sequence[CodeStateGroup] groups: Two or more distinct states.
    :param Experiment experiment: The experiment whose patch directory is named.
    :return str: The note, without a final period.
    """
    note = f"trials ran under {plural(len(groups), 'code state')}: {code_states_text(groups)}"
    if any(group["diff"] is not None for group in groups):
        note += f"; patches in {display_path(patch_dir(experiment))}"
    return note


def _state_label(state: CodeState) -> str:
    """Name one code state by its short commit and diff digest.

    :param CodeState state: The state.
    :return str: Such as ``commit 1a2b3c4d5e6f with uncommitted changes 9f8e7d6c5b4a``.
    """
    label = f"commit {state['commit'][:_SHORT]}"
    if state["diff"] is not None:
        label += f" with uncommitted changes {state['diff'][:_SHORT]}"
    return label


def record_launch(
    reader: CodeStateReader | None,
    trial: optuna.Trial,
    study: optuna.Study,
    *,
    phase: str,
) -> None:
    """Record the code a trial launches under, warning when its state differs from the last one.

    A launch that can read no state after an earlier trial recorded one warns once per
    invocation: the study then holds trials whose code is unknown, which a session with a
    shorter ``PATH`` produces without any other sign.

    :param CodeStateReader | None reader: The invocation's reader, or ``None`` to record nothing.
    :param optuna.Trial trial: The trial about to launch.
    :param optuna.Study study: Study whose latest earlier trial with a recorded state is compared.
    :param str phase: Phase named in the warning.
    """
    if reader is None:
        return
    state = reader.capture()
    trial.set_user_attr(TRAINER_FILES_ATTR, reader.trainer_files())
    if state is not None:
        trial.set_user_attr(CODE_STATE_ATTR, dict(state))
    recorded = [
        (other.number, previous)
        for other in study.get_trials(deepcopy=False)
        if other.number < trial.number and (previous := trial_code_state(other)) is not None
    ]
    if not recorded:
        return
    number, previous = max(recorded, key=lambda item: item[0])
    if state is None:
        if reader.claim_unrecorded_warning():
            reason = _NO_GIT if _git_missing() else "git could not read the trainer cwd's work tree"
            log.warning(
                PhaseWarning(
                    phase,
                    f"trainer code is not recorded for this run's trials: {reason}; "
                    f"trial {number} ran under {_state_label(previous)}",
                    trial=trial.number,
                )
            )
        return
    if same_code(previous, state):
        return
    changes: list[str] = []
    if previous["tree"] != state["tree"]:
        changes.append(f"commit {previous['commit'][:_SHORT]} to {state['commit'][:_SHORT]}")
    if previous["diff"] != state["diff"]:
        before, after = (
            None if digest is None else display_path(patch_path(reader.experiment, digest))
            for digest in (previous["diff"], state["diff"])
        )
        if before is None:
            changes.append(f"uncommitted changes appeared, saved as {after}")
        elif after is None:
            changes.append(f"the uncommitted changes in {before} are gone")
        else:
            changes.append(f"uncommitted changes differ, {before} to {after}")
    log.warning(
        PhaseWarning(
            phase,
            f"trainer code differs from trial {number}'s: {'; '.join(changes)}",
            trial=trial.number,
        )
    )


def code_state_facts(experiment: Experiment) -> list[Fact]:
    """Say what the code state record reads and where it writes, for ``validate`` and dry runs.

    :param Experiment experiment: The experiment.
    :return list[Fact]: The work tree read and the patch directory written, or why nothing is
        recorded: no git program, a trainer directory outside any git work tree, or a work tree
        without a commit.
    """
    if _git_missing():
        return [Fact("code state", f"not recorded: {_NO_GIT}")]
    cwd = fingerprint_ops.trainer_directory(experiment)
    top = _work_tree_top(cwd)
    if top is None:
        return [Fact("code state", "not recorded: the trainer cwd is not in a git work tree")]
    if _git_stdout(cwd, "rev-parse", "HEAD") is None:
        return [Fact("code state", "not recorded: the trainer's git work tree has no commit yet")]
    patches = display_path(patch_dir(experiment))
    return [
        Fact("code state", str(top), is_path=True),
        Fact(
            "",
            "git work tree: each trial records its commit, and uncommitted changes to tracked "
            f"files are saved as patches under {patches}",
        ),
    ]
