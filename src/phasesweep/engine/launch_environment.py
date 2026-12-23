"""The trainer environment a study's trials share, and what a launch needs before its first trial."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from stat import S_ISREG
from typing import NamedTuple

import optuna

from phasesweep.config.models import (
    Experiment,
    Phase,
    looks_like_credential,
)
from phasesweep.config.search import (
    retries_failures,
)
from phasesweep.engine.errors import (
    LaunchEnvironmentError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
)
from phasesweep.engine.fingerprints import (
    _render_value,
    capped_listing,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import _warn_once
from phasesweep.engine.state import (
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    _failure_reason_starts,
    _trainer_never_started,
    _trainer_seconds,
    _trial_interrupted,
)
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    _environment_identity,
    _is_search_path,
    _missing_trainer_cwd,
    _shell_reported_signal,
    _unset_listed_names,
    unset_listed_sentence,
)
from phasesweep.engine.trial_dirs import ProducingAttempt
from phasesweep.errors import (
    OperatorAction,
    short_digest,
)
from phasesweep.runtime.json import json_map
from phasesweep.runtime.process import TIMEOUT_REASON_PREFIX

log = logging.getLogger(__name__)

_NO_RECORDED_ENVIRONMENT = (
    "No trial from the other cohort recorded its environment, so the difference cannot be named."
)


def _environment_entries(old: Mapping[str, str], new: Mapping[str, str]) -> dict[str, str]:
    """Describe each tracked environment change by variable name.

    Search paths show only the entries that differ. A name that looks like a credential is named
    without either value, since the text reaches terminals, logs and agent transcripts.

    :param Mapping[str, str] old: Mapping a trial of the other cohort recorded.
    :param Mapping[str, str] new: Mapping this invocation composes.
    :return dict[str, str]: Changed variables, then added ones, then removed ones.
    """
    changes = {}
    for name in sorted(old.keys() & new.keys()):
        before, after = old[name], new[name]
        if before == after:
            continue
        if looks_like_credential(name):
            changes[name] = f"{name} changed"
        elif _is_search_path(name):
            changes[name] = f"{name}: {_path_list_difference(before, after)}"
        else:
            changes[name] = f"{name} {_render_value(before)} -> {_render_value(after)}"
    for name in sorted(new.keys() - old.keys()):
        changes[name] = (
            f"added {name}"
            if looks_like_credential(name)
            else f"added {name}={_render_value(new[name])}"
        )
    for name in sorted(old.keys() - new.keys()):
        changes[name] = (
            f"removed {name}"
            if looks_like_credential(name)
            else f"removed {name} (was {_render_value(old[name])})"
        )
    return changes


def _path_list_difference(before: str, after: str) -> str:
    """Name the entries two search-path lists do not share, and the recorded order if it moved.

    :param str before: Recorded value.
    :param str after: Current value.
    :return str: ``only recorded: a, b; only current: c``, then the recorded value if reordered.
    """
    recorded, current = before.split(os.pathsep), after.split(os.pathsep)
    parts = [
        f"only {side}: {', '.join(entries)}"
        for side, entries in (
            ("recorded", [entry for entry in recorded if entry not in current]),
            ("current", [entry for entry in current if entry not in recorded]),
        )
        if entries
    ]
    if [entry for entry in recorded if entry in current] != [
        entry for entry in current if entry in recorded
    ]:
        shared = "shared entries" if parts else "the same entries"
        parts.append(f"{shared} in another order (recorded {_render_value(before)})")
    return "; ".join(parts)


def _environment_difference(
    current: EnvironmentIdentity, trials: Sequence[optuna.trial.FrozenTrial]
) -> str | None:
    """Show what differs between this invocation's environment and another cohort's trial.

    Compares the tracked mapping against the last of ``trials`` that recorded one, leaving out
    the names the current config passes through and, for a trainer that failed, the names it
    did not record (:func:`_validate_environment_cohort`).

    :param EnvironmentIdentity current: Environment this invocation composes.
    :param Sequence[optuna.trial.FrozenTrial] trials: Trials from other cohorts.
    :return str | None: The differences as one sentence, or ``None`` when no trial recorded any.
    """
    for trial in reversed(trials):
        mapping = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str)
        if mapping is None:
            continue
        recorded = current.comparable(mapping)
        composed = current.tracked
        if _trainer_failed(trial):
            composed = {name: value for name, value in composed.items() if name in recorded}
        changes = _environment_entries(recorded, composed)
        if changes:
            return f"Compared with trial {trial.number}: {capped_listing(list(changes.values()))}."
    return None


def _environment_mappings(
    trials: Sequence[optuna.trial.FrozenTrial],
) -> dict[str, dict[str, str]]:
    """Index the tracked mappings trials recorded by their digest.

    A trial that recorded only a digest takes the mapping of another trial with that digest.

    :param Sequence[optuna.trial.FrozenTrial] trials: Trials of one study, with any it takes.
    :return dict[str, dict[str, str]]: Mapping by recorded digest.
    """
    mappings: dict[str, dict[str, str]] = {}
    for trial in trials:
        digest = trial.user_attrs.get(TRAINER_ENV_DIGEST_ATTR)
        mapping = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str)
        if isinstance(digest, str) and mapping is not None:
            mappings[digest] = mapping
    return mappings


def _trial_cohort(
    current: EnvironmentIdentity,
    trial: optuna.trial.FrozenTrial,
    mappings: Mapping[str, Mapping[str, str]],
) -> str | None:
    """Return the environment digest a trial has as the current config compares it.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param optuna.trial.FrozenTrial trial: The trial.
    :param Mapping[str, Mapping[str, str]] mappings: :func:`_environment_mappings` of the trials
        it is judged among.
    :return str | None: The digest to set beside ``current.digest``, or ``None`` when the trial
        has no environment identity.
    """
    environment = trial.user_attrs.get(TRAINER_ENV_DIGEST_ATTR)
    if not isinstance(environment, str) or not environment:
        return None
    return current.cohort_digest(environment, mappings.get(environment))


def same_cohort(
    current: EnvironmentIdentity, study: optuna.Study, trial: optuna.trial.FrozenTrial
) -> bool:
    """Say whether a trial of a study belongs to the environment cohort this invocation launches.

    This is the per-trial rule :func:`_validate_environment_cohort` refuses a study by, so a trial
    that passes it never makes a study that takes it refuse itself.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param optuna.Study study: Study holding the trial.
    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether its environment, as the current config compares it, is this one.
    """
    mappings = _environment_mappings([*study.get_trials(deepcopy=False), trial])
    return _trial_cohort(current, trial, mappings) == current.digest


def checkpoint_from_elsewhere(
    current: EnvironmentIdentity, producers: Iterable[ProducingAttempt]
) -> str | None:
    """Say that a trainer directory holds training from another environment, which no launch may continue.

    A retry can launch with a listed variable its failed trial missed (:func:`_environment_holders`).
    Continuing that trial's checkpoint would train one result under two environments.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param Iterable[ProducingAttempt] producers: The attempts that may have trained in the directory.
    :return str | None: What differs, following "because", or ``None`` when all share this environment.
    """
    for study, trial, _ in producers:
        if same_cohort(current, study, trial):
            continue
        recorded = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str) or {}
        changes = _environment_entries(current.comparable(recorded), current.tracked)
        named = f" ({capped_listing(list(changes.values()))})" if changes else ""
        return f"trial {trial.number} trained there under another trainer environment{named}"
    return None


def _trainer_finished(trial: optuna.trial.FrozenTrial) -> bool:
    """Say whether a trial has a result: one a reading ranks, or can rank once corrected.

    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether its trainer finished.
    """
    return trial.state == optuna.trial.TrialState.COMPLETE or _trainer_seconds(trial) is not None


def _trainer_failed(trial: optuna.trial.FrozenTrial) -> bool:
    """Say whether a trial's trainer failed by itself, as one does on a variable it misses.

    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether it ended without a result and neither PhaseSweep nor a signal, such as
        the kernel's out-of-memory kill, stopped it.
    """
    code = trial.user_attrs.get(RETURN_CODE_ATTR)
    return (
        trial.state == optuna.trial.TrialState.FAIL
        and not _trainer_finished(trial)
        and not _trial_interrupted(trial)
        and not _failure_reason_starts(trial, TIMEOUT_REASON_PREFIX)
        # Without its exit status nothing says that the trainer ended by itself.
        and type(code) is int
        and code > 0
        and _shell_reported_signal(code) is None
    )


class _EnvironmentHolders(NamedTuple):
    """The trials that tie a study to the trainer environment they ran under."""

    #: Held to every tracked name: the trials with a result, then those stopped while training.
    exact: list[optuna.trial.FrozenTrial]
    #: Held to the values they recorded: those whose trainer failed by itself, owed a retry.
    failed: list[optuna.trial.FrozenTrial]


def _environment_holders(
    trials: Sequence[optuna.trial.FrozenTrial],
    phase: Phase,
    root: Path,
    later: Sequence[optuna.trial.FrozenTrial] = (),
    *,
    launching: bool = True,
) -> _EnvironmentHolders:
    """Name the trials that tie a study to a trainer environment: the one rule for what it may join and launch.

    A trial whose trainer finished has a result a reading ranks, or can rank once corrected. One
    that was stopped, or failed, holds only a launch: a stopped trainer's retry continues its
    checkpoint, and a failed one ran under the values it recorded, though a variable it missed
    may be why it failed. A trial whose trainer never started, or whose retry launched, holds
    nothing, nor does a failed one no retry can continue.

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the study.
    :param Phase phase: The phase, whose sampler says whether failures are retried.
    :param Path root: The artifact root where the tree is now, which holds the attempt records.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the study takes after a launch.
    :param bool launching: Whether the study launches trials, defaults to True.
    :return _EnvironmentHolders: The trials, by how much they hold.
    """
    exact = [trial for trial in (*trials, *later) if _trainer_finished(trial)]
    failed: list[optuna.trial.FrozenTrial] = []
    if launching:
        launched = [trial for trial in trials if not _trainer_never_started(trial, root)]
        retried = {trial.user_attrs.get(RERUN_OF_ATTR) for trial in launched}
        for trial in (*(trial for trial in launched if trial.number not in retried), *later):
            if _trainer_failed(trial):
                if retries_failures(phase):
                    failed.append(trial)
            elif not _trainer_finished(trial) and not _trainer_never_started(trial, root):
                exact.append(trial)
    return _EnvironmentHolders(exact, failed)


def phase_environment(
    phase: Phase,
    current: EnvironmentIdentity,
    studies: Sequence[optuna.Study],
    root: Path,
    *,
    any_shell: bool,
) -> EnvironmentIdentity | None:
    """Return the trainer environment that whatever a phase reuses must have run under.

    The first study with a trial that holds one (:func:`_environment_holders`) decides, whatever
    this invocation composes, so a launch refused for another environment names the one that
    every trial of the study shares. Where none does, the launch decides.

    :param Phase phase: The phase.
    :param EnvironmentIdentity current: The environment this invocation composes.
    :param Sequence[optuna.Study] studies: The phase's own studies, the one that decides first.
    :param Path root: The artifact root where the tree is now.
    :param bool any_shell: Whether the launch may come from another shell than this one.
    :return EnvironmentIdentity | None: The environment, as the current config compares it, or
        ``None`` when only a launch from a shell this invocation cannot know decides it.
    """
    for study in studies:
        held = _environment_holders(study.get_trials(deepcopy=False), phase, root)
        failed = [
            trial
            for trial in held.failed
            if not current.extends(json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str) or {})
        ]
        if held.failed and not held.exact and any_shell:
            return None
        for trial in (*held.exact, *failed):
            recorded = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str)
            if recorded is not None:
                return replace(
                    current,
                    digest=current.comparable_digest(recorded),
                    tracked=current.comparable(recorded),
                )
        if held.exact or held.failed:
            break
    return None if any_shell else current


def _validate_environment_cohort(
    study: optuna.Study,
    phase: Phase,
    current: EnvironmentIdentity,
    later: Sequence[optuna.trial.FrozenTrial] = (),
    *,
    root: Path,
    launching: bool = True,
) -> None:
    """Refuse to allocate into a different or unknown environment cohort.

    Each trial that holds the study (:func:`_environment_holders`) is compared as the current
    config would compare it, without the names it passes through.

    :param optuna.Study study: Existing study whose trials define the cohort.
    :param Phase phase: The phase, whose sampler says whether failures are retried.
    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the study takes after a launch.
    :param Path root: The artifact root where the tree is now, which holds the attempt records.
    :param bool launching: Whether trials are about to launch under ``current``, defaults to True.
        Otherwise the trials only have to share one cohort, whichever it is.
    :raises StudySchemaMismatchError: A populated study has a trial with no environment identity.
    :raises StudyFingerprintMismatchError: Recorded trials belong to another environment cohort,
        or to more than one.
    """
    exact, failed = _environment_holders(
        study.get_trials(deepcopy=False), phase, root, later, launching=launching
    )
    mappings = _environment_mappings(exact)
    missing: list[int] = []
    recorded: set[str] = set()
    elsewhere: list[optuna.trial.FrozenTrial] = []
    for trial in exact:
        environment = _trial_cohort(current, trial, mappings)
        if environment is None:
            missing.append(trial.number)
            continue
        recorded.add(environment)
        if environment != current.digest:
            elsewhere.append(trial)
    if missing:
        raise StudySchemaMismatchError(
            f"Study {study.study_name!r} contains populated trial(s) without a "
            f"semantic trainer-environment identity: {missing}.",
        )
    if not elsewhere:
        elsewhere = [
            trial
            for trial in failed
            if not current.extends(json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str) or {})
        ]
    if len(recorded) > 1 or (launching and elsewhere):
        # A name tracked for only some trials cannot be restored by listing or unlisting it.
        # Either choice would still disagree with one of the recorded environments.
        if len(recorded) > 1 and mappings:
            first, *others = (current.comparable(values) for values in mappings.values())
            mixed = sorted(
                {name for other in others for name in _environment_entries(first, other)}
            )
            if mixed:
                names = ", ".join(f"`{name}`" for name in mixed)
                raise StudyFingerprintMismatchError(
                    f"Study {study.study_name!r} has trials with different recorded trainer "
                    f"environments for {names}.",
                    action=OperatorAction.FIX_CONFIG,
                    remediation="Give the phase a new `name`.",
                )
        change = _environment_difference(current, elsewhere)
        cohorts = (
            ""
            if change
            else f" ({', '.join(sorted(short_digest(digest) for digest in recorded))}; this run "
            f"composes {short_digest(current.digest)})"
        )
        raise StudyFingerprintMismatchError(
            f"Study {study.study_name!r} ran its trials under a different trainer "
            f"environment{cohorts}. {change or _NO_RECORDED_ENVIRONMENT}",
            action=OperatorAction.FIX_CONFIG,
            remediation="Restore that environment to continue this study, or give the phase a new "
            "`name`.",
        )


#: Reserved words and builtins of dash and bash, either of which may be ``/bin/sh``.
_SHELL_OWN_WORDS = frozenset(
    [
        "case",
        "coproc",
        "do",
        "done",
        "elif",
        "else",
        "esac",
        "fi",
        "for",
        "function",
        "if",
        "in",
        "select",
        "then",
        "time",
        "until",
        "while",
        ".",
        "alias",
        "bg",
        "bind",
        "break",
        "builtin",
        "caller",
        "cd",
        "chdir",
        "command",
        "compgen",
        "complete",
        "compopt",
        "continue",
        "declare",
        "dirs",
        "disown",
        "echo",
        "enable",
        "eval",
        "exec",
        "exit",
        "export",
        "false",
        "fc",
        "fg",
        "getopts",
        "hash",
        "help",
        "history",
        "jobs",
        "kill",
        "let",
        "local",
        "logout",
        "mapfile",
        "popd",
        "printf",
        "pushd",
        "pwd",
        "read",
        "readarray",
        "readonly",
        "return",
        "set",
        "shift",
        "shopt",
        "source",
        "suspend",
        "test",
        "times",
        "trap",
        "true",
        "type",
        "typeset",
        "ulimit",
        "umask",
        "unalias",
        "unset",
        "wait",
    ]
)
_PLAIN_PROGRAM = re.compile(r"[A-Za-z0-9_./+-]+")


def _require_launch_target(
    experiment: Experiment,
    *,
    current: EnvironmentIdentity | None = None,
    recorded: Sequence[optuna.Study] = (),
) -> None:
    """Refuse a trainer directory that does not exist or a trial program the shell cannot run.

    :param Experiment experiment: Experiment whose ``execution.cwd`` and trial command are checked.
    :param EnvironmentIdentity | None current: The trainer environment, whose ``PATH`` a plain
        program is looked up on, or ``None`` to judge only a program written with a ``/``.
    :param Sequence[optuna.Study] recorded: This experiment's existing studies, whose trials
        recorded their PATH if ``inherit_env`` listed it.
    :raises LaunchEnvironmentError: The trainer directory or plain program is known unavailable.
    """
    try:
        trainer_cwd = experiment.execution.resolved_cwd()
        missing = _missing_trainer_cwd(experiment)
        if missing is not None:
            raise LaunchEnvironmentError(
                missing,
                remediation=(
                    f"Create {trainer_cwd}, or set execution.cwd to an existing directory."
                ),
            )
        cwd = trainer_cwd or Path.cwd()
    except PermissionError as exc:
        where = exc.filename or "the trainer directory"
        raise LaunchEnvironmentError(
            f"Cannot access the trainer directory: {exc}.",
            remediation=f"Restore access to {where}.",
        ) from exc
    except OSError:
        return
    refusal = _trial_program_refusal(
        experiment.trial_command,
        path=None if current is None else current.values.get("PATH"),
        cwd=cwd,
        path_from_config="PATH" in experiment.env,
        recorded_path=_recorded_path(recorded),
    )
    if refusal is not None:
        message, remediation = refusal
        raise LaunchEnvironmentError(message, remediation=remediation)


def _is_executable_file(path: Path) -> bool | None:
    """Check for a regular executable when its path can be inspected.

    :param Path path: Program candidate as resolved from the trainer's directory.
    :return bool | None: Whether the candidate is executable, or ``None`` if unknown.
    """
    try:
        return S_ISREG(path.stat().st_mode) and os.access(path, os.X_OK)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return None


def _recorded_path(studies: Sequence[optuna.Study]) -> str | None:
    """Return the PATH of the latest trial that recorded one.

    :param Sequence[optuna.Study] studies: Existing studies of the experiment, in phase order.
    :return str | None: The recorded value, or ``None`` when no trial has one.
    """
    trials = [trial for study in studies for trial in study.get_trials(deepcopy=False)]
    for trial in reversed(trials):
        recorded = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str) or {}
        if "PATH" in recorded:
            return recorded["PATH"]
    return None


def _on_path(program: str, path: str, cwd: Path) -> bool:
    """Say whether a plain program may be found on a search path.

    :param str program: Program name without a ``/``.
    :param str path: The search path, entries joined by :data:`os.pathsep`.
    :param Path cwd: Directory relative entries resolve against.
    :return bool: ``False`` only when every entry lacks an executable of that name.
    """
    return any(
        _is_executable_file(cwd / entry / program) is not False for entry in path.split(os.pathsep)
    )


def _trial_program_refusal(
    command: str,
    *,
    path: str | None,
    cwd: Path,
    path_from_config: bool = False,
    recorded_path: str | None = None,
) -> tuple[str, str] | None:
    """Judge whether the shell that runs a trial command can find its program.

    Commands with substitution, assignments or other control flow are left to the shell. When
    PATH comes from the launching shell and the one earlier trials recorded has the missing
    program, the refusal says so.

    :param str command: The trial command template.
    :param str | None path: ``PATH`` the trainer receives, or ``None`` to judge only a program
        written with a ``/``.
    :param Path cwd: Directory the trainer starts in, which relative paths resolve against.
    :param bool path_from_config: Whether the config's ``env`` sets ``PATH``.
    :param str | None recorded_path: ``PATH`` earlier trials recorded (:func:`_recorded_path`).
    :return tuple[str, str] | None: Diagnosis and remedy, or ``None`` when found or unjudgeable.
    """
    text = command
    if "#" not in text:
        text = re.sub(r"(?<!\\)\\\n", "", text)
    text = text.strip(" \t\n")
    # Only an unescaped `&&` or descriptor duplication can account for a bare ampersand.
    control_text = re.sub(r"(?<!\\)(?:&&|[<>]&(?:[0-9]+|-)(?=$|[ \t<>]))", "", text)
    if any(char in control_text for char in "\n\r();|&`") or "${" in text:
        return None
    program = re.split(r"[ \t]", text, maxsplit=1)[0]
    if program in _SHELL_OWN_WORDS or _PLAIN_PROGRAM.fullmatch(program) is None:
        return None
    if "/" in program:
        resolved = cwd / program
        if _is_executable_file(resolved) is not False:
            return None
        where = (
            f"is {program!r}" if str(resolved) == program else f"{program!r} resolves to {resolved}"
        )
        return (
            f"The trial command's program {where}, which is not an executable file.",
            f"Correct {program!r} in trial_command, or make {resolved} an executable file.",
        )
    if path is None or _on_path(program, path, cwd):
        return None
    source = (
        "the PATH the config's `env` sets"
        if path_from_config
        else "the PATH PhaseSweep is launched with"
    )
    missing = f"The trial command's program {program!r} is not on the trainer's PATH"
    if not path_from_config and recorded_path is not None and _on_path(program, recorded_path, cwd):
        return (
            f"{missing}, but is on the `PATH` this experiment's trials ran under.",
            f"Restore that PATH, or put {program!r} on {source}.",
        )
    return f"{missing}.", f"Put {program!r} on {source}."


def _launch_preflight(
    experiment: Experiment,
    phase_name: str,
    study: optuna.Study | None,
    *,
    later: Sequence[optuna.trial.FrozenTrial],
    recorded: Sequence[optuna.Study] = (),
) -> EnvironmentIdentity:
    """Refuse a phase launch whose trials could not start, before any trial is allocated.

    :param Experiment experiment: Experiment supplying the trainer environment and command.
    :param str phase_name: Phase about to allocate trials.
    :param optuna.Study | None study: The phase's existing study, or ``None`` when it has none.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the phase would add after its
        first launch (``AdoptionPlan.later``), which that launch must share an environment with.
    :param Sequence[optuna.Study] recorded: The experiment's other existing studies, whose
        trials recorded their PATH if ``inherit_env`` listed it.
    :return EnvironmentIdentity: The trainer environment the phase launches with.
    :raises StudySchemaMismatchError: A populated study has a trial with no environment identity.
    :raises StudyFingerprintMismatchError: The study's trials ran under another environment.
    :raises LaunchEnvironmentError: The environment, working directory or program is unusable.
    """
    identity = _environment_identity(experiment, phase_name)
    if study is not None:
        phase = experiment.phase(phase_name)
        _validate_environment_cohort(
            study, phase, identity, later, root=_experiment_dir(experiment)
        )
    _require_launch_target(experiment, current=identity, recorded=recorded)
    return identity


def warn_unset_listed(experiment: Experiment, identity: EnvironmentIdentity) -> None:
    """Warn that a variable the config lists is unset where a phase is about to launch trials.

    A warning, never a refusal: the trainer may read the value from a file it loads itself. It is called where a run's phase launches, with ``run.log`` open, and where a dry run counts a phase's launches; never from ``validate``, which reads no environment, nor for a phase with nothing to launch. Every phase judges the same environment, so one key keeps it to one report per run.

    :param Experiment experiment: Experiment whose ``execution`` lists the variables.
    :param EnvironmentIdentity identity: The trainer environment the phase launches with.
    """
    unset = _unset_listed_names(experiment.execution, identity.values)
    if (sentence := unset_listed_sentence(unset, where="launch")) is not None:
        _warn_once(log, ("unset-listed-env", experiment.experiment, unset), sentence)
