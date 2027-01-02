"""The trainer environment a study's trials share, and what a launch needs before its first trial."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from stat import S_ISDIR, S_ISREG

import optuna

from phasesweep.config.models import (
    Experiment,
    Phase,
    looks_like_credential,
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
    ATTEMPT_ID_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRAINER_ENV_ATTR,
    TrainerLaunch,
    _failure_reason_starts,
    _required_trial_dir,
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
    environment_digest,
    unset_listed_sentence,
)
from phasesweep.errors import (
    FRESH_STUDY,
    MIXED_VARIABLES_STEP,
    OperatorAction,
    changed_variables_step,
)
from phasesweep.runtime.commands import TRAINER_INPUTS
from phasesweep.runtime.json import json_map
from phasesweep.runtime.process import TIMEOUT_REASON_PREFIX
from phasesweep.runtime.terminal import and_list

log = logging.getLogger(__name__)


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
            f"{name} was not recorded"
            if looks_like_credential(name)
            else f"{name} not recorded -> {_render_value(new[name])}"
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

    Report the most recent difference among the trials holding a cohort or supplying a result.

    :param EnvironmentIdentity current: Environment this invocation composes.
    :param Sequence[optuna.trial.FrozenTrial] trials: Trials from other cohorts.
    :return str | None: The differences as one sentence, or ``None`` when no trial recorded any.
    """
    for trial in reversed(trials):
        changes = environment_changes(current, trial)
        if changes:
            return f"Compared with trial {trial.number}: {changes}."
    return None


def _recorded_environment(
    current: EnvironmentIdentity, trial: optuna.trial.FrozenTrial
) -> dict[str, str] | None:
    """Return the trainer environment a trial recorded, as the current config compares it.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param optuna.trial.FrozenTrial trial: The trial.
    :return dict[str, str] | None: The mapping to set beside ``current.tracked``, or ``None``
        when the trial has no environment identity.
    """
    mapping = json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str)
    if mapping is None:
        return None
    return current.comparable(mapping)


def same_cohort(current: EnvironmentIdentity, trial: optuna.trial.FrozenTrial) -> bool:
    """Say whether a trial belongs to the environment cohort this invocation launches.

    This is the per-trial rule :func:`_validate_environment_cohort` refuses a study by, so a trial
    that passes it never makes a study that takes it refuse itself.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether its environment, as the current config compares it, is this one.
    """
    return _recorded_environment(current, trial) == current.tracked


def checkpoint_from_elsewhere(
    current: EnvironmentIdentity, producers: Iterable[optuna.trial.FrozenTrial]
) -> str | None:
    """Say that a trainer directory holds training from another environment, which no launch may continue.

    A retry can launch under another value than its failed trial had (:func:`_environment_holders`).
    Continuing that trial's checkpoint would train one result under two environments.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param Iterable[optuna.trial.FrozenTrial] producers: The producing rows of the attempts that may have trained in the directory.
    :return str | None: What differs, following "because", or ``None`` when all share this environment.
    """
    for trial in producers:
        if same_cohort(current, trial):
            continue
        changes = environment_changes(current, trial)
        named = f" ({changes})" if changes else ""
        return f"trial {trial.number} trained there under another trainer environment{named}"
    return None


def environment_changes(current: EnvironmentIdentity, trial: optuna.trial.FrozenTrial) -> str:
    """List the tracked variables that differ from a trial's, with old and new value.

    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param optuna.trial.FrozenTrial trial: The trial whose recorded environment is being compared.
    :return str: The variables, empty when the trial recorded no environment to compare.
    """
    recorded = _recorded_environment(current, trial)
    changes = {} if recorded is None else _environment_entries(recorded, current.tracked)
    return capped_listing(list(changes.values()))


def _trainer_finished(trial: optuna.trial.FrozenTrial) -> bool:
    """Say whether a trial has a result: one a reading ranks, or can rank once corrected.

    :param optuna.trial.FrozenTrial trial: The trial.
    :return bool: Whether its trainer finished.
    """
    return trial.state == optuna.trial.TrialState.COMPLETE or _trainer_seconds(trial) is not None


def _trainer_failed(trial: optuna.trial.FrozenTrial) -> bool:
    """Say whether a trial's trainer failed by itself, as one does on a missing or wrong variable.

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


def _left_training(launch: TrainerLaunch) -> bool:
    """Say whether a stopped trial's directory may hold training that its retry would continue.

    :param TrainerLaunch launch: A trial that launched and has no result.
    :return bool: Whether its trainer left a file with content there, or may still write one.
    """
    if not launch.exited:
        return True
    directory = _required_trial_dir(launch.trial, launch.root)
    ours = {directory / trainer_input.filename for trainer_input in TRAINER_INPUTS.values()}
    return any(
        path not in ours and not S_ISDIR((info := path.lstat()).st_mode) and info.st_size > 0
        for path in directory.rglob("*")
    )


def _may_resume_training(launch: TrainerLaunch) -> bool:
    """Check whether another attempt could continue work from this launch.

    :param TrainerLaunch launch: The trial offering a checkpoint.
    :return bool: Whether the trainer may have started and left work to continue.
    """
    return not launch.never_started and _left_training(launch)


def can_restart_failed_training(trials: Sequence[optuna.trial.FrozenTrial], root: Path) -> bool:
    """Say whether a config correction can start a new study after a trainer failure.

    Require an ordinary trainer failure. Any other trial must be settled as interrupted,
    with no finished result or work its trainer could continue.

    :param Sequence[optuna.trial.FrozenTrial] trials: All trials of the study.
    :param Path root: The current artifact root holding their attempt records.
    :return bool: Whether these trials can be left in their own study after a correction.
    """
    others = [trial for trial in trials if not _trainer_failed(trial)]
    return len(others) < len(trials) and all(
        _trial_interrupted(trial)
        and not _trainer_finished(trial)
        and not _may_resume_training(TrainerLaunch(trial, root))
        for trial in others
    )


def _started_rerun_sources(launches: Iterable[TrainerLaunch]) -> Iterator[int]:
    """Yield the trial numbers superseded by a retry that actually started.

    :param Iterable[TrainerLaunch] launches: The trials of one study.
    :return Iterator[int]: Source trial numbers in that study.
    """
    for launch in launches:
        number = launch.trial.user_attrs.get(RERUN_OF_ATTR)
        if isinstance(number, int) and not launch.never_started:
            yield number


def _environment_holders(
    trials: Sequence[optuna.trial.FrozenTrial],
    root: Path,
    later: Sequence[optuna.trial.FrozenTrial] = (),
    *,
    launching: bool = True,
) -> list[TrainerLaunch]:
    """Name the trials that tie a study to a trainer environment: the one rule for what it may join and launch.

    A trial whose trainer finished has a result a reading ranks, or can rank once corrected. One
    that was stopped holds only a launch, since its retry continues what it saved
    (:func:`_left_training`). A trial whose trainer never started or saved nothing, or whose
    retry launched, holds nothing. Nor does one whose trainer failed by itself: it has no result,
    a missing or wrong variable may be why, and its retry under another environment starts over
    (:func:`checkpoint_from_elsewhere`).

    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of the study.
    :param Path root: The artifact root where the tree is now, which holds the attempt records.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the study takes after a launch.
    :param bool launching: Whether the study launches trials, defaults to True.
    :return list[TrainerLaunch]: Launches with a result, then those stopped with training to continue.
    """
    own = [TrainerLaunch(trial, root) for trial in trials]
    kept = [TrainerLaunch(trial, root) for trial in later]
    holders = [launch for launch in (*own, *kept) if _trainer_finished(launch.trial)]
    if launching:
        # Trial numbers in a kept study do not refer to this study's retries.
        retried = set(_started_rerun_sources(own))
        remaining = (launch for launch in own if launch.trial.number not in retried)
        holders.extend(
            launch
            for launch in (*remaining, *kept)
            if not _trainer_finished(launch.trial)
            and not _trainer_failed(launch.trial)
            and _may_resume_training(launch)
        )
    return holders


def replay_environment(
    experiment: Experiment, phase: Phase, study: optuna.Study | None
) -> EnvironmentIdentity:
    """Check that the results to replay still agree under the current tracking rules.

    :param Experiment experiment: Current config, including names passed through.
    :param Phase phase: Phase whose winner the run can use.
    :param optuna.Study | None study: Its addressed study, when one exists.
    :raises StudyFingerprintMismatchError: Recorded results belong to different environments.
    :return EnvironmentIdentity: The current shell's identity, which may differ on replay.
    """
    current = _environment_identity(experiment, phase.name, require_wandb_online=False)
    if study is not None:
        _validate_environment_cohort(
            study, phase, current, root=_experiment_dir(experiment), launching=False
        )
    return current


def phase_environment(
    current: EnvironmentIdentity,
    studies: Sequence[optuna.Study],
    root: Path,
    *,
    any_shell: bool,
) -> EnvironmentIdentity | None:
    """Return the trainer environment that whatever a phase reuses must have run under.

    The first study with a trial that holds one (:func:`_environment_holders`) decides, whatever
    this invocation composes, so a launch refused for another environment names the one that
    every trial of the study shares. An interrupted attempt that another study retried no longer
    holds its original study. Where none does, the launch decides.

    :param EnvironmentIdentity current: The environment this invocation composes.
    :param Sequence[optuna.Study] studies: The phase's own studies, the one that decides first.
    :param Path root: The artifact root where the tree is now.
    :param bool any_shell: Whether the launch may come from another shell than this one.
    :return EnvironmentIdentity | None: The environment, as the current config compares it, or
        ``None`` when only a launch from a shell this invocation cannot know decides it.
    """
    snapshots = [study.get_trials(deepcopy=False) for study in studies]
    retried: set[object] = set()
    if len(snapshots) > 1:
        # A reading edit can retry a copy of an interrupted row. The physical attempt
        # ID identifies its source under the old reading, where the retry has no row.
        for trials in snapshots:
            sources = _started_rerun_sources(TrainerLaunch(row, root) for row in trials)
            by_number = {row.number: row for row in trials}
            retried.update(
                by_number[number].user_attrs[ATTEMPT_ID_ATTR]
                for number in sources
                if number in by_number and ATTEMPT_ID_ATTR in by_number[number].user_attrs
            )
    for trials in snapshots:
        for launch in _environment_holders(trials, root):
            trial = launch.trial
            if trial.user_attrs.get(ATTEMPT_ID_ATTR) in retried and not _trainer_finished(trial):
                continue
            recorded = _recorded_environment(current, trial)
            if recorded is not None:
                return replace(current, digest=environment_digest(recorded), tracked=recorded)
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
    :param Phase phase: The phase, which the refusal names.
    :param EnvironmentIdentity current: Semantic environment this invocation composes.
    :param Sequence[optuna.trial.FrozenTrial] later: Kept trials the study takes after a launch.
    :param Path root: The artifact root where the tree is now, which holds the attempt records.
    :param bool launching: Whether trials are about to launch under ``current``, defaults to True.
        Otherwise the trials only have to share one cohort, whichever it is.
    :raises StudySchemaMismatchError: A populated study has a trial with no environment identity.
    :raises StudyFingerprintMismatchError: Recorded trials belong to another environment cohort,
        or to more than one.
    """
    recorded: list[dict[str, str]] = []
    elsewhere: list[TrainerLaunch] = []
    for launch in _environment_holders(
        study.get_trials(deepcopy=False), root, later, launching=launching
    ):
        environment = _recorded_environment(current, launch.trial)
        if environment is None:
            raise StudySchemaMismatchError(
                f"Study {study.study_name!r} holds records this PhaseSweep cannot use."
            )
        if environment not in recorded:
            recorded.append(environment)
        if environment != current.tracked:
            elsewhere.append(launch)
    if len(recorded) > 1:
        first, *others = recorded
        mixed = {name for other in others for name in _environment_entries(first, other)}
        names = ", ".join(f"`{name}`" for name in sorted(mixed))
        raise StudyFingerprintMismatchError(
            f"The recorded trials of phase {phase.name!r} ran under more than one trainer "
            f"environment; they differ in {names}.",
            action=OperatorAction.FIX_CONFIG,
            remediation=MIXED_VARIABLES_STEP,
            changed_keys=tuple(sorted(mixed)),
        )
    if launching and elsewhere:
        # Each of these trials recorded an environment that differs, so there is a change to name.
        change = _environment_difference(current, [launch.trial for launch in elsewhere])
        assert change is not None
        otherwise = FRESH_STUDY
        if all(
            launch.trial.state.is_finished()
            and not _trainer_finished(launch.trial)
            and launch.exited
            for launch in elsewhere
        ):
            # Only what these left in their directories ties the study to their environment. One
            # that no run has settled yet may have finished there.
            saved = and_list([str(_required_trial_dir(launch.trial, root)) for launch in elsewhere])
            change += f" A rerun would continue what was saved in {saved}."
            numbers = and_list([str(launch.trial.number) for launch in elsewhere])
            otherwise = (
                f"start trial {numbers} over by deleting its directory"
                if len(elsewhere) == 1
                else f"start trials {numbers} over by deleting their directories"
            )
        raise StudyFingerprintMismatchError(
            f"The recorded trials of phase {phase.name!r} ran under another trainer environment. "
            f"{change}",
            action=OperatorAction.FIX_CONFIG,
            remediation=changed_variables_step(otherwise),
            changed_keys=tuple(_environment_entries(recorded[0], current.tracked)),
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
            raise LaunchEnvironmentError(missing)
        cwd = trainer_cwd or Path.cwd()
    except PermissionError as exc:
        raise LaunchEnvironmentError(f"Cannot access the trainer directory: {exc}.") from exc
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
        raise LaunchEnvironmentError(refusal)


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
) -> str | None:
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
    :return str | None: The diagnosis, or ``None`` when found or unjudgeable.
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
        return f"The trial command's program {where}, which is not an executable file."
    if path is None or _on_path(program, path, cwd):
        return None
    missing = f"The trial command's program {program!r} is not on the trainer's PATH"
    if not path_from_config and recorded_path is not None and _on_path(program, recorded_path, cwd):
        return f"{missing}, but is on the `PATH` this experiment's trials ran under."
    return f"{missing}."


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
