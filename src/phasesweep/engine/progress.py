"""Engine progress lines and process-scoped warnings.

A live phase reports one rerun line per rerun, and per trial a line as its trainer starts and
one as it finishes; recovery reports the trials it settles as trial lines marked recovered.
"""

from __future__ import annotations

import logging
import typing
from collections.abc import Hashable, Mapping, Sequence

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.bounds import trial_reason
from phasesweep.engine.optuna import _trial_count_state
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.repeats import repeat_axis
from phasesweep.engine.state import DURATION_ATTR, _rerun_source
from phasesweep.evidence.models import compile_wandb_query, is_extremum_key
from phasesweep.run_report import duration_text, progress_line, report
from phasesweep.runtime.terminal import PhaseWarning, Style, objective_text, param_facts, param_text

if typing.TYPE_CHECKING:
    from phasesweep.engine.trial import EnvironmentIdentity

# Warnings keep the phase channel that run.log readers match on.
log = logging.getLogger("phasesweep.engine.phase")
_WARNED: set[Hashable] = set()

#: How the console styles a trial state that needs attention; other states print plain.
_STATE_STYLES: dict[str, Style] = {"FAIL": "error", "INFEASIBLE": "error", "INTERRUPTED": "warning"}


def _warn_once(logger: logging.Logger, key: Hashable, message: object, *args: object) -> None:
    """Log a warning once per run for its key, which leads with the warning kind.

    :param logging.Logger logger: Logger that emits the warning.
    :param Hashable key: Warning kind and the identities defining its scope.
    :param object message: Logging format string, or a block that draws itself.
    :param object args: Values substituted into the format string.
    """
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def start_warnings_over() -> None:
    """Let a new invocation in this process give its own warnings, whose log an earlier preview or run did not write."""
    _WARNED.clear()


def _warn_deferred_extraction(
    attempt_id: str, phase_name: str, trial_number: int, *, persistent: bool
) -> None:
    """Explain once across shutdown and reconciliation what becomes of unextracted training.

    :param str attempt_id: Attempt whose completed training was not extracted.
    :param str phase_name: Owning phase.
    :param int trial_number: Trial number within that phase.
    :param bool persistent: Whether the trial's study outlives this run.
    """
    if persistent:
        message = (
            "finished training; its result is retained. The next run extracts it without "
            "retraining."
        )
    else:
        message = "finished training, but its result was not extracted and is lost."
    _warn_once(
        log,
        ("deferred-extraction", attempt_id),
        PhaseWarning(phase_name, message, trial=trial_number),
    )


def _configuration_tail(phase: Phase, params: Mapping[str, object]) -> list[str]:
    """Name what a trial runs, for the start of its line's tail: params, then its repeat.

    :param Phase phase: The trial's phase, whose repeat key is named apart.
    :param Mapping[str, object] params: The trial's parameters.
    :return list[str]: One ``key=value`` fact per param, then ``repeat key=value``.
    """
    axis = repeat_axis(phase.repeats, phase.sampler.type)
    tail = param_facts(
        {key: value for key, value in params.items() if axis is None or key != axis.key}
    )
    if axis is not None and axis.key in params:
        tail.append(f"repeat {axis.key}={param_text(params[axis.key])}")
    return tail


def log_trial_line(
    experiment: Experiment,
    phase: Phase,
    trial: optuna.trial.FrozenTrial,
    trials: Sequence[optuna.trial.FrozenTrial],
    finished: int,
    *,
    recovered: bool,
    target: int,
    taken_from: str | None = None,
) -> None:
    """Report one finished trial's state, objective, duration, parameters and first cause line.

    :param Experiment experiment: The experiment the phase belongs to, for a recovered trial
        the configuration that produced its attempt.
    :param Phase phase: The phase the trial belongs to.
    :param optuna.trial.FrozenTrial trial: The finished trial.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of its study, which names the
        trial it reruns.
    :param int finished: Trials of the phase's study that count toward its target now.
    :param bool recovered: Whether a later run's recovery settled the trial.
    :param int target: The study's ``_trial_target``, the finished trials that complete the phase.
    :param str | None taken_from: The trial that trained the measurement a parent's winner filled
        this one with, as :attr:`~phasesweep.engine.optuna.TakenFrom.label` spells it; the line
        then carries no duration, which is the parent's, defaults to None.
    """
    # Optuna's span also covers the lease wait, the evidence read and any recovery, so the
    # trainer's recorded time is shown, as `status --trials` shows it.
    duration = trial.user_attrs.get(DURATION_ATTR)
    seconds: float | None
    if taken_from is not None:
        seconds = None
    elif isinstance(duration, int | float):
        seconds = float(duration)
    elif recovered or trial.duration is None:
        seconds = None
    else:
        seconds = trial.duration.total_seconds()
    state = _trial_count_state(trial, experiment)
    facts = [
        f"trial {trial.number}",
        state,
        None if trial.value is None else f"{experiment.metric.name} {objective_text(trial.value)}",
        None if seconds is None else duration_text(seconds),
        f"{finished}/{target}",
    ]
    tail = _configuration_tail(phase, trial.params)
    root = _experiment_dir(experiment)
    if (rerun_of := _rerun_source({row.number: row for row in trials}, trial, root)) is not None:
        tail.append(f"rerun of {rerun_of}")
    if recovered:
        tail.append("recovered")
    if taken_from is not None:
        tail.append(f"taken from {taken_from}")
    style = _STATE_STYLES.get(state)
    report.info(
        progress_line(
            experiment,
            phase,
            [fact for fact in facts if fact is not None],
            tail,
            note=_first_cause_line(trial, experiment),
            marked=None if style is None else (state, style),
        )
    )


def _log_trial_start(
    experiment: Experiment,
    phase: Phase,
    trial: optuna.Trial,
    *,
    gpu: str | None,
    opened_by: int | None,
) -> None:
    """Report a trial whose trainer is about to start, and the trial whose directory a rerun in place uses.

    :param Experiment experiment: The experiment the phase belongs to.
    :param Phase phase: The phase the trial belongs to.
    :param optuna.Trial trial: The trial about to launch.
    :param str | None gpu: The devices its trainer sees, ``None`` or empty when it leases none.
    :param int | None opened_by: The trial that opened the directory it continues in, which the
        directory is named after; ``None`` in a directory of its own.
    """
    tail = _configuration_tail(phase, trial.params)
    if opened_by is not None:
        # Whether training continues there or starts over is the trainer's doing.
        tail.append(f"in trial {opened_by}'s directory")
    head = [f"trial {trial.number}", "RUNNING", *([f"gpu {gpu}"] if gpu else [])]
    report.info(progress_line(experiment, phase, head, tail))


def _first_cause_line(trial: optuna.trial.FrozenTrial, experiment: Experiment) -> str | None:
    """Return the first line of the reason the trial table shows for a trial.

    :param optuna.trial.FrozenTrial trial: Trial whose failure or outcome record is read.
    :param Experiment experiment: Config whose bounds judge a measured trial.
    :return str | None: The first line of :func:`~phasesweep.engine.bounds.trial_reason`,
        or ``None`` when it supplies no text.
    """
    cause = trial_reason(trial, experiment)
    lines = cause.strip().splitlines() if cause else []
    return lines[0] if lines else None


def _log_reruns(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    reruns: Sequence[int],
    *,
    identity: EnvironmentIdentity,
    explain: bool = True,
) -> None:
    """Report each rerun, optionally explain its source's cause, and warn about directory reuse.

    A trial queued for a source stopped before launch reruns nothing, so it gets no line unless
    an earlier link of its draw launched. A rerun queued past the remaining target waits for a
    raised one, so it gets no line either.

    :param Experiment experiment: The experiment the phase belongs to.
    :param Phase phase: The phase whose study scheduled the reruns.
    :param optuna.Study study: That study.
    :param Sequence[int] reruns: Newly queued trial numbers, as
        :func:`~phasesweep.engine.study_policy._record_reruns` returns them.
    :param EnvironmentIdentity identity: The trainer environment the reruns launch under.
    :param bool explain: Whether to print the source's cause on the rerun line.
    """
    if not reruns:
        return
    # The study rules import this module, so they load on first use.
    from phasesweep.engine.study_policy import _rerun_slots

    rows = study.get_trials(deepcopy=False)
    launching = {row.number for row in _rerun_slots(rows, phase)}
    reruns = [rerun for rerun in reruns if rerun in launching]
    trials = {trial.number: trial for trial in rows}
    root = _experiment_dir(experiment)
    for rerun in reruns:
        source = _rerun_source(trials, trials[rerun], root)
        if source is None:
            continue
        report.info(
            progress_line(
                experiment,
                phase,
                [f"trial {rerun}", f"RERUN of trial {source}"],
                note=_first_cause_line(trials[source], experiment) if explain else None,
            )
        )
    # The trial-directory rules import this module, so they load on first use.
    from phasesweep.engine.launch_environment import same_cohort
    from phasesweep.engine.ledger import phase_studies_for
    from phasesweep.engine.paths import _phase_dir
    from phasesweep.engine.trial_dirs import rerun_directory_reuse

    overwriting, continuing = rerun_directory_reuse(
        phase_studies_for(study),
        trials,
        reruns,
        root,
        continues=lambda source: same_cohort(identity, study, source),
    )
    if len(overwriting) == 1:
        number, name = overwriting[0]
        log.warning(
            PhaseWarning(
                phase.name,
                f"Reruns in {_phase_dir(experiment, phase.name) / name}, where a finished "
                "attempt's model can be overwritten. "
                'See docs/runtime.md ("Interrupted trials rerun").',
                trial=number,
            )
        )
    elif overwriting:
        log.warning(
            PhaseWarning(
                phase.name,
                f"{len(overwriting)} reruns write where finished attempts' models can be "
                'overwritten. See docs/runtime.md ("Interrupted trials rerun").',
            )
        )
    query = compile_wandb_query(experiment, phase.gates)
    if query is None:
        return
    unmerged = [
        key for key in query.numeric_keys if key not in query.merged_keys and is_extremum_key(key)
    ]
    if unmerged and continuing:
        # W&B computes a define_metric aggregate per run, so a resumed trainer's covers only
        # the rows it logged; a key the trainer writes itself is right as read.
        rerunning = (
            f"Trial {continuing[0]} reruns"
            if len(continuing) == 1
            else f"{len(continuing)} trials rerun"
        )
        log.warning(
            PhaseWarning(
                phase.name,
                f"{rerunning} in an earlier attempt's directory. W&B "
                f"{', '.join(repr(key) for key in unmerged)} is read from the rerun's run "
                "alone; set merge_attempts: true if W&B computes it and the trainer resumes from "
                'a checkpoint. See docs/config.md ("W&B evidence").',
            )
        )
