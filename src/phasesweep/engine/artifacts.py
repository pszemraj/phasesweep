"""Artifact serialization, logging, and winner persistence."""

from __future__ import annotations

import contextlib
import csv
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import optuna
import yaml

import phasesweep.engine.paths as path_ops
from phasesweep.config.models import Experiment
from phasesweep.engine.fingerprints import capped_listing
from phasesweep.engine.launch_environment import _environment_entries
from phasesweep.engine.optuna import _count_states, _study_phase, study_named
from phasesweep.engine.progress import _warn_once
from phasesweep.engine.repeats import (
    RepeatAxis,
    group_labels_for,
    study_repeat_axis,
)
from phasesweep.engine.state import (
    TAKEN_FROM_ATTR,
    TRAINER_ENV_ATTR,
    Winner,
    _trial_attempt_dir,
)
from phasesweep.engine.trial import _environment_identity
from phasesweep.engine.trial_dirs import removed_directory_notes
from phasesweep.errors import PhaseSweepError, with_fix
from phasesweep.runtime.console import LOG_FORMAT
from phasesweep.runtime.files import atomic_text_writer
from phasesweep.runtime.terminal import PhaseWarning

log = logging.getLogger(__name__)


def read_yaml_or_none(path: Path) -> object:
    """Read optional YAML without propagating read or decoding failures.

    :param Path path: YAML artifact path, read as UTF-8 as every writer of these files writes it.
    :return object: Decoded YAML value, or ``None`` when absent, unreadable, or malformed.
    """
    try:
        value: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        return value
    except (OSError, ValueError, yaml.YAMLError):
        return None


def _write_yaml_atomic(path: Path, payload: object, *, comments: Iterable[str] = ()) -> None:
    """Atomically write a YAML document to ``path``.

    :param Path path: Destination YAML path to replace.
    :param object payload: YAML-serializable value to write.
    :param Iterable[str] comments: Comment lines above the document, defaults to none.
    """
    text = "".join(f"# {comment}\n" for comment in comments)
    text += yaml.safe_dump(payload, sort_keys=False)
    with atomic_text_writer(path, newline="") as handle:
        handle.write(text)


@contextlib.contextmanager
def _file_log_handler(path: Path) -> Iterator[None]:
    """Capture phasesweep logs from ``INFO``, or ``DEBUG`` when a caller set it, and a routed failure with its advice, in the run log.

    :param Path path: Log file path to append to.
    :raises PhaseSweepError: The operational failure raised inside the context.
    :return Iterator[None]: Context manager that removes the handler on exit.
    """
    logger = logging.getLogger("phasesweep")
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter(
            fmt=LOG_FORMAT,
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    handler.setLevel(logging.DEBUG)
    old_level = logger.level
    if old_level == logging.NOTSET or old_level > logging.INFO:
        logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield
    except PhaseSweepError as exc:
        # The caller prints the error to its own stderr, so the log records it with its step,
        # and with its traceback when DEBUG is on, which the console never shows.
        error_info = (
            (type(exc), exc, exc.__traceback__) if logger.isEnabledFor(logging.DEBUG) else None
        )
        text = with_fix(exc, exc.remediation)
        handler.handle(
            logger.makeRecord(logger.name, logging.ERROR, __file__, 0, "%s", (text,), error_info)
        )
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(old_level)


def _write_trials_csv(
    study: optuna.Study,
    path: Path,
    experiment: Experiment,
    *,
    repeats: RepeatAxis | None = None,
    current: Mapping[str, optuna.Study] | None = None,
) -> None:
    """Snapshot every trial in ``study`` to ``path`` as stdlib CSV, with run-log state labels and every user attribute but the environment and a take's source, which the ``taken_from`` column names.

    :param optuna.Study study: Study whose trials are serialized.
    :param Path path: Destination CSV path.
    :param Experiment experiment: Config whose bounds judge each measured trial.
    :param RepeatAxis | None repeats: The phase's repeat axis, or ``None`` without repeats.
    :param Mapping[str, optuna.Study] | None current: The studies already addressed for source labels, resolved from ``study`` by default.
    """
    from phasesweep.engine.read import source_labels

    trials = study.get_trials(deepcopy=False)
    if not trials:
        return
    states = _count_states(trials, experiment)
    param_names = sorted({n for t in trials for n in t.params})
    # The tracked environment is ledger provenance; its PATH and HOME are noise in a results table.
    attr_names = sorted(
        {n for t in trials for n in t.user_attrs} - {TRAINER_ENV_ATTR, TAKEN_FROM_ATTR}
    )
    # The highest trial number in each trial's repeat group so far, grouped as selection groups.
    labels = group_labels_for(trials, repeats)
    taken = source_labels(experiment, study, current)
    fieldnames = [
        "number",
        "state",
        "value",
        "datetime_start",
        "datetime_complete",
        "duration",
        "attempt_dir",
        *(["repeat_group"] if repeats is not None else []),
        *(["taken_from"] if taken else []),
        *[f"param:{n}" for n in param_names],
        *[f"user_attr:{n}" for n in attr_names],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text_writer(path, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for t in trials:
            row: dict[str, object] = {
                "number": t.number,
                "state": states[t.number],
                "value": t.value,
                "datetime_start": t.datetime_start,
                "datetime_complete": t.datetime_complete,
                "duration": t.duration,
                "attempt_dir": _trial_attempt_dir(t, path_ops._experiment_dir(experiment)),
            }
            if repeats is not None:
                row["repeat_group"] = labels.get(t.number)
            if taken:
                row["taken_from"] = taken.get(t.number)
            for n in param_names:
                row[f"param:{n}"] = t.params.get(n)
            for n in attr_names:
                row[f"user_attr:{n}"] = t.user_attrs.get(n)
            writer.writerow(row)


def _refresh_recovered_trials_csv(
    studies: Mapping[str, Sequence[optuna.Study]],
    experiment: Experiment,
    *,
    settled: Iterable[optuna.Study] = (),
) -> None:
    """Refresh each phase's ``trials.csv``, grouped by its recorded repeat axis, from the studies recovery opened and settled.

    :param Mapping[str, Sequence[optuna.Study]] studies: Every recovered study by configured
        phase.
    :param Experiment experiment: Config that locates the CSV and judges each trial's bounds.
    :param Iterable[optuna.Study] settled: Studies the attempt registry settled a trial in,
        whichever phase they belong to, defaults to none.
    """
    from phasesweep.engine.read import study_addresses

    projected: dict[str, optuna.Study] = {}
    current: Mapping[str, optuna.Study] | None = None
    if studies:
        try:
            addressed = study_addresses(experiment, studies).addresses
        except Exception as exc:
            log.warning("Could not refresh trials.csv: %s", exc)
        else:
            for phase in experiment.phases:
                address = addressed.get(phase.name)
                if address is None:
                    continue
                study = study_named(studies.get(phase.name, ()), address.name)
                if study is not None:
                    projected[phase.name] = study
            current = projected.copy()
    configured = {phase.name: phase for phase in experiment.phases}
    # A configured phase shows the study status addresses; a renamed or removed one shows the
    # study the registry settled a trial in.
    for study in settled:
        owner = _study_phase(study.study_name)
        if owner is not None and owner[0] == experiment.experiment and owner[1] not in configured:
            projected[owner[1]] = study
    for phase_name, study in projected.items():
        try:
            _write_trials_csv(
                study,
                path_ops._trials_csv_path(experiment, phase_name),
                experiment,
                repeats=study_repeat_axis(study, configured.get(phase_name)),
                current=current,
            )
        except Exception as exc:
            log.warning(PhaseWarning(phase_name, f"Could not refresh trials.csv: {exc}"))


def _save_winner(
    experiment: Experiment,
    phase_name: str,
    winner: Winner,
    *,
    generation_id: str,
) -> None:
    """Persist a phase winner, with its fingerprint for resume validation, into its immutable generation namespace.

    :param Experiment experiment: Parsed experiment config; supplies the metric name used in
        the persisted payload.
    :param str phase_name: Name of the phase whose winner is being saved.
    :param Winner winner: The winning trial.
    :param str generation_id: Immutable generation namespace to write into.
    """
    path = path_ops._generation_winner_path(experiment, generation_id, phase_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    notes = removed_directory_notes(winner, path_ops._experiment_dir(experiment))
    _write_yaml_atomic(path, _winner_payload(experiment, phase_name, winner), comments=notes)


def _winner_payload(experiment: Experiment, phase_name: str, winner: Winner) -> dict[str, object]:
    """Build the mapping a phase's ``winner.yaml`` holds.

    :param Experiment experiment: Parsed experiment config; supplies the metric name and goal.
    :param str phase_name: Name of the phase the winner belongs to.
    :param Winner winner: The winning trial.
    :return dict[str, object]: The winner file's payload.
    """
    source = winner.source
    assert source is not None, "only the never-persisted dry-run placeholder has no source"
    return {
        "phase": phase_name,
        "metric": {experiment.metric.name: winner.metric, "goal": experiment.metric.goal},
        "trial_number": winner.trial_number,
        "params": winner.params,
        "effective_overrides": winner.effective_overrides,
        "constraints": winner.constraints,
        "gates": winner.gates,
        "completion": winner.completion,
        "generation_id": winner.generation_id,
        "attempt_id": winner.attempt_id,
        "trial_dir": winner.trial_dir,
        "winner_source": asdict(source),
        "trainer_input": winner.trainer_input,
        "confound": winner.confound,
        "observed": winner.observed,
        "repeats": winner.repeats,
        "phase_fingerprint": winner.phase_fingerprint,
        "study_name": winner.study_name,
        "study_outcome_sequence": winner.study_outcome_sequence,
        "objective_provenance": winner.objective_provenance,
        "trainer_env_digest": winner.trainer_env_digest,
    }


# Resume preflight and execution can read the same winner; both use the same
# warning identity so the environment divergence is reported once.
def _warn_environment_drift(
    experiment: Experiment,
    phase_name: str,
    stored_digest: str,
    stored_environment: dict[str, str] | None,
) -> None:
    """Warn once when reusing a result without allocating crosses environment cohorts, naming the changes.

    The recorded mapping is compared as the cohort check compares it, without the names the
    current config passes through. No change can be named when no study holds the winning trial
    any more, as for an in-memory study after its run.

    :param Experiment experiment: Parsed experiment supplying the current contract.
    :param str phase_name: Phase whose winner was reused, used in the warn-once key.
    :param str stored_digest: Digest recorded on the reused winner or its trial.
    :param dict[str, str] | None stored_environment: Tracked mapping the winning trial
        recorded, or ``None`` when that trial cannot be read.
    """
    current = _environment_identity(
        experiment,
        phase_name,
        require_wandb_online=False,
    )
    changes: dict[str, str] = {}
    if stored_environment is not None:
        changes = _environment_entries(current.comparable(stored_environment), current.tracked)
        if not changes:
            return
    elif stored_digest == current.digest:
        return
    named = f": {capped_listing(list(changes.values()))}" if changes else ""
    _warn_once(
        log,
        ("environment-drift", experiment.experiment, phase_name, stored_digest),
        PhaseWarning(phase_name, f"reused winner ran under another trainer environment{named}."),
    )
