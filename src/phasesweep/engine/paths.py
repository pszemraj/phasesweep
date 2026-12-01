"""Filesystem paths for engine artifacts, and the listings of records laid out by them."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from phasesweep.config.models import Experiment
from phasesweep.engine.state import (
    GENERATION_CONFIG_SNAPSHOT_FILENAME,
    GENERATION_REPRODUCIBILITY_FILENAME,
    WINNER_FILENAME,
)
from phasesweep.runtime.files import artifact_root_path


def _experiment_dir(experiment: Experiment) -> Path:
    """Resolve the workdir, leaving the experiment leaf unresolved.

    :param Experiment experiment: Configuration naming the experiment directory.
    :return Path: Absolute experiment directory with any leaf symlink still unresolved.
    """
    return artifact_root_path(experiment.workdir, experiment.experiment)


def _artifact_root_identity(experiment: Experiment) -> str:
    """Resolve the artifact namespace through any symlinked experiment leaf.

    :param Experiment experiment: Configuration naming the artifact namespace.
    :return str: Fully resolved artifact-root path used for ownership comparisons.
    """
    return str(_experiment_dir(experiment).resolve())


def _phase_dir(experiment: Experiment, phase_name: str) -> Path:
    """Return the phase directory under the experiment artifact root.

    :param Experiment experiment: Configuration naming the experiment directory.
    :param str phase_name: Phase whose live artifacts are addressed.
    :return Path: Phase directory under the experiment namespace.
    """
    return _experiment_dir(experiment) / phase_name


def _run_log_path(experiment: Experiment) -> Path:
    """Return the experiment-root run.log path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :return Path: Shared run log path for the experiment.
    """
    return _experiment_dir(experiment) / "run.log"


def _trial_dir_name(trial_number: int, attempt_id: str) -> str:
    """Name the directory a trial's trainer writes into.

    :param int trial_number: Number of the trial that opened the directory.
    :param str attempt_id: Attempt that opened it, which keeps names unique across
        in-memory runs that restart trial numbers.
    :return str: The directory name, ``trial_{n:05d}__{attempt_id}``.
    """
    return f"trial_{trial_number:05d}__{attempt_id}"


_TRIAL_DIR_NAME = re.compile(r"trial_(\d{5,})__([A-Za-z0-9][A-Za-z0-9_.-]*)")


def _valid_trial_dir_name(value: object, *, label: str) -> str:
    """Require a recorded trial directory name, one path component inside its phase.

    :param object value: The stored name.
    :param str label: What the value is, for the error.
    :raises ValueError: The value is not a name :func:`_trial_dir_name` builds.
    :return str: The name.
    """
    if not isinstance(value, str) or not _TRIAL_DIR_NAME.fullmatch(value):
        raise ValueError(f"invalid {label} {value!r}")
    return value


def _trial_dir_opener(name: str) -> tuple[int, str]:
    """Return the trial and attempt that opened a trial directory, from its name.

    :param str name: A trial directory's name.
    :raises ValueError: The name is not one :func:`_trial_dir_name` builds.
    :return tuple[int, str]: The opening trial's number and attempt ID.
    """
    match = _TRIAL_DIR_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"invalid trial directory {name!r}")
    return int(match[1]), match[2]


def _trial_dir_for(
    experiment: Experiment, phase_name: str, trial_number: int, *, attempt_id: str
) -> Path:
    """Return the directory a trial's trainer writes into, as the attempt that opened it names it.

    :param Experiment experiment: Configuration naming the experiment directory.
    :param str phase_name: Phase containing the trial.
    :param int trial_number: Number of the trial that opened the directory.
    :param str attempt_id: Attempt that opened it.
    :return Path: The trial directory, ``{trial_dir}`` and ``PHASESWEEP_TRIAL_DIR``.
    """
    return _phase_dir(experiment, phase_name) / _trial_dir_name(trial_number, attempt_id)


def _attempt_dir(phase_dir: Path, attempt_id: str) -> Path:
    """Return the directory holding one attempt's own records, beside the trial directories.

    The lifecycle record, process identity, command, captured streams, environment record
    and evidence baseline live here rather than in the trial directory, so
    a trainer that clears its output directory cannot delete its own process identity.

    :param Path phase_dir: Phase directory holding the trial directory.
    :param str attempt_id: Attempt whose records are addressed.
    :return Path: ``<phase>/attempts/<attempt_id>``.
    """
    return phase_dir / "attempts" / attempt_id


def _attempts_dir(experiment: Experiment) -> Path:
    """Return the trial and tracking attempt registry directory.

    :param Experiment experiment: Configuration naming the experiment directory.
    :return Path: Directory containing durable attempt registry records.
    """
    return _experiment_dir(experiment) / "attempts"


def _artifact_root_binding_path(experiment: Experiment) -> Path:
    """Return the artifact-root-to-storage ownership record path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :return Path: Artifact-root ownership record binding this tree to its storage.
    """
    return _experiment_dir(experiment) / "artifact_root_binding.json"


def _generation_path(experiment: Experiment) -> Path:
    """Return the current engine generation pointer path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :return Path: Experiment-root pointer to the current generation.
    """
    return _experiment_dir(experiment) / "generation.yaml"


def _generations_dir(artifact_root: Path) -> Path:
    """Return the root of the experiment's generation namespaces.

    :param Path artifact_root: Experiment artifact directory.
    :return Path: Parent directory of all generation artifact namespaces.
    """
    return artifact_root / "generations"


def _generation_dir(artifact_root: Path, generation_id: str) -> Path:
    """Return one generation's artifact namespace.

    :param Path artifact_root: Experiment artifact directory.
    :param str generation_id: Generation whose artifacts are addressed.
    :return Path: Artifact directory for that generation.
    """
    return _generations_dir(artifact_root) / generation_id


def _generation_record_path(experiment: Experiment, generation_id: str) -> Path:
    """Return one generation's lifecycle generation.yaml path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :param str generation_id: Generation whose lifecycle record is addressed.
    :return Path: Lifecycle record inside the generation namespace.
    """
    return _generation_dir(_experiment_dir(experiment), generation_id) / "generation.yaml"


GENERATION_SUMMARY_FILENAME = "summary.yaml"


def _generation_summary_path(experiment: Experiment, generation_id: str) -> Path:
    """Return one generation's summary.yaml path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :param str generation_id: Generation whose result summary is addressed.
    :return Path: Summary record inside the generation namespace.
    """
    return _generation_dir(_experiment_dir(experiment), generation_id) / GENERATION_SUMMARY_FILENAME


TRIALS_CSV_FILENAME = "trials.csv"


def _trials_csv_path(experiment: Experiment, phase_name: str) -> Path:
    """Return one phase's trials.csv snapshot path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :param str phase_name: Phase whose trial table is addressed.
    :return Path: The snapshot inside the phase directory.
    """
    return _phase_dir(experiment, phase_name) / TRIALS_CSV_FILENAME


def _generation_phases_dir(generation_dir: Path) -> Path:
    """Return the directory holding one generation's per-phase records.

    :param Path generation_dir: The generation's namespace, as :func:`_generation_dir` names it.
    :return Path: ``<generation>/phases``.
    """
    return generation_dir / "phases"


def _phase_winner_path(generation_dir: Path, phase_name: str) -> Path:
    """Return the winner record path of one phase inside a generation's namespace.

    :param Path generation_dir: The generation's namespace, as :func:`_generation_dir` names it.
    :param str phase_name: Phase whose winner record is addressed.
    :return Path: ``<generation>/phases/<phase_name>/winner.yaml``.
    """
    return _generation_phases_dir(generation_dir) / phase_name / WINNER_FILENAME


def _generation_winner_path(experiment: Experiment, generation_id: str, phase_name: str) -> Path:
    """Return the generation-scoped phases/<phase_name>/winner.yaml path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :param str generation_id: Generation containing the selected phase result.
    :param str phase_name: Phase whose winner record is addressed.
    :return Path: Phase winner record inside the generation namespace.
    """
    return _phase_winner_path(
        _generation_dir(_experiment_dir(experiment), generation_id), phase_name
    )


def _generation_winner_files(generation_dir: Path) -> Iterator[tuple[str, Path]]:
    """List the winner files one generation's namespace holds.

    :param Path generation_dir: The generation's namespace, as :func:`_generation_dir` names it.
    :return Iterator[tuple[str, Path]]: Phase name and path of each winner record that is a
        file, in phase-name order.
    """
    phases_dir = _generation_phases_dir(generation_dir)
    if not phases_dir.is_dir():
        return
    for phase_dir in sorted(phases_dir.iterdir()):
        path = _phase_winner_path(generation_dir, phase_dir.name)
        if path.is_file():
            yield phase_dir.name, path


def _recorded_winner_paths(artifact_root: Path) -> Iterator[tuple[str, Path]]:
    """List every entry at a winner record's path, in any generation.

    An entry of any type is listed, so a caller that must honor every record can refuse one it
    cannot read instead of passing over it.

    :param Path artifact_root: Experiment artifact directory.
    :return Iterator[tuple[str, Path]]: Generation ID and path of each entry, in generation and
        then phase-name order.
    """
    generations = _generations_dir(artifact_root)
    # The winner layout with the generation and phase names left wild.
    for path in sorted(generations.glob(str(_phase_winner_path(Path("*"), "*")))):
        yield path.relative_to(generations).parts[0], path


def _last_successful_generation_path(experiment: Experiment) -> Path:
    """Return the last fully published generation pointer path.

    :param Experiment experiment: Configuration naming the experiment directory.
    :return Path: Experiment-root pointer to the last fully published generation.
    """
    return _experiment_dir(experiment) / "last_successful_generation.yaml"


def _generation_config_snapshot_path(artifact_root: Path, generation_id: str) -> Path:
    """Return one generation's saved configuration path.

    :param Path artifact_root: Experiment artifact directory.
    :param str generation_id: Generation whose launch configuration is addressed.
    :return Path: Configuration snapshot inside the generation namespace.
    """
    return _generation_dir(artifact_root, generation_id) / GENERATION_CONFIG_SNAPSHOT_FILENAME


def _generation_reproducibility_path(artifact_root: Path, generation_id: str) -> Path:
    """Return one generation's shareable reproducibility record path.

    :param Path artifact_root: Experiment artifact directory.
    :param str generation_id: Generation whose reproducibility record is addressed.
    :return Path: Reproducibility record inside the generation namespace.
    """
    return _generation_dir(artifact_root, generation_id) / GENERATION_REPRODUCIBILITY_FILENAME
