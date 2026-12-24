"""Take an inherited parent's measured winner for the draw that would train it again.

A child phase inherits its parent's winner and sweeps another field. The child's cell whose searched keys sit at the values the parent ran at is the exact trainer configuration the parent's winner trained, so the cell takes the winner's measurement instead of launching the trainer. A child whose search space is finite draws that cell first (:func:`phasesweep.engine.grid_order.inherited_start`). :func:`lent_attempts` matches the winner, and its members join the phase's own kept attempts as candidates for the cells (:func:`phasesweep.engine.reread.kept_attempts`), so one walk decides every cell: a trial the phase trained to its end goes before the parent's, and the parent's before a crash.

A taken row belongs to the study that took it alone. No other study adopts it and nothing reads it again: a study under changed reading settings takes the parent's winner as the parent then reads it. The parent alone re-reads, retains and retries what the trial left on disk, so the two never disagree.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import distinct_trials
from phasesweep.engine.fingerprints import reading_settings, recorded_reading
from phasesweep.engine.inherited_measurement import InheritedMeasurement, measured_inheritance
from phasesweep.engine.launch_environment import same_cohort
from phasesweep.engine.optuna import (
    TakenFrom,
    _study_phase,
    _trial_target,
    study_named,
    taken_from,
)
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.state import (
    GATES_ATTR,
    TAKEN_FROM_ATTR,
    Winner,
    _finished_trials,
    _winning_trials,
)
from phasesweep.engine.trial import EnvironmentIdentity
from phasesweep.runtime.json import JsonObject, strict_json_loads

#: Loads every study of a phase by name.
PhaseStudies = Callable[[str], Sequence[optuna.Study]]


@dataclass(frozen=True)
class Lending:
    """The members of an inherited parent's winner that a phase's draws at the same configuration take."""

    #: The inherited phase whose winner lends them.
    lender: str
    #: The study the winner stands in.
    study: optuna.Study
    #: The parent's rows under the taking phase's params and gates: one per repeat member in the
    #: parent's order, or the winner alone.
    members: tuple[optuna.trial.FrozenTrial, ...]


def drawable_inheritance(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, Winner],
    *,
    environment: Callable[[Winner], bool] | None = None,
) -> InheritedMeasurement | None:
    """Find an inherited measurement the phase draws: only a finite search space reaches a given configuration for certain.

    :param Experiment experiment: The config.
    :param Phase phase: The inheriting phase.
    :param Mapping[str, Winner] inherited: The parents' winners or stand-ins, by phase name.
    :param Callable[[Winner], bool] | None environment: Check the lending rows, or judge the configuration alone for stand-ins, defaults to None.
    :return InheritedMeasurement | None: The parent and the cells a draw would take, or ``None``.
    """
    if not (phase.inherits and phase.search_space and distinct_trials(phase) is not None):
        return None
    found = measured_inheritance(experiment, phase, inherited, environment=environment)
    if found is None or found.cells is None or not found.baselines_in_space(phase):
        return None
    return found


def _lender_rows(
    experiment: Experiment,
    winner: Winner,
    phase_studies: PhaseStudies,
    environment: EnvironmentIdentity,
) -> tuple[optuna.Study, list[optuna.trial.FrozenTrial]] | None:
    """Find the measured rows a parent's winner stands on, as the child can take them now.

    The rows are in the study the winner names, which must still read results as the parent's config does, so the recorded values are current, and they ran under the trainer environment of everything else the phase reuses. A member the child's study already holds stays among them: :func:`phasesweep.engine.reread.kept_attempts` leaves it out, so a stop between two members' takes still lets the next run take the rest.

    :param Experiment experiment: The config.
    :param Winner winner: A parent's winner.
    :param PhaseStudies phase_studies: Loads a phase's studies.
    :param EnvironmentIdentity environment: The environment the rows must have run under.
    :return tuple[optuna.Study, list[optuna.trial.FrozenTrial]] | None: The study and its rows in member order, or ``None`` when the
        winner lends nothing.
    """
    owner = None if winner.study_name is None else _study_phase(winner.study_name)
    if owner is None:
        return None
    lender = study_named(phase_studies(owner[1]), winner.study_name)
    if lender is None or recorded_reading(lender) != reading_settings(
        experiment, experiment.phase(owner[1])
    ):
        return None
    trials = lender.get_trials(deepcopy=False)
    standing = _winning_trials(winner.trial_number, winner.attempt_id, winner.repeats)
    rows = [trials[number] for number in standing]
    return (lender, rows) if all(same_cohort(environment, row) for row in rows) else None


def lent_attempts(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, Winner],
    phase_studies: PhaseStudies,
    environment: EnvironmentIdentity,
) -> Lending | None:
    """Match an inherited parent's winner to the draws that would train its configuration again.

    The parent is the one :func:`phasesweep.engine.inherited_measurement.measured_inheritance` finds, with :func:`_lender_rows` as its check on the rows. A phase takes nothing with a search space that is not finite, a searched key left to the trainer's default or a cell outside its search space. Each trains as it would without a parent.

    :param Experiment experiment: The config.
    :param Phase phase: The inheriting phase.
    :param Mapping[str, Winner] inherited: The parents' winners by phase name.
    :param PhaseStudies phase_studies: Loads a phase's studies: a run's storage as it is now, or a dry run's capture.
    :param EnvironmentIdentity environment: The environment of the phase's own trials, else the one it launches under (:func:`phasesweep.engine.launch_environment.phase_environment`).
    :return Lending | None: The members, or ``None``.
    """
    accepted: list[tuple[optuna.Study, list[optuna.trial.FrozenTrial]]] = []

    def lends(winner: Winner) -> bool:
        """Accept a parent's winner whose rows the phase can take now.

        :param Winner winner: A parent's winner.
        :return bool: Whether :func:`_lender_rows` finds its rows.
        """
        lent = _lender_rows(experiment, winner, phase_studies, environment)
        if lent is not None:
            accepted.append(lent)
        return lent is not None

    found = drawable_inheritance(experiment, phase, inherited, environment=lends)
    if found is None or found.cells is None:
        return None
    # The judge calls the predicate last and stops at the first winner it accepts.
    ((lender, rows),) = accepted
    members = []
    for row, cell in zip(rows, found.cells, strict=True):
        content = _read_under(phase, experiment.phase(found.parent), row, cell)
        if content is None:
            return None
        members.append(content)
    return Lending(found.parent, lender, tuple(members))


def _read_under(
    phase: Phase, parent: Phase, row: optuna.trial.FrozenTrial, cell: JsonObject
) -> optuna.trial.FrozenTrial | None:
    """Return a parent's row as the taking phase holds it: under its own params, with a verdict for each of its gates in its order and the trial that trained it.

    A row records one verdict per gate of the study that measured it, in that study's order (:func:`phasesweep.engine.fingerprints.recorded_gates`), and every reader pairs them by position. The phase's gates are among the parent's (:func:`phasesweep.engine.inherited_measurement.measured_inheritance`), and the parent's winner passed them all, so the taken row keeps the verdicts of the phase's gates and drops the rest.

    :param Phase phase: The taking phase.
    :param Phase parent: The parent phase, whose current gates are the lender study's.
    :param optuna.trial.FrozenTrial row: The parent's row.
    :param JsonObject cell: The taking phase's params at the measured configuration.
    :return optuna.trial.FrozenTrial | None: The row, or ``None`` when its verdicts are not one per parent gate.
    """
    taken = copy.copy(row)
    taken.params = dict(cell)
    # A parent's winner can itself be a row taken from a grandparent.
    source = taken_from(row) or TakenFrom(parent.name, row.number)
    taken.user_attrs = {**row.user_attrs, TAKEN_FROM_ATTR: source._asdict()}
    raw = row.user_attrs.get(GATES_ATTR)
    if raw is None:
        return taken
    verdicts = strict_json_loads(raw) if isinstance(raw, str) else None
    order = [gate.model_dump_json() for gate in parent.gates]
    if not isinstance(verdicts, list) or len(verdicts) != len(order):
        return None
    kept = [verdicts[order.index(gate.model_dump_json())] for gate in phase.gates]
    taken.user_attrs[GATES_ATTR] = json.dumps(kept, sort_keys=True)
    return taken


def log_takes(
    experiment: Experiment, phase: Phase, study: optuna.Study, takes: Sequence[int]
) -> None:
    """Print each take's trial line, naming the trial that trained the measurement.

    :param Experiment experiment: The config.
    :param Phase phase: The taking phase.
    :param optuna.Study study: The live study.
    :param Sequence[int] takes: Numbers of the rows adoption took (:attr:`phasesweep.engine.reread.Adoption.taken`), printed once the phase's start line, which counts them, is out.
    """
    trials = study.get_trials(deepcopy=False)
    for number in takes:
        source = taken_from(trials[number])
        assert source is not None  # A lent row names the trial that trained it.
        log_trial_line(
            experiment,
            phase,
            trials[number],
            trials,
            len(_finished_trials(trials[: number + 1])),
            recovered=False,
            target=_trial_target(phase, trials),
            taken_from=source.label,
        )
