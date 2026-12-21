"""Take an inherited parent's measured winner for the child draw that would train it again.

A child phase inherits its parent's winner and sweeps another field. The child's draw whose searched keys sit at the values the parent ran at is the exact trainer configuration the parent's winner trained, so the draw takes the winner's measurement instead of launching the trainer. :func:`lent_attempts` matches the winner and builds the candidates the kept-attempt walk (:func:`phasesweep.engine.reread.walk`) places; nothing here writes a row.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Mapping, Sequence

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import draws_discrete_cells
from phasesweep.engine.fingerprints import reading_settings, recorded_reading
from phasesweep.engine.inherited_measurement import InheritedMeasurement, measured_inheritance
from phasesweep.engine.optuna import _study_phase, study_named
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.reread import Lending, _Candidate, _domain, _draw_params_in_domain
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    GENERATION_ID_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_OUTCOME_ATTR,
    Winner,
    _parsed_trial_outcome,
    _recorded_trial_dir,
    directory_phase,
)
from phasesweep.engine.study_policy import same_cohort
from phasesweep.engine.trial import EnvironmentIdentity
from phasesweep.engine.trial_dirs import producing_attempts
from phasesweep.runtime.json import strict_json_loads

#: Loads every study of a phase by name.
PhaseStudies = Callable[[str], Sequence[optuna.Study]]


def stand_in_take(
    experiment: Experiment, phase: Phase, inherited: Mapping[str, Winner]
) -> InheritedMeasurement | None:
    """Find the parent whose winner a phase's draw would take, judging the configuration alone.

    A dry run before the parent runs has stand-in winners, so only what the config decides is judged: the configuration, the sampler and the cells' place in the search space.

    :param Experiment experiment: The config.
    :param Phase phase: The inheriting phase.
    :param Mapping[str, Winner] inherited: The parents' winners or stand-ins, by phase name.
    :return InheritedMeasurement | None: The parent and the cells a draw would take, or ``None``.
    """
    if not draws_discrete_cells(phase):
        return None
    found = measured_inheritance(experiment, phase, inherited, environment=None)
    if found is None or found.cells is None:
        return None
    domain = _domain(phase)
    return found if all(_draw_params_in_domain(cell, domain) for cell in found.cells) else None


def _members(winner: Winner) -> list[tuple[int, str | None, float]]:
    """List the rows a winner stands on: its group's members under ``repeats``, else itself.

    :param Winner winner: A parent's published winner.
    :return list[tuple[int, str | None, float]]: Each row's trial number, attempt and metric.
    """
    if winner.repeats is None:
        return [(winner.trial_number, winner.attempt_id, winner.metric)]
    return [
        (member["trial_number"], member["attempt_id"], member["metric"])
        for member in winner.repeats["members"]
    ]


def _lender_rows(
    experiment: Experiment,
    winner: Winner,
    phase_studies: PhaseStudies,
    identity: EnvironmentIdentity,
    present: frozenset[object],
) -> tuple[optuna.Study, list[optuna.trial.FrozenTrial]] | None:
    """Find the measured rows a parent's winner stands on, as the child can take them now.

    The rows are in the study the winner names, which must still read results as the parent's config does, so the recorded values are current. Each is the winner's own attempt, a finished success with a finite value, trained under the child's launch environment and not yet in the child's study.

    :param Experiment experiment: The config.
    :param Winner winner: A parent's winner.
    :param PhaseStudies phase_studies: Loads a phase's studies.
    :param EnvironmentIdentity identity: The environment the child's trials launch under.
    :param frozenset[object] present: The attempt IDs the child's study holds.
    :return tuple[optuna.Study, list[optuna.trial.FrozenTrial]] | None: The study and the rows in
        member order, or ``None`` when the winner lends nothing.
    """
    owner = None if winner.study_name is None else _study_phase(winner.study_name)
    if owner is None:
        return None
    lender = study_named(phase_studies(owner[1]), winner.study_name)
    if lender is None or recorded_reading(lender) != reading_settings(
        experiment, experiment.phase(owner[1])
    ):
        return None
    numbered = {trial.number: trial for trial in lender.get_trials(deepcopy=False)}
    rows = []
    for number, attempt_id, metric in _members(winner):
        row = numbered.get(number)
        if row is None or attempt_id is None or attempt_id in present:
            return None
        outcome = _parsed_trial_outcome(row.user_attrs.get(TRIAL_OUTCOME_ATTR))
        try:
            directory = _recorded_trial_dir(row)
        except ValueError:
            return None
        if (
            row.user_attrs.get(ATTEMPT_ID_ATTR) != attempt_id
            or row.state != optuna.trial.TrialState.COMPLETE
            or outcome is None
            or outcome.outcome != "success"
            or row.value is None
            or not math.isfinite(row.value)
            or row.value != metric
            or directory is None
            or not isinstance(row.user_attrs.get(GENERATION_ID_ATTR), str)
            or not isinstance(row.user_attrs.get(TRAINER_INPUT_ATTR), dict)
            or not same_cohort(identity, lender, row)
        ):
            return None
        rows.append(row)
    return lender, rows


def lent_attempts(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study | None,
    inherited: Mapping[str, Winner],
    phase_studies: PhaseStudies,
    identity: EnvironmentIdentity,
) -> Lending | None:
    """Match an inherited parent's winner to the draws of a phase that would train its configuration again.

    The parent is the one :func:`phasesweep.engine.inherited_measurement.measured_inheritance` finds, with :func:`_lender_rows` as its environment check. Each member of the winner becomes a candidate for the draw at its cell, produced by the attempt that trained it. A phase that does not draw discrete cells (:func:`phasesweep.config.search.draws_discrete_cells`) takes nothing: ``tpe`` and ``cmaes`` draw from the results so far, so the draw a preview shows need not be the draw a run makes. Nor does one with a searched key left to the trainer's default or a cell outside its search space; each trains as it would without a parent.

    :param Experiment experiment: The config.
    :param Phase phase: The inheriting phase.
    :param optuna.Study | None study: The phase's addressed study, if it exists.
    :param Mapping[str, Winner] inherited: The parents' winners by phase name.
    :param PhaseStudies phase_studies: Loads a phase's studies: a run's storage as it is now, or a dry run's capture.
    :param EnvironmentIdentity identity: The environment the phase's trials launch under.
    :return Lending | None: The candidates and the studies that own them, or ``None``.
    """
    if not phase.inherits or not draws_discrete_cells(phase):
        return None
    present = frozenset(
        ()
        if study is None
        else (row.user_attrs.get(ATTEMPT_ID_ATTR) for row in study.get_trials(deepcopy=False))
    )
    lenders: dict[int, tuple[optuna.Study, list[optuna.trial.FrozenTrial]]] = {}

    def lends(winner: Winner) -> bool:
        """Accept a parent's winner whose rows the phase can take now.

        :param Winner winner: A parent's winner.
        :return bool: Whether :func:`_lender_rows` finds its rows.
        """
        rows = _lender_rows(experiment, winner, phase_studies, identity, present)
        if rows is not None:
            lenders[id(winner)] = rows
        return rows is not None

    found = measured_inheritance(experiment, phase, inherited, environment=lends)
    if found is None or found.cells is None:
        return None
    domain = _domain(phase)
    lender, rows = lenders[id(found.winner)]
    if len(rows) != len(found.cells) or not all(
        _draw_params_in_domain(cell, domain) for cell in found.cells
    ):
        return None
    # A parent's winner can itself be a row taken from a grandparent, trained in its directory.
    elsewhere = {
        name for row in rows if (name := directory_phase(row)) is not None and name != found.parent
    }
    studies = (
        *phase_studies(found.parent),
        *(other for name in sorted(elsewhere) for other in phase_studies(name)),
    )
    producers = producing_attempts(studies, root=_experiment_dir(experiment))
    candidates = []
    for row, cell in zip(rows, found.cells, strict=True):
        attempt_id = row.user_attrs[ATTEMPT_ID_ATTR]
        assert isinstance(attempt_id, str)  # _lender_rows matched it to the winner's.
        producer = producers.get(attempt_id)
        content = _read_under(phase, experiment.phase(found.parent), row)
        if producer is None or content is None:
            return None
        candidates.append(
            _Candidate(producer, -1, True, None, (lender, content), (), cell, found.parent)
        )
    return Lending(tuple(candidates), studies)


def _read_under(
    phase: Phase, parent: Phase, row: optuna.trial.FrozenTrial
) -> optuna.trial.FrozenTrial | None:
    """Return a parent's row as the taking phase reads it: with a verdict for each of its gates, in its order.

    A row records one verdict per gate of the study that measured it, in that study's order (:func:`phasesweep.engine.fingerprints.recorded_gates`), and every reader pairs them by position. The phase's gates are among the parent's (:func:`phasesweep.engine.inherited_measurement.measured_inheritance`), and the parent's winner passed them all, so the taken row keeps the verdicts of the phase's gates and drops the rest.

    :param Phase phase: The taking phase.
    :param Phase parent: The parent phase, whose current gates are the lender study's.
    :param optuna.trial.FrozenTrial row: The parent's row.
    :return optuna.trial.FrozenTrial | None: The row with the phase's verdicts, or ``None`` when its verdicts are not one per parent gate.
    """
    raw = row.user_attrs.get(GATES_ATTR)
    if raw is None:
        return row
    verdicts = strict_json_loads(raw) if isinstance(raw, str) else None
    order = [gate.model_dump_json() for gate in parent.gates]
    if not isinstance(verdicts, list) or len(verdicts) != len(order):
        return None
    kept = [verdicts[order.index(gate.model_dump_json())] for gate in phase.gates]
    taken = copy.copy(row)
    taken.user_attrs = {**row.user_attrs, GATES_ATTR: json.dumps(kept, sort_keys=True)}
    return taken
