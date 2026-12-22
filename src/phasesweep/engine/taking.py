"""Take an inherited parent's measured winner for the child draw that would train it again.

A child phase inherits its parent's winner and sweeps another field. The child's draw whose searched keys sit at the values the parent ran at is the exact trainer configuration the parent's winner trained, so the draw takes the winner's measurement instead of launching the trainer. :func:`lent_attempts` matches the winner, and :func:`take_winner` adds its rows before the phase launches anything, each at the draw position whose turn it fills (:data:`phasesweep.engine.state.DRAW_POSITION_ATTR`).
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import drawn_cells, draws_discrete_cells
from phasesweep.engine.errors import StudyFingerprintMismatchError, StudySchemaMismatchError
from phasesweep.engine.fingerprints import _same_value, reading_settings, recorded_reading
from phasesweep.engine.inherited_measurement import InheritedMeasurement, measured_inheritance
from phasesweep.engine.optuna import (
    _draw_positions,
    _study_phase,
    _trial_target,
    next_draw_position,
    study_named,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.reread import (
    Slot,
    _adopted_row,
    _domain,
    _draw_params_in_domain,
    ask_draw,
    kept_attempts,
    mirror_study,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    GENERATION_ID_ATTR,
    PHASE_DECISION_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_OUTCOME_ATTR,
    Winner,
    _finished_trials,
    _parsed_trial_outcome,
    _recorded_trial_dir,
    directory_phase,
)
from phasesweep.engine.study_policy import (
    _load_phase_policy_state,
    _record_recovery_boundary,
    _rerun_slots,
    _standing_abort,
    _undrawn_cells,
    _validate_environment_cohort,
    same_cohort,
)
from phasesweep.engine.trial import EnvironmentIdentity
from phasesweep.engine.trial_dirs import ProducingAttempt, producing_attempts, taken_label
from phasesweep.runtime.json import JsonObject, strict_json_loads

#: Loads every study of a phase by name.
PhaseStudies = Callable[[str], Sequence[optuna.Study]]


class LentMember(NamedTuple):
    """One measured row a parent's winner stands on, as the taking phase reads it."""

    #: The row that launched the attempt, in the study of the phase that trained it.
    producer: ProducingAttempt
    #: The parent's row under the taking phase's params and gates.
    row: optuna.trial.FrozenTrial


@dataclass(frozen=True)
class Lending:
    """The members of an inherited parent's winner that a phase's draws at the same configuration take."""

    #: The inherited phase whose winner lends them.
    lender: str
    #: One per repeat member in the parent's order, or the winner alone.
    members: tuple[LentMember, ...]
    #: The studies of every phase the members' rows and directories are in.
    studies: tuple[optuna.Study, ...]


class Take(NamedTuple):
    """A row a phase's study took from its parent's winner."""

    producer: ProducingAttempt
    #: Finished trials of the study once the row was written.
    finished: int
    number: int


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
) -> list[optuna.trial.FrozenTrial] | None:
    """Find the measured rows a parent's winner stands on, as the child can take them now.

    The rows are in the study the winner names, which must still read results as the parent's config does, so the recorded values are current. Each is the winner's own attempt, a finished success with a finite value, trained under the child's launch environment. A member the child's study already holds stays among them: :func:`take_winner` leaves it out, so a stop between two members' takes still lets the next run take the rest.

    :param Experiment experiment: The config.
    :param Winner winner: A parent's winner.
    :param PhaseStudies phase_studies: Loads a phase's studies.
    :param EnvironmentIdentity identity: The environment the child's trials launch under.
    :return list[optuna.trial.FrozenTrial] | None: The rows in member order, or ``None`` when the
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
    numbered = {trial.number: trial for trial in lender.get_trials(deepcopy=False)}
    rows = []
    for number, attempt_id, metric in _members(winner):
        row = numbered.get(number)
        if row is None or attempt_id is None:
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
    return rows


def lent_attempts(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, Winner],
    phase_studies: PhaseStudies,
    identity: EnvironmentIdentity,
    study: optuna.Study | None,
) -> Lending | None:
    """Match an inherited parent's winner to the draws of a phase that would train its configuration again.

    The parent is the one :func:`phasesweep.engine.inherited_measurement.measured_inheritance` finds, with :func:`_lender_rows` as its environment check. A phase that does not draw discrete cells (:func:`phasesweep.config.search.draws_discrete_cells`) takes nothing: ``tpe`` and ``cmaes`` draw from the results so far, so the draw a preview shows need not be the draw a run makes. Nor does one with a searched key left to the trainer's default or a cell outside its search space; each trains as it would without a parent. A phase whose own study ran under another trainer environment takes nothing either: its launch is refused, and a row added first would leave that study holding two environments.

    :param Experiment experiment: The config.
    :param Phase phase: The inheriting phase.
    :param Mapping[str, Winner] inherited: The parents' winners by phase name.
    :param PhaseStudies phase_studies: Loads a phase's studies: a run's storage as it is now, or a dry run's capture.
    :param EnvironmentIdentity identity: The environment the phase's trials launch under.
    :param optuna.Study | None study: The study the phase addresses, or ``None`` before it exists.
    :return Lending | None: The members and the studies that own them, or ``None``.
    """
    if not phase.inherits or not draws_discrete_cells(phase):
        return None
    if study is not None:
        try:
            _validate_environment_cohort(study, identity)
        except (StudyFingerprintMismatchError, StudySchemaMismatchError):
            return None
    accepted: list[list[optuna.trial.FrozenTrial]] = []

    def lends(winner: Winner) -> bool:
        """Accept a parent's winner whose rows the phase can take now.

        :param Winner winner: A parent's winner.
        :return bool: Whether :func:`_lender_rows` finds its rows.
        """
        rows = _lender_rows(experiment, winner, phase_studies, identity)
        if rows is not None:
            accepted.append(rows)
        return rows is not None

    found = measured_inheritance(experiment, phase, inherited, environment=lends)
    if found is None or found.cells is None:
        return None
    domain = _domain(phase)
    # The judge calls the predicate last and stops at the first winner it accepts.
    (rows,) = accepted
    if not all(_draw_params_in_domain(cell, domain) for cell in found.cells):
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
    members = []
    for row, cell in zip(rows, found.cells, strict=True):
        attempt_id = row.user_attrs[ATTEMPT_ID_ATTR]
        assert isinstance(attempt_id, str)  # _lender_rows matched it to the winner's.
        producer = producers.get(attempt_id)
        content = _read_under(phase, experiment.phase(found.parent), row, cell)
        if producer is None or content is None:
            return None
        members.append(LentMember(producer, content))
    return Lending(found.parent, tuple(members), studies)


def _read_under(
    phase: Phase, parent: Phase, row: optuna.trial.FrozenTrial, cell: JsonObject
) -> optuna.trial.FrozenTrial | None:
    """Return a parent's row as the taking phase reads it: under its own params, with a verdict for each of its gates in its order.

    A row records one verdict per gate of the study that measured it, in that study's order (:func:`phasesweep.engine.fingerprints.recorded_gates`), and every reader pairs them by position. The phase's gates are among the parent's (:func:`phasesweep.engine.inherited_measurement.measured_inheritance`), and the parent's winner passed them all, so the taken row keeps the verdicts of the phase's gates and drops the rest.

    :param Phase phase: The taking phase.
    :param Phase parent: The parent phase, whose current gates are the lender study's.
    :param optuna.trial.FrozenTrial row: The parent's row.
    :param JsonObject cell: The taking phase's params at the measured configuration.
    :return optuna.trial.FrozenTrial | None: The row, or ``None`` when its verdicts are not one per parent gate.
    """
    taken = copy.copy(row)
    taken.params = dict(cell)
    raw = row.user_attrs.get(GATES_ATTR)
    if raw is None:
        return taken
    verdicts = strict_json_loads(raw) if isinstance(raw, str) else None
    order = [gate.model_dump_json() for gate in parent.gates]
    if not isinstance(verdicts, list) or len(verdicts) != len(order):
        return None
    kept = [verdicts[order.index(gate.model_dump_json())] for gate in phase.gates]
    taken.user_attrs = {**row.user_attrs, GATES_ATTR: json.dumps(kept, sort_keys=True)}
    return taken


def _draws_left(phase: Phase, trials: Sequence[optuna.trial.FrozenTrial]) -> int:
    """Count the new draws the phase's target still makes, beside the reruns and retries it owes.

    :param Phase phase: A phase that draws discrete cells.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of its study.
    :return int: The new draws.
    """
    owed = len(_finished_trials(trials)) + len(_rerun_slots(trials, None))
    left = max(0, _trial_target(phase, trials) - owed)
    return (
        left if drawn_cells(phase, retried=0) is None else min(left, _undrawn_cells(phase, trials))
    )


def take_winner(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending | None,
) -> list[Take]:
    """Fill the draws at a parent's winning configuration with its measurement, before the phase launches anything.

    Each row records the draw position it fills, so the launches that follow run side by side past it. Only a draw the target reaches is filled, and one no attempt of the phase has trained: a parent's winner never stands for a retry, nor for a result the phase measured itself. Each row is one storage write, so a stop between two members keeps the first and the next run takes the rest.

    :param Experiment experiment: The config.
    :param Phase phase: The phase.
    :param optuna.Study study: The live study, or a dry run's in-memory copy, with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Lending | None lending: The parent's winner, or ``None`` when nothing is lent.
    :return list[Take]: The rows added, in draw order.
    """
    if lending is None:
        return []
    abort, retired = _standing_abort(phase, study, _load_phase_policy_state(study, experiment))
    if not retired:
        return []
    trials = study.get_trials(deepcopy=False)
    present = {trial.user_attrs.get(ATTEMPT_ID_ATTR) for trial in trials}
    kept = [
        candidate.owner.trial
        for candidate in kept_attempts(experiment, phase, study, others)[0]
        # The parent's winner now replaces a copy of an earlier one.
        if candidate.terminal and directory_phase(candidate.owner.trial) == phase.name
    ]
    wanted = [
        member
        for member in lending.members
        if (attempt_id := member.row.user_attrs[ATTEMPT_ID_ATTR]) not in present
        and not any(
            trial.user_attrs[ATTEMPT_ID_ATTR] != attempt_id
            and _same_value(trial.params, member.row.params)
            for trial in kept
        )
    ]
    probe = mirror_study(experiment, phase, study, study_name=study.study_name)
    positions = _draw_positions(trials)
    filled: list[tuple[LentMember, optuna.trial.FrozenTrial]] = []
    for _ in range(_draws_left(phase, trials)):
        if not wanted:
            break
        position = next_draw_position(positions)
        proposal = ask_draw(probe, phase, position)
        positions[proposal.number] = position
        for index, member in enumerate(wanted):
            if _same_value(member.row.params, proposal.params):
                filled.append((wanted.pop(index), proposal))
                break
    if filled and abort is not None:
        # The recovery boundary comes before the first row past a retired abort.
        _record_recovery_boundary(study, phase)
    if filled and study.user_attrs.get(PHASE_DECISION_ATTR) is not None:
        # A partial result accepted below the current target no longer governs it.
        study.set_user_attr(PHASE_DECISION_ATTR, None)
    takes = []
    for member, proposal in filled:
        measured = _parsed_trial_outcome(member.row.user_attrs[TRIAL_OUTCOME_ATTR])
        assert measured is not None  # _lender_rows requires a recorded success.
        study.add_trial(
            _adopted_row(phase, study, Slot(None), member.producer, member.row, proposal, measured)
        )
        rows = study.get_trials(deepcopy=False)
        takes.append(Take(member.producer, len(_finished_trials(rows)), rows[-1].number))
    return takes


def log_takes(
    experiment: Experiment, phase: Phase, study: optuna.Study, takes: Sequence[Take]
) -> None:
    """Print each take's trial line, naming the trial that trained the measurement.

    :param Experiment experiment: The config.
    :param Phase phase: The taking phase.
    :param optuna.Study study: The live study.
    :param Sequence[Take] takes: The rows :func:`take_winner` added, printed once the phase's start line, which counts them, is out.
    """
    trials = study.get_trials(deepcopy=False)
    for take in takes:
        log_trial_line(
            experiment,
            phase,
            trials[take.number],
            trials,
            take.finished,
            recovered=False,
            target=_trial_target(phase, trials),
            taken_from=taken_label(take.producer),
        )
