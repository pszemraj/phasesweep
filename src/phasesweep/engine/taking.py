"""Take an inherited parent's measured winner for the grid cell that would train it again.

A child phase inherits its parent's winner and sweeps another field. The child's cell whose searched keys sit at the values the parent ran at is the exact trainer configuration the parent's winner trained, so the cell takes the winner's measurement instead of launching the trainer. A child grid draws that cell first (:func:`phasesweep.engine.grid_order.grid_start`). :func:`lent_attempts` matches the winner, and :func:`take_winner` adds its rows before the phase launches anything.

A taken row belongs to the study that took it alone. No other study adopts it and nothing reads it again: a study under changed reading settings takes the parent's winner as the parent then reads it. The parent alone re-reads, retains and retries what the trial left on disk, so the two never disagree.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import StudyFingerprintMismatchError, StudySchemaMismatchError
from phasesweep.engine.fingerprints import _same_value, reading_settings, recorded_reading
from phasesweep.engine.inherited_measurement import InheritedMeasurement, measured_inheritance
from phasesweep.engine.optuna import (
    TakenFrom,
    _study_phase,
    _trial_target,
    study_named,
    taken_from,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.reread import (
    Slot,
    _adopted_row,
    ask_draw,
    kept_attempts,
    mirror_study,
)
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    TAKEN_FROM_ATTR,
    TRIAL_OUTCOME_ATTR,
    Winner,
    _finished_trials,
    _parsed_trial_outcome,
    _trial_interrupted,
    _winning_trials,
)
from phasesweep.engine.study_policy import (
    _load_phase_policy_state,
    _record_recovery_boundary,
    _rerun_slots,
    _retire_partial_decision,
    _standing_abort,
    _trainer_finished,
    _undrawn_cells,
    _validate_environment_cohort,
)
from phasesweep.engine.trial import EnvironmentIdentity
from phasesweep.runtime.json import JsonObject, canonical_json_sha256, strict_json_loads

#: Loads every study of a phase by name.
PhaseStudies = Callable[[str], Sequence[optuna.Study]]


@dataclass(frozen=True)
class Lending:
    """The members of an inherited parent's winner that a phase's draws at the same configuration take."""

    #: The inherited phase whose winner lends them.
    lender: str
    #: The parent's rows under the taking phase's params and gates: one per repeat member in the
    #: parent's order, or the winner alone.
    members: tuple[optuna.trial.FrozenTrial, ...]
    #: The trainer environment the phase launches under.
    identity: EnvironmentIdentity


class Take(NamedTuple):
    """A row a phase's study took from its parent's winner."""

    #: Finished trials of the study once the row was written.
    finished: int
    number: int


def drawable_inheritance(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, Winner],
    *,
    environment: Callable[[Winner], bool] | None = None,
) -> InheritedMeasurement | None:
    """Find an inherited measurement the phase's sampler can draw.

    :param Experiment experiment: The config.
    :param Phase phase: The inheriting phase.
    :param Mapping[str, Winner] inherited: The parents' winners or stand-ins, by phase name.
    :param Callable[[Winner], bool] | None environment: Check the lending rows, or judge the configuration alone for stand-ins, defaults to None.
    :return InheritedMeasurement | None: The parent and the cells a draw would take, or ``None``.
    """
    if not (phase.inherits and phase.search_space and phase.sampler.type == "grid"):
        return None
    found = measured_inheritance(experiment, phase, inherited, environment=environment)
    if found is None or found.cells is None or not found.baselines_in_space(phase):
        return None
    return found


def _lender_rows(
    experiment: Experiment,
    winner: Winner,
    phase_studies: PhaseStudies,
) -> list[optuna.trial.FrozenTrial] | None:
    """Find the measured rows a parent's winner stands on, as the child can take them now.

    The rows are in the study the winner names, which must still read results as the parent's config does, so the recorded values are current. A member the child's study already holds stays among them: :func:`take_winner` leaves it out, so a stop between two members' takes still lets the next run take the rest.

    :param Experiment experiment: The config.
    :param Winner winner: A parent's winner.
    :param PhaseStudies phase_studies: Loads a phase's studies.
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
    trials = lender.get_trials(deepcopy=False)
    standing = _winning_trials(winner.trial_number, winner.attempt_id, winner.repeats)
    return [trials[number] for number in standing]


def lent_attempts(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, Winner],
    phase_studies: PhaseStudies,
    identity: EnvironmentIdentity,
) -> Lending | None:
    """Match an inherited parent's winner to the cells of a grid that would train its configuration again.

    The parent is the one :func:`phasesweep.engine.inherited_measurement.measured_inheritance` finds, with :func:`_lender_rows` as its check on the rows. A sampler that is no grid takes nothing, since it may never draw the configuration. Nor does a grid with a searched key left to the trainer's default or a cell outside its search space. Each trains as it would without a parent.

    :param Experiment experiment: The config.
    :param Phase phase: The inheriting phase.
    :param Mapping[str, Winner] inherited: The parents' winners by phase name.
    :param PhaseStudies phase_studies: Loads a phase's studies: a run's storage as it is now, or a dry run's capture.
    :param EnvironmentIdentity identity: The environment the phase's trials launch under.
    :return Lending | None: The members, or ``None``.
    """
    accepted: list[list[optuna.trial.FrozenTrial]] = []

    def lends(winner: Winner) -> bool:
        """Accept a parent's winner whose rows the phase can take now.

        :param Winner winner: A parent's winner.
        :return bool: Whether :func:`_lender_rows` finds its rows.
        """
        rows = _lender_rows(experiment, winner, phase_studies)
        if rows is not None:
            accepted.append(rows)
        return rows is not None

    found = drawable_inheritance(experiment, phase, inherited, environment=lends)
    if found is None or found.cells is None:
        return None
    # The judge calls the predicate last and stops at the first winner it accepts.
    (rows,) = accepted
    members = []
    for row, cell in zip(rows, found.cells, strict=True):
        content = _read_under(phase, experiment.phase(found.parent), row, cell)
        if content is None:
            return None
        members.append(content)
    return Lending(found.parent, tuple(members), identity)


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


def _draws_left(phase: Phase, trials: Sequence[optuna.trial.FrozenTrial]) -> int:
    """Count the new cells a grid's target still draws, beside the reruns it owes.

    :param Phase phase: A grid phase.
    :param Sequence[optuna.trial.FrozenTrial] trials: Every trial of its study.
    :return int: The new draws.
    """
    owed = len(_finished_trials(trials)) + len(_rerun_slots(trials, None))
    return min(max(0, _trial_target(phase, trials) - owed), _undrawn_cells(phase, trials))


def take_winner(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending | None,
) -> list[Take]:
    """Fill a grid's next draws with its parent's winner, before the phase launches anything.

    A grid draws the configuration it inherits first (:func:`phasesweep.engine.grid_order.grid_start`), so a take is always the study's next draw and never lies ahead of an open one. A cell the phase trained itself under another reading is re-read instead. The members must share one trainer environment with every result of the phase's own, in this study or kept from another reading, or run under the launch environment when it has none: the ranking never mixes two, and a finished phase replays under any. Each row is one storage write, so a stop between two members keeps the first and the next run takes the rest.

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
        candidate.owner.trial for candidate in kept_attempts(experiment, phase, study, others)[0]
    ]
    try:
        _validate_environment_cohort(
            study,
            phase,
            lending.identity,
            [*kept, *lending.members],
            root=_experiment_dir(experiment),
            launching=not any(map(_trainer_finished, (*trials, *kept))),
        )
    except (StudyFingerprintMismatchError, StudySchemaMismatchError):
        return []
    held = [row.params for row in kept if not _trial_interrupted(row)]
    wanted = {
        canonical_json_sha256(member.params): member
        for member in lending.members
        if member.user_attrs[ATTEMPT_ID_ATTR] not in present
    }
    probe = mirror_study(experiment, phase, study, study_name=study.study_name)
    takes: list[Take] = []
    for _ in range(min(len(wanted), _draws_left(phase, trials))):
        proposal = ask_draw(probe, phase)
        member = wanted.get(canonical_json_sha256(proposal.params))
        if member is None or any(_same_value(proposal.params, params) for params in held):
            break
        if not takes:
            if abort is not None:
                # The recovery boundary comes before the first row past a retired abort.
                _record_recovery_boundary(study, phase)
            _retire_partial_decision(study)
        measured = _parsed_trial_outcome(member.user_attrs[TRIAL_OUTCOME_ATTR])
        assert measured is not None  # Selection requires it of a winner.
        study.add_trial(_adopted_row(phase, study, Slot(None), member, proposal, measured))
        rows = study.get_trials(deepcopy=False)
        takes.append(Take(len(_finished_trials(rows)), rows[-1].number))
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
        source = taken_from(trials[take.number])
        assert source is not None  # take_winner added the row.
        log_trial_line(
            experiment,
            phase,
            trials[take.number],
            trials,
            take.finished,
            recovered=False,
            target=_trial_target(phase, trials),
            taken_from=source.label,
        )
