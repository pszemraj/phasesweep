"""Project what adoption would do to a study, for the reads that write nothing.

A dry run, preflight and ``status`` need the study a run would leave without reading evidence or writing a row. :func:`plan_adoption` walks the kept attempts in memory with :func:`~phasesweep.engine.reread.walk`, once assuming every re-read measures and once assuming every one fails, and :func:`addressed_adoption` and :func:`pending_reread` build the status notices from it. The module is separate from :mod:`phasesweep.engine.reread` because that module is the writing path (:func:`~phasesweep.engine.reread.adopt_kept_attempts`), and these projections only read it: they depend on its walk and never the reverse.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import conditional_retries, retries_failures
from phasesweep.engine.errors import StudyFingerprintMismatchError, TrialEvidenceMissingError
from phasesweep.engine.evidence import _selection_evidence
from phasesweep.engine.fingerprints import (
    StudyAddress,
    _judge_record,
    reading_settings,
    study_recorded_root,
)
from phasesweep.engine.optuna import _trial_run_state, _trial_target, study_named
from phasesweep.engine.reread import (
    _COMPLETE,
    Adopt,
    Adoption,
    Launch,
    ReadingChanges,
    _compatible_studies,
    _partial_replay,
    _PartialReplay,
    _replay_walk,
    _with_abort,
    adoption_identity,
    assumed_reader,
    carry_partial_decision,
    kept_attempts,
    mirror_study,
    next_slot,
    reusable_studies,
    walk,
)
from phasesweep.engine.state import (
    FINISHED_TRIAL_STATES,
    RERUN_OF_ATTR,
    _finished_trials,
    _recorded_identity,
    _trial_interrupted,
)
from phasesweep.engine.study_policy import (
    _load_phase_policy_state,
    _record_recovery_boundary,
    _standing_abort,
    validate_adopted_environment,
)
from phasesweep.engine.taking import Lending
from phasesweep.runtime.json import JsonValue
from phasesweep.runtime.terminal import plural


@dataclass(frozen=True)
class AdoptionPlan:
    """What adoption would do to a study, projected without reading evidence or writing."""

    #: Rows taken from an inherited parent's winner anywhere in the run, and that parent.
    taken: int
    lender: str | None
    #: Rows adopted before the first launch, by kind.
    adoption: Adoption
    #: Rows adopted anywhere in the run, before or after a launch, by kind, from the projection
    #: that re-reads more: a run also adopts between launches, so these are what it reads.
    whole_run: Adoption
    #: Kept rows projected after the first launch, excluding the simulated launches themselves.
    later: tuple[optuna.trial.FrozenTrial, ...]
    #: The study at its first launch when every re-read measures, and when every one fails.
    complete: optuna.Study
    failed: optuna.Study
    #: Launches to reach the target when every re-read measures, and when every one fails.
    launches: tuple[int, int]
    #: Launches that no mix of re-read outcomes exceeds, if every launch measures, and the retries
    #: that failing launches can add to them. A mix can pass both of :attr:`launches`: it owes
    #: retries that no failure exists for when all measure, and that the failure limit stops when
    #: all fail.
    most_launches: tuple[int, int]
    #: How many fewer than either of :attr:`launches` a mix can launch: a failed re-read can owe a
    #: retry that a kept attempt fills, which spends the trial another draw's retry would launch in.
    spare: int
    #: Whether a failing launch can add one, in either projection or between them.
    failures_add: bool
    #: Whether a compatible study's accepted partial boundary carries over if every re-read measures.
    partial: bool
    #: The phase's other studies, which own the attempts the projections adopt.
    siblings: tuple[optuna.Study, ...]


def _extend_tail(tail: list[Adopt], step: Adopt) -> None:
    """Add an adopted row to the ones a following launch is judged after.

    :param list[Adopt] tail: The last finished row and the interrupted ones after it.
    :param Adopt step: The row adopted next.
    """
    if step.candidate.terminal:
        tail.clear()
    tail.append(step)


def _tripped(tail: Sequence[Adopt]) -> bool:
    """Say whether the adopted rows' failure streak stops the launch after them.

    :param Sequence[Adopt] tail: The last finished row and the interrupted ones after it.
    :return bool: Whether one carries an abort.
    """
    return any(step.abort is not None for step in tail)


def _left_for_launch(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    tail: Sequence[Adopt],
    study_name: str,
    upto: int | None,
) -> optuna.Study:
    """Copy a walked mirror as a run leaves the study before its first launch.

    The last finished row carries the abort its streak trips, as ``_write_adopted`` writes it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: The walked in-memory study.
    :param Sequence[Adopt] tail: The last finished row adopted before the launch, if any, and
        the interrupted ones after it.
    :param str study_name: The study's address.
    :param int | None upto: Number of the trial the launch was asked on, or ``None`` for all.
    :return optuna.Study: The projected study.
    """
    if not _tripped(tail):
        return mirror_study(experiment, phase, mirror, study_name=study_name, upto=upto)
    left = mirror_study(experiment, phase, mirror, study_name=study_name, upto=tail[0].row.number)
    for step in tail:
        left.add_trial(_with_abort(step))
    return left


def plan_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    study: optuna.Study | None,
    studies: Sequence[optuna.Study],
    *,
    study_name: str,
    lending: Lending | None = None,
    any_shell: bool = False,
) -> AdoptionPlan | None:
    """Project adoption for a read that writes nothing: dry run, preflight, status.

    Only re-read verdicts are unknown, so the walk runs once assuming each measures and once
    assuming each fails (:func:`_project`), and :func:`_most_launches` bounds what lies between.
    The failure policy applies to adopted rows only.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param optuna.Study | None study: The addressed study as captured, or ``None`` if absent.
    :param Sequence[optuna.Study] studies: Every study of the phase, oldest first.
    :param str study_name: The addressed study's name.
    :param Lending | None lending: An inherited parent's winner the phase's draws can take,
        defaults to None.
    :param bool any_shell: Whether the run may start from another shell than this one
        (:func:`reusable_studies`), defaults to False.
    :raises StudyFingerprintMismatchError: See :func:`adoption_identity`.
    :return AdoptionPlan | None: The projection, or ``None`` when no compatible study exists
        and nothing is lent.
    """
    others, _ = reusable_studies(experiment, phase, inherited, study, studies, any_shell=any_shell)
    if not others and lending is None:
        return None
    record = None if study is None else _recorded_identity(study)
    if study is None or not study.get_trials(deepcopy=False):
        stamped = record
        record = adoption_identity(experiment, phase, inherited, others)
        if record is None:
            # Lent and kept rows fill a study no other study of the phase shapes, under its own identity.
            record = (
                stamped
                or _judge_record(
                    None, (), study_name, experiment, phase, inherited, recorded_root=None
                ).record
            )
    elif record is not None:
        # The run records a grown search space before it adopts, so the projection walks the
        # cells and draws growth adds; a refused config keeps the recorded identity and the
        # ordinary fingerprint check reports it.
        with contextlib.suppress(StudyFingerprintMismatchError):
            judged = _judge_record(
                record,
                study.get_trials(deepcopy=False),
                study.study_name,
                experiment,
                phase,
                inherited,
                recorded_root=study_recorded_root(study),
            )
            record = judged.record or record
    if record is None:
        return None
    mirror = mirror_study(experiment, phase, study, study_name=study_name, record=record)
    if lending is None and not _compatible_studies(experiment, phase, mirror, others):
        return None
    complete, replay = _project(
        experiment, phase, mirror, others, lending, _COMPLETE, replay=None, study_name=study_name
    )
    failed, _ = _project(
        experiment,
        phase,
        mirror_study(experiment, phase, study, study_name=study_name, record=record),
        others,
        lending,
        optuna.trial.TrialState.FAIL,
        replay=replay,
        study_name=study_name,
    )
    most_launches = _most_launches(phase, complete, failed)
    return AdoptionPlan(
        taken=len(complete.whole_run.taken),
        lender=None if lending is None else lending.lender,
        adoption=complete.adoption,
        # A re-read in either projection is pending.
        whole_run=max(complete.whole_run, failed.whole_run, key=lambda run: run.rereads),
        later=complete.later,
        complete=complete.study,
        failed=failed.study,
        launches=(complete.launches, failed.launches),
        most_launches=most_launches,
        spare=complete.spare if complete.whole_run.rereads and retries_failures(phase) else 0,
        failures_add=max(complete.conditional, failed.conditional, most_launches[1]) > 0,
        partial=complete.partial,
        siblings=tuple(others),
    )


class _Projection(NamedTuple):
    """What a run leaves and launches when every re-read has one outcome."""

    #: The study at its first launch.
    study: optuna.Study
    #: Rows adopted before the first launch, and anywhere in the run.
    adoption: Adoption
    whole_run: Adoption
    #: Kept rows adopted after the first launch.
    later: tuple[optuna.trial.FrozenTrial, ...]
    launches: int
    #: Extra retry slots if those launches fail.
    conditional: int
    #: Whether an accepted partial result ends the phase.
    partial: bool
    #: Launched retries that a finished attempt no slot took could stand in for.
    spare: int


def _most_launches(phase: Phase, complete: _Projection, failed: _Projection) -> tuple[int, int]:
    """Bound the launches over every mix of re-read outcomes.

    Each re-read that fails can owe its draw a retry, within the trials of the target that the
    kept ones leave. A kept retry that failed too stays only if the target reaches it: retries go
    round the failed draws oldest first, so a draw that fails now can come before it each round.

    :param Phase phase: The phase.
    :param _Projection complete: The projection in which every re-read measures.
    :param _Projection failed: The projection in which every one fails.
    :return tuple[int, int]: The bound when every launch measures, and the retries that failing
        launches can add.
    """
    most = max(complete.launches, failed.launches)
    if complete.partial and not failed.partial and phase.repeats is not None:
        # The accepted result ends once no group ranks. One failed member in each does that without
        # the streak that aborts when every re-read fails.
        rejected = failed.study.get_trials(deepcopy=False)
        target = _trial_target(phase, rejected)
        most = max(0, target - len(_finished_trials(rejected)))
        return most, conditional_retries(phase, target, most)
    if complete.partial or not retries_failures(phase):
        return most, max(complete.conditional, failed.conditional)
    rows = [*complete.study.get_trials(deepcopy=False), *complete.later]
    finished = {row.number: row for row in rows if _trial_run_state(row) in FINISHED_TRIAL_STATES}
    first_launch = len(rows) - len(complete.later)
    # Each kept retry that failed: its round, and the launches it waits for whatever fails.
    retries = sorted(
        (depth, complete.launches if at >= first_launch else 0)
        for at, row in enumerate(rows)
        if row.number in finished
        and row.state != _COMPLETE
        and (depth := _retry_depth(row, finished))
    )
    settled = len(finished) - len(retries)
    rereads = complete.whole_run.rereads
    slots = phase.n_trials - settled
    kept = settled + sum(at + waits + rereads < slots for at, (_, waits) in enumerate(retries))
    most = max(most, min(phase.n_trials - kept, complete.launches + rereads))
    # Launches that fail come round again with the re-reads that did.
    kept = settled + sum(
        at + waits + depth * (waits + rereads) < slots for at, (depth, waits) in enumerate(retries)
    )
    return most, conditional_retries(phase, kept + most, most + len(complete.later))


def _retry_depth(
    row: optuna.trial.FrozenTrial, rows: Mapping[int, optuna.trial.FrozenTrial]
) -> int:
    """Count the finished attempts a trial is a retry of, one after another.

    :param optuna.trial.FrozenTrial row: The trial.
    :param Mapping[int, optuna.trial.FrozenTrial] rows: The study's finished trials by number.
    :return int: 0 for a draw's first finished attempt.
    """
    depth = 0
    while (source := rows.get(row.user_attrs.get(RERUN_OF_ATTR, -1))) is not None:
        depth, row = depth + 1, source
    return depth


def _project(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending | None,
    assumed: optuna.trial.TrialState,
    *,
    replay: _PartialReplay | None,
    study_name: str,
) -> tuple[_Projection, _PartialReplay | None]:
    """Walk a phase's kept and lent attempts once, giving every re-read the same outcome.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: In-memory copy of the addressed study, which the walk advances.
    :param Sequence[optuna.Study] others: The phase's other studies the run can adopt from.
    :param Lending | None lending: A parent's winner the phase's draws can take.
    :param optuna.trial.TrialState assumed: COMPLETE, or FAIL.
    :param _PartialReplay | None replay: The accepted partial cohort the measuring projection
        found, or ``None`` in that projection itself, which looks for one.
    :param str study_name: The study's address.
    :return tuple[_Projection, _PartialReplay | None]: The projection, and the replay it used.
    """
    pool, draws = kept_attempts(experiment, phase, mirror, others, lending)
    abort, retired = _standing_abort(phase, mirror, _load_phase_policy_state(mirror, experiment))
    if not retired:
        # The run adopts nothing past an abort the config does not retire.
        pool = []
    elif abort is not None:
        _record_recovery_boundary(mirror, phase)
    adoption = Adoption()
    # The last finished row adopted and the interrupted ones after it: the first carries the
    # abort its streak trips if a launch follows them.
    tail: list[Adopt] = []
    read = assumed_reader(experiment, assumed)
    if assumed == _COMPLETE and retired:
        replay = _partial_replay(experiment, phase, mirror, others, pool, draws)
    if replay is not None:
        asked: int | None = None
        for step in _replay_walk(experiment, phase, mirror, pool, read, draws=draws, replay=replay):
            if isinstance(step, Launch):
                asked = step.asked
            else:
                _extend_tail(tail, step)
                adoption.count(step, experiment, phase)
        left = mirror_study(experiment, phase, mirror, study_name=study_name, upto=asked)
        partial = carry_partial_decision(left, experiment, phase, replay)
        trials = left.get_trials(deepcopy=False)
        target = _trial_target(phase, trials)
        # Without a trial that ranks no boundary carries, and the phase trains on.
        launches = 0 if partial else max(0, target - len(_finished_trials(trials)))
        if launches and _tripped(tail):
            left = _left_for_launch(experiment, phase, mirror, tail, study_name, asked)
            launches = 0
        conditional = conditional_retries(phase, target, launches)
        return _Projection(left, adoption, adoption, (), launches, conditional, partial, 0), replay
    whole_run = Adoption()
    later: list[optuna.trial.FrozenTrial] = []
    first: optuna.Study | None = None
    # Every slot is adopted or launched, so the launches are the finished trials the target
    # still needs after the adopted ones, unless a stop comes first. The target is read once
    # the walk has projected the re-reads, since a draw whose re-read fails owes a retry the
    # target's remainder pays for.
    launches = 0
    unfilled = -len(_finished_trials(mirror.get_trials(deepcopy=False)))
    retries = 0
    stopped = False
    for step in walk(experiment, phase, mirror, pool, read, draws=draws, through_launches=True):
        if isinstance(step, Adopt):
            whole_run.count(step, experiment, phase)
            _extend_tail(tail, step)
            if first is None:
                adoption.count(step, experiment, phase)
            else:
                later.append(step.row)
            unfilled -= _trial_run_state(step.row) in FINISHED_TRIAL_STATES
            continue
        if (
            first is None
            and step.slot.rerun is not None
            and _trial_interrupted(step.slot.rerun)
            and not _tripped(tail)
        ):
            # The run adopts past an interrupted trial's rerun and launches it with the
            # first batch (:func:`walk`).
            launches += 1
            continue
        if first is None:
            first = _left_for_launch(experiment, phase, mirror, tail, study_name, step.asked)
        if _tripped(tail):
            stopped = True
            break
        launches += 1
        retries += step.slot.rerun is not None
    launch_follows = next_slot(mirror, experiment, phase) is not None
    stopped = stopped or (launch_follows and _tripped(tail))
    if first is None:
        first = (
            _left_for_launch(experiment, phase, mirror, tail, study_name, None)
            if launch_follows
            else mirror_study(experiment, phase, mirror, study_name=study_name)
        )
    conditional = 0
    if not stopped:
        # The walked target less the rows finished before the walk or adopted in it counts
        # the launches the walk projected as finished rows and every slot left after them.
        target = _trial_target(phase, mirror.get_trials(deepcopy=False))
        launches = max(0, target + unfilled)
        if launches:
            before_launch = len(_finished_trials(first.get_trials(deepcopy=False)))
            conditional = conditional_retries(phase, target, max(0, target - before_launch))
    spare = min(retries, sum(kept.terminal and not kept.lent for kept in pool))
    return (
        _Projection(first, adoption, whole_run, tuple(later), launches, conditional, False, spare),
        replay,
    )


@dataclass(frozen=True)
class PendingNotice:
    """What a phase's counts stand for until the next run settles them."""

    message: str

    def __str__(self) -> str:
        """Return the notice's text.

        :return str: :attr:`message`.
        """
        return self.message


@dataclass(frozen=True)
class PendingRereadNotice(PendingNotice):
    """A phase not started under the current reading settings, which a run re-reads, not retrains."""

    #: :attr:`message` with the changed keys but not their values, for the status payload.
    statement: str
    #: Finished trials the next run re-reads or keeps as recorded, retraining none.
    finished_trials: int


def _pending_notice(rereads: int, changes: ReadingChanges, phase: str) -> PendingRereadNotice:
    """Build both texts of a :class:`PendingRereadNotice` from one description of the re-read.

    :param int rereads: Finished trials the next run re-reads or keeps as recorded.
    :param ReadingChanges changes: The reading settings that changed since those trials were read.
    :param str phase: The phase's name.
    :return PendingRereadNotice: The notice, with its :attr:`PendingRereadNotice.statement`.
    """
    reuses = f"the next run reuses up to {plural(rereads, 'finished trial')}."
    if not changes.keys:
        text = f"Phase {phase!r} has not run since the phases before it changed; {reuses}"
        return PendingRereadNotice(message=text, statement=text, finished_trials=rereads)
    opening = f"Phase {phase!r} has not started under the current reading settings"
    statement = f"{opening} ({changes.keys} changed); {reuses}"
    return PendingRereadNotice(
        message=statement
        if changes.text == changes.keys
        else f"{opening} ({changes.text}); {reuses}",
        statement=statement,
        finished_trials=rereads,
    )


def pending_reread(
    experiment: Experiment,
    phase: Phase,
    address: StudyAddress,
    studies: Sequence[optuna.Study],
    *,
    unsettled: Sequence[str] = (),
) -> PendingRereadNotice | TrialEvidenceMissingError | None:
    """Say that a phase's addressed study holds no rows yet and would re-read kept attempts.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param StudyAddress address: The study it addresses.
    :param Sequence[optuna.Study] studies: Every study of the phase, oldest first.
    :param Sequence[str] unsettled: Parents whose winner the next run selects again first,
        defaults to none.
    :raises StudyFingerprintMismatchError: The training identity changed or the kept trials
        would mix trainer environments.
    :raises StudySchemaMismatchError: A kept trial lacks its environment identity.
    :return PendingRereadNotice | TrialEvidenceMissingError | None: The notice, the run's refusal
        when the recorded winner's evidence is gone or changed, or ``None`` when the next run
        has no finished trial to reuse.
    """
    addressed = study_named(studies, address.name)
    if addressed is not None and addressed.get_trials(deepcopy=False):
        return None
    projected = addressed_adoption(experiment, phase, address, studies)
    if projected is None:
        return None
    validate_adopted_environment(experiment, phase, projected.plan)
    reused = projected.plan.whole_run
    finished = reused.rereads + reused.carried
    if not finished:
        # Failed and interrupted rows alone leave the next run no finished trial to reuse.
        return None
    if not reused.rereads and not unsettled:
        # Every score is recorded, so the run selects from the carried rows and refuses as
        # ``run --dry-run`` does when the winner's evidence is gone or changed.
        try:
            _selection_evidence(
                experiment, phase, projected.plan.failed, siblings=projected.plan.siblings
            )
        except TrialEvidenceMissingError as exc:
            return exc
    return _pending_notice(finished, projected.changes, phase.name)


class AddressedAdoption(NamedTuple):
    """What a run adopts into the study it addresses, and how its reading differs from theirs."""

    plan: AdoptionPlan
    #: The reading settings that changed since those trials were read.
    changes: ReadingChanges


def addressed_adoption(
    experiment: Experiment,
    phase: Phase,
    address: StudyAddress,
    studies: Sequence[optuna.Study],
    *,
    any_shell: bool = False,
) -> AddressedAdoption | None:
    """Project what the next run adopts into the study it addresses, whether or not that study holds rows.

    The attempts actually adopted supply the reading settings the changes are named against.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param StudyAddress address: The study the run addresses.
    :param Sequence[optuna.Study] studies: Every study of the phase, oldest first.
    :param bool any_shell: Whether the run may start from another shell than this one
        (:func:`reusable_studies`), defaults to False.
    :raises StudyFingerprintMismatchError: See :func:`adoption_identity`.
    :return AddressedAdoption | None: The projection, or ``None`` when no other study is
        compatible.
    """
    plan = plan_adoption(
        experiment,
        phase,
        address.inherited,
        study_named(studies, address.name),
        studies,
        study_name=address.name,
        any_shell=any_shell,
    )
    if plan is None:
        return None
    return AddressedAdoption(
        plan, plan.whole_run.reading_changes(reading_settings(experiment, phase))
    )
