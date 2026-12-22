"""Project what adoption would do to a study, for the reads that write nothing.

A dry run, preflight, ``validate`` and ``status`` need the study a run would leave without reading evidence or writing a row. :func:`plan_adoption` walks the kept attempts in memory with :func:`~phasesweep.engine.reread.walk`, once assuming every re-read measures and once assuming every one fails, and :func:`addressed_adoption` and :func:`pending_reread` build the status notices from it. The module is separate from :mod:`phasesweep.engine.reread` because that module is the writing path (:func:`~phasesweep.engine.reread.adopt_kept_attempts`), and these projections only read it: they depend on its walk and never the reverse.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import conditional_member_retries
from phasesweep.engine.errors import StudyFingerprintMismatchError, TrialEvidenceMissingError
from phasesweep.engine.evidence import _selection_evidence
from phasesweep.engine.fingerprints import (
    _judge_record,
    _recorded_inheritance,
    format_changed_keys,
    phase_study_name,
    reading_settings,
    study_recorded_root,
)
from phasesweep.engine.ledger import parent_studies_for
from phasesweep.engine.optuna import _trial_run_state, _trial_target, study_named
from phasesweep.engine.reread import (
    _COMPLETE,
    Adopt,
    Adoption,
    Launch,
    _compatible_studies,
    _partial_replay,
    _replay_walk,
    _with_abort,
    adoption_identity,
    assumed_reader,
    carry_partial_decision,
    kept_attempts,
    mirror_study,
    next_slot,
    walk,
)
from phasesweep.engine.state import (
    FINISHED_TRIAL_STATES,
    _finished_trials,
    _recorded_identity,
    _trial_interrupted,
)
from phasesweep.engine.study_policy import (
    _load_phase_policy_state,
    _standing_abort,
    validate_adopted_environment,
)
from phasesweep.engine.taking import Lending, take_winner
from phasesweep.runtime.terminal import plural


@dataclass(frozen=True)
class AdoptionPlan:
    """What adoption would do to a study, projected without reading evidence or writing."""

    #: Rows taken from an inherited parent's winner before anything else, and that parent.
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
    #: The study wherever the run can check the trial it would select, when every re-read and
    #: launch fails: :attr:`failed`, then after each adoption that follows a launch, then after
    #: the whole walk. The run checks once after the adoptions between two launch batches; every
    #: adoption is held here so the set does not depend on where those batches fall. A launch
    #: that measures either wins a check or leaves the selection on a kept trial, so these
    #: selections are every kept trial a check can select.
    checked: tuple[optuna.Study, ...]
    #: Whether the kept trials the run adopts depend on how its launches end: failed launches
    #: can complete a failure streak that a kept failure then trips, ending the walk early.
    launch_dependent: bool
    #: Launches to reach the target when every re-read measures, and when every one fails.
    launches: tuple[int, int]
    #: Extra retry slots if the projected launches fail, by re-read outcome.
    conditional_reruns: tuple[int, int]
    #: Whether a compatible study's accepted partial boundary carries over if every re-read measures.
    partial: bool
    #: The phase's other studies the projections adopt from, then the studies of the parent whose
    #: winner they take, which own the attempts they carry.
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
    inherited: Mapping[str, object],
    study: optuna.Study | None,
    others: Sequence[optuna.Study],
    *,
    study_name: str,
    lending: Lending | None = None,
) -> AdoptionPlan | None:
    """Project adoption for a read that writes nothing: dry run, preflight, ``validate``, status.

    Only re-read verdicts are unknown, so the walk runs once assuming each measures and once
    assuming each fails. The failure policy applies to adopted rows only, so the most launches
    is an upper bound.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param Mapping[str, object] inherited: The parent layer the phase inherits now.
    :param optuna.Study | None study: The addressed study as captured, or ``None`` if absent.
    :param Sequence[optuna.Study] others: The phase's studies.
    :param str study_name: The addressed study's name.
    :param Lending | None lending: An inherited parent's winner the phase's draws can take,
        defaults to None.
    :raises StudyFingerprintMismatchError: See :func:`adoption_identity`.
    :return AdoptionPlan | None: The projection, or ``None`` when no compatible study exists
        and nothing is lent.
    """
    others = [other for other in others if other.study_name != study_name]
    if not others and lending is None:
        return None
    record = None if study is None else _recorded_identity(study)
    if study is None or not study.get_trials(deepcopy=False):
        stamped = record
        record = adoption_identity(experiment, phase, inherited, others)
        if record is None and lending is not None:
            # A lent row fills a study no other study of the phase shapes, under its own identity.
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
    # A row taken from a parent's winner is verified against the parent's row, whether this plan
    # takes it or an earlier run did.
    parents = {
        other.study_name: other
        for other in (
            *parent_studies_for((*others, *(() if study is None else (study,)))),
            *(() if lending is None else lending.studies),
        )
    }
    projections = []
    later: list[optuna.trial.FrozenTrial] = []
    replay = None
    for assumed in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL):
        mirror = mirror_study(experiment, phase, study, study_name=study_name, record=record)
        if lending is None and not _compatible_studies(experiment, phase, mirror, others):
            return None
        # The run takes its parent's winner before it adopts or launches anything.
        taken = len(take_winner(experiment, phase, mirror, others, lending))
        pool, draws = kept_attempts(experiment, phase, mirror, others)
        _, retired = _standing_abort(phase, mirror, _load_phase_policy_state(mirror, experiment))
        if not retired:
            # The run adopts nothing past an abort the config does not retire.
            pool = []
        adoption = Adoption()
        # The last finished row adopted and the interrupted ones after it: the first carries the
        # abort its streak trips if a launch follows them.
        tail: list[Adopt] = []
        read = assumed_reader(experiment, assumed)
        if assumed == _COMPLETE and retired:
            replay = _partial_replay(experiment, phase, mirror, others, pool, draws)
        if replay is not None:
            asked: int | None = None
            for step in _replay_walk(
                experiment, phase, mirror, pool, read, draws=draws, replay=replay
            ):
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
            conditional = conditional_member_retries(phase, target, launches) if launches else 0
            checked: tuple[optuna.Study, ...] = (left,)
            projections.append((left, adoption, adoption, checked, launches, conditional, partial))
            continue
        whole_run = Adoption()
        first: optuna.Study | None = None
        # The run checks its selection again after the adoptions between two launch batches.
        between: list[optuna.Study] = []
        # Every slot is adopted or launched, so the launches are the finished trials the target
        # still needs after the adopted ones, unless a stop comes first. The target is read once
        # the walk has projected the re-reads, since a re-read that fails a repeat member owes it
        # a retry the target's remainder pays for.
        launches = 0
        unfilled = -len(_finished_trials(mirror.get_trials(deepcopy=False)))
        stopped = False
        for step in walk(
            experiment,
            phase,
            mirror,
            pool,
            read,
            draws=draws,
            through_launches=True,
            assumed=assumed,
        ):
            if isinstance(step, Adopt):
                whole_run.count(step, experiment, phase)
                _extend_tail(tail, step)
                if first is None:
                    adoption.count(step, experiment, phase)
                elif assumed == _COMPLETE:
                    later.append(step.row)
                else:
                    # Only the projection whose launches all fail is judged at each check.
                    between.append(mirror_study(experiment, phase, mirror, study_name=study_name))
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
        if first is None:
            launch_follows = next_slot(mirror, experiment, phase) is not None
            first = (
                _left_for_launch(experiment, phase, mirror, tail, study_name, None)
                if launch_follows
                else mirror_study(experiment, phase, mirror, study_name=study_name)
            )
            stopped = launch_follows and _tripped(tail)
        conditional = 0
        if not stopped:
            # The walked target less the rows finished before the walk or adopted in it counts
            # the launches the walk projected as finished rows and every slot left after them.
            target = _trial_target(phase, mirror.get_trials(deepcopy=False))
            launches = max(0, target + unfilled)
            if launches:
                before_launch = len(_finished_trials(first.get_trials(deepcopy=False)))
                conditional = conditional_member_retries(
                    phase, target, max(0, target - before_launch)
                )
        checked = (first, *between, mirror)
        projections.append((first, adoption, whole_run, checked, launches, conditional, False))
    (
        (complete, adoption, measured_run, _, low, low_retries, partial),
        (failed, _, failed_run, checked, high, high_retries, _),
    ) = projections
    return AdoptionPlan(
        taken=taken,
        lender=None if lending is None else lending.lender,
        adoption=adoption,
        # A re-read in either projection is pending.
        whole_run=max(measured_run, failed_run, key=lambda run: run.rereads),
        later=tuple(later),
        complete=complete,
        failed=failed,
        checked=checked,
        # A launched slot had no kept trial to take, nor has its retry, so without re-reads both
        # projections adopt the same kept trials until the one whose launches fail stops at an
        # abort; only then do their counts differ.
        launch_dependent=measured_run.total != failed_run.total,
        launches=(low, high),
        conditional_reruns=(low_retries, high_retries),
        partial=partial,
        siblings=(*others, *parents.values()),
    )


@dataclass(frozen=True)
class PendingNotice:
    """A status notice that a run settles: its diagnosis, its ``fix:`` step, and what it waits on."""

    message: str
    remediation: str
    #: Parents whose next winner the phase waits for.
    parents: tuple[str, ...]

    def __str__(self) -> str:
        """Return the diagnosis, as a refusal's text reads.

        :return str: :attr:`message`.
        """
        return self.message


@dataclass(frozen=True)
class PendingRereadNotice(PendingNotice):
    """A phase not started under the current reading settings, which a run re-reads, not retrains."""

    #: The value-free sentence the status payload carries (:func:`_pending_notice`).
    statement: str
    #: Finished trials the next run re-reads or keeps as recorded, retraining none.
    finished_trials: int


def _pending_notice(
    rereads: int,
    changes: Sequence[tuple[str, object, object]],
    phase: str,
    unsettled: Sequence[str],
) -> PendingRereadNotice:
    """Build both texts of a :class:`PendingRereadNotice` from one description of the re-read.

    :param int rereads: Finished trials the next run re-reads or keeps as recorded.
    :param Sequence[tuple[str, object, object]] changes: Each changed reading setting, with its
        recorded and current value.
    :param str phase: The phase's name.
    :param Sequence[str] unsettled: Parents whose winner the next run selects again first.
    :return PendingRereadNotice: The notice, with its :attr:`PendingRereadNotice.statement`.
    """
    opening = f"Phase {phase!r} has not started under the current reading settings"
    trials = plural(rereads, "finished trial")
    settings = ", ".join(dict.fromkeys(path for path, _, _ in changes)) or "reading settings"
    if unsettled:
        names = " and ".join(repr(name) for name in unsettled)
        keeps = "keeps its winner" if len(unsettled) == 1 else "keep their winners"
        remediation = (
            f"Run the same configuration. If {names} {keeps}, this phase reuses {trials} "
            "without retraining them. Different inherited values select a different study."
        )
        statement = (
            f"{opening} ({settings} changed); the next run reuses {trials} "
            f"if {names} {keeps}. Different inherited values select a different study."
        )
    else:
        remediation = (
            f"Run the same configuration to reuse {trials} without retraining those trials."
        )
        statement = (
            f"{opening} ({settings} changed); the next run reuses {trials} without retraining them."
        )
    return PendingRereadNotice(
        message=f"{opening} ({format_changed_keys(changes) or 'reading settings'}).",
        remediation=remediation,
        statement=statement,
        finished_trials=rereads,
        parents=tuple(unsettled),
    )


def pending_reread(
    experiment: Experiment,
    phase: Phase,
    study_name: str,
    studies: Sequence[optuna.Study],
    *,
    unsettled: Sequence[str] = (),
) -> PendingRereadNotice | TrialEvidenceMissingError | None:
    """Say that a phase's addressed study holds no rows yet and would re-read kept attempts.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param str study_name: The study it addresses (:func:`phase_study_name`).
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
    addressed = study_named(studies, study_name)
    if addressed is not None and addressed.get_trials(deepcopy=False):
        return None
    projected = addressed_adoption(experiment, phase, study_name, studies)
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
    return _pending_notice(finished, tuple(projected.changes), phase.name, unsettled)


class AddressedAdoption(NamedTuple):
    """What a run adopts into the study it addresses, and how its reading differs from theirs."""

    plan: AdoptionPlan
    #: Each reading setting changed since the source study scored its trials, with its recorded
    #: and current value.
    changes: list[tuple[str, object, object]]


def addressed_adoption(
    experiment: Experiment, phase: Phase, study_name: str, studies: Sequence[optuna.Study]
) -> AddressedAdoption | None:
    """Project what the next run adopts into the study it addresses, whether or not that study holds rows.

    A populated sibling supplies the inherited values. The attempts actually adopted
    supply the reading settings the changes are named against.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param str study_name: The study the run addresses (:func:`phase_study_name`).
    :param Sequence[optuna.Study] studies: Every study of the phase, oldest first.
    :raises StudyFingerprintMismatchError: See :func:`adoption_identity`.
    :return AddressedAdoption | None: The projection, or ``None`` when no other study holds
        those inherited values or none is compatible.
    """
    addressed = study_named(studies, study_name)
    for study in reversed(studies):
        record = _recorded_identity(study)
        if study is addressed or record is None or not study.get_trials(deepcopy=False):
            continue
        inherited = _recorded_inheritance(record)
        if phase_study_name(experiment, phase, inherited) != study_name:
            continue
        plan = plan_adoption(
            experiment, phase, inherited, addressed, studies, study_name=study_name
        )
        if plan is None:
            return None
        changes = plan.whole_run.reading_changes(reading_settings(experiment, phase))
        return AddressedAdoption(plan, changes)
    return None
