"""Project what adoption would do to a study, for the reads that write nothing.

A dry run, preflight and ``status`` need the study a run would leave without reading evidence or writing a row. :func:`plan_adoption` walks the kept attempts in memory with :func:`~phasesweep.engine.reread.walk`, once assuming every re-read measures and once assuming every one fails, and :func:`addressed_adoption` and :func:`pending_reread` build the status notices from it. The module is separate from :mod:`phasesweep.engine.reread` because that module is the writing path (:func:`~phasesweep.engine.reread.adopt_kept_attempts`), and these projections only read it: they depend on its walk and never the reverse.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import conditional_retries, draws_adaptively, retries_failures
from phasesweep.engine.candidates import _Candidate
from phasesweep.engine.errors import TrialEvidenceMissingError
from phasesweep.engine.evidence import _selection_evidence
from phasesweep.engine.fingerprints import (
    StudyAddress,
    _judge_record,
    reading_settings,
    refuse_changed_training,
)
from phasesweep.engine.launch_environment import _trainer_finished
from phasesweep.engine.optuna import DrawHistory, study_named, taken_from
from phasesweep.engine.reread import (
    _COMPLETE,
    Adopt,
    Adoption,
    Launch,
    ReadingChanges,
    _partial_replay,
    _PartialReplay,
    _replay_walk,
    _with_abort,
    assumed_reader,
    carry_partial_decision,
    failure_origin,
    kept_attempts,
    mirror_study,
    next_slot,
    reusable_studies,
    walk,
)
from phasesweep.engine.state import (
    ASSUMED_ATTR,
    LEFT_NOTHING_TO_SCORE_ATTR,
    RERUN_OF_ATTR,
    _finished_trials,
    _released_trials,
)
from phasesweep.engine.study_policy import (
    _allocated_generations,
    _failed_draws,
    _load_phase_policy_state,
    _record_recovery_boundary,
    _standing_abort,
    validate_adopted_environment,
)
from phasesweep.engine.taking import NOTHING_LENT, Lending, draws_whole_space
from phasesweep.runtime.json import JsonValue
from phasesweep.runtime.terminal import and_list, plural


@dataclass(frozen=True)
class AdoptionPlan:
    """What adoption would do to a study, projected without reading evidence or writing."""

    #: Rows taken from other phases anywhere in the run that fill a slot, by the phase that trained them.
    taken: Mapping[str, int]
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
    #: Upper limits on launches and additional retries. An open adaptive draw's limit covers both.
    most_launches: tuple[int, int]
    #: Whether a sampler draw depends on a result that the walk substituted.
    open_draws: bool
    #: Whether a compatible study's accepted partial boundary carries over if every re-read measures.
    partial: bool
    #: The phase's other studies, which own the attempts the projections adopt.
    siblings: tuple[optuna.Study, ...]
    #: Whether the run reads a result again, to place it or to choose which ones stay.
    unread: bool

    @property
    def certain_launches(self) -> int | None:
        """Return the launches, or ``None`` while a draw or a result to come decides how many."""
        return None if self.open_draws or len(set(self.launches)) > 1 else self.launches[0]

    @property
    def least_launches(self) -> int:
        """Return the launch floor for preflight, allowing an adaptive draw to find a match."""
        return 0 if self.open_draws else min(self.launches)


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
    :return bool: Whether an abort on one of them or on an earlier row stops it.
    """
    return any(step.stops for step in tail)


def _left_for_launch(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    tail: Sequence[Adopt],
    upto: int | None,
) -> optuna.Study:
    """Copy a walked mirror as a run leaves the study before its first launch.

    The last finished row carries the abort its streak trips, as ``_write_adopted`` writes it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: The walked in-memory study.
    :param Sequence[Adopt] tail: The last finished row adopted before the launch, if any, and
        the interrupted ones after it.
    :param int | None upto: Number of the trial the launch was asked on, or ``None`` for all.
    :return optuna.Study: The projected study.
    """
    if not _tripped(tail):
        return mirror_study(experiment, phase, mirror, study_name=mirror.study_name, upto=upto)
    left = mirror_study(
        experiment, phase, mirror, study_name=mirror.study_name, upto=tail[0].row.number
    )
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
    lending: Lending = NOTHING_LENT,
    any_shell: bool = False,
) -> AdoptionPlan | None:
    """Project adoption for a read that writes nothing: dry run, preflight, status.

    The walk runs once assuming each re-read measures and once assuming each fails.
    A draw that depends on an unknown score can leave both paths, so its upper bound
    allows a launch for every remaining slot.
    The failure policy applies to adopted rows only.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param optuna.Study | None study: The addressed study as captured, or ``None`` if absent.
    :param Sequence[optuna.Study] studies: Every study of the phase, oldest first.
    :param str study_name: The addressed study's name.
    :param Lending lending: What other phases trained for the phase, defaults to nothing.
    :param bool any_shell: Whether the run may start from another shell than this one
        (:func:`reusable_studies`), defaults to False.
    :raises StudyFingerprintMismatchError: See :func:`phasesweep.engine.fingerprints.refuse_changed_training`.
    :return AdoptionPlan | None: The projection, or ``None`` when the study takes nothing.
    """
    others, _ = reusable_studies(experiment, phase, inherited, study, studies, any_shell=any_shell)
    if not others and not lending.attempts:
        return None
    record = None
    if study is None or not study.get_trials(deepcopy=False):
        refuse_changed_training(experiment, phase, inherited, others)
        record = _judge_record(
            None, (), study_name, experiment, phase, inherited, recorded_root=None
        ).record
    mirror = mirror_study(experiment, phase, study, study_name=study_name, record=record)
    pool = kept_attempts(experiment, phase, mirror, others, lending)
    if not pool:
        return None
    # Both walks start with the same attempts, but each consumes its own list.
    complete, replay = _project(
        experiment, phase, mirror, others, pool.copy(), _COMPLETE, replay=None
    )
    failed, _ = _project(
        experiment,
        phase,
        mirror_study(experiment, phase, study, study_name=study_name, record=record),
        others,
        pool,
        optuna.trial.TrialState.FAIL,
        replay=replay,
    )
    open_draws = complete.open_draws or failed.open_draws
    if open_draws:
        rows = () if study is None else study.get_trials(deepcopy=False)
        spent = sum(
            row.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is not True
            for row in _finished_trials(rows)
        )
        # The phase's own results and the takes it is sure of fill their slots before the
        # sampler is asked. A different draw can miss every other attempt after the unknown result.
        # Leave room within the target for retries as well, and for recorded failures a
        # measurement releases.
        run = complete.whole_run
        certain = {taken_from(each.owner.trial) for each in lending.attempts if each.unasked}
        spent += run.rereads + run.carried
        spent += sum(source in certain for source in run.taken.values())
        most_launches = (max(0, phase.n_trials - spent), 0)
    else:
        most_launches = _most_launches(phase, complete, failed)
    # The phase runs a taken trial that waits for its rerun itself.
    waiting = _released_trials([*complete.study.get_trials(deepcopy=False), *complete.later])
    taken = complete.whole_run.taken
    return AdoptionPlan(
        taken=Counter(taken[number].phase for number in taken.keys() - waiting),
        adoption=complete.adoption,
        # A re-read in either projection is pending.
        whole_run=max(complete.whole_run, failed.whole_run, key=lambda run: run.rereads),
        later=complete.later,
        complete=complete.study,
        failed=failed.study,
        launches=(complete.launches, failed.launches),
        most_launches=most_launches,
        open_draws=open_draws,
        partial=complete.partial,
        siblings=tuple(others),
        unread=complete.unread,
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
    #: Whether the walk assumed the outcome of a result the run reads again.
    unread: bool
    #: Whether a later sampled slot can change with a result the walk does not know.
    open_draws: bool = False


def _most_launches(phase: Phase, complete: _Projection, failed: _Projection) -> tuple[int, int]:
    """Bound the launches over every mix of re-read outcomes.

    A mix can pass both projections: a re-read that fails may owe its draw a retry under a raised
    target, the failure limit stops the projection in which all fail, and an attempt that left
    nothing to score is owed a rerun if its re-read finds nothing again while another measures.

    :param Phase phase: The phase.
    :param _Projection complete: The projection in which every re-read measures.
    :param _Projection failed: The projection in which every one fails.
    :return tuple[int, int]: The bound when every launch measures, and the retries that failing
        launches can add.
    """
    most = max(complete.launches, failed.launches)
    kept = failed.study.get_trials(deepcopy=False)
    read = [*complete.study.get_trials(deepcopy=False), *complete.later]
    scored = [trial for trial in read if trial.state == _COMPLETE]
    # Only a projected measurement keeps the mark.
    marked = sum(trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True for trial in scored)
    # One launch or re-read has to measure, and the projection scores each draw once.
    again = max(0, min(marked, most + len(scored) - 1))
    if complete.partial and not failed.partial and phase.repeats is not None:
        # The accepted result ends once no group ranks. One failed member in each does that without
        # the streak that aborts when every re-read fails.
        draws = DrawHistory(kept)
        target = draws.target(phase)
        most = max(0, target - len(draws.finished))
        return most, conditional_retries(phase, target, most)
    adds = max(complete.conditional, failed.conditional)
    rereads = failed.whole_run.rereads + failed.whole_run.taken_rereads
    if complete.partial or not rereads or not retries_failures(phase):
        return most + again, adds
    owed = sum(map(_trainer_finished, _failed_draws(phase, DrawHistory([*kept, *failed.later]))))
    spent = len(_finished_trials(read))
    most = max(most, min(phase.n_trials - spent, complete.launches + owed))
    adds = max(adds, conditional_retries(phase, spent + most, most))
    return most + again, min(adds, max(0, phase.n_trials - spent - most))


def _project(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    others: Sequence[optuna.Study],
    pool: list[_Candidate],
    assumed: optuna.trial.TrialState,
    *,
    replay: _PartialReplay | None,
) -> tuple[_Projection, _PartialReplay | None]:
    """Walk a phase's kept and lent attempts once, giving every re-read the same outcome.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: In-memory copy of the addressed study, which the walk advances.
    :param Sequence[optuna.Study] others: The phase's other studies the run can adopt from.
    :param list[_Candidate] pool: Kept and lent attempts this projection can consume.
    :param optuna.trial.TrialState assumed: COMPLETE, or FAIL.
    :param _PartialReplay | None replay: The accepted partial cohort the measuring projection
        found, or ``None`` in that projection itself, which looks for one.
    :return tuple[_Projection, _PartialReplay | None]: The projection, and the replay it used.
    """
    abort, retired = _standing_abort(phase, mirror, _load_phase_policy_state(mirror, experiment))
    if not _allocated_generations(mirror):
        # An interruption may have cut the adoption short. The walk judges the rows once all are in.
        abort, retired = None, True
    if not retired:
        # The run adopts nothing past an abort the config does not retire.
        pool = []
    elif abort is not None:
        _record_recovery_boundary(mirror, phase)
    adoption = Adoption()
    # The last finished row adopted and the interrupted ones after it: the first carries the
    # abort its streak trips if a launch follows them.
    tail: list[Adopt] = []
    assume = assumed_reader(experiment, assumed)
    unread: list[_Candidate] = []

    def read(candidate: _Candidate) -> optuna.trial.FrozenTrial:
        if candidate.rereads:
            unread.append(candidate)
        return assume(candidate)

    if assumed == _COMPLETE and retired:
        replay = _partial_replay(experiment, phase, mirror, others, pool)
    origin = failure_origin(mirror, others, pool)
    if replay is not None:
        asked: int | None = None
        for step in _replay_walk(
            experiment, phase, mirror, pool, read, replay=replay, origin=origin
        ):
            if isinstance(step, Launch):
                asked = step.asked
            else:
                _extend_tail(tail, step)
                adoption.count(step, experiment, phase)
        left = mirror_study(experiment, phase, mirror, study_name=mirror.study_name, upto=asked)
        partial = carry_partial_decision(left, experiment, phase, replay)
        draws = DrawHistory(left.get_trials(deepcopy=False))
        target = draws.target(phase)
        # Without a trial that ranks no boundary carries, and the phase trains on.
        launches = 0 if partial else max(0, target - len(draws.finished))
        if launches and _tripped(tail):
            left = _left_for_launch(experiment, phase, mirror, tail, asked)
            launches = 0
        conditional = conditional_retries(phase, target, launches)
        projection = _Projection(
            left, adoption, adoption, (), launches, conditional, partial, bool(unread)
        )
        return projection, replay
    whole_run = Adoption()
    later: list[optuna.trial.FrozenTrial] = []
    first: optuna.Study | None = None
    # Every slot is adopted or launched, so the launches are the finished trials the target
    # still needs after the adopted ones, unless a stop comes first. The target is read once
    # the walk has projected the re-reads, since a draw whose re-read fails owes a retry the
    # target's remainder pays for.
    launches = 0
    kept = {trial.number for trial in mirror.get_trials(deepcopy=False)}
    stopped = False
    adaptive = draws_adaptively(phase) and not draws_whole_space(phase)
    unknown_result = open_draws = False
    for step in walk(experiment, phase, mirror, pool, read, through_launches=True, origin=origin):
        if isinstance(step, Adopt):
            if (
                unknown_result
                and not step.candidate.unasked
                and RERUN_OF_ATTR not in step.row.user_attrs
            ):
                open_draws = True
            if adaptive and ASSUMED_ATTR in step.row.user_attrs:
                unknown_result = True
            whole_run.count(step, experiment, phase)
            _extend_tail(tail, step)
            if first is None:
                adoption.count(step, experiment, phase)
            else:
                later.append(step.row)
            kept.add(step.row.number)
            continue
        if first is None and step.waits:
            # The run launches it with the first batch, if the rows adopted by then trip no abort.
            launches += 1
            continue
        if first is None:
            first = _left_for_launch(experiment, phase, mirror, tail, step.asked)
            launches = 0 if _tripped(tail) else launches
        if _tripped(tail):
            stopped = True
            break
        if unknown_result and step.slot.rerun is None:
            open_draws = True
        unknown_result = adaptive
        launches += 1
    draws = DrawHistory(mirror.get_trials(deepcopy=False))
    launch_follows = next_slot(mirror, experiment, phase, draws=draws) is not None
    stopped = stopped or (launch_follows and _tripped(tail))
    if first is None:
        launches = 0
        first = (
            _left_for_launch(experiment, phase, mirror, tail, None)
            if launch_follows
            else mirror_study(experiment, phase, mirror, study_name=mirror.study_name)
        )
    conditional = 0
    if not stopped:
        # The walked target less the rows finished before the walk or adopted in it counts
        # the launches the walk projected as finished rows and every slot left after them.
        target = draws.target(phase)
        launches = max(0, target - sum(t.number in kept for t in draws.finished))
        conditional = conditional_retries(phase, target, launches)
    return (
        _Projection(
            first,
            adoption,
            whole_run,
            tuple(later),
            launches,
            conditional,
            partial=False,
            unread=bool(unread),
            open_draws=open_draws,
        ),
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


def _pending_notice(
    rereads: int, changes: ReadingChanges, phase: str, unsettled: Sequence[str]
) -> PendingRereadNotice:
    """Build both texts of a :class:`PendingRereadNotice` from one description of the re-read.

    :param int rereads: Finished trials the next run re-reads or keeps as recorded.
    :param ReadingChanges changes: The reading settings that changed since those trials were read.
    :param str phase: The phase's name.
    :param Sequence[str] unsettled: Parents whose next winner decides which trials those are.
    :return PendingRereadNotice: The notice, with its :attr:`PendingRereadNotice.statement`.
    """
    condition = ""
    if unsettled:
        keep = "keeps its winner" if len(unsettled) == 1 else "keep their winners"
        condition = f" if {and_list([repr(parent) for parent in unsettled])} {keep}"
    reuses = f"the next run reuses up to {plural(rereads, 'finished trial')}{condition}."
    if not changes.keys:
        text = (
            f"Phase {phase!r} has not run since its search or a phase before it changed; {reuses}"
        )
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
    return _pending_notice(finished, projected.changes, phase.name, unsettled)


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
    :raises StudyFingerprintMismatchError: See :func:`phasesweep.engine.fingerprints.refuse_changed_training`.
    :return AddressedAdoption | None: The projection, or ``None`` when the study takes nothing.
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
