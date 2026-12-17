"""Re-read a phase's kept attempts into the study its current reading settings address.

:func:`walk` gives each of the study's next slots, in the order a run fills them, the oldest
compatible attempt that trained it; an interrupted attempt is copied as interrupted so the
ordinary rerun continues it. Each adopted row is one storage write, so an interruption keeps
every row written.
"""

from __future__ import annotations

import contextlib
import copy
import heapq
import logging
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import conditional_member_retries, phase_draws, sampler_search_space
from phasesweep.engine.attempts import (
    GateMeasurement,
    _pending_evidence_refusal,
    _record_stale_trial_outcome,
    _trial_attempt,
    artifact_gate_verdicts,
    read_finished_attempt,
    uncopied_value_files,
)
from phasesweep.engine.errors import (
    StudyFingerprintMismatchError,
    TrialEvidenceMissingError,
    WinnerIntegrityError,
    phase_timeout,
)
from phasesweep.engine.evidence import _selection_evidence
from phasesweep.engine.fingerprints import (
    READING_KEY,
    _changed_payload_keys,
    _extracted_reading,
    _identity_payload,
    _identity_record,
    _inherited_values,
    _judge_record,
    _payload_search_space,
    _recorded_inheritance,
    _recorded_trainer_directory,
    _same_value,
    _stamp_identity,
    _with_search_space,
    _without_names,
    format_changed_keys,
    judged_as_recorded,
    phase_study_name,
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
    spelled_today,
    study_recorded_root,
)
from phasesweep.engine.optuna import (
    _counted_outcome,
    _distribution,
    _draw_positions,
    _measured_trial_count,
    _PositionGridSampler,
    _sampling_trial_for_reread,
    _suggest_all,
    _trial_run_state,
    _trial_target,
    study_named,
    tpe_feasibility,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FAILURE_REASON_ATTR,
    FINISHED_TRIAL_STATES,
    OVERRIDES_ATTR,
    PHASE_DECISION_ATTR,
    RERUN_OF_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
    PhaseIdentityRecord,
    _completed_trainer_duration,
    _finished_trials,
    _parsed_trial_outcome,
    _recorded_identity,
    _trial_interrupted,
    _trial_outcome_payload,
    constraint_attr,
)
from phasesweep.engine.study_policy import (
    _abort_decision,
    _AcceptedPartialDecision,
    _at_accepted_partial_target,
    _load_accepted_partial_decision,
    _load_phase_policy_state,
    _record_accepted_partial_decision,
    _record_recovery_boundary,
    _recorded_outcome_sequence,
    _scheduled_reruns,
    _standing_abort,
    _trial_environment,
    _undrawn_cells,
    _validate_environment_cohort,
)
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    TrialResult,
    record_trial_result,
    result_verdict,
)
from phasesweep.engine.trial_dirs import (
    ProducingAttempt,
    _rerun_chain,
    directory_history,
    directory_launches,
    producing_attempts,
)
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.evidence.baseline import artifact_path, read_evidence_baseline
from phasesweep.evidence.models import Gate
from phasesweep.runtime.json import JsonObject, canonical_json_sha256, json_object
from phasesweep.runtime.terminal import REPORT_LOGGER, plural

log = logging.getLogger(__name__)
report = logging.getLogger(REPORT_LOGGER)

#: The recorded outcomes a re-read replaces; an interruption or a fatal outcome stands as it was.
_REREAD_OUTCOMES = frozenset({"success", "failure"})
#: Outcomes of attempts another study can take: a fatal outcome is no training result.
_ADOPTED_OUTCOMES = _REREAD_OUTCOMES | {"interrupted"}
_ADAPTIVE_SAMPLERS = frozenset({"tpe", "cmaes"})
_COMPLETE = optuna.trial.TrialState.COMPLETE


def _trainer_seconds(trial: optuna.trial.FrozenTrial) -> float | None:
    """Return a finished trial's trainer time when its trainer exited successfully.

    :param optuna.trial.FrozenTrial trial: The producing row, else the row holding the attempt.
    :return float | None: The trainer's seconds, or ``None`` when the trial is copied unread.
    """
    outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    if (
        trial.state not in {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL}
        or outcome is None
        or outcome.outcome not in _REREAD_OUTCOMES
    ):
        return None
    return _completed_trainer_duration(trial, None, rechecking_evidence=True)


class Deadline(NamedTuple):
    """A ``time.monotonic()`` deadline and the budget that set it."""

    at: float
    #: ``"run"`` or ``"phase"``.
    scope: str | None


def _require_reread_time(
    experiment: Experiment, phase: Phase, deadline: Deadline | None, *, exhausted: bool = False
) -> None:
    """Refuse to start another read or accept incomplete evidence after the deadline.

    :param Experiment experiment: Current configuration for recovery instructions.
    :param Phase phase: Phase re-reading evidence.
    :param Deadline | None deadline: The deadline the re-read stops at.
    :param bool exhausted: Whether a read already stopped at the deadline, defaults to False.
    :raises PhaseTimeoutError: The deadline has passed.
    """
    if deadline is not None and (exhausted or time.monotonic() >= deadline.at):
        raise phase_timeout(
            f"Phase {phase.name!r} hit its {deadline.scope} deadline while re-reading kept "
            "evidence. The study keeps the rows already re-read.",
            scope=deadline.scope,
            experiment=experiment,
        )


def adoption_identity(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, object],
    others: Sequence[optuna.Study],
) -> PhaseIdentityRecord | None:
    """Choose the identity an empty study takes so its draws line up with kept attempts.

    A seeded draw depends on the search-space history at its position, so the empty study takes
    the identity of the newest study holding trials under the same inherited values.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase whose addressed study holds no trials.
    :param Mapping[str, object] inherited: The parent layer the phase inherits now.
    :param Sequence[optuna.Study] others: The phase's other studies, oldest first.
    :raises StudyFingerprintMismatchError: Every study with these inherited values has another
        training identity.
    :return PhaseIdentityRecord | None: The record under the current reading settings, or ``None``
        when no study holds these values.
    """
    reading = reading_settings(experiment, phase)
    values = _inherited_values(phase, inherited)
    refusal: StudyFingerprintMismatchError | None = None
    for study in reversed(others):
        record = _recorded_identity(study)
        trials = study.get_trials(deepcopy=False)
        if (
            record is None
            or not trials
            or not _same_value(record["payload"].get("inherited_effective_overrides"), values)
        ):
            continue
        payload = {**record["payload"], READING_KEY: reading}
        candidate = _identity_record(
            canonical_json_sha256(payload), payload, list(record["search_spaces"])
        )
        try:
            verdict = _judge_record(
                candidate,
                trials,
                study.study_name,
                experiment,
                phase,
                inherited,
                recorded_root=study_recorded_root(study),
            )
        except StudyFingerprintMismatchError as exc:
            refusal = refusal or exc
            continue
        return verdict.record or candidate
    if refusal is not None:
        raise refusal
    return None


class _Candidate(NamedTuple):
    """A kept attempt another study of the phase holds, as a slot of this study can take it."""

    owner: ProducingAttempt
    #: Draw position in the study that launched it.
    position: int
    #: Whether it finished with a success or failure; otherwise it was interrupted.
    terminal: bool
    #: Physical opener of an adaptive draw, shared by its reruns.
    draw: str | None
    #: The study and row recording its result under the current extraction, or ``None``.
    recorded: tuple[optuna.Study, optuna.trial.FrozenTrial] | None
    #: Gate verdicts from the studies that measured this physical attempt.
    measurements: Sequence[GateMeasurement]

    @property
    def content(self) -> optuna.trial.FrozenTrial:
        """Return the row whose result a slot takes when the attempt is not read again."""
        return self.owner.trial if self.recorded is None else self.recorded[1]

    @property
    def measured(self) -> bool:
        """Say whether the attempt holds a finished trainer's result."""
        return self.terminal and _trainer_seconds(self.owner.trial) is not None

    @property
    def rereads(self) -> bool:
        """Say whether taking the attempt reads its evidence again under the current settings."""
        return self.measured and self.recorded is None


def _compatible_studies(
    experiment: Experiment, phase: Phase, study: optuna.Study, others: Sequence[optuna.Study]
) -> list[optuna.Study]:
    """Return the other studies whose attempts trained what this study's would.

    A draw trained under another parent value is never adopted, since its score would describe
    other training. A study is judged as :func:`_judge_record` judges a record: named as
    today's layout names its trainer directory (:func:`spelled_today`), in its own trainer
    directory when that moved and no run has recorded the move yet, and without the names the
    config now passes through, which its ``env`` may still hold from before.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study study: Study with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's studies, oldest first.
    :return list[optuna.Study]: Compatible studies, oldest first.
    """
    record = _recorded_identity(study)
    if record is None:
        return []
    inherited = _recorded_inheritance(record)
    passthrough = frozenset(experiment.execution.effective_passthrough_env())
    compatible = []
    for other in others:
        if other.study_name == study.study_name or (identity := _recorded_identity(other)) is None:
            continue
        identity, root = spelled_today(identity, experiment, study_recorded_root(other))
        judged = judged_as_recorded(experiment, _recorded_trainer_directory(identity), root)
        payload = _identity_payload(judged, phase, inherited)
        source = _with_search_space(
            {**identity["payload"], READING_KEY: payload[READING_KEY]},
            _payload_search_space(payload),
        )
        if _same_value(_without_names(source, passthrough), payload):
            compatible.append(other)
    return compatible


def _allocation_order(pool: Sequence[_Candidate]) -> list[_Candidate]:
    """Order kept attempts oldest first: each study's by row number, the studies by start time.

    A start time only interleaves studies and never reorders one study's rows.

    :param Sequence[_Candidate] pool: Kept attempts in any order.
    :return list[_Candidate]: The attempts in allocation order.
    """
    by_study: dict[str, list[_Candidate]] = {}
    for candidate in pool:
        by_study.setdefault(candidate.owner.study.study_name, []).append(candidate)
    rows = [
        sorted(candidates, key=lambda candidate: candidate.owner.trial.number)
        for _, candidates in sorted(by_study.items())
    ]
    return list(
        heapq.merge(
            *rows,
            key=lambda candidate: (
                0.0
                if (start := candidate.owner.trial.datetime_start) is None
                else start.timestamp()
            ),
        )
    )


def _draw_params_in_domain(
    params: Mapping[str, object], domain: Mapping[str, optuna.distributions.BaseDistribution]
) -> bool:
    """Check whether the current search space could draw these exact parameters.

    :param Mapping[str, object] params: Parameters of a kept attempt.
    :param Mapping[str, optuna.distributions.BaseDistribution] domain: Current search parameters.
    :return bool: Whether the parameters match the keys, values and types the study can draw.
    """
    if params.keys() != domain.keys():
        return False
    for name, value in params.items():
        distribution = domain[name]
        try:
            internal = distribution.to_internal_repr(value)
        except (ValueError, OverflowError):
            return False
        # Optuna can coerce equal values such as 1.0 and 1, but slot matching cannot.
        if not distribution._contains(internal) or not _same_value(
            value, distribution.to_external_repr(internal)
        ):
            return False
    return True


def _domain(phase: Phase) -> dict[str, optuna.distributions.BaseDistribution]:
    """Return the distributions the phase's sampler draws from.

    :param Phase phase: The phase.
    :return dict[str, optuna.distributions.BaseDistribution]: Distribution by parameter name.
    """
    space = sampler_search_space(phase.search_space, phase.repeats)
    return {name: _distribution(param) for name, param in space.items()}


def kept_attempts(
    experiment: Experiment, phase: Phase, study: optuna.Study, others: Sequence[optuna.Study]
) -> tuple[list[_Candidate], dict[str, str]]:
    """Collect the attempts compatible studies hold and this study does not, oldest first.

    An attempt comes from the study that launched it, else from the oldest compatible study
    holding a copy, so deleting a study never retrains its work.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study study: Study with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's studies.
    :return tuple[list[_Candidate], dict[str, str]]: Compatible terminal and interrupted
        attempts and the mapping from attempt IDs to physical draws for adaptive samplers.
    """
    compatible = _compatible_studies(experiment, phase, study, others)
    if not compatible:
        return [], {}
    names = {other.study_name for other in compatible}
    present = {trial.user_attrs.get(ATTEMPT_ID_ATTR) for trial in study.get_trials(deepcopy=False)}
    domain = _domain(phase)
    current = reading_settings(experiment, phase)
    # A row's values were read under its own study's reading (its address), so a study whose
    # extraction matches holds the attempt's current result whether it launched, re-read or
    # carried it. Two such studies hold the same measurement, so taking the newest is right.
    recorded: dict[str, tuple[optuna.Study, optuna.trial.FrozenTrial]] = {}
    measurements: dict[str, list[GateMeasurement]] = {}
    has_artifacts = any(artifact_path(gate) is not None for gate in phase.gates)
    positions: dict[str, dict[int, int]] = {}
    pool = []
    owners = producing_attempts((study, *compatible), root=_experiment_dir(experiment))
    for other in (*compatible, study):
        rows = {trial.number: trial for trial in other.get_trials(deepcopy=False)}
        reading = recorded_reading(other)
        matches = same_extraction(reading, current)
        gates = recorded_gates(reading) if has_artifacts else []
        for trial in rows.values():
            attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
            if not isinstance(attempt_id, str):
                continue
            if attempt_id not in owners:
                owners[attempt_id] = ProducingAttempt(other, trial, rows)
            if attempt_id in present:
                continue
            if matches:
                outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
                if outcome and outcome.outcome in _REREAD_OUTCOMES:
                    recorded[attempt_id] = other, trial
            if gates and trial.state.is_finished():
                original = owners[attempt_id].study.study_name == other.study_name
                measurements.setdefault(attempt_id, []).append(
                    GateMeasurement(trial, gates, original)
                )
    # An adaptive draw is identified by the earliest physical attempt along its rerun chain.
    draws: dict[str, str] = {}
    if phase.sampler.type in _ADAPTIVE_SAMPLERS:
        for attempt_id, owner in owners.items():
            chain = _rerun_chain(owner.rows, owner.trial, attempts=owners)
            identities = [trial.user_attrs.get(ATTEMPT_ID_ATTR) for trial in chain]
            draws[attempt_id] = next(
                (identity for identity in reversed(identities) if isinstance(identity, str)),
                attempt_id,
            )
    for attempt_id, owner in owners.items():
        if attempt_id in present or owner.study.study_name not in names:
            continue
        outcome = _parsed_trial_outcome(owner.trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
        if (
            not owner.trial.state.is_finished()
            or outcome is None
            or outcome.outcome not in _ADOPTED_OUTCOMES
            or not _draw_params_in_domain(owner.trial.params, domain)
        ):
            continue
        name = owner.study.study_name
        if name not in positions:
            positions[name] = _draw_positions(owner.rows.values())
        kept = recorded.get(attempt_id)
        if kept is not None and kept[1].state != _COMPLETE and kept[0].study_name != name:
            # A failure another study's re-read recorded is no measurement: the evidence is
            # read again, so a directory restored since then is scored.
            kept = None
        pool.append(
            _Candidate(
                owner,
                positions[name][owner.trial.number],
                outcome.outcome != "interrupted",
                draws.get(attempt_id),
                kept,
                measurements.get(attempt_id, ()),
            )
        )
    return _allocation_order(pool), draws


class Slot(NamedTuple):
    """The next trial a study's run would allocate."""

    #: The row this slot reruns, or ``None`` for a new draw.
    rerun: optuna.trial.FrozenTrial | None
    #: The queued WAITING rerun that holds the slot, if one does.
    waiting: optuna.trial.FrozenTrial | None = None


class _PartialReplay(NamedTuple):
    """The accepted boundary and the missing attempts in the order the sibling allocated them."""

    decision: _AcceptedPartialDecision
    attempts: list[_Candidate]
    retry_sources: dict[str, str]


def _replay_slot(
    candidate: _Candidate,
    trials: Sequence[optuna.trial.FrozenTrial],
    replay: _PartialReplay,
) -> Slot | None:
    """Map a sibling's retry to the local row of its physical predecessor.

    :param _Candidate candidate: An attempt the adopted boundary holds.
    :param Sequence[optuna.trial.FrozenTrial] trials: Local rows, including earlier replayed ones.
    :param _PartialReplay replay: Donor retry sources keyed by physical attempt ID.
    :return Slot | None: A new draw or a verified rerun slot, or none if it cannot be placed.
    """
    attempt_id = candidate.owner.trial.user_attrs[ATTEMPT_ID_ATTR]
    source_id = replay.retry_sources.get(attempt_id)
    if source_id is None:
        return Slot(None)
    source = next((row for row in trials if row.user_attrs.get(ATTEMPT_ID_ATTR) == source_id), None)
    if source is None:
        return None
    for row in trials:
        if row.user_attrs.get(RERUN_OF_ATTR) != source.number:
            continue
        if row.state == optuna.trial.TrialState.WAITING:
            return Slot(source, row)
        if _trial_interrupted(row) and row.user_attrs.get(ATTEMPT_ID_ATTR) is None:
            # A restart can have settled the queued slot before committing its kept attempt.
            source = row
    return Slot(source)


def next_slot(study: optuna.Study, phase: Phase, launching: Collection[int] = ()) -> Slot | None:
    """Return the trial a run of the study allocates next: the one budget rule.

    A queued rerun runs first, then the reruns :func:`_scheduled_reruns` owes, then a new draw,
    and every slot spends one trial of the target. A study holding an accepted partial result at
    the target allocates nothing.

    :param optuna.Study study: A live study or an in-memory copy of one.
    :param Phase phase: The phase whose target applies.
    :param Collection[int] launching: Rows whose rerun the run launches, each holding one trial
        of the target, defaults to none.
    :return Slot | None: The slot, or ``None`` when the target is met or an accepted partial
        result holds it.
    """
    trials = study.get_trials(deepcopy=False)
    if len(_finished_trials(trials)) + len(launching) >= _trial_target(
        phase, trials
    ) or _at_accepted_partial_target(_load_accepted_partial_decision(study), phase):
        return None
    by_number = {trial.number: trial for trial in trials}
    for trial in trials:
        if trial.state == optuna.trial.TrialState.WAITING and RERUN_OF_ATTR in trial.user_attrs:
            source = trial.user_attrs[RERUN_OF_ATTR]
            assert type(source) is int  # _draw_positions validated the link.
            if source not in launching:
                return Slot(by_number[source], trial)
    scheduled = [
        trial for trial in _scheduled_reruns(trials, phase) if trial.number not in launching
    ]
    return Slot(scheduled[0]) if scheduled else Slot(None)


class Adopt(NamedTuple):
    """A slot a kept attempt fills."""

    candidate: _Candidate
    #: The row to append, after the WAITING rerun it settles, if any.
    row: optuna.trial.FrozenTrial
    waiting: optuna.trial.FrozenTrial | None
    #: The abort the target's failure policy records with the row if a launch follows it.
    abort: JsonObject | None


class Launch(NamedTuple):
    """A slot no kept attempt fills, so the run launches a trainer for it."""

    slot: Slot
    #: The in-memory trial the slot's proposal was asked on, which no run holds.
    asked: int | None


#: Gives the row content an attempt reads as under the current settings.
Reader = Callable[[_Candidate], optuna.trial.FrozenTrial]


def mirror_study(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study | None,
    *,
    study_name: str,
    record: PhaseIdentityRecord | None = None,
    upto: int | None = None,
) -> optuna.Study:
    """Copy a study into memory, so a walk can project its next slots without writing it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study | None study: The study to copy, or ``None`` for one that does not exist.
    :param str study_name: The study's address.
    :param PhaseIdentityRecord | None record: Identity to bind the copy to, defaults to the study's.
    :param int | None upto: Copy only the trials numbered below this, defaults to all.
    :return optuna.Study: The in-memory copy.
    """
    from phasesweep.engine.ledger import open_preview_study

    mirror = open_preview_study(experiment, phase, study_name=study_name)
    if study is not None:
        mirror.add_trials(study.get_trials(deepcopy=False)[:upto])
        for key, value in json_object(study.user_attrs).items():
            mirror.set_user_attr(key, value)
    if record is not None:
        _stamp_identity(mirror, record)
    return mirror


def _settle_waiting(study: optuna.Study, number: int) -> None:
    """Settle a queued rerun that a kept attempt fills, so it cannot launch again.

    :param optuna.Study study: The study holding the WAITING rerun.
    :param int number: Its trial number.
    """
    trial = study.get_trials(deepcopy=False)[number]
    study._storage.set_trial_state_values(trial._trial_id, optuna.trial.TrialState.RUNNING)
    _record_stale_trial_outcome(
        study, trial, cause="a kept attempt of the phase finished this rerun"
    )
    study.tell(number, state=optuna.trial.TrialState.FAIL)


def _finish_asked(
    study: optuna.Study,
    trial_id: int,
    state: optuna.trial.TrialState,
    value: float | None,
    attrs: Mapping[str, object],
) -> None:
    """Finish the in-memory trial a slot's proposal was asked on, keeping its parameters.

    :param optuna.Study study: An in-memory copy.
    :param int trial_id: The asked trial's storage ID.
    :param optuna.trial.TrialState state: The state it finishes in.
    :param float | None value: Its objective value, if any.
    :param Mapping[str, object] attrs: User attributes to set on it.
    """
    for key, attr in attrs.items():
        study._storage.set_trial_user_attr(trial_id, key, attr)
    study._storage.set_trial_state_values(trial_id, state, None if value is None else [value])


def _adopted_row(
    phase: Phase,
    study: optuna.Study,
    slot: Slot,
    candidate: _Candidate,
    content: optuna.trial.FrozenTrial,
    proposal: optuna.trial.FrozenTrial | None,
    outcome: JsonObject,
) -> optuna.trial.FrozenTrial:
    """Build the row a slot takes from a kept attempt's content as read under this study.

    A rerun keeps the sampling state of the row it reruns; a new draw takes the proposal's, or
    the attempt's own for an adaptive sampler. The outcome takes this study's next completion
    sequence.

    :param Phase phase: The phase, whose search space an adaptive new draw takes.
    :param optuna.Study study: The study, or its in-memory copy.
    :param Slot slot: The slot being filled.
    :param _Candidate candidate: The kept attempt.
    :param optuna.trial.FrozenTrial content: The attempt's row as read under this study.
    :param optuna.trial.FrozenTrial | None proposal: The study's own draw for a seeded new slot.
    :param JsonObject outcome: Serialized outcome with this study's next sequence.
    :return optuna.trial.FrozenTrial: The row.
    """
    attrs = {**content.user_attrs, TRIAL_OUTCOME_ATTR: outcome}
    if not attrs.get(TRAINER_ENV_DIGEST_ATTR):
        environment = _trial_environment(candidate.owner.study, candidate.owner.trial)
        if environment is not None:
            attrs[TRAINER_ENV_DIGEST_ATTR] = environment
    if slot.rerun is not None:
        source = slot.waiting or slot.rerun
        attrs[RERUN_OF_ATTR] = source.number
        distributions, system_attrs = source.distributions, dict(source.system_attrs)
    else:
        attrs.pop(RERUN_OF_ATTR, None)
        if proposal is not None:
            distributions, system_attrs = proposal.distributions, dict(proposal.system_attrs)
        else:
            sampled = _sampling_trial_for_reread(content, study.sampler)
            distributions = _domain(phase)
            system_attrs = dict(sampled.system_attrs)
    return optuna.trial.FrozenTrial(
        number=len(study.get_trials(deepcopy=False)) if proposal is None else proposal.number,
        state=content.state,
        value=content.value,
        datetime_start=content.datetime_start,
        datetime_complete=content.datetime_complete,
        params=dict(content.params),
        distributions=distributions,
        user_attrs=attrs,
        system_attrs=system_attrs,
        intermediate_values=dict(content.intermediate_values),
        trial_id=-1,
    )


def _inside(low: float | None, high: float | None) -> float:
    """Return a value no bound excludes.

    :param float | None low: Inclusive lower bound, or ``None``.
    :param float | None high: Inclusive upper bound, or ``None``.
    :return float: The midpoint of two bounds, the one bound given, or zero.
    """
    if low is not None and high is not None:
        return (low + high) / 2
    return next((bound for bound in (low, high) if bound is not None), 0.0)


def _assumed_verdict(
    experiment: Experiment, study: optuna.Study, assumed: optuna.trial.TrialState
) -> tuple[float | None, dict[str, object]]:
    """Return the value and attributes a projection records for a verdict it cannot know.

    An assumed measurement satisfies every bound, so it never counts toward a failure streak.

    :param Experiment experiment: Config whose bounds the measurement satisfies.
    :param optuna.Study study: The study whose next completion sequence the outcome takes.
    :param optuna.trial.TrialState assumed: COMPLETE or FAIL.
    :return tuple[float | None, dict[str, object]]: The value, and the outcome and constraint
        attributes.
    """
    sequence = _recorded_outcome_sequence(study) + 1
    if assumed != optuna.trial.TrialState.COMPLETE:
        outcome = _trial_outcome_payload(sequence, "failure", cause="assumed by the projection")
        return None, {TRIAL_OUTCOME_ATTR: outcome}
    value = _inside(experiment.metric.min, experiment.metric.max)
    attrs: dict[str, object] = {
        constraint_attr(constraint.name): _inside(constraint.min, constraint.max)
        for constraint in experiment.constraints
    }
    attrs[TRIAL_OUTCOME_ATTR] = _trial_outcome_payload(sequence, "success", metric=value)
    return value, attrs


def walk(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: list[_Candidate],
    read: Reader,
    *,
    draws: Mapping[str, str],
    through_launches: bool = False,
    assumed: optuna.trial.TrialState = optuna.trial.TrialState.COMPLETE,
    replay: _PartialReplay | None = None,
) -> Iterator[Adopt | Launch]:
    """Walk a study's next slots, filling each with the oldest kept attempt that trained it.

    An interrupted attempt fills only a new draw, so the ordinary rerun continues its checkpoint.
    The unfilled rerun of an interrupted trial holds its trial of the target and the walk goes
    on; every other unfilled slot ends it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase whose target and failure policy apply.
    :param optuna.Study mirror: In-memory copy of the study, advanced as slots fill.
    :param list[_Candidate] pool: Kept attempts, consumed as slots take them.
    :param Reader read: Gives each taken attempt's content under the current settings.
    :param Mapping[str, str] draws: Physical draw identities for adaptive attempts.
    :param bool through_launches: Keep projecting past unfilled slots, assuming each launch ends
        in ``assumed``, until no kept attempt can fill a later slot; otherwise stop at the first.
    :param optuna.trial.TrialState assumed: State a projected launch ends in.
    :param _PartialReplay | None replay: Replay already allocated slots at a sibling's accepted
        boundary in its recorded order, without scheduling slots beyond that boundary.
    :return Iterator[Adopt | Launch]: The slots in allocation order.
    """
    adaptive = phase.sampler.type in _ADAPTIVE_SAMPLERS
    held = (
        {
            draws[attempt_id]
            for row in mirror.get_trials(deepcopy=False)
            if isinstance(attempt_id := row.user_attrs.get(ATTEMPT_ID_ATTR), str)
            and attempt_id in draws
        }
        if draws
        else set()
    )
    positioned = phase.sampler.type == "random" and phase_draws(phase)
    cells = None
    if phase.sampler.type == "grid" and phase_draws(phase):
        sampler = mirror.sampler
        assert isinstance(sampler, _PositionGridSampler)
        assert _recorded_identity(mirror) is not None
        cells = len(sampler.cell_order(mirror))
    launching: set[int] = set()
    while pool:
        trials = mirror.get_trials(deepcopy=False)
        if replay is None:
            slot = next_slot(mirror, phase, launching)
        else:
            slot = _replay_slot(pool[0], trials, replay)
        if slot is None:
            return
        candidates = pool if replay is None else pool[:1]
        positions = _draw_positions(trials)
        asked: optuna.trial.FrozenTrial | None = None
        if slot.rerun is not None:
            at = positions[slot.rerun.number]
            params = slot.rerun.params
            eligible = (
                candidate
                for candidate in candidates
                if candidate.terminal
                and _same_value(candidate.owner.trial.params, params)
                and (replay is not None or not positioned or candidate.position == at)
            )
            attempt_id = slot.rerun.user_attrs.get(ATTEMPT_ID_ATTR)
            draw = draws.get(attempt_id) if isinstance(attempt_id, str) else None
            match = next(eligible, None)
            if draw is not None and match is not None and match.draw != draw:
                match = next((candidate for candidate in eligible if candidate.draw == draw), match)
        else:
            at = max(positions.values(), default=-1) + 1
            if cells is not None and at >= cells:
                return
            if adaptive:
                match = next(
                    (candidate for candidate in candidates if candidate.draw not in held), None
                )
            else:
                # This slot needs a new draw. Study.ask() could take a queued retry
                # already counted in launching or deferred until after a partial replay.
                trial = optuna.Trial(mirror, mirror._storage.create_new_trial(mirror._study_id))
                _suggest_all(trial, phase)
                asked = mirror._storage.get_trial(trial._trial_id)
                match = next(
                    (
                        candidate
                        for candidate in candidates
                        if _same_value(candidate.owner.trial.params, asked.params)
                        and (not positioned or candidate.position == at)
                    ),
                    None,
                )
        if match is None:
            if replay is not None:
                return
            yield Launch(slot, None if asked is None else asked.number)
            if slot.rerun is not None and _trial_interrupted(slot.rerun):
                launching.add(slot.rerun.number)
                continue
            if (
                not through_launches
                or (slot.rerun is None and adaptive)
                or (positioned and all(candidate.position <= at for candidate in pool))
            ):
                return
            # The projected launch leaves its slot finished in the assumed state.
            if slot.waiting is not None:
                _settle_waiting(mirror, slot.waiting.number)
            value, attrs = _assumed_verdict(experiment, mirror, assumed)
            source = slot.waiting or slot.rerun
            if asked is not None:
                _finish_asked(mirror, asked._trial_id, assumed, value, attrs)
            else:
                assert source is not None  # An adaptive new draw ended the walk above.
                mirror.add_trial(
                    optuna.trial.create_trial(
                        state=assumed,
                        value=value,
                        params=dict(source.params),
                        distributions=source.distributions,
                        system_attrs=dict(source.system_attrs),
                        user_attrs={RERUN_OF_ATTR: source.number, **attrs},
                    )
                )
            continue
        content = read(match)
        if slot.waiting is not None:
            _settle_waiting(mirror, slot.waiting.number)
        state = _load_phase_policy_state(mirror, experiment)
        measured = _parsed_trial_outcome(content.user_attrs.get(TRIAL_OUTCOME_ATTR))
        assert measured is not None  # kept_attempts takes only attempts with an outcome.
        outcome = _trial_outcome_payload(
            state.max_sequence + 1,
            measured.outcome,
            metric=measured.metric,
            cause=measured.cause,
            policy=measured.policy,
        )
        row = _adopted_row(phase, mirror, slot, match, content, asked, outcome)
        if row.state == optuna.trial.TrialState.COMPLETE:
            row.system_attrs.update(tpe_feasibility(phase, experiment, row))
        abort = _abort_decision(
            phase,
            row.number,
            _counted_outcome(measured.outcome, measured.metric, row, experiment),
            completion_sequence=state.max_sequence,
            consecutive_failures=state.consecutive_failures,
            abort_recorded=state.abort is not None,
        )
        if asked is not None:
            _finish_asked(mirror, asked._trial_id, row.state, row.value, row.user_attrs)
        else:
            mirror.add_trial(row)
        pool.remove(match)
        if match.draw is not None:
            held.add(match.draw)
        yield Adopt(match, row, slot.waiting, abort)


def assumed_reader(experiment: Experiment, assumed: optuna.trial.TrialState) -> Reader:
    """Read every attempt as a projection must: re-reads end in ``assumed``, the rest as recorded.

    :param Experiment experiment: Config whose bounds a stand-in measurement satisfies.
    :param optuna.trial.TrialState assumed: COMPLETE or FAIL.
    :return Reader: The reader.
    """

    def read(candidate: _Candidate) -> optuna.trial.FrozenTrial:
        """Project a kept attempt without opening its evidence.

        :param _Candidate candidate: The kept attempt filling a projected slot.
        :return optuna.trial.FrozenTrial: The kept row with any assumed verdict applied.
        """
        if not candidate.rereads:
            return candidate.content
        trial = copy.copy(candidate.content)
        value, attrs = _assumed_verdict(experiment, candidate.owner.study, assumed)
        trial.state, trial.value = assumed, value
        trial.user_attrs = {**trial.user_attrs, **attrs}
        return trial

    return read


def _untested_artifact_gates(
    candidate: _Candidate, experiment: Experiment, phase: Phase
) -> tuple[Gate, ...]:
    """Name the artifact gates a re-read cannot test after pruning.

    :param _Candidate candidate: A kept attempt filling a slot.
    :param Experiment experiment: The config naming the artifact root.
    :param Phase phase: The phase under the current reading.
    :return tuple[Gate, ...]: The gates with no verdict and no artifact to test.
    """
    if not candidate.rereads:
        return ()
    try:
        record = _trial_attempt(candidate.owner.trial, phase.name, _experiment_dir(experiment))
    except ProcessCleanupUncertainError:
        return ()
    # Only a gone directory leaves a gate untested, whether or not a later launch reused it.
    verdicts = artifact_gate_verdicts(
        record, gates=phase.gates, measurements=candidate.measurements, reused=False
    )
    return () if verdicts is None else verdicts.untested


def _uncopied_value_files(
    candidate: _Candidate, experiment: Experiment, phase: Phase
) -> tuple[str, ...]:
    """Name the value files a re-read cannot read after pruning.

    :param _Candidate candidate: A kept attempt filling a slot.
    :param Experiment experiment: The config whose reading applies.
    :param Phase phase: The phase under the current reading.
    :return tuple[str, ...]: The files with no retained copy and no trial directory.
    """
    if not candidate.rereads:
        return ()
    try:
        record = _trial_attempt(candidate.owner.trial, phase.name, _experiment_dir(experiment))
    except ProcessCleanupUncertainError:
        return ()
    return uncopied_value_files(record, experiment)


def _evidence_reader(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    deadline: Deadline | None,
    reader_generation_id: str,
) -> Reader:
    """Read each taken attempt from its kept evidence when it needs a new verdict.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study study: The adopting study.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Deadline | None deadline: The deadline a re-read stops at.
    :param str reader_generation_id: Generation that owns any supervised tracker work.
    :return Reader: The reader.
    """
    root = _experiment_dir(experiment)
    attempts = producing_attempts(
        (study, *(other for other in others if other.study_name != study.study_name)), root=root
    )
    launches = directory_launches(attempts, root)
    producing: dict[str, Experiment | WinnerIntegrityError] = {}

    def read(candidate: _Candidate) -> optuna.trial.FrozenTrial:
        """Read a kept attempt under the current settings when it needs a new verdict.

        :param _Candidate candidate: The kept attempt filling the next slot.
        :raises PhaseTimeoutError: The invocation deadline expires before or during the re-read.
        :raises TrackingTargetUnavailableError: The tracker cannot supply a verdict yet.
        :return optuna.trial.FrozenTrial: Carried content or the result of re-reading.
        """
        trial = candidate.owner.trial
        _require_reread_time(experiment, phase, deadline)
        if not candidate.rereads:
            return candidate.content
        log.info(
            "Phase %s re-reading trial %d of study %s.",
            phase.name,
            trial.number,
            candidate.owner.study.study_name,
        )
        attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
        owner = attempts.get(attempt_id) if isinstance(attempt_id, str) else None
        physical = trial if owner is None else owner.trial
        seconds = _trainer_seconds(physical)
        outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
        # A trainer that failed or timed out holds no result for any reading.
        if (
            seconds is None
            or outcome is None
            or not isinstance(physical.user_attrs.get(OVERRIDES_ATTR), str)
        ):
            _require_reread_time(experiment, phase, deadline)
            return trial
        record = None
        with contextlib.suppress(ProcessCleanupUncertainError):
            record = _trial_attempt(physical, phase.name, root)
        if record is None or record.generation_id is None or record.trial_dir is None:
            _require_reread_time(experiment, phase, deadline)
            return trial
        result: TrialResult
        try:
            baseline = read_evidence_baseline(record.attempt_dir)
            if record.generation_id not in producing:
                try:
                    producing[record.generation_id] = _load_generation_experiment(
                        _experiment_dir(experiment), record.generation_id
                    )
                except WinnerIntegrityError as exc:
                    producing[record.generation_id] = exc
            launched = producing[record.generation_id]
            if isinstance(launched, WinnerIntegrityError):
                raise ValueError(str(launched))
            result = read_finished_attempt(
                directory_history(
                    launches,
                    record.trial_dir,
                    candidate.owner.rows,
                    trial,
                    attempts,
                    attempt_id=record.attempt_id,
                    baseline=baseline,
                ),
                physical,
                record,
                producing=launched,
                reading=experiment,
                current=experiment,
                trainer_duration=seconds,
                baseline=baseline,
                measurements=candidate.measurements,
                deadline=None if deadline is None else deadline.at,
                reader_generation_id=reader_generation_id,
            )
        except ValueError as exc:
            result = TrialResult(
                metric=None,
                constraints={},
                return_code=0,
                duration_seconds=seconds,
                failure_reason=str(exc),
            )
        # Successful extraction checks the deadline after reading required evidence and before
        # optional position and observation reads. Their cleanup can finish after the deadline.
        if result.metric is None:
            _require_reread_time(experiment, phase, deadline, exhausted=result.deadline_exhausted)
        # A re-read launches nothing, so a row whose wanted evidence does not exist fails and owes
        # no rerun; a later retry continues the directory, where the trainer can write it.
        result = replace(result, nothing_to_score=False)
        verdict = result_verdict(result)
        if verdict is None:
            assert result.failure_reason is not None
            raise _pending_evidence_refusal({record.attempt_id: result.failure_reason})
        attrs = dict(trial.user_attrs)
        attrs.update(record_trial_result(attrs, result))
        if verdict.cause is None:
            attrs.pop(FAILURE_REASON_ATTR, None)
        else:
            attrs[FAILURE_REASON_ATTR] = verdict.cause
        attrs[TRIAL_OUTCOME_ATTR] = _trial_outcome_payload(
            outcome.sequence, verdict.outcome, metric=verdict.metric, cause=verdict.cause
        )
        row = copy.copy(trial)
        row.state = (
            optuna.trial.TrialState.COMPLETE
            if verdict.metric is not None
            else optuna.trial.TrialState.FAIL
        )
        row.value = verdict.metric
        row.user_attrs = attrs
        return row

    return read


@dataclass
class Adoption:
    """What adoption appended to a study: rows by kind, and outcomes a re-read changed."""

    rereads: int = 0
    changed: int = 0
    #: Finished trainers whose recorded results stand (:attr:`_Candidate.recorded`).
    carried: int = 0
    failures: int = 0
    interrupted: int = 0
    #: Settings of the studies supplying the measurements we carry or re-read.
    readings: list[JsonObject] = field(default_factory=list)
    #: Re-reads with an artifact gate their measurement never judged and a trial directory gone.
    untested: int = 0
    #: Those gates, as ``<type> <path>``.
    untested_gates: list[str] = field(default_factory=list)
    #: Re-reads of a value file that has no retained copy and whose trial directory is gone.
    unread: int = 0
    #: Those files, by configured path.
    unread_files: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Return the number of rows appended."""
        return self.rereads + self.carried + self.failures + self.interrupted

    def count(self, step: Adopt, experiment: Experiment, phase: Phase) -> None:
        """Count one adopted row.

        :param Adopt step: The row and the attempt it came from.
        :param Experiment experiment: The config whose metric, constraints and observations
            apply to this reading.
        :param Phase phase: The phase whose gates apply to this reading.
        """
        untested = _untested_artifact_gates(step.candidate, experiment, phase)
        if untested:
            self.untested += 1
            for gate in untested:
                label = f"{gate.type} {artifact_path(gate)}"
                if label not in self.untested_gates:
                    self.untested_gates.append(label)
        unread = _uncopied_value_files(step.candidate, experiment, phase)
        if unread:
            self.unread += 1
            self.unread_files.extend(path for path in unread if path not in self.unread_files)
        candidate = step.candidate
        study = candidate.owner.study if candidate.recorded is None else candidate.recorded[0]
        reading = recorded_reading(study)
        if candidate.measured and reading is not None and reading not in self.readings:
            self.readings.append(reading)
        if step.candidate.rereads:
            self.rereads += 1
            producer = step.candidate.owner.trial
            self.changed += (step.row.state, step.row.value) != (producer.state, producer.value)
        elif step.candidate.measured:
            self.carried += 1
        elif step.candidate.terminal:
            self.failures += 1
        else:
            self.interrupted += 1

    def reading_changes(self, reading: JsonObject) -> list[tuple[str, object, object]]:
        """Compare with the studies that supplied the scores.

        A goal change alone carries scores. When any scores need re-reading, report only
        extraction changes, so the carried rows contribute no misleading differences.

        :param JsonObject reading: The current reading settings.
        :return list[tuple[str, object, object]]: Distinct changes in adoption order.
        """
        current = _extracted_reading(reading) if self.rereads else reading
        changes: list[tuple[str, object, object]] = []
        for source in self.readings:
            previous = _extracted_reading(source) if self.rereads else source
            for change in _changed_payload_keys(previous, current):
                if change not in changes:
                    changes.append(change)
        return changes

    def changed_reading(self, reading: JsonObject) -> str:
        """Name the reading settings that changed for the adopted scores.

        :param JsonObject reading: The phase's current reading settings.
        :return str: ``reading settings changed (<keys>): ``, or empty for no changes.
        """
        changes = format_changed_keys(self.reading_changes(reading))
        return f"reading settings changed ({changes}): " if changes else ""

    def describe(self, *, planned: bool) -> str:
        """Name the adopted rows by kind, which a dry run and a run both report.

        :param bool planned: Whether the rows are a dry run's plan rather than rows a run wrote.
        :return str: The rows, joined into one clause.
        """
        parts = []
        keep = "keep" if planned else "kept"
        if self.rereads:
            notes = [] if planned else [f"{self.changed} changed outcome"]
            could = "cannot" if planned else "could not"
            for count, verb, names, tail in (
                (self.untested, "pass", self.untested_gates, "gone"),
                (self.unread, "read", self.unread_files, "gone and prune kept no copy"),
            ):
                if count:
                    whose = (
                        "its trial directory is" if count == 1 else "their trial directories are"
                    )
                    notes.append(f"{count} {could} {verb} {', '.join(names)}: {whose} {tail}")
            parts.append(
                f"re-read {plural(self.rereads, 'kept trial')} from other reading studies"
                + (f" ({'; '.join(notes)})" if notes else "")
            )
        if self.carried:
            parts.append(f"{keep} {plural(self.carried, 'finished trial')} as recorded")
        if self.failures:
            parts.append(f"{keep} {plural(self.failures, 'trainer failure')} as recorded")
        if self.interrupted:
            parts.append(f"{keep} {plural(self.interrupted, 'interrupted trial')} as recorded")
        return ", ".join(parts)


def _write_adopted(
    study: optuna.Study,
    step: Adopt,
    *,
    launch_follows: bool,
) -> None:
    """Append one adopted row to the live study, after settling the queued rerun it fills.

    Taking a kept attempt launches nothing, so a row records the abort its streak trips only
    when the next slot needs a launch.

    :param optuna.Study study: The live study.
    :param Adopt step: The row.
    :param bool launch_follows: Whether the slot after this row needs a launch.
    """
    if study.user_attrs.get(PHASE_DECISION_ATTR) is not None:
        # Adoption only gets a slot after the old decision stops governing the target.
        study.set_user_attr(PHASE_DECISION_ATTR, None)
    if step.waiting is not None:
        _settle_waiting(study, step.waiting.number)
    study.add_trial(_with_abort(step) if launch_follows else step.row)


def _with_abort(step: Adopt) -> optuna.trial.FrozenTrial:
    """Return an adopted row carrying the abort its streak trips, for a launch to stop at.

    :param Adopt step: The row and the abort its outcome trips, if any.
    :return optuna.trial.FrozenTrial: The row, with the abort in its outcome when there is one.
    """
    if step.abort is None:
        return step.row
    row = copy.copy(step.row)
    outcome: object = row.user_attrs[TRIAL_OUTCOME_ATTR]
    assert isinstance(outcome, dict)
    row.user_attrs = {
        **row.user_attrs,
        TRIAL_OUTCOME_ATTR: {**outcome, TRIAL_OUTCOME_ABORT_KEY: step.abort},
    }
    return row


def _partial_replay(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    pool: Sequence[_Candidate],
    draws: Mapping[str, str],
) -> _PartialReplay | None:
    """Find the newest compatible accepted boundary the study can replay without allocating work.

    :param Experiment experiment: Current config.
    :param Phase phase: Phase whose requested target governs the boundary.
    :param optuna.Study study: The addressed study before adoption.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Sequence[_Candidate] pool: Kept attempts missing from the addressed study.
    :param Mapping[str, str] draws: Physical draw identities for adaptive attempts.
    :return _PartialReplay | None: Proof the accepted cohort fits the study, or none.
    """
    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    current = _load_accepted_partial_decision(study)
    if (
        (current is not None and current.trial_target >= phase.n_trials)
        or finished >= _trial_target(phase, trials)
        or _load_phase_policy_state(study, experiment).abort is not None
    ):
        return None
    present = {trial.user_attrs.get(ATTEMPT_ID_ATTR) for trial in trials}
    available = {item.owner.trial.user_attrs[ATTEMPT_ID_ATTR]: item for item in pool}
    for other in reversed(_compatible_studies(experiment, phase, study, others)):
        decision = _load_accepted_partial_decision(other)
        if not _at_accepted_partial_target(decision, phase):
            continue
        donor_trials = {trial.number: trial for trial in other.get_trials(deepcopy=False)}
        admitted = {
            attempt_id: trial
            for trial in donor_trials.values()
            if isinstance(attempt_id := trial.user_attrs.get(ATTEMPT_ID_ATTR), str)
            and (outcome := _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR)))
            is not None
            and outcome.sequence <= decision.outcome_sequence
        }
        counted = {
            attempt_id
            for attempt_id, trial in admitted.items()
            if _trial_run_state(trial) in FINISHED_TRIAL_STATES
        }
        roots = {
            attempt_id
            for attempt_id, trial in admitted.items()
            if RERUN_OF_ATTR not in trial.user_attrs
        }
        required = counted - present
        if (
            len(counted) != decision.finished_trials
            or finished + len(required) > phase.n_trials
            or not required <= available.keys()
        ):
            continue
        missing = required | ((roots - present) & available.keys())
        represented = present | missing
        retry_sources: dict[str, str] = {}
        for attempt_id in missing:
            ancestors = _rerun_chain(donor_trials, admitted[attempt_id])
            next(ancestors)
            # An uncounted retry stays in directory history. Only a represented ancestor
            # can hold the local retry link.
            for parent in ancestors:
                predecessor = parent.user_attrs.get(ATTEMPT_ID_ATTR)
                if isinstance(predecessor, str) and predecessor in represented:
                    retry_sources[attempt_id] = predecessor
                    break
        attempts = [available[attempt_id] for attempt_id in admitted if attempt_id in missing]
        replay = _PartialReplay(decision, attempts, retry_sources)
        probe = mirror_study(experiment, phase, study, study_name=study.study_name)
        placed = [
            step.candidate
            for step in walk(
                experiment,
                phase,
                probe,
                list(attempts),
                assumed_reader(experiment, _COMPLETE),
                draws=draws,
                replay=replay,
            )
            if isinstance(step, Adopt)
        ]
        if required <= {item.owner.trial.user_attrs[ATTEMPT_ID_ATTR] for item in placed}:
            return replay._replace(attempts=placed)
    return None


def carry_partial_decision(study: optuna.Study, replay: _PartialReplay) -> bool:
    """Accept the sibling's timeout boundary with this study's durable counts.

    :param optuna.Study study: The study holding the whole accepted cohort.
    :param _PartialReplay replay: The sibling decision whose timeout scope carries.
    :return bool: Whether the combined cohort is partial, so its boundary was written.
    """
    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    if finished == replay.decision.trial_target:
        return False
    _record_accepted_partial_decision(
        study,
        replay.decision.trial_target,
        outcome_sequence=_recorded_outcome_sequence(study),
        finished_trials=finished,
        measured_trials=_measured_trial_count(trials),
        timeout_scope=replay.decision.timeout_scope,
    )
    return True


def _replay_walk(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: Sequence[_Candidate],
    read: Reader,
    *,
    draws: Mapping[str, str],
    replay: _PartialReplay,
) -> Iterator[Adopt | Launch]:
    """Place a sibling's accepted cohort, then fill the slots after it with other kept attempts.

    Kept attempts the cohort does not hold fill the slots after it through the ordinary walk.
    Nothing launches before a carried boundary, so the first slot none fills ends the walk.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: In-memory copy of the study, advanced as slots fill.
    :param Sequence[_Candidate] pool: Every kept attempt the study is missing.
    :param Reader read: Gives each taken attempt's content under the current settings.
    :param Mapping[str, str] draws: Physical draw identities for adaptive attempts.
    :param _PartialReplay replay: The accepted cohort and its retry links.
    :return Iterator[Adopt | Launch]: The adopted slots, then the unfilled slot if one ends it.
    """
    rest = list(pool)
    for step in walk(
        experiment, phase, mirror, list(replay.attempts), read, draws=draws, replay=replay
    ):
        assert isinstance(step, Adopt)  # A replay ends at a slot it cannot fill.
        rest.remove(step.candidate)
        yield step
    for step in walk(experiment, phase, mirror, rest, read, draws=draws):
        yield step
        if isinstance(step, Launch):
            return


def adopt_kept_attempts(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    deadline: Deadline | None,
    reader_generation_id: str,
    *,
    launched_under: EnvironmentIdentity | None,
) -> Adoption:
    """Append the kept attempts that fill the study's next slots, re-reading finished ones.

    Rows are written one at a time, each once the slot after it is known, so a stop keeps every
    row written. Before the first launch, a compatible study's accepted partial cohort is placed
    first (:func:`_replay_walk`).

    :param Experiment experiment: Current reading and budget settings.
    :param Phase phase: Phase whose target and failure policy apply.
    :param optuna.Study study: The live study, with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Deadline | None deadline: The deadline a re-read stops at.
    :param str reader_generation_id: Generation that owns any tracker reader.
    :param EnvironmentIdentity | None launched_under: The phase's launch environment, or
        ``None`` before the first launch, when a replay needs no environment check.
    :raises StudyFingerprintMismatchError: A kept trial would mix trainer environments after launch.
    :raises PhaseTimeoutError: The deadline stopped a read before its row was committed.
    :raises StudySchemaMismatchError: A kept success lacks its training record.
    :raises TrackingTargetUnavailableError: A tracker gave no answer for a finished attempt.
    :return Adoption: What was appended.
    """
    adoption = Adoption()
    if _recorded_identity(study) is None:
        return adoption
    pool, draws = kept_attempts(experiment, phase, study, others)
    # Rows past a standing abort are new work, so adoption adds them, through the ordinary walk
    # or a sibling's partial cohort alike, only once the abort is retired, as before a launch.
    abort, retired = _standing_abort(phase, study, _load_phase_policy_state(study, experiment))
    replay = (
        _partial_replay(experiment, phase, study, others, pool, draws)
        if launched_under is None and others and retired
        else None
    )
    if pool and abort is not None and replay is None:
        # The recovery boundary comes before the first row past a retired abort.
        probe = mirror_study(experiment, phase, study, study_name=study.study_name)
        first = next(
            walk(
                experiment,
                phase,
                probe,
                list(pool),
                assumed_reader(experiment, _COMPLETE),
                draws=draws,
            ),
            None,
        )
        if not retired or not isinstance(first, Adopt):
            pool = []
        else:
            _record_recovery_boundary(study, phase)
    if pool:
        mirror = mirror_study(experiment, phase, study, study_name=study.study_name)
        read = _evidence_reader(experiment, phase, study, others, deadline, reader_generation_id)
        held: list[Adopt] = []

        def flush(launch_follows: bool) -> None:
            """Write and count any held adoption once the following slot is known.

            :param bool launch_follows: Whether a new trial follows this row.
            """
            if held:
                row = held.pop()
                _write_adopted(study, row, launch_follows=launch_follows)
                adoption.count(row, experiment, phase)

        def read_after_flush(candidate: _Candidate) -> optuna.trial.FrozenTrial:
            """Read the next kept attempt after committing any held adoption.

            :param _Candidate candidate: The attempt filling the next slot.
            :raises PhaseTimeoutError: The invocation deadline stops the next read.
            :raises TrackingTargetUnavailableError: The tracker cannot supply a verdict yet.
            :return optuna.trial.FrozenTrial: The row under the current reading settings.
            """
            # The walk reads only for a slot a kept attempt fills, so the held row is followed by
            # no launch, and writing it first keeps it across a stop during this read.
            flush(False)
            return read(candidate)

        steps = (
            walk(experiment, phase, mirror, pool, read_after_flush, draws=draws)
            if replay is None
            else _replay_walk(
                experiment, phase, mirror, pool, read_after_flush, draws=draws, replay=replay
            )
        )
        for step in steps:
            if isinstance(step, Launch):
                # No launch follows rows adopted before a carried boundary.
                flush(replay is None)
            else:
                if launched_under is not None:
                    _validate_environment_cohort(study, launched_under, (step.row,))
                held.append(step)
        # The kept attempts ran out, so any slot left launches.
        flush(replay is None and next_slot(mirror, phase) is not None)
    if replay is not None:
        carry_partial_decision(study, replay)
    if adoption.total:
        report.info(
            "%s  %s%s; no kept trial was retrained.",
            phase.name,
            adoption.changed_reading(reading_settings(experiment, phase)),
            adoption.describe(planned=False),
        )
    return adoption


def launch_batch(
    experiment: Experiment, phase: Phase, study: optuna.Study, others: Sequence[optuna.Study]
) -> int:
    """Bound launches before the next slot a kept attempt could fill.

    Launches stop at that slot so adoption runs again; with none, the whole remaining target
    launches. A grid with undrawn cells also stops after its queued reruns and those cells, since
    failed-cell retries are queued only after the last cell is drawn.

    :param Experiment experiment: Current config.
    :param Phase phase: Phase whose target applies.
    :param optuna.Study study: The study about to launch trials.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :return int: Maximum launches before checking kept attempts again.
    """
    trials = study.get_trials(deepcopy=False)
    remaining = max(0, _trial_target(phase, trials) - len(_finished_trials(trials)))
    if undrawn := _undrawn_cells(phase, trials):
        waiting = sum(trial.state == optuna.trial.TrialState.WAITING for trial in trials)
        remaining = min(remaining, waiting + undrawn)
    pool, draws = kept_attempts(experiment, phase, study, others)
    if not pool:
        return remaining
    mirror = mirror_study(experiment, phase, study, study_name=study.study_name)
    launches = 0
    for step in walk(
        experiment,
        phase,
        mirror,
        pool,
        assumed_reader(experiment, optuna.trial.TrialState.COMPLETE),
        draws=draws,
        through_launches=True,
    ):
        if isinstance(step, Launch):
            launches += 1
        else:
            return min(max(1, launches), remaining)
    return remaining


@dataclass(frozen=True)
class AdoptionPlan:
    """What adoption would do to a study, projected without reading evidence or writing."""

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
    #: Whether a compatible study's accepted partial boundary carries over.
    partial: bool
    #: The phase's other studies the projections adopt from, which own the attempts they carry.
    siblings: tuple[optuna.Study, ...]


def _left_for_launch(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    last: Adopt | None,
    study_name: str,
    upto: int | None,
) -> optuna.Study:
    """Copy a walked mirror as a run leaves the study before its first launch.

    The last adopted row carries the abort its streak trips, as :func:`_write_adopted` writes it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study mirror: The walked in-memory study.
    :param Adopt | None last: The last row adopted before the launch, if any.
    :param str study_name: The study's address.
    :param int | None upto: Number of the trial the launch was asked on, or ``None`` for all.
    :return optuna.Study: The projected study.
    """
    if last is None or last.abort is None:
        return mirror_study(experiment, phase, mirror, study_name=study_name, upto=upto)
    left = mirror_study(experiment, phase, mirror, study_name=study_name, upto=last.row.number)
    left.add_trial(_with_abort(last))
    return left


def plan_adoption(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, object],
    study: optuna.Study | None,
    others: Sequence[optuna.Study],
    *,
    study_name: str,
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
    :raises StudyFingerprintMismatchError: See :func:`adoption_identity`.
    :return AdoptionPlan | None: The projection, or ``None`` when no compatible study exists.
    """
    others = [other for other in others if other.study_name != study_name]
    if not others:
        return None
    record = None if study is None else _recorded_identity(study)
    if study is None or not study.get_trials(deepcopy=False):
        record = adoption_identity(experiment, phase, inherited, others)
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
    projections = []
    later: list[optuna.trial.FrozenTrial] = []
    replay = None
    for assumed in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL):
        mirror = mirror_study(experiment, phase, study, study_name=study_name, record=record)
        if not _compatible_studies(experiment, phase, mirror, others):
            return None
        pool, draws = kept_attempts(experiment, phase, mirror, others)
        _, retired = _standing_abort(phase, mirror, _load_phase_policy_state(mirror, experiment))
        if not retired:
            # The run adopts nothing past an abort the config does not retire.
            pool = []
        adoption = Adoption()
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
                    adoption.count(step, experiment, phase)
            left = mirror_study(experiment, phase, mirror, study_name=study_name, upto=asked)
            partial = carry_partial_decision(left, replay)
            checked: tuple[optuna.Study, ...] = (left,)
            projections.append((left, adoption, adoption, checked, 0, 0, partial))
            continue
        whole_run = Adoption()
        first: optuna.Study | None = None
        # The run checks its selection again after the adoptions between two launch batches.
        between: list[optuna.Study] = []
        last: Adopt | None = None
        abort: JsonObject | None = None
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
                if first is None:
                    adoption.count(step, experiment, phase)
                    last = step
                elif assumed == _COMPLETE:
                    later.append(step.row)
                else:
                    # Only the projection whose launches all fail is judged at each check.
                    between.append(mirror_study(experiment, phase, mirror, study_name=study_name))
                abort = step.abort
                unfilled -= _trial_run_state(step.row) in FINISHED_TRIAL_STATES
                continue
            if (
                first is None
                and step.slot.rerun is not None
                and _trial_interrupted(step.slot.rerun)
                and abort is None
            ):
                # The run adopts past an interrupted trial's rerun and launches it with the
                # first batch (:func:`walk`).
                launches += 1
                continue
            if first is None:
                first = _left_for_launch(experiment, phase, mirror, last, study_name, step.asked)
            if abort is not None:
                stopped = True
                break
            launches += 1
        if first is None:
            launch_follows = next_slot(mirror, phase) is not None
            first = (
                _left_for_launch(experiment, phase, mirror, last, study_name, None)
                if launch_follows
                else mirror_study(experiment, phase, mirror, study_name=study_name)
            )
            stopped = abort is not None and launch_follows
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
        siblings=tuple(others),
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
    :raises StudyFingerprintMismatchError: A study with these inherited values has another
        training identity (:func:`adoption_identity`).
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
