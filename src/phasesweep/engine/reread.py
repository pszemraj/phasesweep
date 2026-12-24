"""Re-read a phase's kept attempts into the study its current reading settings address.

:func:`walk` gives each of the study's next slots, in the order a run fills them, the best
compatible attempt that trained it (:func:`_by_fit`, :func:`_read_one`); an interrupted attempt is copied as interrupted so the
ordinary rerun continues it. Each adopted row is one storage write, so an interruption keeps
every row written.
"""

from __future__ import annotations

import contextlib
import copy
import heapq
import logging
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    configuration_id,
    distinct_trials,
    draws_whole_groups,
    phase_draws,
    sampler_search_space,
)
from phasesweep.engine.attempts import (
    GateMeasurement,
    _pending_evidence_refusal,
    _settle_waiting,
    _trial_attempt,
    artifact_gate_verdicts,
    lost_mlflow_run,
    read_finished_attempt,
    uncopied_value_files,
)
from phasesweep.engine.bounds import recorded_constraints
from phasesweep.engine.errors import (
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    WinnerIntegrityError,
    phase_timeout,
)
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
    reading_settings,
    recorded_gates,
    recorded_reading,
    same_extraction,
    spelled_today,
    study_recorded_root,
)
from phasesweep.engine.grid_order import recorded_search_space
from phasesweep.engine.inherited_measurement import PER_TRIAL_STAND_INS
from phasesweep.engine.launch_environment import (
    _environment_difference,
    _validate_environment_cohort,
    phase_environment,
)
from phasesweep.engine.optuna import (
    _counted_outcome,
    _distribution,
    _draw_positions,
    _held_retries,
    _measured_trial_count,
    _sampling_trial_for_reread,
    _suggest_all,
    _trial_count_state,
    _trial_run_state,
    _trial_target,
    _undrawn_cells,
    taken_from,
    tpe_feasibility,
)
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.selection import accepted_partial, has_partial_result
from phasesweep.engine.state import (
    _REREAD_OUTCOMES,
    ATTEMPT_ID_ATTR,
    CONSTRAINT_PREFIX,
    FAILURE_REASON_ATTR,
    FINISHED_TRIAL_STATES,
    OBJECTIVE_PROVENANCE_ATTR,
    OVERRIDES_ATTR,
    RERUN_OF_ATTR,
    TRIAL_OUTCOME_ABORT_KEY,
    TRIAL_OUTCOME_ATTR,
    PhaseIdentityRecord,
    _finished_trials,
    _parsed_trial_outcome,
    _ParsedTrialOutcome,
    _recorded_identity,
    _trainer_seconds,
    _trial_interrupted,
    _trial_outcome_payload,
    constraint_attr,
)
from phasesweep.engine.study_policy import (
    _abort_decision,
    _AcceptedPartialDecision,
    _at_accepted_partial_target,
    _failed_draws,
    _load_accepted_partial_decision,
    _load_phase_policy_state,
    _record_accepted_partial_decision,
    _record_recovery_boundary,
    _recorded_outcome_sequence,
    _retire_partial_decision,
    _scheduled_reruns,
    _standing_abort,
)
from phasesweep.engine.taking import Lending
from phasesweep.engine.trial import (
    EnvironmentIdentity,
    ResultVerdict,
    TrialResult,
    _environment_identity,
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
from phasesweep.run_report import progress_line, report
from phasesweep.runtime.commands import compose_trainer_input
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    canonical_json_sha256,
    json_object,
)
from phasesweep.runtime.terminal import plural

log = logging.getLogger(__name__)

#: Outcomes of attempts another study can take: a fatal outcome is no training result.
_ADOPTED_OUTCOMES = _REREAD_OUTCOMES | {"interrupted"}
_ADAPTIVE_SAMPLERS = frozenset({"tpe", "cmaes"})
#: The identity payload's sources of the trainer's input beside the phase's own ``fixed_overrides``.
_TRAINER_INPUT_KEYS = ("trainer_config", "inherited_effective_overrides")
_COMPLETE = optuna.trial.TrialState.COMPLETE


class Deadline(NamedTuple):
    """A ``time.monotonic()`` deadline and the budget that set it."""

    at: float
    #: ``"run"`` or ``"phase"``.
    scope: str | None
    #: Whether this run already finished or re-read a trial within that budget.
    finished: bool = False


def _require_reread_time(
    experiment: Experiment, phase: Phase, deadline: Deadline | None, *, exhausted: bool = False
) -> None:
    """Refuse to start another read or accept incomplete evidence after the deadline.

    :param Experiment experiment: Current configuration, which holds the budgets.
    :param Phase phase: Phase re-reading evidence.
    :param Deadline | None deadline: The deadline the re-read stops at.
    :param bool exhausted: Whether a read already stopped at the deadline, defaults to False.
    :raises PhaseTimeoutError: The deadline has passed.
    """
    if deadline is not None and (exhausted or time.monotonic() >= deadline.at):
        raise phase_timeout(
            "while re-reading finished trials",
            scope=deadline.scope,
            experiment=experiment,
            phase=phase,
            finished=deadline.finished,
        )


def adoption_identity(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    others: Sequence[optuna.Study],
) -> PhaseIdentityRecord | None:
    """Choose the identity an empty study takes so its draws line up with kept attempts.

    A seeded draw depends on the search-space history at its position, so the empty study takes
    the identity of the newest study holding trials under the same inherited values, or under
    others that gave the trainer the same input (:func:`_trained_alike`). A search drawn whole
    that gained the configuration it inherits after its first draws starts over with that
    configuration, so the parent's winner fills it: every cell is drawn in either order, and a
    kept attempt fills its cell wherever that is.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase whose addressed study holds no trials.
    :param Mapping[str, JsonValue] inherited: The parent layer the phase inherits now.
    :param Sequence[optuna.Study] others: The phase's other studies, oldest first.
    :raises StudyFingerprintMismatchError: Every study with these inherited values has another
        training identity.
    :return PhaseIdentityRecord | None: The record under the current reading settings, or ``None``
        when no study holds these values or trained their input.
    """
    reading = reading_settings(experiment, phase)
    values = _inherited_values(phase, inherited)
    current = _identity_payload(experiment, phase, inherited)
    refusal: StudyFingerprintMismatchError | None = None
    for study in reversed(others):
        record = _recorded_identity(study)
        trials = study.get_trials(deepcopy=False)
        if record is None or not trials:
            continue
        payload = {**record["payload"], READING_KEY: reading}
        elsewhere = not _same_value(_recorded_inheritance(record), values)
        if elsewhere:
            if not _trained_alike(experiment, phase, inherited, study):
                continue
            payload.update({key: current[key] for key in _TRAINER_INPUT_KEYS})
            fixed = json_object(current["phase"])["fixed_overrides"]
            payload["phase"] = {**json_object(payload["phase"]), "fixed_overrides": fixed}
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
            # Other inherited values already mean a new study, whatever else changed.
            refusal = refusal or (None if elsewhere else exc)
            continue
        chosen = verdict.record or candidate
        first, last = chosen["search_spaces"][0], chosen["search_spaces"][-1]
        cells = distinct_trials(phase)
        whole = cells is not None and phase.n_trials >= cells
        if whole and last["start"] not in (None, first["start"]):
            chosen["search_spaces"] = [{**last, "first_position": 0}]
        return chosen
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
    #: What makes two attempts one draw: the configuration in a finite search space, else the
    #: physical opener of an adaptive draw, shared by its reruns, or ``None`` for a random one.
    draw: str | None
    #: The study and row recording its result under the current extraction, or ``None``.
    recorded: tuple[optuna.Study, optuna.trial.FrozenTrial] | None
    #: Gate verdicts from the studies that measured this physical attempt.
    measurements: Sequence[GateMeasurement]
    #: Whether an inherited parent's winner lends it, rather than the phase having trained it.
    lent: bool = False
    #: Reading settings of the studies that read its result: of those with the current extraction,
    #: else of all, the launching study's among them.
    readings: Sequence[JsonObject] = ()

    @property
    def content(self) -> optuna.trial.FrozenTrial:
        """Return the row whose result a slot takes when the attempt is not read again."""
        return self.owner.trial if self.recorded is None else self.recorded[1]

    def fills_draw(self, phase: Phase, params: JsonObject, at: int) -> bool:
        """Say whether the attempt stands for a draw made without it.

        A random draw from an endless search space belongs to its position, so an attempt drawn at another one never stands for it. A finite one holds each configuration once, wherever it is drawn.

        :param Phase phase: The phase whose sampler makes the draw.
        :param JsonObject params: The draw's parameters.
        :param int at: The draw's position.
        :return bool: Whether it trained these parameters as this draw.
        """
        return (self.draw is not None or self.position == at) and (
            configuration_id(phase.search_space, self.owner.trial.params)
            == configuration_id(phase.search_space, params)
        )

    @property
    def measured(self) -> bool:
        """Say whether the attempt holds a finished trainer's result."""
        return self.terminal and _trainer_seconds(self.owner.trial) is not None

    @property
    def scored(self) -> bool:
        """Say whether the attempt's objective was read, whatever its bounds and gates then said."""
        content = self.content
        return content.state == _COMPLETE or OBJECTIVE_PROVENANCE_ATTR in content.user_attrs

    @property
    def rereads(self) -> bool:
        """Say whether taking the attempt reads its evidence again under the current settings."""
        return self.measured and self.recorded is None


def _adaptive(phase: Phase) -> bool:
    """Say whether a phase's sampler proposes each draw from the results before it.

    :param Phase phase: The phase.
    :return bool: ``True`` under tpe and cmaes, unless the phase holds one fixed configuration.
    """
    return phase_draws(phase) and phase.sampler.type in _ADAPTIVE_SAMPLERS


def _as_trained(payload: JsonObject) -> JsonObject:
    """Return an identity payload with its inherited and fixed values composed into the trainer's input.

    The trainer cannot tell an inherited or fixed value from the same value in
    ``trainer_config``. A base value's placeholders are expanded and an override's are not, so
    those stay apart.

    :param JsonObject payload: A canonical phase fingerprint payload.
    :return JsonObject: The new payload, or ``payload`` itself when its input cannot be composed.
    """
    phase = json_object(payload["phase"])
    inherited = json_object(payload["inherited_effective_overrides"])
    try:
        composed = compose_trainer_input(
            json_object(payload["trainer_config"]),
            {**inherited, **json_object(phase["fixed_overrides"])},
            str(payload["override_format"]),
            substitutions={**PER_TRIAL_STAND_INS, "{phase}": str(phase["name"])},
        )
    except ValueError:
        return payload
    rest = {key: value for key, value in payload.items() if key not in _TRAINER_INPUT_KEYS}
    searched = {key: value for key, value in phase.items() if key != "fixed_overrides"}
    return {**rest, "phase": searched, "trainer_config": composed}


def _trained_alike(
    experiment: Experiment, phase: Phase, inherited: Mapping[str, JsonValue], study: optuna.Study
) -> bool:
    """Say whether a study's attempts trained what the phase's draws train under these parent values.

    A draw trained under another parent value is never adopted, since its score would describe
    other training. Where the value came from does not matter: a parent whose winner equals the
    ``trainer_config`` value, or a winner copied into ``fixed_overrides``, gives the trainer
    what it already had (:func:`_as_trained`). A study is judged as :func:`_judge_record` judges a record: named as today's layout names its
    trainer directory (:func:`spelled_today`), in its own trainer directory when that moved and
    no run has recorded the move yet, and without the names the config now passes through,
    which its ``env`` may still hold from before. The search space is left to the draws.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param Mapping[str, JsonValue] inherited: The parent layer.
    :param optuna.Study study: One of the phase's studies.
    :return bool: Whether its attempts can fill draws under these values.
    """
    identity = _recorded_identity(study)
    if identity is None:
        return False
    identity, root = spelled_today(identity, experiment, study_recorded_root(study))
    judged = judged_as_recorded(experiment, _recorded_trainer_directory(identity), root)
    payload = _identity_payload(judged, phase, inherited)
    source = _with_search_space(
        {**identity["payload"], READING_KEY: payload[READING_KEY]}, _payload_search_space(payload)
    )
    passthrough = frozenset(experiment.execution.effective_passthrough_env())
    return _same_value(_as_trained(_without_names(source, passthrough)), _as_trained(payload))


def _compatible_studies(
    experiment: Experiment, phase: Phase, study: optuna.Study, others: Sequence[optuna.Study]
) -> list[optuna.Study]:
    """Return the other studies whose attempts trained what this study's would (:func:`_trained_alike`).

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study study: Study with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's :func:`reusable_studies`, oldest first.
    :return list[optuna.Study]: Compatible studies, oldest first.
    """
    record = _recorded_identity(study)
    if record is None:
        return []
    inherited = _recorded_inheritance(record)
    return [
        other
        for other in others
        if other.study_name != study.study_name
        and _trained_alike(experiment, phase, inherited, other)
    ]


class Reusable(NamedTuple):
    """The other studies a phase can continue or adopt from, and the environment that settled it."""

    studies: list[optuna.Study]
    #: What every trial the phase joins to its own ran under, or ``None`` when only the shell of a
    #: later launch decides it (:func:`phasesweep.engine.launch_environment.phase_environment`).
    environment: EnvironmentIdentity | None


def reusable_studies(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, object],
    study: optuna.Study | None,
    studies: Sequence[optuna.Study],
    *,
    any_shell: bool = False,
) -> Reusable:
    """Return a phase's other studies, without those under other inherited values whose trials ran under another trainer environment.

    Such a study only saves training, so it is left alone and its configurations train again,
    instead of stopping the sweep. A study under the same inherited values is the phase's own
    work, and a run that does not match it is refused (:func:`_validate_environment_cohort`).

    The phase's own trials decide the environment: those of the study it addresses, else those
    of its studies under the same inherited values, newest first. Each other study is held to it
    as to a launch, its stopped and failed trials included, so one that is left out now stays
    out when a run is interrupted and repeated.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: The phase.
    :param Mapping[str, object] inherited: The parent layer the phase inherits now.
    :param optuna.Study | None study: The study the phase addresses, or ``None`` if absent.
    :param Sequence[optuna.Study] studies: The phase's studies, oldest first.
    :param bool any_shell: Whether the run that reuses them may start from another shell than this
        one, as the run after a prune may, so a study only this shell rules out stays in.
    :return Reusable: The other studies a launch can continue or adopt from.
    """
    values = _inherited_values(phase, inherited)
    others = [other for other in studies if study is None or other.study_name != study.study_name]
    beside = [
        other
        for other in reversed(others)
        if (record := _recorded_identity(other)) is None
        or _same_value(_recorded_inheritance(record), values)
    ]
    root = _experiment_dir(experiment)
    environment = phase_environment(
        phase,
        _environment_identity(experiment, phase.name, require_wandb_online=False),
        [*([] if study is None else [study]), *beside],
        root,
        any_shell=any_shell,
    )
    if environment is None:
        return Reusable(others, None)
    reusable = []
    own = {other.study_name for other in beside}
    for other in others:
        with contextlib.suppress(StudyFingerprintMismatchError, StudySchemaMismatchError):
            if other.study_name not in own:
                _validate_environment_cohort(other, phase, environment, root=root)
            reusable.append(other)
    return Reusable(reusable, environment)


def changed_environment_note(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, JsonValue],
    others: Sequence[optuna.Study],
) -> str | None:
    """Say that a changed tracked variable keeps a phase from reusing its finished trials.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase, whose addressed study holds no trials yet.
    :param Mapping[str, JsonValue] inherited: The parent layer it inherits now.
    :param Sequence[optuna.Study] others: The phase's other studies, oldest first.
    :return str | None: What follows ``since``, or ``None`` when no variable stands in the way.
    """
    domain = _domain(phase)
    for study in reversed(others):
        reusable = [
            trial
            for trial in study.get_trials(deepcopy=False)
            if _trainer_seconds(trial) is not None
            and taken_from(trial) is None
            and _draw_params_in_domain(trial.params, domain)
        ]
        if not reusable or not _trained_alike(experiment, phase, inherited, study):
            continue
        change = _environment_difference(
            _environment_identity(experiment, phase.name, require_wandb_online=False), reusable
        )
        if change is None:
            return None
        return (
            f"its {plural(len(reusable), 'finished trial')} ran under another trainer "
            f"environment. {change}"
        )
    return None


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
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending | None = None,
) -> tuple[list[_Candidate], dict[str, str]]:
    """Collect the finished work this study does not hold: attempts compatible studies keep, oldest first, and what a parent lends.

    An attempt comes from the study that launched it, else from the oldest compatible study
    holding a copy, so deleting a study never retrains its work. A row taken from a parent's
    winner stays in the study that took it: this study takes the parent's current winner
    instead, whose members come last.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param optuna.Study study: Study with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's studies.
    :param Lending | None lending: The parent's winner whose members the study can take, defaults
        to None.
    :return tuple[list[_Candidate], dict[str, str]]: Compatible terminal and interrupted
        attempts and the mapping from attempt IDs to physical draws for adaptive samplers.
    """
    present = {trial.user_attrs.get(ATTEMPT_ID_ATTR) for trial in study.get_trials(deepcopy=False)}
    finite = distinct_trials(phase) is not None
    lent = []
    if lending is not None:
        lent = [
            _Candidate(
                ProducingAttempt(lending.study, member, {}),
                -1,
                True,
                configuration_id(phase.search_space, member.params),
                (lending.study, member),
                (),
                lent=True,
            )
            for member in lending.members
            if member.user_attrs[ATTEMPT_ID_ATTR] not in present
        ]
    compatible = _compatible_studies(experiment, phase, study, others)
    if not compatible:
        return lent, {}
    names = {other.study_name for other in compatible}
    domain = _domain(phase)
    current = reading_settings(experiment, phase)
    # A row's values were read under its own study's reading (its address), so a study whose
    # extraction matches holds the attempt's current result whether it launched, re-read or
    # carried it. Two such studies hold the same measurement, so taking the newest is right.
    recorded: dict[str, tuple[optuna.Study, optuna.trial.FrozenTrial]] = {}
    measurements: dict[str, list[GateMeasurement]] = {}
    readings: dict[str, list[JsonObject]] = {}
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
            if not isinstance(attempt_id, str) or taken_from(trial) is not None:
                continue
            if attempt_id not in owners:
                owners[attempt_id] = ProducingAttempt(other, trial, rows)
            if attempt_id in present:
                continue
            if matches:
                outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
                if outcome and outcome.outcome in _REREAD_OUTCOMES:
                    recorded[attempt_id] = other, trial
            if reading is not None and trial.state.is_finished():
                readings.setdefault(attempt_id, []).append(reading)
            if gates and trial.state.is_finished():
                original = owners[attempt_id].study.study_name == other.study_name
                measurements.setdefault(attempt_id, []).append(
                    GateMeasurement(trial, gates, original)
                )
    # Where a value can be drawn twice, an adaptive draw is identified by the earliest physical
    # attempt along its rerun chain.
    draws: dict[str, str] = {}
    if _adaptive(phase) and not finite:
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
        read = readings.get(attempt_id, [])
        pool.append(
            _Candidate(
                owner,
                positions[name][owner.trial.number],
                outcome.outcome != "interrupted",
                (
                    configuration_id(phase.search_space, owner.trial.params)
                    if finite
                    else draws.get(attempt_id)
                ),
                kept,
                measurements.get(attempt_id, ()),
                readings=[each for each in read if same_extraction(each, current)] or read,
            )
        )
    return [*_allocation_order(pool), *lent], draws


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


#: Why a queued rerun that a kept attempt fills never launches.
_FILLED = "a kept attempt of the phase finished this rerun"


def next_slot(
    study: optuna.Study, experiment: Experiment, phase: Phase, launching: Collection[int] = ()
) -> Slot | None:
    """Return the trial a run of the study allocates next: the one budget rule.

    A queued rerun runs first, then the reruns :func:`_scheduled_reruns` owes, then a new draw,
    and every slot spends one trial of the target. Queued retries wait for the undrawn cells of
    a finite search space (:func:`_held_retries`). A study an accepted partial result ends
    (:func:`phasesweep.engine.selection.accepted_partial`) allocates nothing.

    :param optuna.Study study: A live study or an in-memory copy of one.
    :param Experiment experiment: Current config, whose bounds decide what ranks.
    :param Phase phase: The phase whose target applies.
    :param Collection[int] launching: Rows whose rerun the run launches, each holding one trial
        of the target, defaults to none.
    :return Slot | None: The slot, or ``None`` when the target is met or an accepted partial
        result holds it.
    """
    trials = study.get_trials(deepcopy=False)
    if (
        len(_finished_trials(trials)) + len(launching) >= _trial_target(phase, trials)
        or accepted_partial(study, experiment, phase) is not None
    ):
        return None
    by_number = {trial.number: trial for trial in trials}
    held = _held_retries(trials, phase)
    for trial in trials:
        if trial.number in held:
            continue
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
    #: Whether the row reaches the failure limit where its own study went on, so the count restarts.
    continued: bool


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


def ask_draw(mirror: optuna.Study, phase: Phase) -> optuna.trial.FrozenTrial:
    """Ask an in-memory study for a new draw, never a queued rerun, which ``Study.ask()`` could return.

    :param optuna.Study mirror: An in-memory copy, which keeps the asked trial.
    :param Phase phase: The phase whose search space is drawn.
    :return optuna.trial.FrozenTrial: The trial with its parameters and sampling state.
    """
    trial_id = mirror._storage.create_new_trial(mirror._study_id)
    _suggest_all(optuna.Trial(mirror, trial_id), phase)
    return mirror._storage.get_trial(trial_id)


def _adopted_row(
    phase: Phase,
    study: optuna.Study,
    slot: Slot,
    content: optuna.trial.FrozenTrial,
    proposal: optuna.trial.FrozenTrial | None,
    measured: _ParsedTrialOutcome,
) -> optuna.trial.FrozenTrial:
    """Build the row a slot takes from an attempt's content as read under this study.

    A rerun keeps the sampling state of the row it reruns. A new draw keeps the proposal's
    exact parameters even when an inherited value matches by roundoff. An
    adaptive sampler keeps the attempt's own state. The outcome takes this study's next
    completion sequence.

    :param Phase phase: The phase, whose search space an adaptive new draw takes.
    :param optuna.Study study: The study, or its in-memory copy.
    :param Slot slot: The slot being filled.
    :param optuna.trial.FrozenTrial content: The attempt's row as read under this study.
    :param optuna.trial.FrozenTrial | None proposal: The study's own draw for a seeded new slot.
    :param _ParsedTrialOutcome measured: The content's recorded outcome.
    :return optuna.trial.FrozenTrial: The row.
    """
    outcome = _trial_outcome_payload(
        _recorded_outcome_sequence(study) + 1,
        measured.outcome,
        metric=measured.metric,
        cause=measured.cause,
        policy=measured.policy,
    )
    attrs = {**content.user_attrs, TRIAL_OUTCOME_ATTR: outcome}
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
        params=dict(content.params if proposal is None else proposal.params),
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


def _by_fit(
    candidates: Iterable[_Candidate], at: int, draw: str | None = None, *, by_result: bool
) -> list[_Candidate]:
    """Order the attempts that can fill a slot, the one that fits best first.

    One of the same physical draw goes first, then one that trained at the slot's position, so an attempt that fits several draws leaves each to the attempt made for it. The oldest goes first among equals.

    Before all that, a draw from a finite search space takes an attempt whose trainer finished, one with a score first, and the phase's own before one its parent lends, so neither a crash nor a NaN holds the slot of the retry that replaced it or of the parent's result. Under seeded random with ``repeats`` a retry is placed after the crash instead (:func:`walk`), since the crash spends a trial the groups are sized by.

    :param Iterable[_Candidate] candidates: Kept attempts that can fill the slot, oldest first.
    :param int at: The slot's draw position.
    :param str | None draw: The physical draw a rerun repeats, if known.
    :param bool by_result: Whether an attempt whose trainer finished goes first.
    :return list[_Candidate]: The attempts.
    """
    return sorted(
        candidates,
        key=lambda candidate: (
            by_result and not candidate.measured,
            by_result and not candidate.scored,
            candidate.lent,
            draw is not None and candidate.draw != draw,
            candidate.position != at,
        ),
    )


def _read_one(
    fits: Sequence[_Candidate], read: Reader
) -> tuple[_Candidate, optuna.trial.FrozenTrial]:
    """Read the attempt that takes a slot: the first finished one that scores now, else the best fit.

    One attempt speaks for the draw whatever the others read as, so no reading can change how many
    trials the study holds or launches.

    :param Sequence[_Candidate] fits: The attempts that can fill the slot, in order.
    :param Reader read: Gives an attempt's content under the current settings.
    :return tuple[_Candidate, optuna.trial.FrozenTrial]: The attempt and its content.
    """
    best = (fits[0], read(fits[0]))
    if fits[0].measured and best[1].state != _COMPLETE:
        others = ((other, read(other)) for other in fits[1:] if other.measured)
        return next((pair for pair in others if pair[1].state == _COMPLETE), best)
    return best


def walk(
    experiment: Experiment,
    phase: Phase,
    mirror: optuna.Study,
    pool: list[_Candidate],
    read: Reader,
    *,
    draws: Mapping[str, str],
    through_launches: bool = False,
    replay: _PartialReplay | None = None,
) -> Iterator[Adopt | Launch]:
    """Walk a study's next slots, filling each with the best kept attempt that trained it (:func:`_by_fit`, :func:`_read_one`).

    An interrupted attempt fills only a new draw, so the ordinary rerun continues its checkpoint.
    So does a measurement a parent lends.
    The unfilled rerun of an interrupted trial holds its trial of the target and the walk goes
    on; every other unfilled slot ends it.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase whose target and failure policy apply.
    :param optuna.Study mirror: In-memory copy of the study, advanced as slots fill.
    :param list[_Candidate] pool: Kept attempts, consumed as slots take them.
    :param Reader read: Gives each taken attempt's content under the current settings.
    :param Mapping[str, str] draws: Physical draw identities for adaptive attempts.
    :param bool through_launches: Keep projecting past unfilled slots, assuming each launch
        measures, until no kept attempt can fill a later slot; otherwise stop at the first.
    :param _PartialReplay | None replay: Replay already allocated slots at a sibling's accepted
        boundary in its recorded order, without scheduling slots beyond that boundary.
    :return Iterator[Adopt | Launch]: The slots in allocation order.
    """
    adaptive = _adaptive(phase)
    finite = distinct_trials(phase) is not None
    by_result = finite and not draws_whole_groups(phase)
    rows = mirror.get_trials(deepcopy=False)
    held = (
        {configuration_id(phase.search_space, row.params) for row in rows}
        if finite
        else {
            draws[attempt_id]
            for row in rows
            if isinstance(attempt_id := row.user_attrs.get(ATTEMPT_ID_ATTR), str)
            and attempt_id in draws
        }
    )
    cells = None
    if phase_draws(phase) and not adaptive:
        # The draws a projection asks for are those of the recorded space, which a refused config leaves unchanged.
        record = _recorded_identity(mirror)
        assert record is not None
        space = recorded_search_space(record["search_spaces"][-1]["search_space"])
        cells = distinct_trials(phase.model_copy(update={"search_space": space}))
    launching: set[int] = set()
    while pool:
        trials = mirror.get_trials(deepcopy=False)
        if replay is None:
            slot = next_slot(mirror, experiment, phase, launching)
        else:
            slot = _replay_slot(pool[0], trials, replay)
        if slot is None:
            return
        candidates = pool if replay is None else pool[:1]
        positions = _draw_positions(trials)
        if (
            replay is None
            and slot.waiting is None
            and draws_whole_groups(phase)
            and (slot.rerun is None or not _trial_interrupted(slot.rerun))
        ):
            # Kept draws come before kept retries, as they were first tried, and both before a
            # launch, which would end the walk or give a kept retry's slot to a new group.
            drawn = max(positions.values(), default=-1)
            if _undrawn_cells(phase, trials) and any(kept.position > drawn for kept in pool):
                slot = Slot(None)
            else:
                retried = (
                    Slot(failed)
                    for failed in _failed_draws(phase, trials)
                    if any(
                        kept.terminal
                        and kept.fills_draw(phase, failed.params, positions[failed.number])
                        for kept in pool
                    )
                )
                slot = next(retried, slot)
        asked: optuna.trial.FrozenTrial | None = None
        if slot.rerun is not None:
            at = positions[slot.rerun.number]
            params = slot.rerun.params
            eligible = (
                candidate
                for candidate in candidates
                if candidate.terminal
                and not candidate.lent
                and (
                    _same_value(candidate.owner.trial.params, params)
                    if replay is not None
                    else candidate.fills_draw(phase, params, at)
                )
            )
            attempt_id = slot.rerun.user_attrs.get(ATTEMPT_ID_ATTR)
            draw = draws.get(attempt_id) if isinstance(attempt_id, str) else None
            fits = _by_fit(eligible, at, draw, by_result=by_result)
        else:
            at = max(positions.values(), default=-1) + 1
            if cells is not None and at >= cells:
                return
            if adaptive:
                fresh = [candidate for candidate in candidates if candidate.draw not in held]
                fits = fresh[:1]
                if finite:
                    alike = (kept for kept in fresh if kept.draw == fresh[0].draw)
                    fits = _by_fit(alike, at, by_result=by_result)
            else:
                # A queued retry can already be counted in launching or be deferred until after
                # a partial replay.
                asked = ask_draw(mirror, phase)
                fits = _by_fit(
                    (
                        candidate
                        for candidate in candidates
                        if candidate.fills_draw(phase, asked.params, at)
                    ),
                    at,
                    by_result=by_result,
                )
        if not fits:
            if replay is not None:
                return
            yield Launch(slot, None if asked is None else asked.number)
            if slot.rerun is not None and _trial_interrupted(slot.rerun):
                launching.add(slot.rerun.number)
                continue
            if (
                not through_launches
                or (slot.rerun is None and adaptive)
                or all(kept.draw is None and kept.position <= at for kept in pool)
            ):
                return
            if slot.waiting is not None:
                _settle_waiting(mirror, slot.waiting.number, _FILLED)
            value, attrs = _assumed_verdict(experiment, mirror, _COMPLETE)
            source = slot.waiting or slot.rerun
            if asked is not None:
                _finish_asked(mirror, asked._trial_id, _COMPLETE, value, attrs)
            else:
                assert source is not None  # An adaptive new draw ended the walk above.
                mirror.add_trial(
                    optuna.trial.create_trial(
                        state=_COMPLETE,
                        value=value,
                        params=dict(source.params),
                        distributions=source.distributions,
                        system_attrs=dict(source.system_attrs),
                        user_attrs={RERUN_OF_ATTR: source.number, **attrs},
                    )
                )
            continue
        match, content = _read_one(fits, read)
        if slot.waiting is not None:
            _settle_waiting(mirror, slot.waiting.number, _FILLED)
        state = _load_phase_policy_state(mirror, experiment)
        measured = _parsed_trial_outcome(content.user_attrs.get(TRIAL_OUTCOME_ATTR))
        assert measured is not None  # kept_attempts takes only attempts with an outcome.
        row = _adopted_row(phase, mirror, slot, content, asked, measured)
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
        continued = False
        if abort is not None and not match.rereads:
            # The outcome is the source study's, so it stops this one only while it stops that one.
            origin = match.owner.study if match.recorded is None else match.recorded[0]
            standing, retired = _standing_abort(
                phase, origin, _load_phase_policy_state(origin, experiment)
            )
            if standing is None or retired:
                abort, continued = None, True
        if asked is not None:
            _finish_asked(mirror, asked._trial_id, row.state, row.value, row.user_attrs)
        else:
            mirror.add_trial(row)
        # A finished attempt speaks for its draw, so the draw's others neither spend a trial nor
        # stand in for a retry.
        for taken in fits if match.measured else (match,):
            pool.remove(taken)
        if match.draw is not None:
            held.add(match.draw)
        if continued:
            _record_recovery_boundary(mirror, phase)
        yield Adopt(match, row, slot.waiting, abort, continued)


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
        nonlocal deadline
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
            record = _trial_attempt(physical, candidate.owner.phase, root)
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
            history = directory_history(
                launches,
                record.trial_dir,
                candidate.owner.rows,
                trial,
                attempts,
                attempt_id=record.attempt_id,
                baseline=baseline,
            )
            result = read_finished_attempt(
                history,
                physical,
                record,
                producing=launched,
                reading=experiment,
                gates=phase.gates,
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
        verdict = result_verdict(result, study)
        if verdict is None:
            assert result.failure_reason is not None
            lost = lost_mlflow_run(
                history,
                record,
                record.generation_id,
                reading=experiment,
                gates=phase.gates,
                current=experiment,
            )
            if lost is None:
                raise _pending_evidence_refusal({record.attempt_id: result.failure_reason})
            result = replace(result, evidence_unreadable=False, failure_reason=lost)
            verdict = ResultVerdict("failure", None, lost)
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
        if deadline is not None:
            # The row is written before the next read, so a rerun does not read it again.
            deadline = deadline._replace(finished=True)
        return row

    return read


class ReadingChanges(NamedTuple):
    """The reading settings that changed since finished trials were read; both texts are empty for none."""

    #: The changed keys.
    keys: str
    #: Each changed key with its old and new value, or :attr:`keys` when the trials were read
    #: under several earlier settings, which have no one old value.
    text: str


@dataclass
class Adoption:
    """What adoption appended to a study: rows by kind, and outcomes a re-read changed."""

    #: Numbers of the rows taken from an inherited parent's winner, which no other count includes.
    taken: list[int] = field(default_factory=list)
    rereads: int = 0
    #: Re-read trials whose outcome changed since the study that launched them read it, or ``None``
    #: when :attr:`readings` leaves out that reading, or it had a constraint the config no longer
    #: has: no study records its bound, so whether it rejected the trial is unknown.
    changed: int | None = 0
    #: Finished trainers whose recorded results stand (:attr:`_Candidate.recorded`).
    carried: int = 0
    failures: int = 0
    interrupted: int = 0
    #: Every earlier reading of the re-read trials, or, while none is re-read, the readings that
    #: recorded the carried scores.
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
        """Return the number of the phase's own kept rows appended."""
        return self.rereads + self.carried + self.failures + self.interrupted

    def count(self, step: Adopt, experiment: Experiment, phase: Phase) -> None:
        """Count one adopted row.

        :param Adopt step: The row and the attempt it came from.
        :param Experiment experiment: The config whose metric, constraints and observations
            apply to this reading.
        :param Phase phase: The phase whose gates apply to this reading.
        """
        candidate = step.candidate
        if candidate.lent:
            self.taken.append(step.row.number)
            return
        if candidate.rereads:
            if not self.rereads:
                self.readings.clear()
            self.readings.extend(candidate.readings)
            self.rereads += 1
            self._count_missing(candidate, experiment, phase)
            producer = candidate.owner.trial
            # A constraint the earlier reading never read rejected nothing under it.
            read = recorded_constraints(producer, experiment)
            earlier = experiment.model_copy(
                update={
                    "constraints": [each for each in experiment.constraints if each.name in read]
                }
            )
            if recorded_reading(candidate.owner.study) not in candidate.readings or any(
                key.startswith(CONSTRAINT_PREFIX) and value is not None
                for key, value in producer.user_attrs.items()
                if key.removeprefix(CONSTRAINT_PREFIX) not in read
            ):
                self.changed = None
            if self.changed is not None:
                self.changed += (_trial_count_state(step.row, experiment), step.row.value) != (
                    _trial_count_state(producer, earlier),
                    producer.value,
                )
        elif candidate.measured:
            self.carried += 1
            reading = candidate.recorded and recorded_reading(candidate.recorded[0])
            if reading and not self.rereads:
                self.readings.append(reading)
        elif candidate.terminal:
            self.failures += 1
        else:
            self.interrupted += 1

    def _count_missing(self, candidate: _Candidate, experiment: Experiment, phase: Phase) -> None:
        """Count a re-read that needs an artifact or value file gone with the trial directory.

        :param _Candidate candidate: The kept attempt being re-read.
        :param Experiment experiment: The config whose reading applies.
        :param Phase phase: The phase whose gates apply to this reading.
        """
        try:
            record = _trial_attempt(
                candidate.owner.trial, candidate.owner.phase, _experiment_dir(experiment)
            )
        except ProcessCleanupUncertainError:
            return
        # Only a gone directory leaves a gate untested, whether or not a later launch reused it.
        verdicts = artifact_gate_verdicts(
            record, gates=phase.gates, measurements=candidate.measurements, reused=False
        )
        if verdicts is not None and verdicts.untested:
            self.untested += 1
            for gate in verdicts.untested:
                label = f"{gate.type} {artifact_path(gate)}"
                if label not in self.untested_gates:
                    self.untested_gates.append(label)
        unread = uncopied_value_files(record, experiment)
        if unread:
            self.unread += 1
            self.unread_files.extend(path for path in unread if path not in self.unread_files)

    def reading_changes(self, reading: JsonObject) -> ReadingChanges:
        """Compare with every earlier reading of the re-read trials, else with those that recorded the carried scores.

        A goal change alone carries scores, so it is reported only when no trial was read under
        another extraction.

        :param JsonObject reading: The current reading settings.
        :return ReadingChanges: The changed keys, with their values when one earlier reading
            holds every old value. Pairing the values of several would show a config change
            nobody made.
        """
        moved = [
            _extracted_reading(each) for each in self.readings if not same_extraction(each, reading)
        ]
        current = _extracted_reading(reading) if moved else reading
        earlier: list[JsonObject] = []
        for previous in moved or self.readings:
            if previous not in earlier:
                earlier.append(previous)
        changes = [
            each for previous in earlier for each in _changed_payload_keys(previous, current)
        ]
        keys = ", ".join(sorted({path for path, _, _ in changes}))
        return ReadingChanges(keys, format_changed_keys(changes) if len(earlier) == 1 else keys)

    def changed_reading(self, reading: JsonObject) -> str:
        """Name the reading settings that changed for the adopted scores.

        :param JsonObject reading: The phase's current reading settings.
        :return str: ``reading settings changed (<keys>): ``, or empty for no changes.
        """
        changes = self.reading_changes(reading).text
        return f"reading settings changed ({changes}): " if changes else ""

    def describe(self, *, planned: bool) -> str:
        """Name the finished trials the phase reuses, which a dry run and a run both report.

        :param bool planned: Whether the rows are a dry run's plan rather than rows a run wrote.
        :return str: One clause; empty when only failed and interrupted trials were adopted,
            which the phase may train again.
        """
        parts = []
        if self.rereads:
            # The count compares with the launching study's outcomes, which a later reading replaced.
            counted = (
                not planned
                and self.changed is not None
                and all(same_extraction(each, self.readings[0]) for each in self.readings)
            )
            notes = [f"{self.changed} changed outcome"] if counted else []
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
                f"re-read {plural(self.rereads, 'finished trial')}"
                + (f" ({'; '.join(notes)})" if notes else "")
            )
        if self.carried:
            keep = "keep" if planned else "kept"
            parts.append(f"{keep} {plural(self.carried, 'finished trial')} as recorded")
        return ", ".join(parts)


def _write_adopted(
    study: optuna.Study,
    phase: Phase,
    step: Adopt,
    *,
    launch_follows: bool,
) -> None:
    """Append one adopted row to the live study, after settling the queued rerun it fills.

    Taking a kept attempt launches nothing, so a row records the abort its streak trips only
    when the next slot needs a launch.

    :param optuna.Study study: The live study.
    :param Phase phase: The phase.
    :param Adopt step: The row.
    :param bool launch_follows: Whether the slot after this row needs a launch.
    """
    _retire_partial_decision(study)
    if step.waiting is not None:
        _settle_waiting(study, step.waiting.number, _FILLED)
    study.add_trial(_with_abort(step) if launch_follows else step.row)
    if step.continued:
        _record_recovery_boundary(study, phase)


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
    """Find the study's own accepted boundary, or the newest compatible one it can replay without allocating work.

    Trials re-read under the new settings are assumed to measure. A boundary whose recorded trials then leave nothing to rank is none to replay.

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
    if finished >= _trial_target(phase, trials):
        return None
    own = accepted_partial(study, experiment, phase)
    if own is not None:
        # The study holds its accepted cohort, and trials another reading trained since fill on.
        return _PartialReplay(own, [], {}) if pool else None
    current = _load_accepted_partial_decision(study)
    if current is not None and current.trial_target >= phase.n_trials:
        return None
    present = {trial.user_attrs.get(ATTEMPT_ID_ATTR) for trial in trials}
    available = {
        item.owner.trial.user_attrs[ATTEMPT_ID_ATTR]: item for item in pool if not item.lent
    }
    lent = {canonical_json_sha256(item.content.params): item for item in pool if item.lent}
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
        # The sibling's take stays with it, and so does its failure at a configuration the parent
        # lends (:func:`_by_fit`): this study takes what the parent lends now.
        cells = {key: canonical_json_sha256(trial.params) for key, trial in admitted.items()}
        trained = {
            cells[key]
            for key, trial in admitted.items()
            if trial.state == _COMPLETE and taken_from(trial) is None
        }
        lendable = dict(lent)
        taken = {
            key: lendable.pop(cells[key], None)
            for key, trial in admitted.items()
            if taken_from(trial) is not None
            or (key in counted and cells[key] in lent and cells[key] not in trained)
        }
        required = counted - present - taken.keys()
        lends = sum(candidate is not None for candidate in taken.values())
        if (
            len(counted) != decision.finished_trials
            or finished + len(required) + lends > phase.n_trials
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
        fills = {**{attempt_id: available[attempt_id] for attempt_id in missing}, **taken}
        attempts = [fill for attempt_id in admitted if (fill := fills.get(attempt_id)) is not None]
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
        if required <= {
            item.owner.trial.user_attrs[ATTEMPT_ID_ATTR] for item in placed
        } and has_partial_result(probe, experiment, phase):
            return replay._replace(attempts=placed)
    return None


def carry_partial_decision(
    study: optuna.Study, experiment: Experiment, phase: Phase, replay: _PartialReplay
) -> bool:
    """Accept the replayed timeout boundary with this study's durable counts.

    Nothing is accepted without a result of the phase's own (:func:`phasesweep.engine.selection.has_partial_result`), as when a deadline ends a live phase, so the run trains the rest of the target.

    :param optuna.Study study: The study holding the whole accepted cohort.
    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param _PartialReplay replay: The decision whose timeout scope carries.
    :return bool: Whether the combined cohort is partial and has such a result, so its boundary was written.
    """
    trials = study.get_trials(deepcopy=False)
    finished = len(_finished_trials(trials))
    if finished >= _trial_target(phase, trials) or not has_partial_result(study, experiment, phase):
        return False
    _record_accepted_partial_decision(
        study,
        phase,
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
    """Place an accepted cohort, then fill the slots after it with other kept attempts.

    Kept attempts the cohort does not hold fill the slots after it through the ordinary walk,
    which the first slot none fills ends.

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
    _retire_partial_decision(mirror)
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
    lending: Lending | None = None,
    launched_under: EnvironmentIdentity | None,
) -> Adoption:
    """Append the kept attempts and lent results that fill the study's next slots, re-reading finished ones.

    Rows are written one at a time, each once the slot after it is known, so a stop keeps every
    row written. Before the first launch, a compatible study's accepted partial cohort is placed
    first (:func:`_replay_walk`).

    :param Experiment experiment: Current reading and budget settings.
    :param Phase phase: Phase whose target and failure policy apply.
    :param optuna.Study study: The live study, with a recorded identity.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Deadline | None deadline: The deadline a re-read stops at.
    :param str reader_generation_id: Generation that owns any tracker reader.
    :param Lending | None lending: An inherited parent's winner whose members the study can take,
        defaults to None.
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
    pool, draws = kept_attempts(experiment, phase, study, others, lending)
    # Rows past a standing abort are new work, so adoption adds them, through the ordinary walk
    # or a sibling's partial cohort alike, only once the abort is retired, as before a launch.
    abort, retired = _standing_abort(phase, study, _load_phase_policy_state(study, experiment))
    replay = (
        _partial_replay(experiment, phase, study, others, pool, draws)
        if launched_under is None and others and retired
        else None
    )
    # The recovery boundary comes before the first row past a retired abort.
    if abort is not None and replay is not None:
        _record_recovery_boundary(study, phase)
    elif pool and abort is not None:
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
            """Write and count the held adoptions once the following slot is known.

            :param bool launch_follows: Whether a new trial follows these rows.
            """
            for row in held:
                _write_adopted(study, phase, row, launch_follows=launch_follows)
                adoption.count(row, experiment, phase)
            held.clear()

        def read_after_flush(candidate: _Candidate) -> optuna.trial.FrozenTrial:
            """Read the next kept attempt after committing any held adoption.

            :param _Candidate candidate: The attempt filling the next slot.
            :raises PhaseTimeoutError: The invocation deadline stops the next read.
            :raises TrackingTargetUnavailableError: The tracker cannot supply a verdict yet.
            :return optuna.trial.FrozenTrial: The row under the current reading settings.
            """
            # The walk reads only for a slot a kept attempt fills, so the held row is followed by
            # no launch, and writing it first keeps it across a stop during this read. An
            # interrupted attempt needs no read and trips no abort, so the finished row before it
            # stays held for a launch that follows them both.
            if candidate.terminal:
                flush(False)
            return read(candidate)

        def continues() -> bool:
            """Say whether the phase trains on past these rows rather than carry a boundary.

            :return bool: Whether no replayed boundary will be accepted.
            """
            return replay is None or not has_partial_result(mirror, experiment, phase)

        steps = (
            walk(experiment, phase, mirror, pool, read_after_flush, draws=draws)
            if replay is None
            else _replay_walk(
                experiment, phase, mirror, pool, read_after_flush, draws=draws, replay=replay
            )
        )
        for step in steps:
            if isinstance(step, Launch):
                flush(continues())
            else:
                if launched_under is not None:
                    _validate_environment_cohort(
                        study,
                        phase,
                        launched_under,
                        (step.row,),
                        root=_experiment_dir(experiment),
                    )
                held.append(step)
        # The kept attempts ran out, so any slot left launches.
        flush(continues() and next_slot(mirror, experiment, phase) is not None)
    if replay is not None:
        carry_partial_decision(study, experiment, phase, replay)
    if rows := adoption.describe(planned=False):
        changed = adoption.changed_reading(reading_settings(experiment, phase))
        report.info(progress_line(experiment, phase, (), note=changed + rows, note_label=""))
    return adoption


def launch_batch(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study,
    others: Sequence[optuna.Study],
    lending: Lending | None,
) -> int:
    """Bound launches before the next slot a kept attempt or a parent's result could fill.

    Launches stop at that slot so adoption runs again; with none, the whole remaining target
    launches. A phase with undrawn cells also stops after its queued reruns and those cells, since
    retries are queued only after the last cell is drawn.

    :param Experiment experiment: Current config.
    :param Phase phase: Phase whose target applies.
    :param optuna.Study study: The study about to launch trials.
    :param Sequence[optuna.Study] others: The phase's other studies.
    :param Lending | None lending: The parent's winner whose members the study can take, if any.
    :return int: Maximum launches before checking kept attempts again.
    """
    trials = study.get_trials(deepcopy=False)
    remaining = max(0, _trial_target(phase, trials) - len(_finished_trials(trials)))
    if undrawn := _undrawn_cells(phase, trials):
        waiting = sum(trial.state == optuna.trial.TrialState.WAITING for trial in trials)
        remaining = min(remaining, waiting + undrawn)
    pool, draws = kept_attempts(experiment, phase, study, others, lending)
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
