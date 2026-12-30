"""Shared engine winner models and persistence constants."""

from __future__ import annotations

import math
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from phasesweep.config.common import _validate_safe_name
from phasesweep.engine.errors import StudySchemaMismatchError
from phasesweep.formats import (
    ABORT_RECORD_SCHEMA_VERSION,
    PHASE_IDENTITY_SCHEMA_VERSION,
    STUDY_SCHEMA_VERSION,
    TRIAL_OUTCOME_SCHEMA_VERSION,
)
from phasesweep.runtime.json import (
    JsonObject,
    json_float,
    json_object,
    number_or_none,
    versioned_object,
)

if TYPE_CHECKING:
    from optuna import Study
    from optuna.trial import FrozenTrial, Trial

    from phasesweep.engine.confound import ConfoundBlock
    from phasesweep.engine.repeats import RepeatsRecord
    from phasesweep.engine.trial_dirs import ProducingAttempt
    from phasesweep.runtime.process import AttemptLifecycle

WinnerSourceKind = Literal["phase_trial"]

PublicationState = Literal["ok", "absent", "failed", "permission_denied"]
"""Verdict on a last-success pointer, including inaccessible validation evidence."""

TrialStateName = Literal["WAITING", "RUNNING", "COMPLETE", "INFEASIBLE", "FAIL", "INTERRUPTED"]
"""Name of a trial state as status, trial tables and logs report it."""

TRIAL_STATE_NAMES: tuple[TrialStateName, ...] = (
    "WAITING",
    "RUNNING",
    "COMPLETE",
    "INFEASIBLE",
    "FAIL",
    "INTERRUPTED",
)
"""Every counted trial state, in the key order status payloads use.

``INFEASIBLE`` is an Optuna ``COMPLETE`` trial that violated a constraint or the
metric's bounds, so it can never win. ``INTERRUPTED`` is an Optuna ``FAIL`` trial whose
recorded outcome is ``interrupted``; it is counted apart from ``FAIL`` and reruns.
Optuna's ``PRUNED`` is absent because the study's ``NopPruner`` never prunes and no
trainer raises ``TrialPruned``.
"""

FINISHED_TRIAL_STATES: tuple[TrialStateName, ...] = ("COMPLETE", "INFEASIBLE", "FAIL")
"""The states that count toward ``n_trials``; an interrupted trial is in none of them."""

RecoveredTrialState = Literal["FAIL", "INTERRUPTED", "EVIDENCE_PENDING"]
"""Predicted recovery state; pending successful evidence requires extraction before counting."""


@dataclass(frozen=True)
class WinnerSource:
    """Concrete trial that supplies an exposed winner."""

    kind: WinnerSourceKind
    phase: str
    trial_number: int
    generation_id: str
    attempt_id: str


def _parse_winner_source(data: object, *, expected_phase: str) -> WinnerSource:
    """Parse a ``winner.yaml`` ``winner_source`` block that must name ``expected_phase``.

    :param object data: The parsed block.
    :param str expected_phase: Phase the source must name.
    :raises ValueError: The block is malformed or names another phase.
    :return WinnerSource: The source.
    """
    fields = data if isinstance(data, Mapping) else {}
    trial_number, generation_id, attempt_id = (
        fields.get(key) for key in ("trial_number", "generation_id", "attempt_id")
    )
    if (
        set(fields) != {"kind", "phase", "trial_number", "generation_id", "attempt_id"}
        or fields["kind"] != "phase_trial"
        or fields["phase"] != expected_phase
        or type(trial_number) is not int
        or not isinstance(generation_id, str)
        or not generation_id
        or not isinstance(attempt_id, str)
        or not attempt_id
    ):
        raise ValueError("winner_source is damaged")
    _validate_safe_name(expected_phase)
    return WinnerSource(
        kind="phase_trial",
        phase=expected_phase,
        trial_number=trial_number,
        generation_id=generation_id,
        attempt_id=attempt_id,
    )


@dataclass
class Winner:
    """Phase winner with sampled params, composed overrides, metric, and retained evidence.

    The semantic phase fingerprint is verified when a resume loads skipped winners.
    Dry-run placeholders lack execution evidence and are never persisted.
    """

    trial_number: int
    params: JsonObject  # sampled params only
    effective_overrides: JsonObject  # full composed overrides (fixed + inherited + sampled)
    metric: float
    constraints: dict[str, float] = field(default_factory=dict)
    gates: list[JsonObject] = field(default_factory=list)
    completion: JsonObject = field(default_factory=dict)
    phase_fingerprint: str | None = None
    # Address of the study that selected this winner, including its reading settings.
    study_name: str | None = None
    # Highest terminal outcome sequence when this study selected the winner.
    study_outcome_sequence: int | None = None
    generation_id: str | None = None
    attempt_id: str | None = None
    # The trial directory the source attempt ran in, as ``<phase>/<name>`` relative to the
    # experiment directory, since a phase may select a trial whose directory another phase holds
    # (:func:`phasesweep.engine.paths._trial_dir_reference`).
    trial_dir: str | None = None
    source: WinnerSource | None = None
    # Frozen evidence provenance captured when the winning objective was
    # extracted: extractor config fingerprint plus source digest / frozen
    # remote summary subset.
    objective_provenance: JsonObject | None = None
    # Versioned identity of the generated input consumed by the source trial.
    # Persisted with the winner so --from-phase can verify carried evidence
    # even if the source study is no longer available.
    trainer_input: JsonObject | None = None
    # SHA-256 of the tracked name/value mapping stored on the source trial.
    trainer_env_digest: str | None = None
    # Advisory verdicts on the population the source selection ranked, frozen
    # at that selection (:mod:`phasesweep.engine.confound`). A carried winner
    # keeps them verbatim; no fingerprint reads them.
    confound: ConfoundBlock | None = None
    # Report-only values the selected trial recorded, by observation name; for
    # a repeats phase, the mean over the members that recorded each name.
    # They never enter a fingerprint or selection.
    observed: dict[str, float] = field(default_factory=dict)
    # The winning repeat group (:mod:`phasesweep.engine.repeats`): reducer,
    # spread and every member. The scalar fields above then describe the
    # group's highest-numbered member and ``metric`` is the reduced value.
    # ``None`` for a phase without repeats.
    repeats: RepeatsRecord | None = None
    # The keys of ``effective_overrides`` whose values are dry-run stand-ins:
    # a placeholder's own searched keys plus those it carries from placeholder
    # parents. Empty on every winner a run selects or loads, and never persisted.
    placeholder_keys: frozenset[str] = frozenset()
    # The facts of the edge, cost and inherited-configuration advisories this run's selection
    # logged for the winner, which the run summary repeats. Empty on a winner that was loaded,
    # replayed or selected without advisories, and never persisted.
    advisory_facts: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class InterruptedReruns:
    """How far a phase's finished results lean on reruns of interrupted trials; never saved.

    ``earlier_attempt`` counts reruns scored from a value an earlier attempt wrote, and ``winner``
    says whether the winner stands on a rerun.
    """

    reruns: int = 0
    earlier_attempt: int = 0
    winner: bool = False


@dataclass(frozen=True)
class PhaseCounts:
    """A phase's trials by recorded state when the phase ended, as the run's summary reports them.

    ``taken`` counts the part of :attr:`counted` that other phases trained, by phase, whichever
    run took it, and ``earlier`` the part a previous run recorded that the phase trained, so the
    two never overlap. ``winner_dirs`` are the trial directories the winner stands on, and
    ``interrupted`` the trials still waiting for a rerun.
    """

    complete: int = 0
    infeasible: int = 0
    failed: int = 0
    interrupted: int = 0
    earlier: int = 0
    taken: Mapping[str, int] = field(default_factory=dict)
    winner_dirs: tuple[Path, ...] = ()

    @property
    def counted(self) -> int:
        """Count the trials that count toward ``n_trials``, as the status heading does.

        :return int: Trials in a state of :data:`FINISHED_TRIAL_STATES`.
        """
        return self.complete + self.infeasible + self.failed


TRIAL_DIR_ATTR = "phasesweep_trial_dir"
GENERATION_ID_ATTR = "phasesweep_generation_id"
ATTEMPT_ID_ATTR = "phasesweep_attempt_id"
# A phase study's identity: its fingerprint, the canonical payload that fingerprint digests
# (so a refusal can name which keys changed instead of two opaque hashes), and the
# configuration a finite search draws first. One attr, so a crash cannot leave a fingerprint
# beside a payload it does not describe.
PHASE_IDENTITY_ATTR = "phasesweep_phase_identity"
STUDY_SCHEMA_ATTR = "phasesweep_study_schema_version"
# On a study, the highest target it ran under. On a trial, its launch or first borrowing target.
TRIAL_TARGET_ATTR = "phasesweep_trial_target"
# On a trial taken from an earlier study, the highest ``n_trials`` at which a later run left it
# alone, which used up the raise. Only one above its own target is recorded.
LEFT_UNDER_ATTR = "phasesweep_left_under"
# On a trial taken from another study, the IDs of the other attempts at its input that got no row of
# their own. Its study does not read them again, so no raise is spent on one.
PASSED_OVER_ATTR = "phasesweep_passed_over"
# Ordered terminal outcome used to reconstruct the failure circuit breaker
# after a restart. Every terminal trial in a current-schema study has one. The
# outcome that trips a phase abort carries that abort record under
# ``TRIAL_OUTCOME_ABORT_KEY``, so the decision is as durable as the outcome and
# a restarted orchestrator cannot reinterpret the same terminal trials as a
# completed phase. A trial whose values were measured records ``success`` with its metric,
# whatever the bounds say: the failure policy judges the values when it replays the outcomes.
TRIAL_OUTCOME_ATTR = "phasesweep_trial_outcome"
TRIAL_OUTCOME_ABORT_KEY = "abort"
# ``interrupted`` is the one label for a trial whose orchestrator stopped it before it
# could finish: a signal, a phase or run deadline, or recovery after the orchestrator died.
# The outcome's ``cause`` says which.
_TRIAL_OUTCOMES = frozenset({"success", "failure", "interrupted", "fatal"})
# On the rerun of an interrupted trial or the retry of a failed one: the source's trial number,
# written in the new attempt's creation record. It takes its source's draw position. On a row
# adopted from another study of the phase it names the row of this study the adopted attempt
# reruns, never a row of the study that launched it.
RERUN_OF_ATTR = "phasesweep_rerun_of"
# On the study that the first phase of a run under an edited config goes on in, followed by the
# config's number: by phase name, what each phase ``drew`` and which phases it ``was`` before, each
# as the number of its config and its name there.
CONFIG_ATTR = "phasesweep_config:"
# On a study, the number of the config that opened it.
OPENED_ATTR = "phasesweep_opened"
# On a row another phase name's trial filled: the phase and trial that trained it, as ``phase`` and
# ``trial``, and whether that was this phase under a ``former`` name. The row belongs to the study that took it alone: no other study adopts it, and
# nothing reads it again.
TAKEN_FROM_ATTR = "phasesweep_taken_from"
# The last completion sequence that no longer counts toward the failure limit.
# A raised n_trials or limit records it, and later failures form a new streak.
PHASE_RECOVERY_ATTR = "phasesweep_phase_recovery"
# Accepted partial-timeout decision; replay selects without allocating the remaining trials.
PHASE_DECISION_ATTR = "phasesweep_phase_decision"
GATES_ATTR = "phasesweep_gates"
# JSON-encoded frozen objective evidence provenance; written when metric
# extraction succeeds.
OBJECTIVE_PROVENANCE_ATTR = "phasesweep_objective_provenance"
# Versioned identity of the exact generated input consumed by the trainer.
# The record stores only format, trial-relative filename, byte length, and
# SHA-256; the generated file itself remains the evidence.
TRAINER_INPUT_ATTR = "phasesweep_trainer_input"
# The SHA-256 of the tracked mapping recorded under ``TRAINER_ENV_ATTR``, for winner.yaml,
# publication validation and the inherited advisory. It is a checksum, not a secrecy measure.
# Written at allocation, so failed trials carry it too.
TRAINER_ENV_DIGEST_ATTR = "phasesweep_trainer_env_digest"
# The tracked trainer environment in plain text, as a name -> value mapping: only what the
# config names, that is the ``inherit_env`` list names, the ``env`` entries and the keys
# PhaseSweep composes from config, without the pass-through names (built-in ``TMPDIR`` and
# ``execution.passthrough_env``). The base inherited names are left out unless listed. It lets
# a cohort refusal show both values of a differing variable. Ledger provenance only:
# trials.csv and every other export leave it out.
TRAINER_ENV_ATTR = "phasesweep_trainer_env"
# The trainer code a trial launched under (``engine.code_state.CodeState``): the git commit of
# the work tree holding the trainer's working directory and digests of its files and of the
# uncommitted changes to them. Absent outside a git work tree or when git failed.
CODE_STATE_ATTR = "phasesweep_code_state"
RETURN_CODE_ATTR = "phasesweep_return_code"
DURATION_ATTR = "phasesweep_duration_s"
OVERRIDES_ATTR = "phasesweep_overrides"
CLEANUP_CONFIRMED_ATTR = "phasesweep_cleanup_confirmed"
CLEANUP_RECOVERED_TRIALS_ATTR = "phasesweep_cleanup_recovered_trials"
FAILURE_REASON_ATTR = "phasesweep_failure_reason"
# ``True`` on a trial whose trainer exited 0 in a directory an earlier attempt used and left
# nothing to score there: interrupted once the study has measured a trial, failed before
# (:func:`phasesweep.engine.trial.result_verdict`), and owed a rerun either way once it has
# (:func:`_released_trials`). Its rerun or retry opens a fresh directory
# (:func:`phasesweep.engine.trial_dirs._rerun_directory_sources`), where nothing predates the
# attempt, so the same verdict cannot recur.
LEFT_NOTHING_TO_SCORE_ATTR = "phasesweep_left_nothing_to_score"
# ``True`` on a trial of an earlier study that finished and only keeps the slot it spent, since
# another attempt with its values counts. It fails unread and is no failure of its trainer.
SPENT_ONLY_ATTR = "phasesweep_spent_only"
# ``True`` on a measured trial whose value evidence includes a file or captured stream an earlier
# attempt of the trial wrote; its reason line says so.
EARLIER_ATTEMPT_RESULT_ATTR = "phasesweep_earlier_attempt_result"
# ``True`` on a row that stands for a result no run has, only ever in an in-memory projection.
ASSUMED_ATTR = "phasesweep_assumed"
# How the metric extractor names itself in a failed trial's reason: ``<label>: <cause>`` when
# the objective could not be read. The producer and the remedy that recognizes the reason
# share this one string.
METRIC_EXTRACTOR_LABEL = "metric extractor"
# Study-level binding from a persistent study to the one artifact root it
# publishes into: the resolved ``<workdir>/<experiment>`` namespace as a string.
# ``workdir`` stays outside semantic fingerprints, so this binding refuses a
# second divergent publication root. It is claimed only on first contact; an
# existing binding remains authoritative.
ARTIFACT_ROOT_ATTR = "phasesweep_artifact_root_v1"
CONSTRAINT_PREFIX = "constraint:"


def _study_schema_supported(version: object, has_trials: bool) -> bool:
    """Accept the current integer stamp or an empty, unmarked allocation.

    :param object version: Decoded study schema attr, or None when absent.
    :param bool has_trials: Whether the study contains any trials.
    :return bool: Whether the study's schema is supported.
    """
    return (type(version) is int and version == STUDY_SCHEMA_VERSION) or (
        version is None and not has_trials
    )


class PhaseIdentityRecord(TypedDict):
    """The identity a phase's study was bound to, under :data:`PHASE_IDENTITY_ATTR`."""

    schema_version: int
    #: SHA-256 of ``payload``.
    fingerprint: str
    #: The canonical fingerprint payload of the config the study is bound to.
    payload: JsonObject
    #: The configuration a finite search draws first: the one the phase inherits, or ``None``.
    start: JsonObject | None


def _malformed_record(study: Study, attr: str) -> StudySchemaMismatchError:
    """Build the refusal of a study's damaged durable record.

    :param Study study: Study holding the record.
    :param str attr: Name of the attr holding the record.
    :return StudySchemaMismatchError: The refusal.
    """
    return StudySchemaMismatchError(f"Study {study.study_name!r} has a damaged {attr!r} record.")


def _recorded_identity(study: Study) -> PhaseIdentityRecord | None:
    """Read the identity a phase's study was bound to.

    :param Study study: A phase's study, live or a read-only snapshot.
    :raises StudySchemaMismatchError: The recorded identity is malformed.
    :return PhaseIdentityRecord | None: The record, or None when the study has none yet.
    """
    value = study.user_attrs.get(PHASE_IDENTITY_ATTR)
    if value is None:
        return None
    try:
        record = versioned_object(value, record="the record", version=PHASE_IDENTITY_SCHEMA_VERSION)
        fingerprint, start = record.get("fingerprint"), record.get("start")
        if set(record) != PhaseIdentityRecord.__required_keys__ or not isinstance(fingerprint, str):
            raise ValueError
        return {
            "schema_version": PHASE_IDENTITY_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "payload": json_object(record["payload"]),
            "start": None if start is None else json_object(start),
        }
    except ValueError as exc:
        raise _malformed_record(study, PHASE_IDENTITY_ATTR) from exc


def constraint_attr(name: str) -> str:
    """Return the persisted user-attr key for a constraint value.

    :return str: ``constraint:`` key for ``name``.
    """
    return f"{CONSTRAINT_PREFIX}{name}"


OBSERVED_PREFIX = "observed:"


def observed_attr(name: str) -> str:
    """Return the persisted user-attr key for a report-only observed value.

    :return str: ``observed:`` key for ``name``.
    """
    return f"{OBSERVED_PREFIX}{name}"


def _validate_observed_block(value: object) -> dict[str, float]:
    """Check a winner's ``observed`` mapping: nonempty string names to finite numbers.

    :param object value: The decoded ``observed`` field of a winner payload.
    :raises ValueError: The value is not a mapping, a name is not a nonempty string,
        or a value is not a finite number.
    :return dict[str, float]: The mapping with every value as a float.
    """
    if not isinstance(value, Mapping) or not all(isinstance(name, str) and name for name in value):
        raise ValueError("observed values are damaged")
    return {
        name: json_float(number, label=f"observed value for {name!r}", finite=True)
        for name, number in value.items()
    }


@dataclass(frozen=True)
class _ParsedTrialOutcome:
    """Validated durable terminal-outcome fields for one trial."""

    sequence: int
    outcome: str
    metric: float | None
    cause: str | None
    policy: str | None
    abort: JsonObject | None
    """The phase abort this outcome tripped, recorded with the outcome itself."""


def _trial_outcome_payload(
    sequence: int,
    outcome: str,
    *,
    metric: float | None = None,
    cause: str | None = None,
    policy: str | None = None,
    abort: JsonObject | None = None,
) -> JsonObject:
    """Serialize one ordered outcome and its optional diagnostics and abort.

    :param int sequence: Completion sequence assigned under the outcome lock.
    :param str outcome: Terminal outcome category.
    :param float | None metric: Measured scalar to tell Optuna, set exactly on a ``success``.
    :param str | None cause: Failure explanation when present.
    :param str | None policy: Fatal policy when present.
    :param JsonObject | None abort: Phase abort tripped by this outcome.
    :return JsonObject: Current-format outcome ready for the trial user attribute.
    """
    payload: JsonObject = {
        "schema_version": TRIAL_OUTCOME_SCHEMA_VERSION,
        "sequence": sequence,
        "outcome": outcome,
    }
    if metric is not None:
        payload["metric"] = metric
    if cause is not None:
        payload["cause"] = cause
    if policy is not None:
        payload["policy"] = policy
    if abort is not None:
        payload[TRIAL_OUTCOME_ABORT_KEY] = abort
    return payload


def _parsed_trial_outcome(value: object) -> _ParsedTrialOutcome | None:
    """Return the ordered outcome fields when a trial attr is well formed.

    :param object value: Raw ``TRIAL_OUTCOME_ATTR`` user-attr value to validate.
    :return _ParsedTrialOutcome | None: The outcome, or ``None`` when the payload is malformed.
    """
    try:
        record = versioned_object(value, record="the outcome", version=TRIAL_OUTCOME_SCHEMA_VERSION)
        abort = record.get(TRIAL_OUTCOME_ABORT_KEY)
        abort_record = (
            None
            if abort is None
            else versioned_object(abort, record="the abort", version=ABORT_RECORD_SCHEMA_VERSION)
        )
    except ValueError:
        return None
    sequence = record.get("sequence")
    outcome = record.get("outcome")
    metric = record.get("metric")
    cause = record.get("cause")
    policy = record.get("policy")
    if (
        type(sequence) is not int
        or sequence < 1
        or not isinstance(outcome, str)
        or outcome not in _TRIAL_OUTCOMES
        or (outcome == "success") != (metric is not None)
        or not isinstance(cause, str | None)
        or (
            policy is not None and (outcome != "fatal" or not isinstance(policy, str) or not policy)
        )
        or (
            abort_record is not None
            and (
                outcome == "interrupted"
                or type(abort_record.get("completion_sequence")) is not int
                or abort_record["completion_sequence"] != sequence
                or type(trial_target := abort_record.get("trial_target")) is not int
                or trial_target < 1
                or not isinstance(abort_policy := abort_record.get("policy"), str)
                or not abort_policy
                or not isinstance(abort_cause := abort_record.get("cause"), str)
                or not abort_cause
            )
        )
    ):
        return None
    number = number_or_none(metric)
    if metric is not None and (number is None or not math.isfinite(number)):
        return None
    return _ParsedTrialOutcome(
        sequence=sequence,
        outcome=outcome,
        metric=number,
        cause=cause,
        policy=policy,
        abort=abort_record,
    )


def _unique_trial_outcomes(
    study_name: str, trials: Iterable[FrozenTrial]
) -> dict[int, _ParsedTrialOutcome]:
    """Read valid outcomes and reject duplicate completion sequences.

    :param str study_name: The study, for the refusal.
    :param Iterable[FrozenTrial] trials: Trials from that study.
    :raises StudySchemaMismatchError: Two outcomes share a completion sequence.
    :return dict[int, _ParsedTrialOutcome]: Parsed outcomes keyed by trial number.
    """
    outcomes: dict[int, _ParsedTrialOutcome] = {}
    sequences: set[int] = set()
    for trial in trials:
        parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
        if parsed is None:
            continue
        if parsed.sequence in sequences:
            raise StudySchemaMismatchError(
                f"Study {study_name!r} holds records this PhaseSweep cannot use."
            )
        sequences.add(parsed.sequence)
        outcomes[trial.number] = parsed
    return outcomes


#: How the reason of a trial begins whose result went with its MLflow run, so no changed setting reads it.
LOST_RUN_REASON_PREFIX = "its result was in MLflow run "


def _failure_reason_starts(trial: FrozenTrial | Trial, prefix: str) -> bool:
    """Say whether a trial's recorded failure reason starts with a prefix.

    :param FrozenTrial | Trial trial: Trial to read.
    :param str prefix: Such as ``TIMEOUT_REASON_PREFIX`` or ``f"{METRIC_EXTRACTOR_LABEL}: "``.
    :return bool: Whether it does.
    """
    reason = trial.user_attrs.get(FAILURE_REASON_ATTR)
    return isinstance(reason, str) and reason.startswith(prefix)


def _completed_trainer_duration(
    trial: FrozenTrial | Trial,
    lifecycle: AttemptLifecycle | None,
    *,
    rechecking_evidence: bool = False,
) -> float | None:
    """Return a trainer's duration when it exited 0, from the ledger or its own lifecycle record.

    :param FrozenTrial | Trial trial: Trial carrying trainer exit attributes, when committed.
    :param AttemptLifecycle | None lifecycle: The attempt's lifecycle record, or None.
    :param bool rechecking_evidence: Count a trainer whose extraction failed, but not one its
        per-trial timeout stopped.
    :return float | None: The duration, or None when exit evidence is incomplete or invalid.
    """
    from phasesweep.runtime.process import TIMEOUT_REASON_PREFIX

    if FAILURE_REASON_ATTR in trial.user_attrs and (
        not rechecking_evidence or _failure_reason_starts(trial, TIMEOUT_REASON_PREFIX)
    ):
        return None
    record = lifecycle if lifecycle is not None and lifecycle.ended_by == "trainer" else None
    return_code = trial.user_attrs.get(
        RETURN_CODE_ATTR, None if record is None else record.return_code
    )
    duration = trial.user_attrs.get(
        DURATION_ATTR, None if record is None else record.duration_seconds
    )
    if type(return_code) is not int or return_code != 0:
        return None
    seconds = number_or_none(duration, nonnegative=True)
    return None if seconds is None else float(seconds)


def _trainer_ended(trial: FrozenTrial) -> bool:
    """Say whether a finished trial's trainer ended on its own, so that a re-read may replace its outcome. A trainer that left nothing to score did, also where the trial counts as interrupted.

    :param FrozenTrial trial: The producing row, else the row holding the attempt.
    :return bool: Whether it did. An interruption or a fatal outcome stands as it was.
    """
    outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    if trial.state.name not in {"COMPLETE", "FAIL"} or outcome is None:
        return False
    return (
        outcome.outcome in {"success", "failure"}
        or trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True
    )


def _trainer_seconds(trial: FrozenTrial) -> float | None:
    """Return a finished trial's trainer time when its trainer exited successfully.

    :param FrozenTrial trial: The producing row, else the row holding the attempt.
    :return float | None: The trainer's seconds, or ``None`` when the trial is copied unread.
    """
    if not _trainer_ended(trial):
        return None
    return _completed_trainer_duration(trial, None, rechecking_evidence=True)


def _trial_lifecycle(trial: FrozenTrial | Trial, root: Path) -> AttemptLifecycle | None:
    """Read the attempt lifecycle record in the directory a trial recorded for its attempt.

    :param FrozenTrial | Trial trial: Trial whose directory and attempt id attributes name the record.
    :param Path root: The artifact root where the tree is now.
    :raises ValueError: The trial directory or the record is malformed, or the record belongs
        to another attempt.
    :return AttemptLifecycle | None: The record, or ``None`` when there is none to read.
    """
    from phasesweep.runtime.process import read_attempt_lifecycle

    directory = _trial_attempt_dir(trial, root)
    attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
    if directory is None or not isinstance(attempt_id, str):
        return None
    return read_attempt_lifecycle(directory, expected_attempt_id=attempt_id)


def _trial_attempt_dir(trial: FrozenTrial | Trial, root: Path) -> Path | None:
    """Return the records directory of the attempt a trial recorded, beside its trial directory.

    :param FrozenTrial | Trial trial: Trial whose directory and attempt id attributes name it.
    :param Path root: The artifact root where the tree is now.
    :raises ValueError: The recorded trial directory is malformed.
    :return Path | None: The attempt directory, or ``None`` when either attribute is missing.
    """
    from phasesweep.engine.paths import _attempt_dir

    directory = _recorded_trial_dir(trial, root)
    attempt_id = trial.user_attrs.get(ATTEMPT_ID_ATTR)
    if directory is None or not isinstance(attempt_id, str) or not attempt_id:
        return None
    return _attempt_dir(directory.parent, attempt_id)


def _trial_interrupted(trial: FrozenTrial) -> bool:
    """Return whether a finished trial was interrupted rather than measured.

    :param FrozenTrial trial: Trial to classify.
    :return bool: Whether the trial is finished and its recorded outcome is ``interrupted``.
    """
    if not trial.state.is_finished():
        return False
    parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    return parsed is not None and parsed.outcome == "interrupted"


@dataclass(frozen=True)
class TrainerLaunch:
    """One observation of a trial's launch for a recovery or checkpoint decision.

    The supervisor can still be writing. Read at most once for this decision and
    construct a fresh observation on the next pass.
    """

    trial: FrozenTrial
    root: Path

    @cached_property
    def _lifecycle(self) -> AttemptLifecycle | None:
        """Missing or unreadable evidence proves neither a withheld launch nor an exit."""
        try:
            return _trial_lifecycle(self.trial, self.root)
        except ValueError:
            return None

    @property
    def exited(self) -> bool:
        """Whether the trainer is known to have stopped writing files."""
        return self._lifecycle is not None and self._lifecycle.state == "exited"

    @cached_property
    def never_started(self) -> bool:
        """Whether allocation or supervisor setup stopped before the trainer started."""
        if TRIAL_DIR_ATTR not in self.trial.user_attrs:
            return True
        # A successful trainer can leave its process slot to a tracker worker.
        code = self.trial.user_attrs.get(RETURN_CODE_ATTR)
        if code == 0 or (type(code) is int and not _trial_interrupted(self.trial)):
            return False
        lifecycle = self._lifecycle
        if lifecycle is None:
            return False
        if lifecycle.ended_by == "not_started":
            return True
        from phasesweep.engine.attempts import _attempt_process_resolution

        directory = _trial_attempt_dir(self.trial, self.root)
        return directory is not None and _attempt_process_resolution(directory, lifecycle) in {
            "allocated",
            "payload_withheld",
        }


def _stopped_before_launch(trial: FrozenTrial, root: Path) -> bool:
    """Identify interrupted draws whose replacement has no trainer to rerun.

    :param FrozenTrial trial: Trial to classify.
    :param Path root: The artifact root where the tree is now.
    :return bool: Whether the interrupted trial trained nothing.
    """
    return _trial_interrupted(trial) and TrainerLaunch(trial, root).never_started


def _rerun_source(trials: Mapping[int, FrozenTrial], trial: FrozenTrial, root: Path) -> int | None:
    """Return the trial a trial reruns as reports name it, past sources that never launched.

    The rerun link still decides the draw position and the slot; only the name skips a source
    stopped before launch, for the nearest earlier link that launched.

    :param Mapping[int, FrozenTrial] trials: The trial's study rows by number.
    :param FrozenTrial trial: Trial whose rerun link is read.
    :param Path root: The artifact root where the tree is now.
    :return int | None: That trial's number, or ``None`` when no launched trial precedes it.
    """
    number, source = trial.number, trial.user_attrs.get(RERUN_OF_ATTR)
    while (
        type(source) is int
        and source < number
        and (row := trials.get(source)) is not None
        and _stopped_before_launch(row, root)
    ):
        number, source = source, row.user_attrs.get(RERUN_OF_ATTR)
    return source if type(source) is int else None


def _released_trials(trials: Iterable[FrozenTrial]) -> set[int]:
    """Return the finished trials that spend no slot of ``n_trials`` and are owed a rerun.

    A rerun that left nothing to score before the study measured a trial failed because the
    settings might have been the cause. The first measurement shows that they were not.

    :param Iterable[FrozenTrial] trials: Every trial of one study.
    :return set[int]: The interrupted trials and, in a study with a measurement, those failures.
    """
    trials = list(trials)
    measured = any(trial.state.name == "COMPLETE" for trial in trials)
    return {
        trial.number
        for trial in trials
        if _trial_interrupted(trial)
        or (
            measured
            and trial.state.name == "FAIL"
            and trial.user_attrs.get(LEFT_NOTHING_TO_SCORE_ATTR) is True
        )
    }


def _finished_trials(trials: Iterable[FrozenTrial]) -> list[FrozenTrial]:
    """Return the trials that count toward ``n_trials`` whatever the bounds, in input order.

    :param Iterable[FrozenTrial] trials: Trials to filter.
    :return list[FrozenTrial]: Those in a state of :data:`FINISHED_TRIAL_STATES` and not in
        :func:`_released_trials`.
    """
    trials = list(trials)
    released = _released_trials(trials)
    return [
        trial
        for trial in trials
        if trial.state.name in FINISHED_TRIAL_STATES and trial.number not in released
    ]


def _unreplaced_attempts(trials: Iterable[FrozenTrial], *, interrupted: bool) -> list[FrozenTrial]:
    """Return the attempts no rerun names, either the :func:`_released_trials` or all the others.

    :param Iterable[FrozenTrial] trials: Every trial of one study.
    :param bool interrupted: ``True`` for the attempts that wait for a rerun, ``False`` for the
        attempts that stand for their cell.
    :return list[FrozenTrial]: Those attempts, in the order ``trials`` gives them.
    """
    trials = list(trials)
    named = {trial.user_attrs.get(RERUN_OF_ATTR) for trial in trials}
    released = _released_trials(trials)
    return [
        trial
        for trial in trials
        if trial.number not in named and (trial.number in released) is interrupted
    ]


def _interrupted_reruns(
    trials: Iterable[FrozenTrial],
    standing: Mapping[int, str | None] | None = None,
    *,
    producers: Mapping[str, ProducingAttempt],
    root: Path,
    counted: Container[int] | None = None,
) -> InterruptedReruns:
    """Count a phase's results whose rerun chain reaches an interrupted attempt that launched.

    :param Iterable[FrozenTrial] trials: Every trial of one study.
    :param Mapping[int, str | None] | None standing: The winner's trials, or ``None`` where the
        caller has no winner, defaults to None.
    :param Mapping[str, ProducingAttempt] producers: The phase's launching rows by attempt ID,
        from the same capture as ``trials``.
    :param Path root: The artifact root where the tree is now.
    :param Container[int] | None counted: The trial numbers to count, defaults to every result.
    :raises ProcessCleanupUncertainError: A rerun link does not name an earlier trial.
    :return InterruptedReruns: The counts, all zero for a phase no interruption touched.
    """
    from phasesweep.engine.trial_dirs import _rerun_chain

    by_number = {trial.number: trial for trial in trials}
    reruns = [
        trial
        for trial in _finished_trials(by_number.values())
        if (counted is None or trial.number in counted)
        and any(
            _trial_interrupted(source) and not TrainerLaunch(source, root).never_started
            for source in islice(_rerun_chain(by_number, trial, attempts=producers), 1, None)
        )
    ]
    return InterruptedReruns(
        reruns=len(reruns),
        earlier_attempt=sum(
            1 for trial in reruns if trial.user_attrs.get(EARLIER_ATTEMPT_RESULT_ATTR) is True
        ),
        winner=standing is not None
        and any(_stands_under_winner(trial, standing) for trial in reruns),
    )


def _winning_trials(
    trial_number: int, attempt_id: str | None, repeats: RepeatsRecord | None
) -> dict[int, str | None]:
    """Map the trial numbers a phase winner stands on, every repeats member, to their attempts.

    :param int trial_number: The winner's trial number.
    :param str | None attempt_id: That trial's attempt, or ``None`` where only the number is known.
    :param RepeatsRecord | None repeats: The winner's repeats block, if its phase has repeats.
    :return dict[int, str | None]: The attempt id to require by trial number.
    """
    if repeats is None:
        return {trial_number: attempt_id}
    return {member["trial_number"]: member["attempt_id"] for member in repeats["members"]}


def _stands_under_winner(trial: FrozenTrial, standing: Mapping[int, str | None]) -> bool:
    """Say whether a trial is one a phase winner stands on, the attempt included.

    :param FrozenTrial trial: Trial to test.
    :param Mapping[int, str | None] standing: The winner's trials by number, each with the
        attempt id the trial must carry, ``None`` where only the number is known.
    :return bool: ``True`` when the number is listed and any attempt id recorded for it matches.
    """
    if trial.number not in standing:
        return False
    attempt = standing[trial.number]
    return attempt is None or trial.user_attrs.get(ATTEMPT_ID_ATTR) == attempt


def _recorded_trial_dir(trial: FrozenTrial | Trial, root: Path | None = None) -> Path | None:
    """Return the trial directory a trial recorded when it launched, if it recorded one.

    :param FrozenTrial | Trial trial: Trial to read.
    :param Path | None root: The artifact root where the tree is now, which every caller that
        opens the directory passes (:func:`_required_trial_dir`), defaults to None.
    :raises ValueError: The attribute is present but malformed.
    :return Path | None: The directory, or ``None`` when the attribute is absent.
    """
    if TRIAL_DIR_ATTR not in trial.user_attrs:
        return None
    return _required_trial_dir(trial, root)


def _required_trial_dir(trial: FrozenTrial | Trial, root: Path | None = None) -> Path:
    """Return the trial directory a trial recorded when it launched.

    The record is the absolute ``<root>/<phase>/<name>`` of its launch. The tree may have moved
    since, so a caller that opens the directory passes the root where the tree is now; without
    one only the recorded path's name and phase are meaningful.

    :param FrozenTrial | Trial trial: Trial to read.
    :param Path | None root: The artifact root where the tree is now, defaults to None.
    :raises ValueError: The attribute is absent, or not a non-empty absolute path string.
    :return Path: The directory, under ``root`` when it is given.
    """
    stored = trial.user_attrs.get(TRIAL_DIR_ATTR)
    if not isinstance(stored, str) or not stored or not Path(stored).is_absolute():
        raise ValueError("its trial directory record is damaged")
    recorded = Path(stored)
    return recorded if root is None else root / recorded.parent.name / recorded.name


# Configuration and reproducibility files frozen into every generation namespace at claim time.
GENERATION_CONFIG_SNAPSHOT_FILENAME = "config.snapshot.yaml"
GENERATION_REPRODUCIBILITY_FILENAME = "reproducibility.json"

WINNER_FILENAME = "winner.yaml"
# Manifest kinds that name a file in the generation namespace root rather than
# a phase. Their entries carry ``path`` instead of ``phase``; both are required
# in every current-format generation.
_GENERATION_FILE_FILENAMES = {
    "config_snapshot": GENERATION_CONFIG_SNAPSHOT_FILENAME,
    "reproducibility": GENERATION_REPRODUCIBILITY_FILENAME,
}
