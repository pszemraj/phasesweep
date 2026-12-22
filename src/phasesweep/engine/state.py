"""Shared engine winner models and persistence constants."""

from __future__ import annotations

import math
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass, field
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
    if not isinstance(data, Mapping):
        raise ValueError("no valid winner_source; refusing ambiguous provenance")
    if data.get("kind") != "phase_trial":
        raise ValueError("invalid winner_source kind")
    fields = {"kind", "phase", "trial_number", "generation_id", "attempt_id"}
    if set(data) != fields:
        missing = sorted(fields - set(data))
        unexpected = sorted(str(key) for key in set(data) - fields)
        raise ValueError(
            f"winner_source fields are not the current set (missing {missing}, "
            f"unexpected {unexpected})"
        )
    phase = data.get("phase")
    if not isinstance(phase, str) or not phase:
        raise ValueError("invalid winner_source phase")
    _validate_safe_name("winner_source phase", phase)
    if phase != expected_phase:
        raise ValueError(f"winner_source names phase {phase!r}, expected {expected_phase!r}")
    trial_number = data["trial_number"]
    if type(trial_number) is not int:
        raise ValueError("invalid winner_source trial_number")
    generation_id = data["generation_id"]
    attempt_id = data["attempt_id"]
    if not isinstance(generation_id, str) or not generation_id:
        raise ValueError("invalid winner_source generation_id")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError("invalid winner_source attempt_id")
    return WinnerSource(
        kind="phase_trial",
        phase=phase,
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

    results: int = 0
    reruns: int = 0
    earlier_attempt: int = 0
    winner: bool = False


@dataclass(frozen=True)
class PhaseCounts:
    """A phase's trials by recorded state when the phase ended, as the run's summary reports them.

    ``taken`` is the part of :attr:`counted` a parent's winner filled without training, whichever
    run took it, and ``earlier`` the part a previous run recorded that the phase trained, so the
    two never overlap. ``winner_dirs`` are the trial directories the winner stands on, and
    ``interrupted`` the trials still waiting for a rerun.
    """

    complete: int = 0
    infeasible: int = 0
    failed: int = 0
    interrupted: int = 0
    earlier: int = 0
    taken: int = 0
    winner_dirs: tuple[Path, ...] = ()
    reruns: InterruptedReruns = InterruptedReruns()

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
# (so a refusal can name which keys changed instead of two opaque hashes), and every search
# space the study has run under with the draw position each took effect at. One attr, so a
# crash cannot leave a fingerprint beside a payload or history it does not describe.
PHASE_IDENTITY_ATTR = "phasesweep_phase_identity"
STUDY_SCHEMA_ATTR = "phasesweep_study_schema_version"
TRIAL_TARGET_ATTR = "phasesweep_trial_target"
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
# On an interrupted rerun or failed grid-cell retry: the source's trial number,
# written in the new attempt's creation record. It takes its source's draw position. On a row
# adopted from another study of the phase it names the row of this study the adopted attempt
# reruns, never a row of the study that launched it.
RERUN_OF_ATTR = "phasesweep_rerun_of"
# On a row added ahead of its turn: the draw position it fills, which later draws skip. A child takes
# its parent's winner before its first launch, wherever its own order draws that configuration, so
# parallel launches never wait for the draw to come up.
DRAW_POSITION_ATTR = "phasesweep_draw_position"
# Durable boundary established when the operator explicitly raises n_trials
# after an abort. Outcomes through this sequence belong to the aborted attempt;
# later failures form the new recovery streak.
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
# The environment cohort key: the SHA-256 of the tracked mapping recorded under
# ``TRAINER_ENV_ATTR``, so the cohort check, winner.yaml, publication validation, the
# allocation context and the drift warning compare one string. It is a checksum of that
# mapping, not a secrecy measure. Written at allocation, so failed trials carry it too.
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
# ``True`` on an interrupted trial whose trainer exited 0 in a directory an earlier attempt
# used and left nothing to score there. Its rerun opens a fresh directory
# (:func:`phasesweep.engine.trial_dirs._rerun_directory_sources`), where nothing predates the
# attempt, so the same verdict cannot recur.
LEFT_NOTHING_TO_SCORE_ATTR = "phasesweep_left_nothing_to_score"
# ``True`` on a measured trial whose value evidence includes a file an earlier attempt of the
# trial wrote and the measured attempt did not rewrite; its reason line says so.
EARLIER_ATTEMPT_RESULT_ATTR = "phasesweep_earlier_attempt_result"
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


class SearchSpaceEntry(TypedDict):
    """One search space a phase's study ran under, from the draw position it took effect at."""

    #: The phase's ``search_space`` as its fingerprint payload holds it, key by key.
    search_space: JsonObject
    #: The first draw position drawn under this space; zero for the study's first entry.
    first_position: int


class PhaseIdentityRecord(TypedDict):
    """The identity a phase's study was bound to, under :data:`PHASE_IDENTITY_ATTR`."""

    schema_version: int
    #: SHA-256 of ``payload``.
    fingerprint: str
    #: The canonical fingerprint payload of the config the study is bound to.
    payload: JsonObject
    #: Every search space the study ran under, oldest first; the last is ``payload``'s.
    search_spaces: list[SearchSpaceEntry]


def _malformed_record(study: Study, attr: str, detail: object) -> StudySchemaMismatchError:
    """Build the refusal of a study's malformed durable record.

    :param Study study: Study holding the record.
    :param str attr: Name of the attr holding the record.
    :param object detail: The stored value, or a sentence saying what is wrong with it.
    :return StudySchemaMismatchError: The refusal.
    """
    shown = detail if isinstance(detail, str) else repr(detail)
    return StudySchemaMismatchError(
        f"Study {study.study_name!r} has a malformed {attr!r} record: {shown}."
    )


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
        if set(record) != PhaseIdentityRecord.__required_keys__:
            raise ValueError("the record's fields differ from the current format")
        fingerprint, payload, entries = (
            record["fingerprint"],
            record["payload"],
            record["search_spaces"],
        )
        if not isinstance(fingerprint, str) or not isinstance(entries, list) or not entries:
            raise ValueError("fingerprint or search_spaces is malformed")
        parsed: list[SearchSpaceEntry] = []
        for entry in entries:
            previous = parsed[-1]["first_position"] if parsed else None
            if not isinstance(entry, dict) or set(entry) != {"search_space", "first_position"}:
                raise ValueError(
                    "a search-space entry needs exactly search_space and first_position"
                )
            position = entry["first_position"]
            if type(position) is not int or (
                position != 0 if previous is None else position < previous
            ):
                raise ValueError(f"first_position {position!r} does not follow {previous!r}")
            parsed.append(
                {"search_space": json_object(entry["search_space"]), "first_position": position}
            )
        return {
            "schema_version": PHASE_IDENTITY_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "payload": json_object(payload),
            "search_spaces": parsed,
        }
    except (KeyError, ValueError) as exc:
        raise _malformed_record(study, PHASE_IDENTITY_ATTR, str(exc)) from exc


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
    if not isinstance(value, Mapping):
        raise ValueError("observed must be a mapping of observation name to value")
    observed: dict[str, float] = {}
    for name, number in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"observed name {name!r} must be a nonempty string")
        observed[name] = json_float(number, label=f"observed value for {name!r}", finite=True)
    return observed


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

    :param str study_name: Study to name if its completion order is ambiguous.
    :param Iterable[FrozenTrial] trials: Trials from that study.
    :raises StudySchemaMismatchError: Two outcomes share a completion sequence.
    :return dict[int, _ParsedTrialOutcome]: Parsed outcomes keyed by trial number.
    """
    outcomes: dict[int, _ParsedTrialOutcome] = {}
    sequences: dict[int, int] = {}
    for trial in trials:
        parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
        if parsed is None:
            continue
        other = sequences.get(parsed.sequence)
        if other is not None:
            raise StudySchemaMismatchError(
                f"In study {study_name!r}, trials {other} and {trial.number} "
                f"both use completion sequence {parsed.sequence}."
            )
        sequences[parsed.sequence] = trial.number
        outcomes[trial.number] = parsed
    return outcomes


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


#: The recorded outcomes a re-read replaces; an interruption or a fatal outcome stands as it was.
_REREAD_OUTCOMES = frozenset({"success", "failure"})


def _trainer_seconds(trial: FrozenTrial) -> float | None:
    """Return a finished trial's trainer time when its trainer exited successfully.

    :param FrozenTrial trial: The producing row, else the row holding the attempt.
    :return float | None: The trainer's seconds, or ``None`` when the trial is copied unread.
    """
    outcome = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
    if (
        trial.state.name not in {"COMPLETE", "FAIL"}
        or outcome is None
        or outcome.outcome not in _REREAD_OUTCOMES
    ):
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


def _trainer_never_started(trial: FrozenTrial, root: Path) -> bool:
    """Check whether the trial records rule out a trainer launch.

    :param FrozenTrial trial: Trial to classify.
    :param Path root: The artifact root where the tree is now, which holds the attempt records.
    :return bool: Whether allocation or supervisor setup stopped before the trainer started.
    """
    if TRIAL_DIR_ATTR not in trial.user_attrs:
        return True
    # A successful trainer can leave its process slot to a tracker worker.
    code = trial.user_attrs.get(RETURN_CODE_ATTR)
    if code == 0 or (type(code) is int and not _trial_interrupted(trial)):
        return False
    try:
        lifecycle = _trial_lifecycle(trial, root)
    except ValueError:
        return False
    if lifecycle is None:
        return False
    if lifecycle.ended_by == "not_started":
        return True
    from phasesweep.engine.attempts import _attempt_process_resolution

    directory = _trial_attempt_dir(trial, root)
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
    return _trial_interrupted(trial) and _trainer_never_started(trial, root)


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


def _finished_trials(trials: Iterable[FrozenTrial]) -> list[FrozenTrial]:
    """Return the trials that count toward ``n_trials`` whatever the bounds, in input order.

    :param Iterable[FrozenTrial] trials: Trials to filter.
    :return list[FrozenTrial]: Those in a state of :data:`FINISHED_TRIAL_STATES` and not
        interrupted.
    """
    return [
        trial
        for trial in trials
        if trial.state.name in FINISHED_TRIAL_STATES and not _trial_interrupted(trial)
    ]


def _unreplaced_attempts(trials: Iterable[FrozenTrial], *, interrupted: bool) -> list[FrozenTrial]:
    """Return the attempts no rerun names, either the interrupted ones or all the others.

    :param Iterable[FrozenTrial] trials: Every trial of one study.
    :param bool interrupted: ``True`` for the interrupted attempts that wait for a rerun,
        ``False`` for the attempts that stand for their cell.
    :return list[FrozenTrial]: Those attempts, in the order ``trials`` gives them.
    """
    trials = list(trials)
    named = {trial.user_attrs.get(RERUN_OF_ATTR) for trial in trials}
    return [
        trial
        for trial in trials
        if trial.number not in named and _trial_interrupted(trial) is interrupted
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
    results = [
        trial
        for trial in _finished_trials(by_number.values())
        if counted is None or trial.number in counted
    ]
    reruns = [
        trial
        for trial in results
        if any(
            _trial_interrupted(source) and not _trainer_never_started(source, root)
            for source in islice(_rerun_chain(by_number, trial, attempts=producers), 1, None)
        )
    ]
    return InterruptedReruns(
        results=len(results),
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


def directory_phase(trial: FrozenTrial) -> str | None:
    """Return the phase a row's recorded trial directory is under.

    A child phase can hold a row its parent trained, whose directory stays under the parent.

    :param FrozenTrial trial: A study row.
    :return str | None: The directory's phase, or ``None`` when the row records no usable one.
    """
    try:
        directory = _recorded_trial_dir(trial)
    except ValueError:
        return None
    return None if directory is None else directory.parent.name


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
        raise ValueError(
            f"its {TRIAL_DIR_ATTR!r} user attribute is missing or invalid ({stored!r})"
        )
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
