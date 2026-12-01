"""Read-only status, winners, and trial tables for engine and MCP callers."""

from __future__ import annotations

import logging
import math
import statistics
import typing
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from stat import S_ISDIR, S_ISREG
from typing import Literal, TypeAlias

import optuna

from phasesweep.config.common import SAFE_NAME_PATTERN, _validate_safe_name
from phasesweep.config.models import Experiment, Phase, _metric_semantics_payload
from phasesweep.engine.artifact_roots import _artifact_path_mode
from phasesweep.engine.artifacts import read_yaml_or_none
from phasesweep.engine.bounds import trial_reason
from phasesweep.engine.confound import (
    _confound_summary,
    _validate_confound_block,
)
from phasesweep.engine.errors import (
    PublicationAccessError,
    PublicationIntegrityError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.fingerprints import (
    _experiment_semantic_fingerprint,
    _recorded_config_matches,
    addressed_study_names,
)
from phasesweep.engine.growth import recorded_growth
from phasesweep.engine.ledger import (
    ValidatedLedger,
    log_storage_read_failure,
    phase_trial_stats,
    read_every_phase_study,
    read_trial_stats,
    resolved_ledger_path,
    validate_ledger,
)
from phasesweep.engine.optuna import (
    _finished_trial_count,
    _PhaseTrialStats,
    _published_phase_trial_refs,
    _trial_count_state,
    _trial_run_state,
    _TrialRef,
    study_named,
)
from phasesweep.engine.paths import (
    _artifact_root_binding_path,
    _experiment_dir,
    _generation_dir,
    _generation_path,
    _generation_summary_path,
    _generation_winner_path,
)
from phasesweep.engine.preview import replay_study_names
from phasesweep.engine.provenance import _load_generation_experiment
from phasesweep.engine.publication import PublicationPointer, _resolve_publication_pointer
from phasesweep.engine.publication_validation import (
    ValidatedWinner,
    _parse_phase_plan,
    _read_summary,
)
from phasesweep.engine.repeats import (
    RankedGroup,
    ReduceName,
    RepeatsRecord,
    RepeatsSummary,
    TieGroupComparison,
    _validate_repeats_block,
    group_labels_for,
    ranked_group,
    repeat_axis,
    standing_repeat_attempts,
    tie_group_comparisons,
)
from phasesweep.engine.reread import PendingRereadNotice
from phasesweep.engine.selection import (
    _cost_advisory,
    _edge_advisory,
    _rank_groups,
)
from phasesweep.engine.state import (
    DURATION_ATTR,
    FINISHED_TRIAL_STATES,
    OBSERVED_PREFIX,
    RERUN_OF_ATTR,
    TRIAL_STATE_NAMES,
    InterruptedReruns,
    PublicationState,
    Winner,
    WinnerSource,
    _interrupted_reruns,
    _parse_winner_source,
    _recorded_identity,
    _recorded_trial_dir,
    _stands_under_winner,
    _unreplaced_attempts,
    _validate_observed_block,
    _winning_trials,
)
from phasesweep.engine.status_refusals import (
    PhaseRefusal,
    _pending_study_notices,
    _phase_refusals,
)
from phasesweep.engine.trial_dirs import (
    producing_attempts,
    reused_checkpoint_warnings,
)
from phasesweep.errors import (
    OperatorAction,
)
from phasesweep.evidence.models import EXTRACTOR_KINDS
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    float_or_none,
    json_object,
    json_required,
)

log = logging.getLogger(__name__)

ResultContext: TypeAlias = Literal["represented_generation", "current_config"]
"""Whether a result payload's labels come from the generation's summary or the current config."""

CostAdvisoryStatus: TypeAlias = Literal[
    "not_configured", "unavailable", "no_cheaper_configuration", "available"
]

EdgeAdvisoryStatus: TypeAlias = Literal["unavailable", "not_at_edge", "available"]
"""Whether the edge advisory could be checked, and whether it found a parameter at an edge."""


class EngineStatus(typing.TypedDict):
    """Path-free status facts for one experiment."""

    experiment: typing.NotRequired[str]
    current_generation_id: str | None
    published_generation_id: str | None
    represented_generation_id: str | None
    is_published: bool
    publication_integrity: PublicationState | Literal["unknown"]
    publication_error: typing.NotRequired[str | None]
    result_context: ResultContext
    published_config_matches_current: bool | None
    result_phase_plan: list[str]
    metric: JsonObject
    phases: list[JsonObject]
    summary_present: bool
    tracking_delivery: typing.NotRequired[dict[str, int]]


@dataclass(frozen=True)
class PhaseWinnerView:
    """Trusted phase winner facts."""

    phase: str
    trial_number: int
    metric: float
    params: JsonObject
    effective_overrides: JsonObject
    gates_passed: bool | None  # None when the phase declared no gates
    incomplete: bool  # True when a wallclock timeout produced a partial winner
    source: WinnerSource | None = None
    study_name: str | None = None
    # Path-free projection of the winner's confound block.
    confound: dict[str, object] | None = None
    observed: dict[str, float] = field(default_factory=dict)
    # Never carries the repeat key or values.
    repeats: RepeatsSummary | None = None
    repeats_detail: RepeatsRecord | None = None
    checkpoint_warnings: tuple[str, ...] = ()
    generation_id: str | None = None
    is_published: bool = False
    config_matches_current: bool | None = None
    cost_advisory: str | None = None
    cost_advisory_status: CostAdvisoryStatus = "not_configured"
    tie_groups: list[TieGroupComparison] | None = None
    edge_advisory: str | None = None
    edge_advisory_status: EdgeAdvisoryStatus = "unavailable"
    reruns: InterruptedReruns = InterruptedReruns()


def _phase_status_payloads(
    experiment: Experiment,
    *,
    phase_stats: Mapping[str, _PhaseTrialStats],
    trial_scope_generation_id: str | None,
    published_trials: Mapping[str, _TrialRef | None],
    winners_present: set[str],
    pending: Mapping[str, PhaseRefusal],
) -> list[JsonObject]:
    """Build path-free per-phase status from one trial and publication capture.

    :param Experiment experiment: Experiment whose phases are reported.
    :param Mapping[str, _PhaseTrialStats] phase_stats: Trial statistics by phase name.
    :param str | None trial_scope_generation_id: Generation whose counts are reported.
    :param Mapping[str, _TrialRef | None] published_trials: Published trial identities by phase.
    :param set[str] winners_present: Phases whose winner the represented generation holds.
    :param Mapping[str, PhaseRefusal] pending: Pending re-read or refusal notices by phase.
    :return list[JsonObject]: One status payload per phase in declaration order.
    """
    phases: list[JsonObject] = []
    for phase in experiment.phases:
        stats = phase_stats[phase.name]
        counts: JsonObject = dict(stats.counts)
        generation_counts: JsonObject = (
            dict(stats.generation_counts.get(trial_scope_generation_id, {}))
            if trial_scope_generation_id
            else {}
        )
        notice = pending.get(phase.name)
        payload: JsonObject = {
            "trials": counts,
            "n_trials": phase.n_trials,
            "generation_trials": generation_counts,
            "trial_data_available": stats.available,
            "published_study_unavailable": (
                phase.name in published_trials and not stats.published_trial_available
            ),
            "phase": phase.name,
            "interrupted_reruns": stats.reruns.reruns,
            "interrupted_reruns_earlier_attempt": stats.reruns.earlier_attempt,
            "winner_present": phase.name in winners_present,
            "running_attempts": (
                None
                if stats.running_attempts is None
                else [
                    {
                        "trial_number": attempt.trial_number,
                        "generation_id": attempt.generation_id,
                        "attempt_id": attempt.attempt_id,
                        "recovers_as": attempt.recovers_as,
                    }
                    for attempt in stats.running_attempts
                ]
            ),
            "reread_pending": (
                {"statement": notice.statement, "finished_trials": notice.finished_trials}
                if isinstance(notice, PendingRereadNotice)
                else None
            ),
        }
        phases.append(payload)
    return phases


def _recorded_winner(winner: object, phase_name: str) -> Winner | None:
    """Read a winner file's payload, or the publication's validated winner, as a winner.

    :param object winner: A decoded winner file, or a :class:`ValidatedWinner`.
    :param str phase_name: Phase the winner is exposed under.
    :return Winner | None: The winner, or ``None`` when the payload is malformed.
    """
    if isinstance(winner, ValidatedWinner):
        validated: ValidatedWinner | None = winner
        data = winner.payload
    elif isinstance(winner, Mapping):
        validated = None
        data = winner
    else:
        return None
    try:
        # Read the metric under its recorded name, even if the current config renamed it.
        metric_block = data.get("metric") or {}
        if not isinstance(metric_block, Mapping):
            return None
        stored_metric_names = [key for key in metric_block if key != "goal"]
        if len(stored_metric_names) != 1:
            return None
        stored_metric_name = str(stored_metric_names[0])
        raw_gates = data.get("gates") or []
        if not isinstance(raw_gates, Iterable):
            raise TypeError("gates are not iterable")
        gates = [g for g in raw_gates if isinstance(g, dict)]
        completion = data.get("completion") or {}
        if not isinstance(completion, Mapping):
            return None
        params = data.get("params") or {}
        if not isinstance(params, Mapping):
            return None
        effective_overrides = data.get("effective_overrides") or {}
        if not isinstance(effective_overrides, Mapping):
            return None
        raw_trial_number = data["trial_number"]
        if not isinstance(raw_trial_number, str | int | float):
            raise TypeError("trial_number is not a number")
        trial_number = int(raw_trial_number)
        if validated is None:
            source = _parse_winner_source(data.get("winner_source"), expected_phase=phase_name)
            confound_block = _validate_confound_block(
                data.get("confound"), winner_trial=trial_number
            )
            metric = float(metric_block[stored_metric_name])
            repeats = _validate_repeats_block(
                data, metric_value=metric, ranked_groups=confound_block["ranked_groups"]
            )
            observed = _validate_observed_block(data.get("observed"))
        else:
            source = validated.source
            confound_block = validated.confound
            metric = validated.metric
            repeats = validated.repeats
            observed = dict(validated.observed)
        provenance = data.get("objective_provenance")
        study_name = data.get("study_name")
        return Winner(
            trial_number=trial_number,
            params=dict(params),
            effective_overrides=dict(effective_overrides),
            metric=metric,
            gates=gates,
            completion=dict(completion),
            study_name=study_name if isinstance(study_name, str) else None,
            source=source,
            objective_provenance=dict(provenance) if isinstance(provenance, Mapping) else None,
            confound=confound_block,
            observed=observed,
            repeats=repeats,
        )
    except (KeyError, ValueError, TypeError, OverflowError):
        return None


def _represented_winners(
    experiment: Experiment,
    publication: PublicationPointer,
    represented_generation_id: str | None,
    phase_names: Sequence[str],
    *,
    ledger: ValidatedLedger,
    captured: Mapping[str, Sequence[optuna.Study]] | None = None,
    fallback_published: bool = False,
    comparison_experiment: Experiment | None = None,
) -> list[PhaseWinnerView]:
    """Return the represented generation's winners, in ``phase_names`` order.

    :param Experiment experiment: Experiment whose artifact tree is read.
    :param PublicationPointer publication: The read's pointer resolution.
    :param str | None represented_generation_id: Generation whose winners are represented.
    :param Sequence[str] phase_names: Safe phase names to enumerate.
    :param ValidatedLedger ledger: Ledger the phases' trials are read from.
    :param Mapping[str, Sequence[optuna.Study]] | None captured: Captured studies by phase.
    :param bool fallback_published: Fill missing phase winners from the publication.
    :param Experiment | None comparison_experiment: Current config for the drift verdict.
    :return list[PhaseWinnerView]: One view per named phase that has a usable winner.
    """
    if represented_generation_id is None:
        return []
    validated = publication.validated
    # ``experiment`` describes the winners; ``comparison`` judges drift.
    comparison = comparison_experiment or experiment
    represents_publication = (
        validated is not None and validated.generation_id == represented_generation_id
    )
    loaded_configs: dict[str, Experiment] = {}

    def producing_config(generation_id: str) -> Experiment:
        if generation_id not in loaded_configs:
            loaded_configs[generation_id] = _load_generation_experiment(
                _experiment_dir(experiment), generation_id
            )
        return loaded_configs[generation_id]

    chosen: list[PhaseWinnerView] = []
    for name in phase_names:
        view_generation = represented_generation_id
        if validated is not None and represents_publication:
            winner = _recorded_winner(validated.winners.get(name), name)
        else:
            winner = _recorded_winner(
                read_yaml_or_none(
                    _generation_winner_path(experiment, represented_generation_id, name)
                ),
                name,
            )
        if winner is None and fallback_published and validated is not None:
            winner = _recorded_winner(validated.winners.get(name), name)
            view_generation = validated.generation_id
        if winner is None:
            continue
        is_published = validated is not None and view_generation == validated.generation_id
        if is_published and validated is not None:
            config_matches = _recorded_config_matches(
                comparison,
                validated.summary.get("config_fingerprint"),
                phase_count=len(validated.phase_plan),
            )
        else:
            producing = producing_config(view_generation)
            config_matches = _recorded_config_matches(
                comparison,
                _experiment_semantic_fingerprint(producing),
                phase_count=len(producing.phases),
            )
        # Advice needs ``experiment`` to be the winner's producing config.
        advice_matches = (
            True
            if comparison_experiment is not None and view_generation == represented_generation_id
            else config_matches
        )
        view = phase_winner_view(
            experiment,
            winner,
            name,
            config_matches=advice_matches is True,
            ledger=ledger,
            captured=captured,
        )
        cost_status = view.cost_advisory_status
        if advice_matches is not True and cost_status == "not_configured":
            cost_status = cost_advisory_status(
                producing_config(view_generation), name, None, available=False
            )
        chosen.append(
            replace(
                view,
                generation_id=view_generation,
                is_published=is_published,
                config_matches_current=config_matches,
                cost_advisory_status=cost_status,
            )
        )
    return chosen


def require_study(experiment: Experiment) -> None:
    """Require evidence of a started study at the configured artifact root.

    :param Experiment experiment: Config locating the study.
    :raises ArtifactRootConflictError: Access to the study path is denied.
    :raises StudyStorageUnavailableError: No study has initialized this root.
    """
    ledger_path = resolved_ledger_path(experiment)
    artifact_root = _experiment_dir(experiment)
    if not S_ISDIR(_artifact_path_mode(artifact_root)) or not any(
        S_ISREG(_artifact_path_mode(path))
        for path in (
            _artifact_root_binding_path(experiment),
            _generation_path(experiment),
            *((ledger_path,) if ledger_path is not None else ()),
        )
    ):
        raise StudyStorageUnavailableError(
            f"No study directory at {artifact_root} contains a started study.",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                "Use the same config and --set overrides as the run that created the study. "
                "If no run has started, run `phasesweep run CONFIG` first."
            ),
        )


def cost_advisory_status(
    experiment: Experiment, phase_name: str, advisory: str | None, *, available: bool
) -> CostAdvisoryStatus:
    """Distinguish a disabled cost comparison from its checked and unavailable outcomes.

    :param Experiment experiment: Display config carrying the optional cost key.
    :param str phase_name: Phase whose cost comparison is described.
    :param str | None advisory: A cheaper configuration, if one was found.
    :param bool available: Whether the winner matches the config and its groups are readable.
    :return CostAdvisoryStatus: Whether cost advice was configured, available, or found.
    """
    phase = next((phase for phase in experiment.phases if phase.name == phase_name), None)
    if phase is None:
        return "unavailable"
    if phase.cost_key is None:
        return "not_configured"
    if not available:
        return "unavailable"
    return "no_cheaper_configuration" if advisory is None else "available"


def phase_winner_view(
    experiment: Experiment,
    winner: Winner,
    phase_name: str,
    *,
    config_matches: bool,
    ledger: ValidatedLedger,
    captured: Mapping[str, Sequence[optuna.Study]] | None = None,
) -> PhaseWinnerView:
    """Describe a winner with the advice and rerun counts its phase's retained trials give.

    :param Experiment experiment: Display config locating the phase's trials.
    :param Winner winner: The winner to describe.
    :param str phase_name: Phase the winner is exposed under.
    :param bool config_matches: Whether ``experiment`` is the producing config.
    :param ValidatedLedger ledger: Ledger the phase's trials are read from.
    :param Mapping[str, Sequence[optuna.Study]] | None captured: Captured studies by phase.
    :raises RuntimeError: The winner carries no confound verdicts.
    :return PhaseWinnerView: The view, without generation identity.
    """
    if winner.confound is None:
        raise RuntimeError("Current-format winner is missing confound verdicts.")
    phase = next((phase for phase in experiment.phases if phase.name == phase_name), None)
    studies: Sequence[optuna.Study] = ()
    if captured is not None and phase_name in captured:
        studies = captured[phase_name]
    elif winner.study_name:
        with suppress(StudyStorageUnavailableError):
            studies = read_every_phase_study(ledger, [phase_name])[phase_name]
    study = study_named(studies, winner.study_name)
    trials = None if study is None else study.get_trials(deepcopy=False)
    standing = _winning_trials(
        winner.trial_number,
        None if winner.source is None else winner.source.attempt_id,
        winner.repeats,
    )
    ranking = _winner_ranked_groups(winner, trials)
    tie_groups = (
        []
        if winner.repeats is None
        else None
        if ranking is None
        else tie_group_comparisons(*ranking)
    )
    cost = (
        _cost_advisory(phase, *ranking, goal=experiment.metric.goal)
        if config_matches
        and phase is not None
        and phase.cost_key is not None
        and ranking is not None
        else None
    )
    finished = sorted(
        (trial for trial in trials or () if _trial_run_state(trial) in FINISHED_TRIAL_STATES),
        key=lambda trial: trial.number,
    )
    selected = winner.completion.get("finished_trials")
    edge_status: EdgeAdvisoryStatus = "unavailable"
    edge = None
    if (
        config_matches
        and phase is not None
        and trials is not None
        and type(selected) is int
        and 0 <= selected <= len(finished)
    ):
        edge = _edge_advisory(
            phase, finished[:selected], winner.params, persistent=experiment.persistent
        )
        edge_status = "not_at_edge" if edge is None else "available"
    provenance = winner.objective_provenance
    extractor = provenance.get("extractor") if provenance is not None else None
    kind = extractor.get("kind") if isinstance(extractor, Mapping) else None
    return PhaseWinnerView(
        phase=phase_name,
        trial_number=winner.trial_number,
        metric=winner.metric,
        params=dict(winner.params),
        effective_overrides=dict(winner.effective_overrides),
        gates_passed=(
            all(bool(gate.get("passed")) for gate in winner.gates) if winner.gates else None
        ),
        incomplete=bool(winner.completion.get("incomplete", False)),
        source=winner.source,
        study_name=winner.study_name,
        confound=_confound_summary(
            winner.confound,
            winner_trial=winner.trial_number,
            extractor_kind=kind if isinstance(kind, str) else "unknown",
            persistent=experiment.persistent,
            dependents=experiment.phases_inheriting(phase_name),
        ),
        observed=dict(winner.observed),
        repeats=(
            None
            if winner.repeats is None
            else {
                "reduce": winner.repeats["reduce"],
                **winner.repeats["spread"],
                "member_trials": [member["trial_number"] for member in winner.repeats["members"]],
            }
        ),
        repeats_detail=winner.repeats,
        cost_advisory=cost,
        cost_advisory_status=cost_advisory_status(
            experiment, phase_name, cost, available=config_matches and tie_groups is not None
        ),
        tie_groups=tie_groups,
        edge_advisory=edge,
        edge_advisory_status=edge_status,
        checkpoint_warnings=reused_checkpoint_warnings(studies, standing),
        reruns=_interrupted_reruns(trials or (), standing, producers=producing_attempts(studies)),
    )


def _winner_ranked_groups(
    winner: Winner, retained: Sequence[optuna.trial.FrozenTrial] | None
) -> tuple[RankedGroup, list[RankedGroup]] | None:
    """Rebuild the repeat groups that selected a winner from the phase's retained trials.

    :param Winner winner: Winner carrying its confound block and repeats record.
    :param Sequence[optuna.trial.FrozenTrial] | None retained: The phase's trials, if readable.
    :return tuple[RankedGroup, list[RankedGroup]] | None: The winner's group and every group.
    """
    if winner.repeats is None or winner.confound is None or retained is None:
        return None
    raw_groups = winner.confound["ranked_groups"]
    if not isinstance(raw_groups, list):
        return None
    trials = {trial.number: trial for trial in retained}
    groups = []
    for numbers in raw_groups:
        if not isinstance(numbers, list) or not all(isinstance(n, int) for n in numbers):
            raise TypeError("validated repeat-group trial numbers are not integer lists")
        members: list[tuple[int, float]] = []
        for number in numbers:
            value = trials[number].value if number in trials else None
            if value is None:
                return None
            members.append((number, value))
        groups.append(
            ranked_group(
                members,
                {k: v for k, v in trials[numbers[-1]].params.items() if k != winner.repeats["key"]},
                winner.repeats["reduce"],
            )
        )
    winning = next((group for group in groups if group.representative == winner.trial_number), None)
    return None if winning is None else (winning, groups)


class GenerationSelection(typing.NamedTuple):
    """Both pointers, read once, and the generations a read represents."""

    #: ``None`` unless the pointer names a safe id.
    current_id: str | None
    #: The current generation if its namespace exists and publication is usable, else published.
    latest_id: str | None
    #: The pinned generation, else the latest for a latest read, else the published one.
    represented_id: str | None
    publication: PublicationPointer


def _read_generation_selection(
    experiment: Experiment, *, generation_id: str | None = None, latest: bool = False
) -> GenerationSelection:
    """Read both pointers and choose the represented generation.

    :param Experiment experiment: Experiment whose pointers are read.
    :param str | None generation_id: Generation to pin, or ``None``.
    :param bool latest: Represent the latest generation instead of the published one.
    :raises ValueError: ``generation_id`` is not a safe name.
    :return GenerationSelection: The pointers and the chosen generations.
    """
    pointer = read_yaml_or_none(_generation_path(experiment))
    current_id = pointer.get("generation_id") if isinstance(pointer, Mapping) else None
    if not isinstance(current_id, str) or not SAFE_NAME_PATTERN.fullmatch(current_id):
        current_id = None
    publication = _resolve_publication_pointer(experiment)
    published_id = publication.generation_id if publication.state == "ok" else None
    latest_id = (
        current_id
        if publication.state in {"ok", "absent"}
        and current_id is not None
        and _generation_dir(_experiment_dir(experiment), current_id).is_dir()
        else published_id
    )
    if generation_id is not None:
        represented_id: str | None = _validate_safe_name("generation", generation_id)
    else:
        represented_id = latest_id if latest else published_id
    return GenerationSelection(current_id, latest_id, represented_id, publication)


def read_status(
    experiment: Experiment,
    *,
    generation_id: str | None = None,
    trial_generation_id: str | None = None,
    ledger: ValidatedLedger | None = None,
) -> EngineStatus:
    """Read path-free progress and represented-result status for one experiment.

    :param Experiment experiment: Experiment whose artifacts and trials are inspected.
    :param str | None generation_id: Generation to represent, leaving pointer identities unchanged.
    :param str | None trial_generation_id: Generation whose trials ``generation_trials`` counts.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :raises ArtifactRootConflictError: The root is unreadable or has different ownership.
    :raises ValueError: ``generation_id`` or ``trial_generation_id`` is not a safe name.
    :return EngineStatus: The status payload.
    """
    return _read_status(
        experiment,
        generation_id=generation_id,
        trial_generation_id=trial_generation_id,
        comparison_experiment=None,
        ledger=ledger,
    )[0]


def read_result(
    experiment: Experiment,
    *,
    generation_id: str | None = None,
    comparison_experiment: Experiment | None = None,
    ledger: ValidatedLedger | None = None,
) -> tuple[EngineStatus, list[PhaseWinnerView]]:
    """Read status and the represented generation's winners from one pointer resolution.

    :param Experiment experiment: Experiment whose phases are inspected.
    :param str | None generation_id: Generation to represent.
    :param Experiment | None comparison_experiment: Current config for the drift verdicts.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :raises ArtifactRootConflictError: The root is unreadable or bound to another owner.
    :raises WinnerIntegrityError: An unpublished winner's producing snapshot is unusable.
    :raises ValueError: ``generation_id`` is not a safe name.
    :return tuple[EngineStatus, list[PhaseWinnerView]]: Status and the usable winners in plan order.
    """
    ledger = validate_ledger(experiment) if ledger is None else ledger
    status, publication, _studies, _pending, every = _read_status(
        experiment,
        generation_id=generation_id,
        trial_generation_id=None,
        comparison_experiment=comparison_experiment,
        ledger=ledger,
    )
    winners = _represented_winners(
        experiment,
        publication,
        status["represented_generation_id"],
        status["result_phase_plan"],
        ledger=ledger,
        captured=every,
        comparison_experiment=comparison_experiment,
    )
    return status, winners


def _read_status(
    experiment: Experiment,
    *,
    generation_id: str | None,
    trial_generation_id: str | None,
    comparison_experiment: Experiment | None,
    latest: bool = False,
    ledger: ValidatedLedger | None = None,
) -> tuple[
    EngineStatus,
    PublicationPointer,
    dict[str, optuna.Study],
    dict[str, PhaseRefusal],
    dict[str, tuple[optuna.Study, ...]],
]:
    """Build the :func:`read_status` payload and return the resolution behind it.

    :param Experiment experiment: Experiment whose phases are inspected.
    :param str | None generation_id: Generation to represent.
    :param str | None trial_generation_id: Generation whose trials ``generation_trials`` counts.
    :param Experiment | None comparison_experiment: Current config for the drift verdicts.
    :param bool latest: Represent the current generation when its namespace exists.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :raises ArtifactRootConflictError: The root is unreadable or bound to another owner.
    :raises ValueError: ``generation_id`` or ``trial_generation_id`` is not a safe name.
    :return tuple[EngineStatus, PublicationPointer, dict[str, optuna.Study], dict[str, PhaseRefusal], dict[str, tuple[optuna.Study, ...]]]:
        The status, its pointer resolution, the addressed study per phase, pending notices and
        every captured study.
    """
    ledger = validate_ledger(experiment) if ledger is None else ledger
    selection = _read_generation_selection(experiment, generation_id=generation_id, latest=latest)
    current_generation_id = selection.current_id
    represented_generation_id = selection.represented_id
    publication = selection.publication
    published_generation_id = publication.generation_id if publication.state == "ok" else None

    trial_scope_generation_id = (
        represented_generation_id if generation_id is not None or latest else current_generation_id
    )
    if trial_generation_id is not None:
        trial_scope_generation_id = _validate_safe_name("generation", trial_generation_id)

    is_published = (
        represented_generation_id is not None
        and represented_generation_id == published_generation_id
    )
    published = publication.validated
    validated = published if is_published else None

    published_trials = (
        _published_phase_trial_refs(published.summary, winners=published.winners)
        if experiment.persistent and published is not None
        else {}
    )
    parent_overrides = _latest_parent_overrides(experiment, publication, selection.latest_id)
    latest_names = addressed_study_names(experiment, parent_overrides)
    # Captured after the pointer resolves, so it holds every trial that generation published.
    phase_stats = read_trial_stats(ledger, published_trials, latest_names)
    every = {name: stats.studies for name, stats in phase_stats.items()}
    study_names, unresolved = replay_study_names(experiment, every, parent_overrides)
    addressed = {
        phase: study
        for phase, name in study_names.items()
        if (study := study_named(every.get(phase, ()), name)) is not None
    }
    for phase, stats in phase_stats.items():
        if study_names.get(phase) != latest_names.get(phase) and stats.available:
            phase_stats[phase] = replace(
                phase_trial_stats(addressed.get(phase), experiment, every[phase]),
                published_trial_available=stats.published_trial_available,
            )
    pending = _pending_study_notices(experiment, every, study_names, unresolved)

    # Prefer the represented generation's recorded metric semantics, else ``experiment``'s.
    metric_payload: JsonObject = _metric_semantics_payload(experiment.metric)
    result_phase_plan = [phase.name for phase in experiment.phases]
    result_context: ResultContext = "current_config"
    summary_payload: Mapping[str, object] | None
    if validated is not None:
        summary_payload = validated.summary
        summary_present = True
        winners_present = set(validated.winners)
        result_phase_plan = [phase.name for phase in validated.phase_plan]
        metric_payload = {
            "name": json_required(validated.metric["name"], str, label="name"),
            "goal": json_required(validated.metric["goal"], str, label="goal"),
            "objective_evidence": json_object(validated.metric["objective_evidence"]),
        }
        result_context = "represented_generation"
    else:
        summary_payload = None
        summary_present = False
        winners_present = set()
        if represented_generation_id is not None:
            summary_present = _generation_summary_path(
                experiment, represented_generation_id
            ).is_file()
            winners_present = {
                phase.name
                for phase in experiment.phases
                if _generation_winner_path(
                    experiment, represented_generation_id, phase.name
                ).is_file()
            }
            with suppress(PublicationAccessError, PublicationIntegrityError):
                summary_payload = _read_summary(experiment, represented_generation_id)[0]
        stored_plan = (
            None
            if summary_payload is None
            else _parse_phase_plan(summary_payload.get("phase_plan"))
        )
        if stored_plan is not None:
            result_phase_plan = [phase.name for phase in stored_plan]
        stored_metric = None if summary_payload is None else summary_payload.get("metric")
        stored_evidence = (
            stored_metric.get("objective_evidence") if isinstance(stored_metric, Mapping) else None
        )
        if (
            isinstance(stored_metric, Mapping)
            and isinstance(stored_metric.get("name"), str)
            and stored_metric.get("goal") in ("minimize", "maximize")
            and isinstance(stored_evidence, Mapping)
            and stored_evidence.get("kind") in EXTRACTOR_KINDS
        ):
            metric_payload = {
                "name": stored_metric["name"],
                "goal": stored_metric["goal"],
                "objective_evidence": {"kind": stored_evidence["kind"]},
            }
            result_context = "represented_generation"
    stored_fingerprint = (
        None if summary_payload is None else summary_payload.get("config_fingerprint")
    )
    # The comparison config only judges drift.
    published_config_matches_current = _recorded_config_matches(
        comparison_experiment or experiment, stored_fingerprint, phase_count=len(result_phase_plan)
    )

    publication_state: PublicationState = publication.state

    latest_winners = (
        {
            view.phase: view
            for view in _represented_winners(
                experiment,
                publication,
                represented_generation_id,
                result_phase_plan,
                ledger=ledger,
                captured=every,
                fallback_published=True,
                comparison_experiment=comparison_experiment,
            )
        }
        if latest and generation_id is None and publication.state in {"ok", "absent"}
        else None
    )
    if latest_winners is not None:
        winners_present = set(latest_winners)

    status: EngineStatus = {
        "experiment": experiment.experiment,
        "current_generation_id": current_generation_id,
        "published_generation_id": published_generation_id,
        "represented_generation_id": represented_generation_id,
        "is_published": is_published,
        "publication_integrity": publication_state,
        "result_context": result_context,
        "published_config_matches_current": published_config_matches_current,
        "result_phase_plan": result_phase_plan,
        "metric": metric_payload,
        "phases": _phase_status_payloads(
            experiment,
            phase_stats=phase_stats,
            trial_scope_generation_id=trial_scope_generation_id,
            published_trials=published_trials,
            winners_present=winners_present,
            pending=pending,
        ),
        "summary_present": summary_present,
    }
    if publication.state in {"failed", "permission_denied"}:
        status["publication_error"] = publication.error
    if latest_winners is not None:
        for phase_payload in status["phases"]:
            view = latest_winners.get(str(phase_payload["phase"]))
            phase_payload["winner_generation_id"] = None if view is None else view.generation_id
            phase_payload["winner_is_published"] = False if view is None else view.is_published
            phase_payload["winner_config_matches_current"] = (
                None if view is None else view.config_matches_current
            )
    return status, publication, addressed, pending, every


def _unsettled_trial_count(phase_studies: Iterable[Sequence[optuna.Study]]) -> int:
    """Count trials that a rerun would settle, including those in other reading studies.

    :param Iterable[Sequence[optuna.Study]] phase_studies: All available studies per phase.
    :return int: Number of trials still recorded RUNNING.
    """
    return sum(
        len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)))
        for studies in phase_studies
        for study in studies
    )


@dataclass(frozen=True)
class _RecordedOverrides:
    """A winner file's composed overrides."""

    effective_overrides: Mapping[str, JsonValue]


def _latest_parent_overrides(
    experiment: Experiment, publication: PublicationPointer, latest_id: str | None
) -> dict[str, _RecordedOverrides]:
    """Read each phase's latest winner's overrides, falling back to the published winner's.

    :param Experiment experiment: Experiment whose phases are addressed.
    :param PublicationPointer publication: The read's publication resolution.
    :param str | None latest_id: The latest generation id.
    :return dict[str, _RecordedOverrides]: Effective overrides by phase for the winners present.
    """
    validated = publication.validated
    winners: dict[str, _RecordedOverrides] = {}
    for phase in experiment.phases:
        overrides: object = None
        if latest_id is not None and (validated is None or latest_id != validated.generation_id):
            loaded = read_yaml_or_none(_generation_winner_path(experiment, latest_id, phase.name))
            overrides = loaded.get("effective_overrides") if isinstance(loaded, Mapping) else None
        if not isinstance(overrides, Mapping) and validated is not None:
            published = validated.winners.get(phase.name)
            overrides = None if published is None else published.payload.get("effective_overrides")
        if isinstance(overrides, Mapping):
            winners[phase.name] = _RecordedOverrides(
                {str(key): value for key, value in overrides.items()}
            )
    return winners


@dataclass(frozen=True)
class RepeatGroupView:
    """Statistics over current completed members of one repeat configuration."""

    group: int
    params: JsonObject
    #: Finite measured values, including infeasible ones.
    n: int
    expected: int
    reduce: ReduceName
    #: ``None`` unless the full group is eligible under the current config.
    aggregate: float | None
    mean: float | None
    #: ``None`` below two measurements.
    sd: float | None
    min: float | None
    max: float | None
    eligible: bool
    winner: bool
    observed: dict[str, float]
    observed_n: dict[str, int]


@dataclass(frozen=True)
class TrialTable:
    """One phase's trials as table rows, in trial-number order."""

    phase: str
    #: ``False`` when the phase's trials could not be read; the rows are then empty.
    available: bool
    #: Keys every row carries, in display order.
    columns: tuple[str, ...]
    #: ``state`` is ``INFEASIBLE`` for a COMPLETE trial violating a constraint or metric bound.
    rows: tuple[JsonObject, ...]
    #: Rows counting toward the phase's ``n_trials``.
    finished: int
    #: ``(state, count)`` of uncounted rows; ``INTERRUPTED`` counts only trials no rerun names.
    uncounted: tuple[tuple[str, int], ...]
    groups: tuple[RepeatGroupView, ...] = ()
    #: Why the phase refuses a run or waits to re-read its kept evidence.
    refusal: PhaseRefusal | None = None
    #: ``(draw position, values added)`` per recorded search-space growth.
    growth: tuple[tuple[int, str], ...] = ()
    #: Finished trials whose directory is gone.
    pruned: tuple[int, ...] = ()
    checkpoint_warnings: tuple[str, ...] = ()
    reruns: InterruptedReruns = InterruptedReruns()


@dataclass(frozen=True)
class TrialTables:
    """Every configured phase's trial table, from one generation-pointer capture."""

    experiment: str
    #: Independent of each displayed winner's generation.
    published_generation_id: str | None
    publication_integrity: PublicationState
    #: Diagnostic beside a ``failed`` or ``permission_denied`` integrity.
    publication_error: str | None
    phases: tuple[TrialTable, ...]
    represented_generation_id: str | None = None
    winner_generations: dict[str, tuple[str, bool]] = field(default_factory=dict)
    #: Winner generations whose recorded config no longer matches the current one.
    historical_generations: frozenset[str] = frozenset()
    #: RUNNING trials in every study of the configured phases.
    unsettled_trials: int = 0


def _cli_phase_payloads(
    experiment: Experiment,
    phases: Sequence[JsonObject],
    represented_generation_id: str | None,
    published_generation_id: str | None,
) -> list[JsonObject]:
    """Add winner paths to the captured phase status for CLI inspection.

    :param Experiment experiment: Experiment supplying artifact paths.
    :param Sequence[JsonObject] phases: Path-free phase payloads.
    :param str | None represented_generation_id: Generation whose winner paths appear.
    :param str | None published_generation_id: Validated publication, for per-phase labels.
    :return list[JsonObject]: CLI phase payloads with name and winner path fields.
    """
    cli_phases: list[JsonObject] = []
    for phase in phases:
        name = phase["phase"]
        if not isinstance(name, str):
            raise TypeError("Phase status name must be a string.")
        winner_generation = phase.get("winner_generation_id", represented_generation_id)
        winner_path = (
            _generation_winner_path(experiment, winner_generation, name)
            if phase["winner_present"] and isinstance(winner_generation, str)
            else None
        )
        cli_phases.append(
            {
                "name": name,
                **{
                    key: value
                    for key, value in phase.items()
                    if key not in {"phase", "winner_present", "running_attempts", "reread_pending"}
                },
                "winner": None if winner_path is None else str(winner_path),
                "winner_generation_id": winner_generation if winner_path is not None else None,
                "winner_is_published": winner_path is not None
                and winner_generation == published_generation_id,
                "winner_config_matches_current": phase.get("winner_config_matches_current"),
            }
        )
    return cli_phases


def experiment_status(
    experiment: Experiment,
    *,
    generation_id: str | None = None,
    ledger: ValidatedLedger | None = None,
) -> JsonObject:
    """Inspect study progress and phase winners without creating or modifying state.

    :param Experiment experiment: Experiment to inspect.
    :param str | None generation_id: Generation pin, disabling the published fallback.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :raises StudyStorageUnavailableError: No study has started at the configured root.
    :raises ArtifactRootConflictError: The root belongs to another ledger or experiment.
    :raises StudySchemaMismatchError: The stored study format is unsupported.
    :raises WinnerIntegrityError: An unpublished winner's producing snapshot is unusable.
    :return JsonObject: Paths, pointer identities, integrity, phase counts and labeled winners.
    """
    payload, _studies, _pending, _unsettled = _experiment_status(
        experiment, generation_id=generation_id, ledger=ledger
    )
    return payload


@dataclass(frozen=True)
class StatusInspection:
    """What ``status`` prints, all from one pointer capture."""

    payload: JsonObject
    refusals: dict[str, PhaseRefusal]
    #: The study each phase's counts and refusal were read from.
    studies: dict[str, optuna.Study]
    #: Finished trials whose directory is gone, for phases that have any.
    pruned: dict[str, tuple[int, ...]]
    #: RUNNING trials in every study of the configured phases.
    unsettled_trials: int


def inspect_status(
    experiment: Experiment, ledger: ValidatedLedger, *, run_active: bool = False
) -> StatusInspection:
    """Read the status payload and the refusal a run would meet at each phase, at once.

    :param Experiment experiment: Experiment to inspect.
    :param ValidatedLedger ledger: Ledger already validated for ``experiment``.
    :param bool run_active: A run may be active, so the current generation is live.
    :raises StudyStorageUnavailableError: No study has started at the configured root.
    :raises ArtifactRootConflictError: The root belongs to another ledger or experiment.
    :raises StudySchemaMismatchError: The stored study format is unsupported.
    :raises WinnerIntegrityError: An unpublished winner's producing snapshot is unusable.
    :return StatusInspection: The payload, refusals, addressed studies and pruned trials.
    """
    payload, studies, pending, unsettled = _experiment_status(
        experiment, generation_id=None, ledger=ledger, run_active=run_active
    )
    refusals, pruned = (
        _phase_refusals(experiment, studies, pending) if experiment.persistent else ({}, {})
    )
    return StatusInspection(payload, refusals, studies, pruned, unsettled)


def _experiment_status(
    experiment: Experiment,
    *,
    generation_id: str | None,
    ledger: ValidatedLedger | None,
    run_active: bool = False,
) -> tuple[JsonObject, dict[str, optuna.Study], dict[str, PhaseRefusal], int]:
    """Build the status payload and keep the studies it counted.

    :param Experiment experiment: Experiment to inspect.
    :param str | None generation_id: Generation pin, disabling the published fallback.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :param bool run_active: The current generation may be live.
    :return tuple[JsonObject, dict[str, optuna.Study], dict[str, PhaseRefusal], int]: The payload,
        the addressed study per phase, pending re-read notices and the unsettled trial count.
    """
    require_study(experiment)
    status, _, studies, pending, every = _read_status(
        experiment,
        generation_id=generation_id,
        trial_generation_id=None,
        comparison_experiment=None,
        latest=True,
        ledger=ledger,
    )
    integrity = status["publication_integrity"]
    ledger_path = resolved_ledger_path(experiment)
    payload: dict[str, object] = {
        "kind": "experiment",
        "experiment": status["experiment"],
        "workdir": str(_experiment_dir(experiment)),
        "ledger_path": None if ledger_path is None else str(ledger_path),
        "current_generation_id": status["current_generation_id"],
        "published_generation_id": status["published_generation_id"],
        "represented_generation_id": status["represented_generation_id"],
        "is_published": status["is_published"],
        "publication_integrity": integrity,
        **(
            {"publication_error": status["publication_error"]}
            if integrity in {"failed", "permission_denied"}
            else {}
        ),
        "phases": _cli_phase_payloads(
            experiment,
            status["phases"],
            status["represented_generation_id"] if integrity in {"ok", "absent"} else None,
            status["published_generation_id"],
        ),
    }
    if experiment.mlflow is not None:
        from phasesweep.tracking.publication import delivery_counts

        live = status["current_generation_id"] if run_active else None
        counts = delivery_counts(experiment, live=live)
        payload["tracking_delivery"] = {"pending": counts.pending, "delivered": counts.delivered}
    return json_object(payload), studies, pending, _unsettled_trial_count(every.values())


#: ``(header, getter)`` pairs for the columns every trial table starts with.
_CORE_TRIAL_COLUMNS: tuple[
    tuple[str, Callable[[optuna.trial.FrozenTrial, Experiment], JsonValue]], ...
] = (
    ("trial", lambda trial, _: trial.number),
    ("state", _trial_count_state),
    ("value", lambda trial, _: trial.value),
    ("params", lambda trial, _: dict(trial.params)),
    ("duration_s", lambda trial, _: float_or_none(trial.user_attrs.get(DURATION_ATTR))),
    (
        "trial_dir",
        lambda trial, _: None if (path := _recorded_trial_dir(trial)) is None else str(path),
    ),
)
_REPEAT_GROUP_COLUMN = "repeat_group"
_RERUN_OF_COLUMN = "rerun_of"
_WINNER_COLUMN = "winner"


def _trial_table(
    experiment: Experiment,
    phase: Phase,
    trials: Sequence[optuna.trial.FrozenTrial],
    winner: PhaseWinnerView | None,
    *,
    available: bool = True,
    refusal: PhaseRefusal | None = None,
    growth: tuple[tuple[int, str], ...] = (),
    pruned: tuple[int, ...] = (),
    studies: Sequence[optuna.Study] = (),
) -> TrialTable:
    """Build one phase's table from its trials and the winner the publication holds for it.

    :param Experiment experiment: Experiment whose metric and constraint bounds judge the trials.
    :param Phase phase: The configured phase the trials belong to.
    :param Sequence[optuna.trial.FrozenTrial] trials: The phase study's trials.
    :param PhaseWinnerView | None winner: The published winner for the phase, if any.
    :param bool available: ``False`` when the trials could not be read, so ``trials`` is empty.
    :param PhaseRefusal | None refusal: Why the phase refuses a run or waits to re-read.
    :param tuple[tuple[int, str], ...] growth: The search-space growths the study recorded.
    :param tuple[int, ...] pruned: Finished trials whose directory is gone.
    :param Sequence[optuna.Study] studies: Every study of the phase, from the same capture.
    :return TrialTable: The rows and the columns they carry.
    """
    axis = repeat_axis(phase.repeats, phase.sampler.type)
    groups = group_labels_for(trials, axis)
    observed = sorted(
        {name for t in trials for name in t.user_attrs if name.startswith(OBSERVED_PREFIX)}
    )
    reruns = any(RERUN_OF_ATTR in t.user_attrs for t in trials)
    reasons = {trial.number: trial_reason(trial, experiment) for trial in trials}
    has_reason = any(reasons.values())
    columns = (
        *(header for header, _ in _CORE_TRIAL_COLUMNS),
        *([] if axis is None else [_REPEAT_GROUP_COLUMN]),
        *([_RERUN_OF_COLUMN] if reruns else []),
        *observed,
        *(["reason"] if has_reason else []),
        _WINNER_COLUMN,
    )
    standing = (
        {}
        if winner is None
        else _winning_trials(
            winner.trial_number,
            None if winner.source is None else winner.source.attempt_id,
            winner.repeats_detail,
        )
    )
    rows: list[JsonObject] = []
    for trial in trials:
        row: JsonObject = {
            header: getter(trial, experiment) for header, getter in _CORE_TRIAL_COLUMNS
        }
        if axis is not None:
            row[_REPEAT_GROUP_COLUMN] = groups.get(trial.number)
        if reruns:
            row[_RERUN_OF_COLUMN] = trial.user_attrs.get(RERUN_OF_ATTR)
        for name in observed:
            row[name] = float_or_none(trial.user_attrs.get(name))
        if has_reason:
            row["reason"] = reasons[trial.number]
        row[_WINNER_COLUMN] = "*" if _stands_under_winner(trial, standing) else ""
        rows.append(row)
    states = [_trial_run_state(trial) for trial in trials]
    states_counted = Counter(states)
    states_counted["INTERRUPTED"] = len(_unreplaced_attempts(trials, interrupted=True))
    return TrialTable(
        phase=phase.name,
        available=available,
        columns=columns,
        rows=tuple(rows),
        finished=_finished_trial_count(trials),
        uncounted=tuple(
            (state, states_counted[state])
            for state in TRIAL_STATE_NAMES
            if state not in FINISHED_TRIAL_STATES and states_counted[state]
        ),
        groups=_repeat_group_views(experiment, phase, trials, rows),
        refusal=refusal,
        growth=growth,
        pruned=pruned,
        checkpoint_warnings=() if winner is None else winner.checkpoint_warnings,
        reruns=_interrupted_reruns(trials, standing, producers=producing_attempts(studies)),
    )


def _repeat_group_views(
    experiment: Experiment,
    phase: Phase,
    trials: Sequence[optuna.trial.FrozenTrial],
    rows: Sequence[JsonObject],
) -> tuple[RepeatGroupView, ...]:
    """Summarize every represented configuration using the trial table's group labels.

    :param Experiment experiment: Experiment whose selection bounds apply.
    :param Phase phase: Phase with the repeat axis and reducer.
    :param Sequence[optuna.trial.FrozenTrial] trials: The phase's trials.
    :param Sequence[JsonObject] rows: Member rows carrying group and winner labels.
    :return tuple[RepeatGroupView, ...]: Groups in ascending label order, empty without repeats.
    """
    axis = repeat_axis(phase.repeats, phase.sampler.type)
    if axis is None:
        return ()
    labels = group_labels_for(trials, axis)
    ranking = _rank_groups(trials, experiment, axis)
    eligible = {labels[group.representative]: group for group in ranking.groups}
    standing = {trial.number for trial in standing_repeat_attempts(trials)}
    marked = {row["trial"] for row in rows if row["winner"] == "*"}
    members: dict[int, list[optuna.trial.FrozenTrial]] = {}
    params: dict[int, JsonObject] = {}
    # A group with no standing members still gets a view; only standing members are measured.
    for trial in trials:
        label = labels.get(trial.number)
        if label is None:
            continue
        members.setdefault(label, [])
        params[label] = {name: value for name, value in trial.params.items() if name != axis.key}
        if trial.number in standing:
            members[label].append(trial)
    views: list[RepeatGroupView] = []
    for label, found in sorted(members.items()):
        values = [
            float(trial.value)
            for trial in found
            if trial.state == optuna.trial.TrialState.COMPLETE
            and trial.value is not None
            and math.isfinite(trial.value)
        ]
        observations: dict[str, list[float]] = {}
        for trial in found:
            if trial.state != optuna.trial.TrialState.COMPLETE:
                continue
            for name, raw in trial.user_attrs.items():
                value = float_or_none(raw)
                if name.startswith(OBSERVED_PREFIX) and value is not None and math.isfinite(value):
                    observations.setdefault(name[len(OBSERVED_PREFIX) :], []).append(value)
        group = eligible.get(label)
        views.append(
            RepeatGroupView(
                group=label,
                params=params[label],
                n=len(values),
                expected=len(axis.values),
                reduce=axis.reduce,
                aggregate=None if group is None else group.aggregate,
                mean=statistics.fmean(values) if values else None,
                sd=statistics.stdev(values) if len(values) > 1 else None,
                min=min(values) if values else None,
                max=max(values) if values else None,
                eligible=group is not None,
                winner=bool(found) and all(trial.number in marked for trial in found),
                observed={name: statistics.fmean(values) for name, values in observations.items()},
                observed_n={name: len(values) for name, values in observations.items()},
            )
        )
    return tuple(views)


def read_trial_tables(experiment: Experiment, *, latest: bool = False) -> TrialTables:
    """Read every configured phase's trial table, marking the represented winners, writing nothing.

    :param Experiment experiment: Experiment whose phases are read.
    :param bool latest: Mark each phase's latest winner instead of the published one.
    :raises ArtifactRootConflictError: The root is unreadable or bound to another ledger.
    :raises StudySchemaMismatchError: A phase's study uses an unsupported schema.
    :return TrialTables: One table per configured phase, in declaration order.
    """
    ledger = validate_ledger(experiment)
    selection = _read_generation_selection(experiment, latest=latest)
    publication = selection.publication
    published_generation_id = publication.generation_id if publication.state == "ok" else None
    represented_generation_id = (
        selection.represented_id if publication.state in {"ok", "absent"} else None
    )
    tables: list[TrialTable] = []
    unreadable: StudyStorageUnavailableError | None = None
    every: dict[str, list[optuna.Study]] = {phase.name: [] for phase in experiment.phases}
    parent_overrides = _latest_parent_overrides(experiment, publication, selection.latest_id)
    studies: dict[str, optuna.Study] = {}
    pending: Mapping[str, PhaseRefusal] = {}
    try:
        every = read_every_phase_study(ledger, [phase.name for phase in experiment.phases])
        study_names, unresolved = replay_study_names(experiment, every, parent_overrides)
        pending = _pending_study_notices(experiment, every, study_names, unresolved)
        studies = {
            phase: study
            for phase, name in study_names.items()
            if (study := study_named(every.get(phase, ()), name)) is not None
        }
    except StudyStorageUnavailableError as exc:
        unreadable = exc
    winners = {
        view.phase: view
        for view in _represented_winners(
            experiment,
            publication,
            represented_generation_id,
            [phase.name for phase in experiment.phases],
            ledger=ledger,
            captured=every,
            fallback_published=latest,
        )
    }
    refusals, prunings = _phase_refusals(experiment, studies, pending)
    for phase in experiment.phases:
        if unreadable is not None:
            log_storage_read_failure(ledger, phase, unreadable, logger=log)
            tables.append(_trial_table(experiment, phase, [], None, available=False))
            continue
        study = studies.get(phase.name)
        refusal = refusals.get(phase.name)
        if study is None:
            tables.append(
                _trial_table(
                    experiment,
                    phase,
                    [],
                    winners.get(phase.name),
                    refusal=refusal,
                )
            )
            continue
        pruned = prunings.get(phase.name, ())
        identity = _recorded_identity(study)
        winner = winners.get(phase.name)
        tables.append(
            _trial_table(
                experiment,
                phase,
                study.get_trials(deepcopy=False),
                winner if winner is not None and winner.study_name == study.study_name else None,
                refusal=refusal,
                growth=() if identity is None else recorded_growth(identity),
                pruned=pruned,
                studies=every[phase.name],
            )
        )
    return TrialTables(
        experiment=experiment.experiment,
        published_generation_id=published_generation_id,
        publication_integrity=publication.state,
        publication_error=publication.error,
        phases=tuple(tables),
        represented_generation_id=represented_generation_id,
        winner_generations={
            name: (view.generation_id, view.is_published)
            for name, view in winners.items()
            if view.generation_id is not None
        },
        historical_generations=frozenset(
            view.generation_id
            for view in winners.values()
            if view.generation_id is not None and view.config_matches_current is False
        ),
        unsettled_trials=_unsettled_trial_count(every.values()),
    )
