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
from functools import cache, partial
from pathlib import Path
from typing import Literal, TypeAlias

import optuna

from phasesweep.config.common import SAFE_NAME_PATTERN, _validate_safe_name
from phasesweep.config.models import Experiment, Phase, _metric_semantics_payload
from phasesweep.engine.adoption_plan import PendingRereadNotice
from phasesweep.engine.artifact_roots import study_started
from phasesweep.engine.artifacts import read_yaml_or_none
from phasesweep.engine.bounds import trial_reason
from phasesweep.engine.code_state import (
    CodeState,
    CodeStateGroup,
    study_code_states,
    trial_code_state,
)
from phasesweep.engine.confound import _confound_summary
from phasesweep.engine.errors import (
    PublicationAccessError,
    PublicationIntegrityError,
    StudySchemaMismatchError,
    StudyStorageUnavailableError,
    WinnerIntegrityError,
)
from phasesweep.engine.fingerprints import (
    StudyAddress,
    _execution_identity,
    _experiment_semantic_fingerprint,
    _recorded_config_matches,
    _recorded_trainer_directory,
    judged_as_recorded,
    read_trainer_directory,
    study_recorded_root,
    with_trainer_directory,
)
from phasesweep.engine.growth import recorded_growth
from phasesweep.engine.ledger import (
    ValidatedLedger,
    log_storage_read_failure,
    phase_trial_stats,
    producer_studies_for,
    read_every_phase_study,
    refuse_missing_tree,
    resolved_ledger_path,
    validate_ledger,
)
from phasesweep.engine.locking import unreachable_launch_path
from phasesweep.engine.optuna import (
    _PhaseTrialStats,
    _trial_count_state,
    _trial_run_state,
    _trial_target,
    study_named,
    taken_rows,
    winning_trial,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
    _generation_path,
    _generation_summary_path,
    _generation_winner_path,
)
from phasesweep.engine.preview import replay_addresses
from phasesweep.engine.provenance import (
    GenerationConfig,
    _load_generation_experiment,
    _load_generation_provenance,
)
from phasesweep.engine.publication import (
    PublicationPointer,
    ValidatedPublication,
    _decode_winner,
    _parse_phase_plan,
    _read_summary,
    _resolve_publication_pointer,
    published_trial_ref,
    raise_for_unusable_publication,
)
from phasesweep.engine.repeats import (
    RankedGroup,
    ReduceName,
    RepeatAxis,
    RepeatsRecord,
    RepeatsSummary,
    TieGroupComparison,
    group_labels_for,
    ranked_group,
    study_repeat_axis,
    tie_group_comparisons,
)
from phasesweep.engine.selection import (
    Advisory,
    _cost_advisory,
    _edge_advisory,
    _inherited_advisory,
    _rank_groups,
    effective_target,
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
    _finished_trials,
    _interrupted_reruns,
    _recorded_identity,
    _recorded_trial_dir,
    _rerun_source,
    _stands_under_winner,
    _stopped_before_launch,
    _unreplaced_attempts,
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
    json_object,
    json_required,
    number_or_none,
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

    experiment: str
    current_generation_id: str | None
    published_generation_id: str | None
    represented_generation_id: str | None
    is_published: bool
    publication_integrity: PublicationState
    publication_error: typing.NotRequired[str | None]
    result_context: ResultContext
    published_config_matches_current: bool | None
    result_phase_plan: list[str]
    metric: JsonObject
    phases: list[JsonObject]
    summary_present: bool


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
    trial_dir: str | None  # ``<phase>/<name>`` relative to the experiment directory.
    source: WinnerSource | None = None
    study_name: str | None = None
    # Path-free projection of the winner's confound block.
    confound: dict[str, object] | None = None
    # The code state the winning trial recorded at launch, ``None`` when no record shows one.
    code_state: CodeState | None = None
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
    # Set when a parent measured the configuration the phase started from and beat or tied it.
    inherited_advisory: str | None = None
    reruns: InterruptedReruns = InterruptedReruns()


@dataclass(frozen=True)
class PhaseStatus:
    """One phase's trial counts and winner presence, from one status capture."""

    phase: str
    stats: _PhaseTrialStats
    #: Finished trials at which the engine completes the phase, reported as ``n_trials``.
    target: int
    #: Counts of the trials the reported generation produced.
    generation_trials: dict[str, int]
    published_study_unavailable: bool
    winner_present: bool
    reread_pending: PendingRereadNotice | None

    def payload(self) -> JsonObject:
        """Project the phase onto its path-free status JSON.

        :return JsonObject: The phase's status payload.
        """
        stats = self.stats
        notice = self.reread_pending
        return {
            "trials": dict(stats.counts),
            "n_trials": self.target,
            "generation_trials": dict(self.generation_trials),
            "trial_data_available": stats.available,
            "published_study_unavailable": self.published_study_unavailable,
            "phase": self.phase,
            "interrupted_reruns": stats.reruns.reruns,
            "interrupted_reruns_earlier_attempt": stats.reruns.earlier_attempt,
            "taken_trials": stats.taken,
            "winner_present": self.winner_present,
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
                None
                if notice is None
                else {"statement": notice.statement, "finished_trials": notice.finished_trials}
            ),
        }


@dataclass(frozen=True)
class StatusCapture:
    """One status read: its path-free facts, typed phase status and the resolution behind them."""

    experiment: str
    current_generation_id: str | None
    published_generation_id: str | None
    represented_generation_id: str | None
    is_published: bool
    result_context: ResultContext
    published_config_matches_current: bool | None
    result_phase_plan: tuple[str, ...]
    metric: JsonObject
    phases: tuple[PhaseStatus, ...]
    summary_present: bool
    #: The read's pointer resolution; its state is the publication integrity.
    publication: PublicationPointer = field(compare=False)
    #: The study each phase's counts were read from.
    addressed: Mapping[str, optuna.Study] = field(compare=False)
    #: Pending re-read or refusal notices by phase.
    pending: Mapping[str, PhaseRefusal] = field(compare=False)
    #: Every captured study by phase.
    every: Mapping[str, Sequence[optuna.Study]] = field(compare=False)
    #: Decoded winner records of the represented generation, captured before its trials.
    represented_winners: Mapping[str, Winner] = field(compare=False)
    #: The config the pending notices judged recorded identities with (:func:`_identity_judge`).
    identity_judge: Experiment = field(compare=False)
    #: Each phase's latest winner, when the read resolved them, else ``None``.
    latest_winners: Mapping[str, PhaseWinnerView] | None = None

    def payload(self) -> EngineStatus:
        """Project the capture onto the path-free status JSON.

        :return EngineStatus: The status payload.
        """
        phases = [phase.payload() for phase in self.phases]
        if self.latest_winners is not None:
            for phase_payload in phases:
                view = self.latest_winners.get(str(phase_payload["phase"]))
                phase_payload["winner_generation_id"] = None if view is None else view.generation_id
                phase_payload["winner_is_published"] = False if view is None else view.is_published
                phase_payload["winner_config_matches_current"] = (
                    None if view is None else view.config_matches_current
                )
        state = self.publication.state
        status: EngineStatus = {
            "experiment": self.experiment,
            "current_generation_id": self.current_generation_id,
            "published_generation_id": self.published_generation_id,
            "represented_generation_id": self.represented_generation_id,
            "is_published": self.is_published,
            "publication_integrity": state,
            "result_context": self.result_context,
            "published_config_matches_current": self.published_config_matches_current,
            "result_phase_plan": list(self.result_phase_plan),
            "metric": self.metric,
            "phases": phases,
            "summary_present": self.summary_present,
        }
        if state in {"failed", "permission_denied"}:
            status["publication_error"] = self.publication.error
        return status


def _recorded_winner(payload: object, phase_name: str, experiment_name: str) -> Winner | None:
    """Decode a winner file outside the publication at best effort, as an unfinished run shows it.

    :param object payload: The parsed winner file, or ``None`` when it is missing or unreadable.
    :param str phase_name: Phase the winner is exposed under.
    :param str experiment_name: Experiment whose study must have selected the winner.
    :return Winner | None: The winner, its metric read under the name it was recorded with, or
        ``None`` when the file is missing or malformed.
    """
    if not isinstance(payload, Mapping):
        return None
    try:
        return _decode_winner(
            payload, phase_name, experiment_name=experiment_name, metric_name=None
        )
    except ValueError:
        return None


def _capture_winners(
    experiment: Experiment,
    publication: PublicationPointer,
    generation_id: str | None,
    phase_names: Iterable[str],
) -> Mapping[str, Winner]:
    """Resolve the generation's winners before reading the ledger that must hold their trials.

    :param Experiment experiment: Experiment whose tree holds the winners.
    :param PublicationPointer publication: The read's pointer resolution.
    :param str | None generation_id: Generation whose winners are captured.
    :param Iterable[str] phase_names: Phase names to inspect outside a validated publication.
    :return Mapping[str, Winner]: Winner records by phase, omitting missing or unreadable files.
    """
    if generation_id is None:
        return {}
    validated = publication.validated
    if validated is not None and generation_id == validated.generation_id:
        return validated.winners
    winners: dict[str, Winner] = {}
    for name in phase_names:
        path = _generation_winner_path(experiment, generation_id, name)
        winner = _recorded_winner(read_yaml_or_none(path), name, experiment.experiment)
        if winner is not None:
            winners[name] = winner
    return winners


def generation_config_matches(
    comparison: Experiment,
    generation_id: str | None,
    fingerprint: object,
    *,
    phase_count: int,
    load: Callable[[str], GenerationConfig] | None = None,
) -> bool | None:
    """Compare a read's current config with the generation's producing phase prefix.

    With ``execution.cwd`` unset the fingerprint holds the directory the trainer ran in, which
    for a read would be wherever the read runs, though that changes no trial, config or winner.
    So a read takes the directory the generation recorded; ``run`` keeps its own invocation
    directory, where its trainer would run. A recorded directory that moved is taken as well
    (:func:`judged_as_recorded`, beside the root the generation's own ``workdir`` named), as
    ``run`` continues in the new one, and that directory is named as today's layout or the
    generation's own names it, whichever its fingerprint holds (:func:`fingerprint_as_recorded`).

    :param Experiment comparison: The current config.
    :param str | None generation_id: Represented generation, if any.
    :param object fingerprint: The recorded semantic fingerprint.
    :param int phase_count: Number of phases in the producing plan.
    :param Callable[[str], GenerationConfig] | None load: Snapshot loader, defaulting to the
        current tree.
    :return bool | None: Agreement, or unknown when a move cannot be distinguished from an edit.
    """
    if generation_id is None or fingerprint is None:
        return None
    if load is None:
        load = partial(_load_generation_provenance, _experiment_dir(comparison))
    try:
        generation = load(generation_id)
    except WinnerIntegrityError:
        # An exact match still proves agreement without access to the artifact volume.
        return _recorded_config_matches(comparison, fingerprint, phase_count=phase_count) or None
    recorded = _execution_identity(generation.experiment)["cwd"]
    if comparison.execution.cwd is None:
        comparison = with_trainer_directory(comparison, recorded)
    else:
        comparison = judged_as_recorded(comparison, recorded, generation.recorded_root)
    return _recorded_config_matches(
        comparison, fingerprint, phase_count=phase_count, recorded_root=generation.recorded_root
    )


def _identity_judge(
    experiment: Experiment,
    latest_generation_id: str | None,
    captured: Mapping[str, Sequence[optuna.Study]],
) -> Experiment:
    """Return the config a read or a prune judges each study's recorded identity with.

    Neither starts a trainer, so with ``execution.cwd`` unset the directory it was started in
    is not the trainer's. A confirmed prune under a set ``execution.cwd`` records a move in the
    studies without replacing the generation snapshot, so their common directory is used even
    if the old path has since been reused. Each recorded name is read beside the root its record
    carries (:func:`read_trainer_directory`), so studies that name one directory from two roots,
    as a move pass leaves them, share it; a name only the trainer directory could place is
    taken as recorded, which judges that record as written.

    :param Experiment experiment: The current config.
    :param str | None latest_generation_id: The latest generation, or ``None`` before any.
    :param Mapping[str, Sequence[optuna.Study]] captured: Studies from this read's ledger capture.
    :return Experiment: ``experiment``, with the usable recorded directory when its own is unset.
    """
    if experiment.execution.cwd is not None or latest_generation_id is None:
        return experiment
    directories: set[str] = set()
    for studies in captured.values():
        for study in studies:
            # A schema error belongs to the affected phase's own diagnostic.
            with suppress(StudySchemaMismatchError):
                record = _recorded_identity(study)
                if record is not None and isinstance(
                    cwd := _recorded_trainer_directory(record), str
                ):
                    directories.add(
                        read_trainer_directory(experiment, cwd, study_recorded_root(study))
                    )
    if len(directories) == 1:
        recorded = Path(directories.pop())
    else:
        try:
            snapshot = _load_generation_provenance(
                _experiment_dir(experiment), latest_generation_id
            )
        except WinnerIntegrityError:
            return experiment
        recorded = Path(
            read_trainer_directory(
                experiment, _execution_identity(snapshot.experiment)["cwd"], snapshot.recorded_root
            )
        )
    if recorded.is_absolute() and not recorded.exists():
        return experiment
    return with_trainer_directory(experiment, str(recorded))


def _represented_winners(
    experiment: Experiment,
    publication: PublicationPointer,
    represented_generation_id: str | None,
    phase_names: Sequence[str],
    *,
    winners: Mapping[str, Winner],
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
    :param Mapping[str, Winner] winners: Winner records already captured for this generation.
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
    producing_generation = cache(partial(_load_generation_provenance, _experiment_dir(experiment)))

    def producing_config(generation_id: str) -> Experiment:
        """Return a generation's producing config, loaded once per read.

        :param str generation_id: The generation.
        :return Experiment: Its config snapshot, anchored where the tree is now.
        """
        return producing_generation(generation_id).experiment

    chosen: list[PhaseWinnerView] = []
    for name in phase_names:
        view_generation = represented_generation_id
        winner = winners.get(name)
        # A generation also saves winners for any replayed parents, so its own records
        # supply the inherited measurements behind a winner's advisory.
        generation_winners = winners
        if winner is None and fallback_published and validated is not None:
            winner = validated.winners.get(name)
            view_generation = validated.generation_id
            generation_winners = validated.winners
        if winner is None:
            continue
        is_published = validated is not None and view_generation == validated.generation_id
        if is_published and validated is not None:
            fingerprint = validated.summary.get("config_fingerprint")
            phase_count = len(validated.phase_plan)
        else:
            producing = producing_config(view_generation)
            fingerprint = _experiment_semantic_fingerprint(producing)
            phase_count = len(producing.phases)
        config_matches = generation_config_matches(
            comparison,
            view_generation,
            fingerprint,
            phase_count=phase_count,
            load=producing_generation,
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
            inherited=generation_winners,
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


def require_study(experiment: Experiment, *, reads_ledger: bool = True) -> None:
    """Require evidence of a started study at the configured artifact root.

    A drive that is not mounted hides a tree that was run behind a link, or the trials of a
    tree that still stands when its explicit journal lies there, behind a link or not. A caller
    that reads the ledger is refused with the link or the missing journal, since an unreachable
    journal otherwise reads as one with no trials (:func:`unreachable_launch_path`).

    :param Experiment experiment: Config locating the study.
    :param bool reads_ledger: Whether the caller goes on to read the ledger; a read of the
        publication alone needs no journal.
    :raises ArtifactRootConflictError: Access to the study path is denied, a link on the
        artifact root's path dangles, or the tree is missing while its journal holds trials
        run in it (:func:`refuse_missing_tree`).
    :raises PhaseSweepError: A link on the journal's path dangles, or the started tree's
        journal is missing.
    :raises StudyStorageUnavailableError: No study has initialized this root.
    """
    started = study_started(experiment)
    if reads_ledger or not started:
        unreachable = unreachable_launch_path(experiment)
        if unreachable is not None:
            raise unreachable
    if not started:
        refuse_missing_tree(experiment)
        raise StudyStorageUnavailableError(
            f"No study directory at {_experiment_dir(experiment)} contains a started study.",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                "Use the same config and --set overrides as the run that created the study. "
                "If no run has started, run `phasesweep run CONFIG` first."
            ),
        )


def cost_advisory_status(
    experiment: Experiment, phase_name: str, advisory: Advisory | None, *, available: bool
) -> CostAdvisoryStatus:
    """Distinguish a disabled cost comparison from its checked and unavailable outcomes.

    :param Experiment experiment: Display config carrying the optional cost key.
    :param str phase_name: Phase whose cost comparison is described.
    :param Advisory | None advisory: A cheaper configuration, if one was found.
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
    inherited: Mapping[str, Winner] | None = None,
) -> PhaseWinnerView:
    """Describe a winner with the advice and rerun counts its phase's retained trials give.

    :param Experiment experiment: Display config locating the phase's trials.
    :param Winner winner: The winner to describe.
    :param str phase_name: Phase the winner is exposed under.
    :param bool config_matches: Whether ``experiment`` is the producing config.
    :param ValidatedLedger ledger: Ledger the phase's trials are read from.
    :param Mapping[str, Sequence[optuna.Study]] | None captured: Captured studies by phase.
    :param Mapping[str, Winner] | None inherited: The winners of the generation ``winner`` belongs to, by phase, which supply the measurements of the parents it inherited, defaults to None.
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
    root = _experiment_dir(experiment)
    producers = producing_attempts(producer_studies_for(studies), root=root)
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
    finished = sorted(_finished_trials(trials or ()), key=lambda trial: trial.number)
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
    start = (
        _inherited_advisory(
            experiment,
            phase,
            winner,
            inherited or {},
            short=winner.completion.get("incomplete") is True,
        )
        if config_matches and phase is not None
        else None
    )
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
        trial_dir=winner.trial_dir,
        source=winner.source,
        study_name=winner.study_name,
        confound=_confound_summary(
            winner.confound,
            winner_trial=winner.trial_number,
            extractor_kind=kind if isinstance(kind, str) else "unknown",
            persistent=experiment.persistent,
            dependents=experiment.phases_inheriting(phase_name),
        ),
        code_state=_winner_code_state(winner, () if trials is None else trials),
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
        cost_advisory=None if cost is None else cost.text,
        cost_advisory_status=cost_advisory_status(
            experiment, phase_name, cost, available=config_matches and tie_groups is not None
        ),
        tie_groups=tie_groups,
        edge_advisory=None if edge is None else edge.text,
        edge_advisory_status=edge_status,
        inherited_advisory=None if start is None else start.text,
        checkpoint_warnings=reused_checkpoint_warnings(producers, standing, root),
        reruns=_interrupted_reruns(trials or (), standing, producers=producers, root=root),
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
    #: The validated publication's generation, if any.
    published_id: str | None
    publication: PublicationPointer
    #: The current generation's lifecycle state, with a validated publication taking precedence.
    current_state: str | None
    #: The exception class the current pointer records for a failed state, else ``None``.
    current_error_class: str | None


def _read_generation_selection(experiment: Experiment) -> GenerationSelection:
    """Resolve the current and published generations together.

    :param Experiment experiment: Experiment whose pointers are read.
    :return GenerationSelection: The pointers and the generations they address.
    """
    pointer = read_yaml_or_none(_generation_path(experiment))
    fields: Mapping[object, object] = pointer if isinstance(pointer, Mapping) else {}
    current_id = fields.get("generation_id")
    if not isinstance(current_id, str) or not SAFE_NAME_PATTERN.fullmatch(current_id):
        current_id = None
    current_state = fields.get("state") if current_id is not None else None
    current_error_class = fields.get("error_class") if current_id is not None else None
    publication = _resolve_publication_pointer(experiment)
    published_id = publication.generation_id if publication.state == "ok" else None
    # Publication commits before the best-effort refresh of the current pointer.
    if current_id is not None and current_id == published_id:
        current_state, current_error_class = "published", None
    latest_id = (
        current_id
        if publication.state in {"ok", "absent"}
        and current_id is not None
        and _generation_dir(_experiment_dir(experiment), current_id).is_dir()
        else published_id
    )
    return GenerationSelection(
        current_id,
        latest_id,
        published_id,
        publication,
        current_state if isinstance(current_state, str) else None,
        current_error_class if isinstance(current_error_class, str) else None,
    )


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
    ).payload()


def read_result(
    experiment: Experiment,
    *,
    generation_id: str | None = None,
    comparison_experiment: Experiment | None = None,
    ledger: ValidatedLedger | None = None,
    selection: GenerationSelection | None = None,
) -> tuple[StatusCapture, list[PhaseWinnerView]]:
    """Read status and the represented generation's winners from one pointer resolution.

    :param Experiment experiment: Experiment whose phases are inspected.
    :param str | None generation_id: Generation to represent.
    :param Experiment | None comparison_experiment: Current config for the drift verdicts.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :param GenerationSelection | None selection: Reuse the pointers that identified this result, or read them here.
    :raises ArtifactRootConflictError: The root is unreadable or bound to another owner.
    :raises WinnerIntegrityError: An unpublished winner's producing snapshot is unusable.
    :raises ValueError: ``generation_id`` is not a safe name.
    :return tuple[StatusCapture, list[PhaseWinnerView]]: Status and the usable winners in plan
        order.
    """
    ledger = validate_ledger(experiment) if ledger is None else ledger
    status = _read_status(
        experiment,
        generation_id=generation_id,
        trial_generation_id=None,
        comparison_experiment=comparison_experiment,
        ledger=ledger,
        selection=selection,
    )
    winners = _represented_winners(
        experiment,
        status.publication,
        status.represented_generation_id,
        status.result_phase_plan,
        winners=status.represented_winners,
        ledger=ledger,
        captured=status.every,
        comparison_experiment=comparison_experiment,
    )
    return status, winners


@dataclass(frozen=True)
class WinnersPhase:
    """One phase as ``show-winners`` prints it."""

    name: str
    comment: str | None
    winner: PhaseWinnerView | None
    #: The name the winner's metric was recorded under.
    metric_name: str
    #: The winner's full record, when it has a generation.
    record: Path | None


@dataclass(frozen=True)
class WinnersRead:
    """What ``show-winners`` prints, from one pointer resolution."""

    generation_id: str | None
    generation_dir: Path | None
    #: Directory the winners' and repeat members' ``trial_dir`` references are relative to.
    experiment_dir: Path
    is_published: bool
    #: The represented generation's publication, when it is the published one.
    publication: ValidatedPublication | None
    #: Whether that publication matches the current config, ``None`` without one.
    publication_matches: bool | None
    #: Producing argparse trainer configs before phase overrides, by winner generation.
    trainer_bases: dict[str | None, JsonObject]
    #: The represented plan, then any phases the current config appends to a matching one.
    phases: tuple[WinnersPhase, ...]


def _winner_code_state(
    winner: Winner, trials: Sequence[optuna.trial.FrozenTrial]
) -> CodeState | None:
    """Read the code state the trial that produced a winner recorded at launch.

    A trial the ledger lacks, as under ``storage: null``, takes the one state the winner
    record's ``code_revision`` check lists for it; an earlier attempt in its directory under
    other code makes that ambiguous.

    :param Winner winner: The winner record.
    :param Sequence[optuna.trial.FrozenTrial] trials: Its study's trials, empty without one.
    :return CodeState | None: The state, or ``None`` when no record shows one.
    """
    source = winner.source
    trial = winning_trial(
        trials,
        winner.trial_number if source is None else source.trial_number,
        None if source is None else source.attempt_id,
    )
    if trial is not None or winner.confound is None:
        return None if trial is None else trial_code_state(trial)
    check = winner.confound["checks"]["code_revision"]
    if check["verdict"] == "n/a":
        return None
    states = [s for s in check["detail"]["states"] if winner.trial_number in s["trials"]]
    return states[0] if len(states) == 1 else None


def read_winners(experiment: Experiment) -> WinnersRead:
    """Read the latest generation's winners, falling back to published ones, writing nothing.

    :param Experiment experiment: Config locating the publication; drift from it is labeled.
    :raises StudyStorageUnavailableError: No study has started at the configured root.
    :raises PublicationAccessError: This user cannot validate the publication.
    :raises PublicationIntegrityError: The publication is corrupt.
    :raises WinnerIntegrityError: An unpublished winner's producing snapshot is unusable.
    :return WinnersRead: The winners and the labels around them, in plan order.
    """
    # Published winners stay readable while an explicit journal's drive is not mounted.
    require_study(experiment, reads_ledger=False)
    ledger = validate_ledger(experiment)
    selection = _read_generation_selection(experiment)
    generation_id, publication = selection.latest_id, selection.publication
    root = _experiment_dir(experiment)
    raise_for_unusable_publication(
        experiment.experiment, publication.state, publication.error, root
    )
    is_published = publication.validated is not None and generation_id == publication.generation_id
    validated = publication.validated if is_published else None
    producing = (
        _load_generation_experiment(root, generation_id)
        if generation_id is not None and not is_published
        else experiment
    )
    planned = producing.phases if validated is None else validated.phase_plan
    plan = [(phase.name, phase.comment) for phase in planned]
    names = [name for name, _ in plan]
    winner_records = _capture_winners(experiment, publication, generation_id, names)
    captured = read_every_phase_study(ledger, names, failures={})
    views = {
        view.phase: view
        for view in _represented_winners(
            experiment,
            publication,
            generation_id,
            names,
            winners=winner_records,
            ledger=ledger,
            captured=captured,
            fallback_published=True,
        )
    }
    matches = None
    if validated is not None:
        matches = generation_config_matches(
            experiment,
            validated.generation_id,
            validated.summary.get("config_fingerprint"),
            phase_count=len(validated.phase_plan),
        )
        if matches is True:
            plan.extend((phase.name, phase.comment) for phase in experiment.phases[len(names) :])
    bases: dict[str | None, JsonObject] = {}
    phases: list[WinnersPhase] = []
    for name, comment in plan:
        view = views.get(name)
        published = publication.validated if view is not None and view.is_published else None
        base = (
            published.argparse_trainer_config
            if published is not None
            else producing.trainer_config
            if generation_id is not None and producing.override_format == "argparse"
            else None
        )
        if view is not None and base is not None:
            bases[view.generation_id] = base
        if published is not None:
            comment = next(phase.comment for phase in published.phase_plan if phase.name == name)
        phases.append(
            WinnersPhase(
                name=name,
                comment=comment,
                winner=view,
                metric_name=(
                    producing.metric.name if published is None else str(published.metric["name"])
                ),
                record=(
                    None
                    if view is None or view.generation_id is None
                    else _generation_winner_path(experiment, view.generation_id, name)
                ),
            )
        )
    return WinnersRead(
        generation_id=generation_id,
        generation_dir=None if generation_id is None else _generation_dir(root, generation_id),
        experiment_dir=root,
        is_published=is_published,
        publication=validated,
        publication_matches=matches,
        trainer_bases=bases,
        phases=tuple(phases),
    )


def study_addresses(
    experiment: Experiment, studies: Mapping[str, Sequence[optuna.Study]]
) -> tuple[dict[str, StudyAddress], dict[str, tuple[str, ...]]]:
    """Address the study each phase's next run reads, from the latest winners' parent values.

    :param Experiment experiment: Config the next run would use.
    :param Mapping[str, Sequence[optuna.Study]] studies: Phase studies from one journal capture.
    :return tuple[dict[str, StudyAddress], dict[str, tuple[str, ...]]]: Addresses by phase, for the
        phases whose address resolves, and the parents whose next winner could change each one
        (:func:`replay_addresses`).
    """
    selection = _read_generation_selection(experiment)
    latest = _latest_parent_overrides(experiment, selection.publication, selection.latest_id)
    return replay_addresses(experiment, studies, latest)


def _addressed_phase_studies(
    experiment: Experiment,
    studies: Mapping[str, Sequence[optuna.Study]],
    overrides: Mapping[str, JsonObject],
) -> tuple[dict[str, optuna.Study], dict[str, PhaseRefusal]]:
    """Choose the studies and pending notices from captured parent winners and the journal.

    :param Experiment experiment: Current experiment configuration.
    :param Mapping[str, Sequence[optuna.Study]] studies: Captured studies by phase.
    :param Mapping[str, JsonObject] overrides: Fallback parent values captured before the studies.
    :return tuple[dict[str, optuna.Study], dict[str, PhaseRefusal]]: Addressed studies and notices.
    """
    addresses, unresolved = replay_addresses(experiment, studies, overrides)
    addressed = {
        phase: study
        for phase, address in addresses.items()
        if (study := study_named(studies.get(phase, ()), address.name)) is not None
    }
    return addressed, _pending_study_notices(experiment, studies, addresses, unresolved)


def _read_status(
    experiment: Experiment,
    *,
    generation_id: str | None,
    trial_generation_id: str | None,
    comparison_experiment: Experiment | None,
    latest: bool = False,
    ledger: ValidatedLedger | None = None,
    selection: GenerationSelection | None = None,
) -> StatusCapture:
    """Capture the status :func:`read_status` projects, with the resolution behind it.

    :param Experiment experiment: Experiment whose phases are inspected.
    :param str | None generation_id: Generation to represent.
    :param str | None trial_generation_id: Generation whose trials ``generation_trials`` counts.
    :param Experiment | None comparison_experiment: Current config for the drift verdicts.
    :param bool latest: Represent the current generation when its namespace exists.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :param GenerationSelection | None selection: Reuse the caller's pointer resolution, or read both here.
    :raises ArtifactRootConflictError: The root is unreadable or bound to another owner.
    :raises ValueError: ``generation_id`` or ``trial_generation_id`` is not a safe name.
    :return StatusCapture: The status, its pointer resolution and the captured studies.
    """
    ledger = validate_ledger(experiment) if ledger is None else ledger
    if selection is None:
        selection = _read_generation_selection(experiment)
    current_generation_id = selection.current_id
    publication = selection.publication
    published_generation_id = selection.published_id
    represented_generation_id = selection.latest_id if latest else published_generation_id
    if generation_id is not None:
        represented_generation_id = _validate_safe_name("generation", generation_id)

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

    # Prefer the represented generation's recorded metric semantics, else ``experiment``'s.
    metric_payload: JsonObject = _metric_semantics_payload(experiment.metric)
    configured_names = [phase.name for phase in experiment.phases]
    result_phase_plan = configured_names
    result_context: ResultContext = "current_config"
    summary_payload: Mapping[str, object] | None
    if validated is not None:
        summary_payload = validated.summary
        summary_present = True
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
        if represented_generation_id is not None:
            summary_present = _generation_summary_path(
                experiment, represented_generation_id
            ).is_file()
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
    published_config_matches_current = generation_config_matches(
        comparison_experiment or experiment,
        represented_generation_id,
        stored_fingerprint,
        phase_count=len(result_phase_plan),
        load=partial(_load_generation_provenance, _experiment_dir(experiment)),
    )

    # A generation can choose a winner while the journal is being read. Capture all
    # winners used for display and study addresses first, reusing the same capture
    # when both uses name the latest generation.
    same_generation = represented_generation_id == selection.latest_id
    names = dict.fromkeys([*configured_names, *result_phase_plan])
    represented = _capture_winners(
        experiment,
        publication,
        represented_generation_id,
        names if same_generation else result_phase_plan,
    )
    latest_records = (
        represented
        if same_generation
        else _capture_winners(experiment, publication, selection.latest_id, configured_names)
    )
    overrides = _latest_parent_overrides(
        experiment, publication, selection.latest_id, winners=latest_records
    )
    published_winners = published.winners if experiment.persistent and published is not None else {}
    failures: dict[str, Exception] = {}
    every = (
        read_every_phase_study(ledger, names, failures=failures)
        if ledger.storage_url is not None
        else {name: [] for name in names}
    )
    judge = _identity_judge(experiment, selection.latest_id, every)
    addressed, pending = _addressed_phase_studies(judge, every, overrides)

    latest_winners = (
        {
            view.phase: view
            for view in _represented_winners(
                experiment,
                publication,
                represented_generation_id,
                result_phase_plan,
                winners=represented,
                ledger=ledger,
                captured=every,
                fallback_published=True,
                comparison_experiment=comparison_experiment,
            )
        }
        if latest and generation_id is None and publication.state in {"ok", "absent"}
        else None
    )
    winners_present = represented if latest_winners is None else latest_winners

    phases: list[PhaseStatus] = []
    for phase in experiment.phases:
        stats = _PhaseTrialStats({}, False, {}, None)
        try:
            if (failure := failures.get(phase.name)) is not None:
                raise failure
            if ledger.storage_url is not None:
                winner = published_winners.get(phase.name)
                stats = phase_trial_stats(
                    addressed.get(phase.name),
                    experiment,
                    every[phase.name],
                    None if winner is None else published_trial_ref(winner),
                )
        except StudySchemaMismatchError:
            raise
        except Exception as exc:
            log_storage_read_failure(ledger, phase, exc)
        notice = pending.get(phase.name)
        study = addressed.get(phase.name) if stats.available else None
        phases.append(
            PhaseStatus(
                phase=phase.name,
                stats=stats,
                # Unread trials leave the target at n_trials; a phase with no study yet
                # completes where a fresh one does.
                target=(
                    _trial_target(phase, ())
                    if study is None
                    else effective_target(study, experiment, phase)
                    if stats.available
                    else phase.n_trials
                ),
                generation_trials=(
                    dict(stats.generation_counts.get(trial_scope_generation_id, {}))
                    if trial_scope_generation_id
                    else {}
                ),
                published_study_unavailable=(
                    phase.name in published_winners and not stats.published_trial_available
                ),
                winner_present=phase.name in winners_present,
                reread_pending=notice if isinstance(notice, PendingRereadNotice) else None,
            )
        )
    return StatusCapture(
        experiment=experiment.experiment,
        current_generation_id=current_generation_id,
        published_generation_id=published_generation_id,
        represented_generation_id=represented_generation_id,
        is_published=is_published,
        result_context=result_context,
        published_config_matches_current=published_config_matches_current,
        result_phase_plan=tuple(result_phase_plan),
        metric=metric_payload,
        phases=tuple(phases),
        summary_present=summary_present,
        publication=publication,
        addressed=addressed,
        pending=pending,
        every=every,
        represented_winners=represented,
        identity_judge=judge,
        latest_winners=latest_winners,
    )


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


def _latest_parent_overrides(
    experiment: Experiment,
    publication: PublicationPointer,
    latest_id: str | None,
    *,
    winners: Mapping[str, Winner] | None = None,
) -> dict[str, JsonObject]:
    """Read each phase's latest winner's overrides, falling back to the published winner's.

    :param Experiment experiment: Experiment whose phases are addressed.
    :param PublicationPointer publication: The read's publication resolution.
    :param str | None latest_id: The latest generation id.
    :param Mapping[str, Winner] | None winners: A capture of the latest generation, or None to capture it here.
    :return dict[str, JsonObject]: Effective overrides by phase for the winners present.
    """
    validated = publication.validated
    overrides: dict[str, JsonObject] = {}
    if winners is None:
        winners = _capture_winners(
            experiment, publication, latest_id, (phase.name for phase in experiment.phases)
        )
    for phase in experiment.phases:
        winner = winners.get(phase.name)
        if winner is None and validated is not None:
            winner = validated.winners.get(phase.name)
        if winner is not None:
            overrides[phase.name] = dict(winner.effective_overrides)
    return overrides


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
    #: Rows counting toward the phase's target.
    finished: int
    #: Finished trials at which the engine completes the phase.
    target: int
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
    #: The distinct code states the trials recorded at launch, empty unless there are two or more.
    code_states: tuple[CodeStateGroup, ...] = ()
    #: Rows a parent's winner filled without training, by the phase that trained each.
    taken: tuple[tuple[str, int], ...] = ()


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
                    # Shown only for a phase that took, so every other phase reads as before.
                    and (key != "taken_trials" or value)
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
    return _experiment_status(experiment, generation_id=generation_id, ledger=ledger)[0]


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
    payload, capture = _experiment_status(
        experiment, generation_id=None, ledger=ledger, run_active=run_active
    )
    studies = dict(capture.addressed)
    refusals, pruned = (
        _phase_refusals(capture.identity_judge, studies, capture.pending)
        if experiment.persistent
        else ({}, {})
    )
    return StatusInspection(
        payload,
        refusals,
        studies,
        pruned,
        _unsettled_trial_count(capture.every[phase.name] for phase in experiment.phases),
    )


def _experiment_status(
    experiment: Experiment,
    *,
    generation_id: str | None,
    ledger: ValidatedLedger | None,
    run_active: bool = False,
) -> tuple[JsonObject, StatusCapture]:
    """Build the status payload and keep the capture it projects.

    :param Experiment experiment: Experiment to inspect.
    :param str | None generation_id: Generation pin, disabling the published fallback.
    :param ValidatedLedger | None ledger: Validated ledger, or ``None`` to validate here.
    :param bool run_active: The current generation may be live.
    :return tuple[JsonObject, StatusCapture]: The payload and the capture it projects.
    """
    require_study(experiment)
    capture = _read_status(
        experiment,
        generation_id=generation_id,
        trial_generation_id=None,
        comparison_experiment=None,
        latest=True,
        ledger=ledger,
    )
    status = capture.payload()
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
    return json_object(payload), capture


#: ``(header, getter)`` pairs for the columns every trial table starts with.
_CORE_TRIAL_COLUMNS: tuple[
    tuple[str, Callable[[optuna.trial.FrozenTrial, Experiment], JsonValue]], ...
] = (
    ("trial", lambda trial, _: trial.number),
    ("state", _trial_count_state),
    ("value", lambda trial, _: trial.value),
    ("params", lambda trial, _: dict(trial.params)),
    ("duration_s", lambda trial, _: number_or_none(trial.user_attrs.get(DURATION_ATTR))),
    (
        "trial_dir",
        lambda trial, experiment: (
            None
            if (path := _recorded_trial_dir(trial, _experiment_dir(experiment))) is None
            else str(path)
        ),
    ),
)
_REPEAT_GROUP_COLUMN = "repeat_group"
_RERUN_OF_COLUMN = "rerun_of"
_TAKEN_FROM_COLUMN = "taken_from"
_WINNER_COLUMN = "winner"


def _row_reason(
    trial: optuna.trial.FrozenTrial, experiment: Experiment, replacements: Mapping[int, int]
) -> str | None:
    """Give a trial row's reason, naming the trial that took the slot of one stopped before launch.

    That replacement shows no rerun link, so this row is where the two meet.

    :param optuna.trial.FrozenTrial trial: The row's trial.
    :param Experiment experiment: Config whose bounds judge a measured trial.
    :param Mapping[int, int] replacements: Trial queued in each source's place, by source.
    :return str | None: :func:`~phasesweep.engine.bounds.trial_reason`, such as
        ``orchestrator interrupted by SIGTERM; never launched, replaced by trial 2``.
    """
    reason = trial_reason(trial, experiment)
    replacement = replacements.get(trial.number)
    if replacement is None or not _stopped_before_launch(trial, _experiment_dir(experiment)):
        return reason
    return f"{reason}, replaced by trial {replacement}"


def _trial_table(
    experiment: Experiment,
    phase: Phase,
    study: optuna.Study | None,
    winner: PhaseWinnerView | None,
    *,
    available: bool = True,
    refusal: PhaseRefusal | None = None,
    growth: tuple[tuple[int, str], ...] = (),
    pruned: tuple[int, ...] = (),
    studies: Sequence[optuna.Study] = (),
) -> TrialTable:
    """Build one phase's table from its study's trials and the winner the publication holds for it.

    Rows group by the repeat axis the study recorded, as selection ranks them.

    :param Experiment experiment: Experiment whose metric and constraint bounds judge the trials.
    :param Phase phase: The configured phase the trials belong to.
    :param optuna.Study | None study: The phase's addressed study, or ``None`` when it has none
        or the trials could not be read.
    :param PhaseWinnerView | None winner: The published winner for the phase, if any.
    :param bool available: ``False`` when the trials could not be read, so ``study`` is ``None``.
    :param PhaseRefusal | None refusal: Why the phase refuses a run or waits to re-read.
    :param tuple[tuple[int, str], ...] growth: The search-space growths the study recorded.
    :param tuple[int, ...] pruned: Finished trials whose directory is gone.
    :param Sequence[optuna.Study] studies: Every study of the phase, from the same capture.
    :return TrialTable: The rows and the columns they carry.
    """
    trials = [] if study is None else study.get_trials(deepcopy=False)
    axis = study_repeat_axis(study, phase)
    groups = group_labels_for(trials, axis)
    observed = sorted(
        {name for t in trials for name in t.user_attrs if name.startswith(OBSERVED_PREFIX)}
    )
    by_number = {trial.number: trial for trial in trials}
    root = _experiment_dir(experiment)
    sources = {trial.number: _rerun_source(by_number, trial, root) for trial in trials}
    reruns = any(source is not None for source in sources.values())
    replacements = {
        source: trial.number
        for trial in trials
        if type(source := trial.user_attrs.get(RERUN_OF_ATTR)) is int
    }
    reasons = {trial.number: _row_reason(trial, experiment, replacements) for trial in trials}
    has_reason = any(reasons.values())
    taken = {} if study is None else taken_rows(study)
    columns = (
        *(header for header, _ in _CORE_TRIAL_COLUMNS),
        *([] if axis is None else [_REPEAT_GROUP_COLUMN]),
        *([_RERUN_OF_COLUMN] if reruns else []),
        *([_TAKEN_FROM_COLUMN] if taken else []),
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
            row[_RERUN_OF_COLUMN] = sources[trial.number]
        if taken:
            source = taken.get(trial.number)
            row[_TAKEN_FROM_COLUMN] = None if source is None else source.label
        for name in observed:
            row[name] = number_or_none(trial.user_attrs.get(name))
        if has_reason:
            row["reason"] = reasons[trial.number]
        row[_WINNER_COLUMN] = "*" if _stands_under_winner(trial, standing) else ""
        rows.append(row)
    code_groups = study_code_states(trials)
    states = [_trial_run_state(trial) for trial in trials]
    states_counted = Counter(states)
    states_counted["INTERRUPTED"] = len(_unreplaced_attempts(trials, interrupted=True))
    return TrialTable(
        phase=phase.name,
        available=available,
        columns=columns,
        rows=tuple(rows),
        finished=len(_finished_trials(trials)),
        target=(
            phase.n_trials
            if not available
            else _trial_target(phase, trials)
            if study is None
            else effective_target(study, experiment, phase)
        ),
        uncounted=tuple(
            (state, states_counted[state])
            for state in TRIAL_STATE_NAMES
            if state not in FINISHED_TRIAL_STATES and states_counted[state]
        ),
        groups=() if axis is None else _repeat_group_views(experiment, axis, trials, rows, groups),
        refusal=refusal,
        growth=growth,
        pruned=pruned,
        checkpoint_warnings=() if winner is None else winner.checkpoint_warnings,
        reruns=_interrupted_reruns(
            trials,
            standing,
            producers=producing_attempts(producer_studies_for(studies), root=root),
            root=root,
        ),
        code_states=tuple(code_groups) if len(code_groups) > 1 else (),
        taken=tuple(sorted(Counter(source.phase for source in taken.values()).items())),
    )


def _repeat_group_views(
    experiment: Experiment,
    axis: RepeatAxis,
    trials: Sequence[optuna.trial.FrozenTrial],
    rows: Sequence[JsonObject],
    labels: Mapping[int, int],
) -> tuple[RepeatGroupView, ...]:
    """Summarize every represented configuration using the trial table's group labels.

    :param Experiment experiment: Experiment whose selection bounds apply.
    :param RepeatAxis axis: The phase's repeat axis and reducer.
    :param Sequence[optuna.trial.FrozenTrial] trials: The phase's trials.
    :param Sequence[JsonObject] rows: Member rows carrying group and winner labels.
    :param Mapping[int, int] labels: Group label by trial number.
    :return tuple[RepeatGroupView, ...]: Groups in ascending label order.
    """
    ranking = _rank_groups(trials, experiment, axis)
    eligible = {labels[group.representative]: group for group in ranking.groups}
    marked = {row["trial"] for row in rows if row["winner"] == "*"}
    by_number = {trial.number: trial for trial in trials}
    views: list[RepeatGroupView] = []
    for label in sorted(set(labels.values())):
        found = ranking.standing.get(label, [])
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
                value = number_or_none(raw)
                if name.startswith(OBSERVED_PREFIX) and value is not None and math.isfinite(value):
                    observations.setdefault(name[len(OBSERVED_PREFIX) :], []).append(value)
        group = eligible.get(label)
        views.append(
            RepeatGroupView(
                group=label,
                params={
                    name: value
                    for name, value in by_number[label].params.items()
                    if name != axis.key
                },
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
    selection = _read_generation_selection(experiment)
    publication = selection.publication
    published_generation_id = selection.published_id
    represented_generation_id = selection.latest_id if latest else published_generation_id
    tables: list[TrialTable] = []
    unreadable: StudyStorageUnavailableError | None = None
    names = [phase.name for phase in experiment.phases]
    every: dict[str, list[optuna.Study]] = {name: [] for name in names}
    latest_records = _capture_winners(experiment, publication, selection.latest_id, names)
    represented = (
        latest_records
        if represented_generation_id == selection.latest_id
        else _capture_winners(experiment, publication, represented_generation_id, names)
    )
    overrides = _latest_parent_overrides(
        experiment, publication, selection.latest_id, winners=latest_records
    )
    studies: Mapping[str, optuna.Study] = {}
    pending: Mapping[str, PhaseRefusal] = {}
    judge = experiment
    try:
        every = read_every_phase_study(ledger, names)
        judge = _identity_judge(experiment, selection.latest_id, every)
        studies, pending = _addressed_phase_studies(judge, every, overrides)
    except StudyStorageUnavailableError as exc:
        unreadable = exc
    winners = {
        view.phase: view
        for view in _represented_winners(
            experiment,
            publication,
            represented_generation_id,
            names,
            winners=represented,
            ledger=ledger,
            captured=every,
            fallback_published=latest,
        )
    }
    refusals, prunings = _phase_refusals(judge, studies, pending)
    for phase in experiment.phases:
        if unreadable is not None:
            log_storage_read_failure(ledger, phase, unreadable, logger=log)
            tables.append(_trial_table(experiment, phase, None, None, available=False))
            continue
        study = studies.get(phase.name)
        refusal = refusals.get(phase.name)
        if study is None:
            tables.append(
                _trial_table(
                    experiment,
                    phase,
                    None,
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
                study,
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
