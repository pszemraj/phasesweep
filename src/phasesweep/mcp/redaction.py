"""Build outbound payloads from path-free status, winner and catalog views."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, TypeAlias

from phasesweep.engine.read import ResultContext
from phasesweep.engine.state import FINISHED_TRIAL_STATES, TRIAL_STATE_NAMES
from phasesweep.mcp.errors import sync_tracking_command
from phasesweep.mcp.registry import VisibleParamsPolicy
from phasesweep.mcp.snapshots import (
    McpPublicationState,
    MetricSnapshot,
    StatusSnapshot,
    WinnerSnapshot,
)
from phasesweep.runtime.json import JsonObject, JsonValue, json_object

ResultSource: TypeAlias = Literal[
    "current_shared_study",
    "frozen_run_snapshot",
    "terminal_snapshot_unavailable",
]


def intersect_visible_params(
    launch_policy: VisibleParamsPolicy,
    current_policy: VisibleParamsPolicy,
) -> VisibleParamsPolicy:
    """Return the non-escalating intersection of two visibility policies.

    :param VisibleParamsPolicy launch_policy: Visibility authorized when the run launched.
    :param VisibleParamsPolicy current_policy: Visibility authorized by the current catalog.
    :return VisibleParamsPolicy: Policy no broader than either input.
    """
    if launch_policy == "none" or current_policy == "none":
        return "none"
    if launch_policy == "all":
        return current_policy
    if current_policy == "all":
        return launch_policy
    current_keys = set(current_policy)
    return [key for key in launch_policy if key in current_keys]


def _visible_winner_params(
    params: Mapping[str, object], policy: VisibleParamsPolicy
) -> tuple[JsonObject, bool]:
    """Filter sampled winner params and report whether any value was withheld.

    :param Mapping[str, object] params: Sampled winner parameters to filter.
    :param VisibleParamsPolicy policy: Visibility policy or allowlist to apply.
    :raises ValueError: A visible value is outside the JSON model, which a sampled
        parameter read from Optuna's JSON-backed storage or a frozen snapshot never is.
    :return tuple[JsonObject, bool]: Filtered parameters and whether any value was withheld.
    """
    if policy == "all":
        return json_object(params), False
    if policy == "none":
        return {key: "<redacted>" for key in params}, bool(params)
    visible = set(policy)
    return (
        json_object(
            {key: value if key in visible else "<redacted>" for key, value in params.items()}
        ),
        any(key not in visible for key in params),
    )


def _tie_groups_payload(
    view: WinnerSnapshot, policy: VisibleParamsPolicy
) -> list[JsonValue] | None:
    """Apply the winner parameter policy to every overlapping configuration.

    :param WinnerSnapshot view: Live or frozen phase winner.
    :param VisibleParamsPolicy policy: Catalog parameter visibility.
    :return list[JsonValue] | None: Redacted comparison objects, or null when trial details
        are unavailable.
    """
    if view.tie_groups is None:
        return None
    public: list[JsonValue] = []
    for group in view.tie_groups:
        payload = json_object(group.model_dump(mode="json"))
        payload["params"] = _visible_winner_params(group.params, policy)[0]
        public.append(payload)
    return public


def _run_wrote_generation(
    result_source: ResultSource, current_generation_id: str | None, run_id: str | None
) -> bool | None:
    """Say whether the queried run wrote its own generation.

    A run that claims its generation moves the current pointer to its run ID.

    :param ResultSource result_source: Where the result facts came from.
    :param str | None current_generation_id: Current generation the facts record.
    :param str | None run_id: Queried run, or ``None`` when no run is queried.
    :return bool | None: Whether it wrote one, or ``None`` for an unavailable snapshot.
    """
    if result_source == "terminal_snapshot_unavailable":
        return None
    return run_id is not None and current_generation_id == run_id


def winners_payload(
    experiment_id: str,
    views: Sequence[WinnerSnapshot],
    *,
    metric: MetricSnapshot,
    declared_phases: list[str],
    result_source: ResultSource,
    publication_integrity: McpPublicationState,
    current_generation_id: str | None,
    run_id: str | None = None,
    represented_generation_id: str | None = None,
    visible_params: VisibleParamsPolicy = "none",
    result_context: ResultContext = "current_config",
    published_config_matches_current: bool | None = None,
) -> JsonObject:
    """Build the ``get_run_results`` payload from live or frozen winners.

    Expose sampled params under the visibility policy; omit effective overrides, fixed
    values and inherited values.

    :param str experiment_id: Catalog id whose winners are being returned.
    :param Sequence[WinnerSnapshot] views: Live winners projected by
        :func:`phasesweep.mcp.snapshots.winner_snapshot`, or the frozen ones.
    :param MetricSnapshot metric: Optimization metric and objective-evidence
        kind the represented generation recorded.
    :param list[str] declared_phases: Phase plan the represented generation
        published under, in execution order.
    :param ResultSource result_source: Whether results came from current shared
        state or a frozen terminal run snapshot.
    :param McpPublicationState publication_integrity: Last-success validation verdict,
        or ``unknown`` when the terminal snapshot is unavailable.
    :param str | None current_generation_id: Current generation the result facts record,
        which names ``run_id`` only when that run wrote its own generation.
    :param str | None run_id: Run id represented by a frozen snapshot, if any.
    :param str | None represented_generation_id: Generation whose results are being represented.
    :param VisibleParamsPolicy visible_params: Catalog policy for sampled param values.
    :param ResultContext result_context: Source of the metric and phase plan:
        represented generation, or current config when nothing is published.
    :param bool | None published_config_matches_current: Represented/current config
        fingerprint agreement, or ``None`` when undeterminable.
    :return JsonObject: MCP-safe winners payload.
    """
    winner_phases = {view.phase for view in views}
    missing_phases: list[JsonValue] = [
        phase for phase in declared_phases if phase not in winner_phases
    ]
    phases: list[JsonValue] = []
    for view in views:
        params, redacted = _visible_winner_params(view.params, visible_params)
        source = view.source
        winner_source: JsonObject = {
            "kind": source.kind,
            "phase": source.phase,
            "trial_number": source.trial_number,
        }
        winner_generation = (
            "unknown"
            if represented_generation_id is None
            else "represented_generation"
            if source.generation_id == represented_generation_id
            else "prior_generation"
        )
        phases.append(
            {
                "phase": view.phase,
                "winner_source": winner_source,
                "winner_generation": winner_generation,
                "metric": view.metric,
                "params": params,
                "params_redacted": redacted,
                "gates_passed": view.gates_passed,
                "incomplete": view.incomplete,
                "confound": view.confound.model_dump(mode="json"),
                "observed": dict(view.observed),
                "repeats": None if view.repeats is None else view.repeats.model_dump(mode="json"),
                "cost_advisory": (
                    view.cost_advisory
                    if visible_params == "all" or view.cost_advisory is None
                    else "A cheaper configuration is within one standard error of the winner; "
                    "the operator can inspect show-winners for its parameters."
                ),
                "cost_advisory_status": view.cost_advisory_status,
                "tie_groups": _tie_groups_payload(view, visible_params),
                "edge_advisory": (
                    view.edge_advisory
                    if visible_params == "all" or view.edge_advisory is None
                    else "No trial ran beyond the winner's value of a searched parameter; the "
                    "operator can inspect show-winners for which one."
                ),
                "edge_advisory_status": view.edge_advisory_status,
                "interrupted_reruns": view.interrupted_reruns,
                "interrupted_reruns_earlier_attempt": view.interrupted_reruns_earlier_attempt,
                "winner_interrupted_rerun": view.winner_interrupted_rerun,
            }
        )
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "result_source": result_source,
        "represented_generation_id": represented_generation_id,
        "run_wrote_generation": _run_wrote_generation(result_source, current_generation_id, run_id),
        "publication_integrity": publication_integrity,
        "result_context": result_context,
        "published_config_matches_current": published_config_matches_current,
        "metric": metric.model_dump(mode="json"),
        "declared_phase_count": len(declared_phases),
        "winner_count": len(views),
        "missing_phases": missing_phases,
        "all_phases_have_winners": not missing_phases,
        "phases": phases,
    }


def _tracking_delivery_payload(counts: Mapping[str, int], run: Mapping[str, object]) -> JsonObject:
    """Attach the retry step to a run's tracking counts once sync can acquire the lock.

    :param Mapping[str, int] counts: Pending ``records`` and unconfirmed ``creations``, and
        ``delivered`` uploads.
    :param Mapping[str, object] run: Path-free detached-run state.
    :return JsonObject: ``pending`` (records and creations together), ``delivered`` and
        ``remedy``, the retry step when anything is pending after the run ended, otherwise
        ``None``.
    """
    from phasesweep.tracking.session import count_text

    pending = counts["records"] + counts["creations"]
    remedy = None
    if pending and run["state"] != "running":
        remedy = (
            f"MLflow: {count_text(counts['records'], counts['creations'])} pending for this "
            "run; its scores and winners are unaffected. The operator can send "
            f"{'it' if pending == 1 else 'them'} with "
            f"`{sync_tracking_command(str(run['run_id']))}` (the config this run launched with)."
        )
    return {"pending": pending, "delivered": counts["delivered"], "remedy": remedy}


def status_payload(
    experiment_id: str,
    status: StatusSnapshot,
    run: JsonObject,
    *,
    tracking_delivery: Mapping[str, int] | None,
    result_source: ResultSource,
    elapsed_seconds: int | None,
) -> JsonObject:
    """Map a live or frozen status and detached-run state to the ``get_run_status`` payload.

    The this-run counts come from ``generation_trials``, which counts the trials of the
    run's own generation.

    :param str experiment_id: Catalog id whose status is being returned.
    :param StatusSnapshot status: Live status projected by
        :func:`phasesweep.mcp.snapshots.status_snapshot`, or the frozen one.
    :param JsonObject run: Path-free detached-run state.
    :param Mapping[str, int] | None tracking_delivery: This run's MLflow delivery counts,
        or ``None`` when it uses no MLflow or its config is unavailable.
    :param ResultSource result_source: Whether status came from current shared
        state or a frozen terminal run snapshot.
    :param int | None elapsed_seconds: Seconds since launch (running) or total
        run duration (terminal); ``None`` without an associated run.
    :return JsonObject: MCP-safe status payload.
    """
    phases: list[JsonValue] = []
    for phase in status.phases:
        available = phase.trial_data_available
        counts: dict[str, JsonValue] = {
            state: phase.trials.get(state, 0) for state in TRIAL_STATE_NAMES
        }
        generation_counts = {
            state: phase.generation_trials.get(state, 0) for state in TRIAL_STATE_NAMES
        }
        finished_trials_total = sum(phase.trials.get(state, 0) for state in FINISHED_TRIAL_STATES)
        finished_trials_this_run = sum(generation_counts[state] for state in FINISHED_TRIAL_STATES)
        finished_trials_before_run = max(0, finished_trials_total - finished_trials_this_run)
        target_finished_trials = phase.n_trials
        phases.append(
            {
                "phase": phase.phase,
                "trials": counts if available else None,
                "target_finished_trials": target_finished_trials,
                "finished_trials_total": finished_trials_total if available else None,
                "finished_trials_before_run": finished_trials_before_run if available else None,
                "attempts_this_run": sum(generation_counts.values()) if available else None,
                "finished_trials_this_run": finished_trials_this_run if available else None,
                "remaining_trials": (
                    max(0, target_finished_trials - finished_trials_total) if available else None
                ),
                "target_already_satisfied": (
                    finished_trials_before_run >= target_finished_trials if available else None
                ),
                "interrupted_reruns": phase.interrupted_reruns if available else None,
                "interrupted_reruns_earlier_attempt": (
                    phase.interrupted_reruns_earlier_attempt if available else None
                ),
                "winner_present": phase.winner_present,
                "trial_data_available": available,
                "published_study_unavailable": phase.published_study_unavailable,
                "reread_pending": (
                    None
                    if phase.reread_pending is None
                    else {
                        "statement": phase.reread_pending.statement,
                        "finished_trials": phase.reread_pending.finished_trials,
                    }
                ),
            }
        )
    run_id = run["run_id"]
    return {
        "experiment_id": experiment_id,
        "result_source": result_source,
        **(
            {"tracking_delivery": _tracking_delivery_payload(tracking_delivery, run)}
            if tracking_delivery is not None
            else {}
        ),
        "current_generation_id": status.current_generation_id,
        "published_generation_id": status.published_generation_id,
        "represented_generation_id": status.represented_generation_id,
        "is_published": status.is_published,
        "run_wrote_generation": _run_wrote_generation(
            result_source,
            status.current_generation_id,
            run_id if isinstance(run_id, str) else None,
        ),
        "publication_integrity": status.publication_integrity,
        "result_context": status.result_context,
        "published_config_matches_current": status.published_config_matches_current,
        "result_phase_plan": list(status.result_phase_plan),
        "metric": status.metric.model_dump(mode="json"),
        "phases": phases,
        "summary_present": status.summary_present,
        "run": run,
        "elapsed_seconds": elapsed_seconds,
    }
