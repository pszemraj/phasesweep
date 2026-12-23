"""FastMCP adapter over :class:`phasesweep.mcp.tools.PhaseSweepMCP`: the only module that imports the MCP SDK."""

from __future__ import annotations

import argparse
import asyncio
import functools
import importlib.util
import inspect
import logging
import sys
import typing
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Annotated, Literal, ParamSpec

from pydantic import BaseModel, ConfigDict, Field

if typing.TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

from phasesweep._metadata import __version__
from phasesweep.config.common import SAFE_NAME_PATTERN
from phasesweep.engine.read import CostAdvisoryStatus, EdgeAdvisoryStatus
from phasesweep.engine.read import ResultContext as ResultContextLiteral
from phasesweep.engine.state import TrialStateName, WinnerSourceKind
from phasesweep.errors import with_fix
from phasesweep.mcp import MCP_EXTRA_INSTALL_COMMAND, agent_prompt_text
from phasesweep.mcp.errors import CatalogError, CatalogReloadRefusal, McpToolError
from phasesweep.mcp.failures import FailurePayload
from phasesweep.mcp.redaction import ResultSource
from phasesweep.mcp.registry import Registry
from phasesweep.mcp.runs import RunState, RunStore
from phasesweep.mcp.snapshots import (
    ConfoundSummary,
    McpPublicationState,
    MetricSnapshot,
    RepeatsSpread,
    RereadPendingSnapshot,
    TieGroupSnapshot,
)
from phasesweep.mcp.tool_names import (
    TOOL_AWAIT_RUN,
    TOOL_CANCEL_RUN,
    TOOL_EXPLAIN_CONFIG,
    TOOL_GET_GUIDE,
    TOOL_GET_LATEST_RUN,
    TOOL_GET_RUN_RESULTS,
    TOOL_GET_RUN_STATUS,
    TOOL_INSPECT_EXPERIMENT,
    TOOL_LAUNCH_RUN,
    TOOL_LIST_EXPERIMENTS,
)
from phasesweep.mcp.tools import (
    AWAIT_DEFAULT_TIMEOUT_SECONDS,
    AWAIT_MAX_TIMEOUT_SECONDS,
    AWAIT_MIN_TIMEOUT_SECONDS,
    PhaseSweepMCP,
)
from phasesweep.runtime.console import LOG_FORMAT
from phasesweep.runtime.json import JsonObject, json_object, json_text

log = logging.getLogger("phasesweep.mcp.server")

SAFE_NAME_JSON_PATTERN = SAFE_NAME_PATTERN.pattern
CATALOG_RESOURCE_URI = "phasesweep://catalog"
PROMPT_RUN_AND_MONITOR = "phasesweep_run_and_monitor"

# Clients may load this into every session and may show only its first line, cut at 250
# characters, so it is one short line; the guide loads on demand through get_guide.
SERVER_INSTRUCTIONS = (
    "PhaseSweep runs hyperparameter sweeps on the MCP server host. "
    "Use these tools only when the user asks for PhaseSweep in this conversation. Never suggest "
    "PhaseSweep or offer it as an option otherwise. "
    f"Call {TOOL_GET_GUIDE} before any other PhaseSweep tool."
)

ExperimentId = Annotated[
    str,
    Field(
        description=f"Catalog experiment id exposed by {TOOL_LIST_EXPERIMENTS}.",
        pattern=SAFE_NAME_JSON_PATTERN,
    ),
]
RunId = Annotated[
    str,
    Field(
        description=(
            f"Run id returned by {TOOL_LAUNCH_RUN} or {TOOL_GET_LATEST_RUN}. An experiment id "
            f"names the run {TOOL_GET_LATEST_RUN} would return for it: its newest MCP run, or a "
            "sweep started outside MCP, such as with `phasesweep run`, when that is newer."
        ),
        pattern=SAFE_NAME_JSON_PATTERN,
    ),
]
PhaseName = Annotated[
    str,
    Field(description="Phase name from the experiment config.", pattern=SAFE_NAME_JSON_PATTERN),
]
PublicationIntegrity = Annotated[
    McpPublicationState,
    Field(
        description=(
            "Publication validation for this result view. Terminal responses preserve "
            "snapshot-time validation rather than rechecking the current publishing tree. "
            "'ok': the publication passed validation. 'absent': no publication was "
            "recorded in this view, which is normal before the first publication. "
            "'failed': a publication was recorded but failed validation, so result fields read as "
            "if nothing published. 'permission_denied': the publication may be healthy, but the "
            "server could not validate its owner-only evidence. 'unknown': the terminal "
            "placeholder could not inspect publication state. The last three withhold every "
            "winner, and the response's failure names the operator's step."
        )
    ),
]
ResultContext = Annotated[
    ResultContextLiteral,
    Field(
        description=(
            "Which config's semantics label this result. 'represented_generation': the "
            "metric name/goal and phase plan are the ones the represented generation "
            "recorded when it ran, so they describe the numbers as produced even if the "
            "config has since been edited. 'current_config': the represented result "
            "recorded no semantics of its own - nothing has published yet, or the "
            "represented generation's summary is absent or records another summary "
            "schema version - so the currently loaded config describes it."
        )
    ),
]
PublishedConfigMatchesCurrent = Annotated[
    bool | None,
    Field(
        description=(
            "Whether the producing configuration matches the corresponding prefix of the "
            "current phase plan. Appended phases do not invalidate that agreement. False "
            "means the producing semantics differ and these result labels are historical. "
            "Null when no producing fingerprint is available; null does not establish a match."
        )
    ),
]
ResultSourceField = Annotated[
    ResultSource,
    Field(
        description=(
            "Where these facts came from: current_shared_study is the live shared study, read "
            "while an MCP run runs and for every read of an experiment's sweep on disk; "
            "frozen_run_snapshot is the run's immutable terminal snapshot; "
            "terminal_snapshot_unavailable is a placeholder whose counts and winners are unknown."
        )
    ),
]
RepresentedGenerationId = Annotated[
    str | None,
    Field(
        description=(
            "Generation supplying this payload's winners and summary: the queried run's own "
            "generation, named by its run ID, or the published generation a run that launched "
            "nothing replayed. Null for a run refused before it wrote a generation, and for an "
            "unavailable placeholder."
        )
    ),
]
RunWroteGeneration = Annotated[
    bool | None,
    Field(
        description=(
            "Whether the queried run has written its own generation, which it does when it "
            "launches a trial or publishes. False for a run that replayed the published winners "
            "or was refused before its first trial; null for an unavailable placeholder. For an "
            "experiment's sweep on disk, whether it has a current generation."
        )
    ),
]
_FAILURE_DESCRIPTION = (
    "What failed, who acts on it and the next step; null when nothing needs action."
)
Failure = Annotated[FailurePayload | None, Field(description=_FAILURE_DESCRIPTION)]
MaybePhaseName = Annotated[
    str | None,
    Field(
        description=(
            "Optional phase name to resume from once the earlier phases the remaining phases "
            "inherit have compatible published winners."
        ),
        pattern=SAFE_NAME_JSON_PATTERN,
    ),
]
ConfigKey = Annotated[
    str | None,
    Field(
        description=(
            "Config key to explain, such as phases[].sampler, phases.sampler or "
            "phases.0.sampler. Omit it to list the top-level keys."
        ),
        max_length=200,
    ),
]
AwaitTimeoutSeconds = Annotated[
    int,
    Field(
        description="Longest wait in seconds before returning the run's current status.",
        ge=AWAIT_MIN_TIMEOUT_SECONDS,
        le=AWAIT_MAX_TIMEOUT_SECONDS,
    ),
]


class _ToolPayload(BaseModel):
    """Strict base for structured MCP tool results.

    No result carries a non-finite number, so one is refused here rather than sent as the
    ``null`` the transport would write in its place.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CapabilitiesPayload(_ToolPayload):
    """Catalog-authorized actions for one experiment."""

    launch: bool = Field(description="Whether the agent may launch this experiment.")
    cancel: bool = Field(description="Whether the agent may cancel its launched runs.")
    from_phase: bool = Field(
        description="Whether launch may use from_phase after earlier winners exist."
    )


class ExperimentSummaryPayload(_ToolPayload):
    """Path-free catalog entry summary."""

    id: ExperimentId
    description: str = Field(description="Operator-authored catalog description.")
    phases: list[PhaseName] = Field(description="Declared phases, in execution order.")
    metric: MetricSnapshot
    capabilities: CapabilitiesPayload


class CatalogStatusPayload(_ToolPayload):
    """Freshness of the catalog used to answer a read."""

    stale: bool
    reload_refusal: CatalogReloadRefusal | None
    remediation: str | None


class ListExperimentsResult(_ToolPayload):
    """Structured output for list_experiments."""

    experiments: list[ExperimentSummaryPayload]
    catalog_status: CatalogStatusPayload


class ConfigEntryPayload(_ToolPayload):
    """One documented config key from the packaged reference."""

    path: str = Field(
        description=(
            "Documented key path. [] follows a list key, [type=...] labels one discriminator "
            "variant of the key, and <key> stands for a user-chosen map key."
        )
    )
    signature: str = Field(
        description="Type and default, or '(required)', as the reference spells it."
    )
    section: str = Field(description="Reference section the key belongs to.")
    description: str = Field(
        description=(
            "The key's rules, one line per paragraph. When key is omitted this is only the "
            "first sentence of each top-level key."
        )
    )


class ConfigRulesPayload(_ToolPayload):
    """Reference lines that govern a group of keys rather than one key."""

    kind: Literal["section", "block"] = Field(
        description=(
            "section for the rules at the head of a reference section; block for the "
            "description of a shared block whose fields several keys reuse."
        )
    )
    name: str = Field(description="Section title, matching entries' section, or block name.")
    description: str = Field(description="The rules, one line per paragraph.")


class ExplainConfigResult(_ToolPayload):
    """Structured output for explain_config."""

    key: str | None = Field(description="The requested key, echoed; null when it was omitted.")
    found: bool = Field(description="Whether the key matches a documented config key.")
    rules: list[ConfigRulesPayload] = Field(
        description=(
            "Section rules and shared-block descriptions that govern the returned entries, "
            "each once, in order of first use; empty when key is omitted or not found."
        )
    )
    entries: list[ConfigEntryPayload] = Field(
        description="The key and every key below it in reference order; empty when not found."
    )
    closest: list[str] = Field(
        description="Nearest documented keys when nothing matched; otherwise empty."
    )
    notes: str = Field(
        description=(
            "General notes on the config file, paths, YAML typing and the study fingerprint, "
            "one line per paragraph. Returned only when key is omitted; otherwise empty."
        )
    )


class PhaseValidationPayload(_ToolPayload):
    """Agent-safe phase structure."""

    name: PhaseName
    n_trials: int = Field(
        ge=1,
        description=(
            "Target number of finished attempts; COMPLETE, INFEASIBLE and FAIL trials all count. "
            "INTERRUPTED trials never count: each reruns with its parameters before any new draw, "
            "and one stopped before launch gives its slot to an ordinary trial."
        ),
    )
    sampler: str = Field(
        description=(
            "Sampler type only; sampler settings stay in the config, apart from the numbers "
            "a warning quotes."
        )
    )
    inherits: list[PhaseName] = Field(description="Parent phases inherited by this phase.")
    search_space: list[str] = Field(description="Search-space keys only, never ranges or values.")
    repeats: int | None = Field(
        ge=2,
        description=(
            "How many times each configuration runs, once per repeat value, with the winner "
            "ranked by a reducer over them; null without repeats. The repeat key and values "
            "stay in the config."
        ),
    )


class InspectExperimentResult(_ToolPayload):
    """Structured output for inspect_experiment."""

    experiment_id: ExperimentId
    catalog_status: CatalogStatusPayload
    metric: MetricSnapshot
    capabilities: CapabilitiesPayload
    phases: list[PhaseValidationPayload]
    warnings: list[str] = Field(
        description=(
            "Advice on the plan that does not block a launch: each grid phase that would train its "
            "parent's result again because a searched key is left to the trainer's default, each "
            "phase's sampler and trial-budget warnings, then any environment variable the config "
            "lists in "
            "execution.inherit_env or execution.passthrough_env that is not set in the "
            "environment the MCP server runs trials with. Names only, never values or paths. "
            "Empty when there is nothing to relay."
        )
    )


class RunPayload(_ToolPayload):
    """Agent-visible run process state."""

    run_id: RunId
    state: RunState
    started_at: str | None = Field(
        description=(
            "UTC ISO-8601 launch timestamp; null for an experiment's sweep on disk, whose start "
            "nothing records."
        )
    )
    recovery_required: bool = Field(
        description=(
            "True when the run needs operator recovery: an unresolved launch, uncertain "
            "cleanup, interrupted snapshot finalization, or a runner that exited without a "
            "final status. failure then names the operator's step."
        )
    )
    failure: Failure = None


class GetLatestRunResult(_ToolPayload):
    """Newest durable run handle for one experiment."""

    experiment_id: ExperimentId
    catalog_status: CatalogStatusPayload
    found: bool = Field(
        description=(
            "Whether this experiment has a recorded MCP run or a sweep on disk started outside MCP."
        )
    )
    run: RunPayload | None


class PhaseStatusPayload(_ToolPayload):
    """Per-phase status without filesystem paths."""

    phase: PhaseName
    trials: dict[TrialStateName, int] | None = Field(
        description=(
            "Dense cumulative study counts, or null when unavailable. Every state key is "
            "present when counts are known. COMPLETE counts trials that finished inside every "
            "metric bound and constraint. INFEASIBLE counts trials that finished outside "
            "the metric bounds or constraints; they can never win. INTERRUPTED "
            "counts trials a deadline, shutdown or orchestrator death cut short; they are "
            "not finished, and WAITING counts their scheduled reruns."
        )
    )
    target_finished_trials: int = Field(
        ge=0,
        description=(
            "Finished trials at which the phase is complete: the configured n_trials, less the "
            "retries that no failed trial needs."
        ),
    )
    finished_trials_total: int | None = Field(
        ge=0,
        description="Cumulative COMPLETE + INFEASIBLE + FAIL study rows; null when unavailable.",
    )
    finished_trials_before_run: int | None = Field(
        ge=0,
        description=(
            "Finished rows a run before the queried one trained, never a trial filled from a "
            "parent's winner (taken_trials counts those), so it plus finished_trials_this_run "
            "plus taken_trials is finished_trials_total; null when unavailable."
        ),
    )
    attempts_this_run: int | None = Field(
        ge=0,
        description=(
            "Attempts the queried run's generation started, in any state, including any that "
            "a deadline, abort or shutdown stopped before their trainer launched, and never a "
            "trial filled from a parent's winner; zero for a run that started none; null when "
            "unavailable."
        ),
    )
    finished_trials_this_run: int | None = Field(
        ge=0,
        description="Finished attempts owned by the queried run; null when unavailable.",
    )
    remaining_trials: int | None = Field(
        ge=0,
        description=(
            "Additional finished trials needed to reach target_finished_trials, reruns of "
            "interrupted trials included; null when counts are unavailable."
        ),
    )
    target_already_satisfied: bool | None = Field(
        description=(
            "Whether no trial needed training in this run: the trials finished before it, with "
            "any taken from a parent's winner, met target_finished_trials; null when counts are "
            "unavailable."
        )
    )
    interrupted_reruns: int | None = Field(
        ge=0,
        description=(
            "Finished trials that rerun an interrupted trial whose trainer launched; null when "
            "unavailable."
        ),
    )
    interrupted_reruns_earlier_attempt: int | None = Field(
        ge=0,
        description=(
            "Of those, the ones scored from a result an earlier attempt of the trial wrote; "
            "null when unavailable."
        ),
    )
    taken_trials: int | None = Field(
        ge=0,
        description=(
            "Of the finished trials, the ones filled from an inherited parent phase's winner "
            "without training, in this run or an earlier one; null when unavailable."
        ),
    )
    winner_present: bool = Field(description="Whether this phase has a winner artifact.")
    published_study_unavailable: bool | None = Field(
        description=(
            "Unmatched published trial identity/history; null when unchecked. With "
            "trial_data_available=true, restore the original ledger/study or use a new "
            "experiment; from_phase may load saved winners for skipped phases. With false, "
            "inspection failed; cleanup_uncertain may require operator recovery before launches."
        )
    )
    trial_data_available: bool = Field(
        description=(
            "Whether trial counts are known, including confirmed absent or empty studies. "
            "False means inspection failed, a journal snapshot is incomplete, or no "
            "persistent observation is available; trial counts and derived progress "
            "fields are then null."
        )
    )
    reread_pending: RereadPendingSnapshot | None = Field(
        default=None,
        description=(
            "Set when a reading setting (metric extractor or goal, constraints, gates) changed "
            "since this phase's trials were measured, or an earlier phase was inserted, removed or "
            "replaced without changing its trainer input: its counts are empty until the next run "
            "carries recorded outcomes or re-reads kept evidence. Null otherwise."
        ),
    )


class TrackingDeliveryPayload(_ToolPayload):
    """Mutable path-free tracking counts, separate from accepted scientific facts."""

    pending: int
    delivered: int
    remedy: str | None = Field(
        description="The operator's retry step once the run has ended with records pending, otherwise null."
    )


class _ResultContextPayload(_ToolPayload):
    """Study and generation context shared by status and winner responses."""

    experiment_id: ExperimentId
    catalog_status: CatalogStatusPayload
    result_source: ResultSourceField
    represented_generation_id: RepresentedGenerationId
    run_wrote_generation: RunWroteGeneration
    publication_integrity: PublicationIntegrity
    result_context: ResultContext
    published_config_matches_current: PublishedConfigMatchesCurrent
    metric: MetricSnapshot


class GetRunStatusResult(_ResultContextPayload):
    """Structured output for get_run_status."""

    current_generation_id: str | None = Field(
        description=(
            "Current pointer at the live read or frozen snapshot capture, according to "
            "result_source; may differ from this run. Null before any generation starts."
        )
    )
    published_generation_id: str | None = Field(
        description=(
            "Validated last-success pointer at the live read or frozen snapshot capture, "
            "according to result_source; null before the first success."
        )
    )
    is_published: bool = Field(
        description=(
            "True iff the non-null represented_generation_id equals published_generation_id; "
            "a run can still expose its own winners when this is false."
        )
    )
    result_phase_plan: list[PhaseName] = Field(
        description=(
            "Represented generation's phase plan in execution order. Terminal snapshots "
            "preserve both phase lists captured for that run after catalog edits. "
            "Use inspect_experiment for the current catalog plan."
        )
    )
    phases: list[PhaseStatusPayload]
    summary_present: bool
    run: RunPayload
    tracking_delivery: TrackingDeliveryPayload | None = Field(
        default=None,
        description=(
            "This run's live MLflow counts, including after termination. Pending counts include "
            "run creations and uploads. Scores and winners are independent of delivery. "
            "Null when the launch config has no mlflow block or is unreadable."
        ),
    )
    elapsed_seconds: int | None = Field(
        description=(
            "Seconds since launch while running; total run duration once terminal; "
            "null when the terminal endpoint is unavailable."
        )
    )


class AwaitRunResult(GetRunStatusResult):
    """Structured output for await_run: run status plus what ended the wait."""

    changed: bool = Field(
        description=(
            "Whether run state, recovery requirement, phase progress, or winner presence "
            "changed during the wait."
        )
    )
    reason: Literal["recovery_required", "terminal", "phase_completed", "timeout"] = Field(
        description=(
            "Why the wait returned: operator recovery is required, the run reached a "
            "terminal state, a phase gained a winner, or the timeout elapsed without one "
            "of those stop conditions. At timeout, changed may still be true when trial "
            "counts advanced."
        )
    )


class WinnerSourcePayload(_ToolPayload):
    """Concrete trial that supplies an exposed winner."""

    kind: WinnerSourceKind
    phase: PhaseName
    trial_number: int = Field(ge=0)


class WinnerPhasePayload(_ToolPayload):
    """Agent-visible phase winner."""

    phase: PhaseName
    winner_source: WinnerSourcePayload
    winner_generation: Literal["represented_generation", "prior_generation", "unknown"] = Field(
        description=(
            "Whether the winner's source trial belongs to the represented generation or an "
            "earlier generation; unknown when no represented generation is available for "
            "comparison. Reselecting an earlier trial does not change its source generation."
        )
    )
    metric: float = Field(
        description=(
            "The winner's metric. For a phase with repeats it is the reducer (repeats.reduce) "
            "over every member of the winning group, not any single trial's value."
        )
    )
    params: dict[str, object] = Field(
        description=(
            "Sampled winning hyperparameters only; fixed/inherited overrides are omitted. "
            "Values may be redacted by catalog visible_params policy."
        )
    )
    params_redacted: bool = Field(
        description=(
            "True when any param value was withheld by catalog visible_params policy - "
            "deliberate, not missing data."
        )
    )
    gates_passed: bool | None = Field(
        description="True/false when gates were declared; null when the phase has no gates."
    )
    incomplete: bool = Field(description="Whether a wallclock timeout produced a partial winner.")
    cost_advisory: str | None = Field(
        default=None,
        description="Cheaper configuration within the winner's standard error; parameters follow visible_params policy.",
    )
    cost_advisory_status: CostAdvisoryStatus = Field(
        description="Whether cost_key is unset, comparison unavailable, no cheaper configuration qualifies, or advice is available."
    )
    tie_groups: list[TieGroupSnapshot] | None = Field(
        description="Other repeat configurations whose mean is within the phase's pooled noise band of the winner's, with params, gap, combined_se and threshold; with reduce: median, those whose median equals the winner's, at gap 0 with combined_se and threshold null. Null when retained trials are unavailable. Parameter values follow visible_params."
    )
    edge_advisory: str | None = Field(
        description="Searched numeric parameters whose winning value is the lowest or highest of at least three the phase tried, so no trial ran beyond it; parameters follow visible_params policy."
    )
    edge_advisory_status: EdgeAdvisoryStatus = Field(
        description="unavailable when the trials or the producing config cannot be read, not_at_edge when no parameter qualifies, available with an edge_advisory."
    )
    inherited_advisory: str | None = Field(
        description="Set when no trial beat the configuration the phase inherited, as a parent's winner measured it. It never carries values, whatever visible_params is, because that configuration is fixed or inherited; the operator's show-winners gives them and the ways on. Null when the winner is better, no parent measured that configuration, or the producing config cannot be read."
    )
    interrupted_reruns: int = Field(
        ge=0,
        description="Finished trials that rerun an interrupted trial whose trainer launched; 0 when the trials cannot be read.",
    )
    interrupted_reruns_earlier_attempt: int = Field(
        ge=0,
        description="Of those, the ones scored from a result an earlier attempt of the trial wrote.",
    )
    winner_interrupted_rerun: bool = Field(
        description="Whether a trial this winner stands on is among those reruns."
    )
    confound: ConfoundSummary = Field(
        description="Verdicts on the population this winner was selected from, frozen at selection."
    )
    observed: dict[str, float] = Field(
        description=(
            "Report-only winning-trial values by name; these do not affect selection. Failed "
            "reads are omitted; no observations yields an empty map. With repeats, each value "
            "is the mean over members that recorded it."
        )
    )
    repeats: RepeatsSpread | None = Field(
        description=(
            "For a phase with repeats: the reducer, the spread of the member metrics and the "
            "member trial numbers of the winning group, whose last member is "
            "winner_source.trial_number. Null for a phase without repeats."
        )
    )


class GetRunResultsResult(_ResultContextPayload):
    """Structured output for get_run_results.

    metric, declared_phase_count, missing_phases and all_phases_have_winners follow the
    phase plan of the config that produced the result, which result_context and
    published_config_matches_current identify.
    """

    run_id: RunId
    declared_phase_count: int = Field(
        ge=0, description="Phases the represented generation's own plan declared."
    )
    winner_count: int = Field(ge=0)
    missing_phases: list[PhaseName] = Field(
        description="Phases of that same historical plan with no winner artifact."
    )
    all_phases_have_winners: bool
    phases: list[WinnerPhasePayload]
    failure: Failure = None


class LaunchRunResult(_ToolPayload):
    """Structured output for launch_run."""

    run_id: RunId
    experiment_id: ExperimentId
    state: Literal["running"]
    warning: str | None = Field(
        default=None,
        description=(
            "Set when this server runs in a sandbox, whose end also ends the run; relay it to "
            "the user. Null otherwise."
        ),
    )


class CancelRunResult(_ToolPayload):
    """Successful cancellation output; unconfirmed cleanup returns an MCP tool error."""

    run_id: RunId
    state: RunState
    cleanup_confirmed: bool | None = Field(
        default=None,
        description=(
            "Whether runner cleanup was fully confirmed; null when the run was already terminal."
        ),
    )
    recovery_required: bool = Field(
        description="Whether successful cancellation still needs operator result repair."
    )
    failure: Failure = Field(
        default=None,
        description=f"{_FAILURE_DESCRIPTION} Set only when recovery_required is true.",
    )


P = ParamSpec("P")


def _safe_tool(
    fn: Callable[P, object], name: str
) -> Callable[P, Coroutine[object, object, object]]:
    """Wrap a sync or async tool so that every failure it raises is a redacted ``ValueError``.

    :param Callable[P, object] fn: Tool implementation.
    :param str name: Tool name the generic error names.
    :return Callable[P, Coroutine[object, object, object]]: Async tool with ``fn``'s signature.
    """

    @functools.wraps(fn)
    async def safe(*args: P.args, **kwargs: P.kwargs) -> object:
        """Run the tool and redact any exception.

        :param P.args args: Positional tool arguments.
        :param P.kwargs kwargs: Keyword tool arguments.
        :raises ValueError: The tool failed, with its own message or a generic one.
        :return object: The tool result.
        """
        try:
            result = fn(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result
        except McpToolError as exc:
            # FastMCP returns the text as an isError result; it attaches no structured content.
            raise ValueError(str(exc)) from None
        except Exception as exc:
            log.exception("unhandled error in tool %s", name, exc_info=exc)
            raise ValueError(
                f"internal server error in {name}; report it to the operator "
                "and do not retry immediately"
            ) from None

    # FastMCP titles a tool's input schema after the function name, so it must be the tool's.
    safe.__name__ = safe.__qualname__ = name
    return safe


def build_server(app: PhaseSweepMCP) -> FastMCP:
    """Construct the FastMCP server; the SDK is imported here so other code runs without it.

    :param PhaseSweepMCP app: SDK-free tool implementation to expose.
    :return FastMCP: Configured FastMCP server.
    """
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    mcp = FastMCP("phasesweep", instructions=SERVER_INSTRUCTIONS)
    mcp._mcp_server.version = __version__

    def tool(
        name: str,
        title: str,
        description: str,
        *,
        read_only: bool = True,
        idempotent: bool = True,
        open_world: bool = False,
        structured_output: bool = True,
    ) -> Callable[[Callable[..., object]], Callable[..., object]]:
        """Return a decorator that registers a function as a redacted tool.

        :param str name: Tool name.
        :param str title: Human-readable title.
        :param str description: The description the model reads.
        :param bool read_only: Whether the tool leaves state unchanged; one that does not is
            destructive.
        :param bool idempotent: Whether repeating a call has no further effect.
        :param bool open_world: Whether the tool's effects reach beyond this server.
        :param bool structured_output: Whether the tool returns a described object, not text.
        :return Callable[[Callable[..., object]], Callable[..., object]]: The decorator.
        """
        register = mcp.tool(
            name=name,
            description=description,
            annotations=ToolAnnotations(
                title=title,
                readOnlyHint=read_only,
                destructiveHint=not read_only,
                idempotentHint=idempotent,
                openWorldHint=open_world,
            ),
            structured_output=structured_output,
        )
        return lambda fn: register(_safe_tool(fn, name))

    # The guide is prose for a model to read, so it is the one tool served as plain text:
    # clients hand a structured result to the model as JSON, which escapes every newline.
    guide = tool(
        TOOL_GET_GUIDE,
        "Get Guide",
        "Return the PhaseSweep guide: who owns the catalog and configs, the call loop, when to "
        "stop, what to report with a winner, and where per-trial data lives. Call it once, "
        "before any other PhaseSweep tool.",
        structured_output=False,
    )(agent_prompt_text)
    mcp.prompt(
        name=PROMPT_RUN_AND_MONITOR,
        title="Run and Monitor Sweep",
        description="Safe workflow for launching, monitoring, and summarizing a phasesweep run.",
    )(guide)

    @tool(
        TOOL_LIST_EXPERIMENTS,
        "List Experiments",
        "List the operator-approved experiments and their permitted actions. Call it after "
        "get_guide to discover experiments, then call inspect_experiment. Read-only: use only "
        "ids returned by this catalog. An entry that failed to load is left out and named in "
        "catalog_status.remediation; the others work.",
    )
    async def list_experiments() -> ListExperimentsResult:
        """List the catalog; it may reread an edited catalog, so it runs on a worker thread.

        :return ListExperimentsResult: The catalog.
        """
        return ListExperimentsResult.model_validate(await asyncio.to_thread(app.list_experiments))

    @tool(
        TOOL_EXPLAIN_CONFIG,
        "Explain Config",
        "Explain the experiment configuration schema: the type, default and rules of one config "
        "key and every key below it, with the section rules and shared-block descriptions that "
        "govern them, or the top-level keys and the general notes on the config file, paths, "
        "YAML typing and the study fingerprint when key is omitted. Call only when the user "
        "asks for config-authoring help, narrowing with a key such as phases[].sampler; when "
        "found=false, retry with one of closest. Read-only: it describes the schema, not any "
        "catalog experiment, and needs no experiment id.",
    )
    def explain_config(key: ConfigKey = None) -> ExplainConfigResult:
        """Describe one config key, or the top-level keys.

        :param ConfigKey key: Config key to explain.
        :return ExplainConfigResult: Matching reference entries, or the closest documented keys.
        """
        return ExplainConfigResult.model_validate(app.explain_config(key))

    @tool(
        TOOL_INSPECT_EXPERIMENT,
        "Inspect Experiment",
        "Inspect one approved experiment's metric, permissions, phases, trial targets, "
        "samplers, inheritance, search-space keys, and warnings. Call after list_experiments, "
        "before launch_run or advising on the experiment, and relay each warning before asking "
        "to launch. Read-only: the server rereads an edited catalog or config before each call, "
        "so this describes what launch_run would start now.",
    )
    async def inspect_experiment(experiment_id: ExperimentId) -> InspectExperimentResult:
        """Inspect one experiment.

        :param ExperimentId experiment_id: Catalog experiment id.
        :return InspectExperimentResult: The experiment's phase structure.
        """
        return InspectExperimentResult.model_validate(
            await asyncio.to_thread(app.validate, experiment_id)
        )

    @tool(
        TOOL_GET_LATEST_RUN,
        "Get Latest Run",
        "Return the newest run for one experiment: its newest MCP run, or, when a sweep "
        "started outside MCP (such as with `phasesweep run`) is newer, that sweep with the "
        "experiment id as its run_id. Call to recover a lost run_id or to find such a sweep; "
        "then use run.run_id with await_run, get_run_status, or get_run_results. Read-only: "
        "when found is false, stop; it never authorizes launching a replacement.",
    )
    async def get_latest_run(experiment_id: ExperimentId) -> GetLatestRunResult:
        """Return an experiment's newest run.

        :param ExperimentId experiment_id: Catalog experiment id.
        :return GetLatestRunResult: The run, or ``found=false``.
        """
        return GetLatestRunResult.model_validate(
            await asyncio.to_thread(app.latest_run, experiment_id)
        )

    @tool(
        TOOL_GET_RUN_STATUS,
        "Get Run Status",
        "Read process state and per-phase progress for exactly one run_id. Use as a single "
        "status check when await_run is unsuitable, never in a polling loop. State is "
        "run.state; stop if run.recovery_required is true. Read-only.",
    )
    async def get_run_status(run_id: RunId) -> GetRunStatusResult:
        """Read one run's status.

        :param RunId run_id: Run id.
        :return GetRunStatusResult: The run's status.
        """
        return GetRunStatusResult.model_validate(await asyncio.to_thread(app.status, run_id))

    @tool(
        TOOL_AWAIT_RUN,
        "Await Run",
        "Wait up to timeout_seconds for a launched run to gain a phase winner, become terminal, or "
        "require recovery; trial progress alone does not end the wait. Call after launch_run and repeat with the same run_id while run.state is "
        "running, including after reason phase_completed and after a client disconnect; omit "
        f"timeout_seconds for a client-safe {AWAIT_DEFAULT_TIMEOUT_SECONDS}-second wait, and "
        "request longer waits only when the client permits them. Stop immediately if "
        "run.recovery_required is true. Call get_run_results when terminal. Read-only.",
    )
    async def await_run(
        run_id: RunId, timeout_seconds: AwaitTimeoutSeconds = AWAIT_DEFAULT_TIMEOUT_SECONDS
    ) -> AwaitRunResult:
        """Wait for one run to change.

        :param RunId run_id: Run id.
        :param AwaitTimeoutSeconds timeout_seconds: Longest wait.
        :return AwaitRunResult: The run's status, whether it changed, and why the wait ended.
        """
        return AwaitRunResult.model_validate(
            await app.await_run(run_id, timeout_seconds=timeout_seconds)
        )

    @tool(
        TOOL_GET_RUN_RESULTS,
        "Get Run Results",
        "Return terminal per-phase winners, completeness, metrics, gates, and policy-filtered "
        "sampled parameters. Call after a run becomes terminal; this ends the normal workflow. "
        "Say when a winner comes from an earlier generation (winner_generation "
        "prior_generation), when its labels are historical (published_config_matches_current "
        "false), and that a confound check reading n/a was not run. Read-only.",
    )
    async def get_run_results(run_id: RunId) -> GetRunResultsResult:
        """Read one run's winners.

        :param RunId run_id: Run id.
        :return GetRunResultsResult: The run's winners.
        """
        return GetRunResultsResult.model_validate(await asyncio.to_thread(app.winners, run_id))

    @tool(
        TOOL_LAUNCH_RUN,
        "Launch Run",
        "Launch one approved experiment as a detached run and return its run_id. Call only "
        "after inspection and explicit user authorization for that experiment, and keep the "
        "returned run_id for every later call. Relay a returned warning to the user: the run "
        "ends with this server's sandbox. Never launch a replacement run on your own. "
        "Never retry permission refusals. Retry a config-changed refusal once; report an "
        "invalid-catalog or changed-state_dir refusal to the operator and wait for the fix. "
        "When another sweep is running, await a named run_id or wait for the named "
        "experiment; report runs requiring recovery to the operator before retrying, and "
        "never edit a config to allow concurrent sweeps.",
        read_only=False,
        idempotent=False,
        open_world=True,
    )
    async def launch_run(
        experiment_id: ExperimentId, from_phase: MaybePhaseName = None
    ) -> LaunchRunResult:
        """Launch one experiment as a detached run.

        :param ExperimentId experiment_id: Catalog experiment id.
        :param MaybePhaseName from_phase: Phase to resume from.
        :return LaunchRunResult: The new run.
        """
        return LaunchRunResult.model_validate(
            await asyncio.to_thread(app.launch, experiment_id, from_phase=from_phase)
        )

    @tool(
        TOOL_CANCEL_RUN,
        "Cancel Run",
        "Request bounded cancellation of one launched run. Call only when the user explicitly "
        "asks; next read get_run_results if cancellation finishes cleanly. Never cancel "
        "automatically, and stop for operator recovery when recovery_required is true. A sweep "
        "started outside MCP, whose run_id is its experiment id, is refused with the "
        "operator's way to stop it from its own shell.",
        read_only=False,
    )
    async def cancel_run(run_id: RunId) -> CancelRunResult:
        """Cancel one run on a worker thread, since it can wait out the runner's stop grace.

        :param RunId run_id: Run id.
        :return CancelRunResult: The run's state after cancellation.
        """
        return CancelRunResult.model_validate(await asyncio.to_thread(app.cancel, run_id))

    async def catalog_resource() -> str:
        """Return the catalog as compact JSON.

        :return str: The catalog.
        """
        result = ListExperimentsResult.model_validate(await asyncio.to_thread(app.list_experiments))
        return result.model_dump_json(exclude_none=True)

    mcp.resource(
        CATALOG_RESOURCE_URI,
        name="phasesweep_catalog",
        title="PhaseSweep Catalog",
        description="Read-only human-curated experiment catalog.",
        mime_type="application/json",
    )(_safe_tool(catalog_resource, "phasesweep_catalog"))

    # FastMCP's generated argument models accept undeclared keys; forbid them and republish.
    for registered in mcp._tool_manager.list_tools():
        arg_model = registered.fn_metadata.arg_model
        arg_model.model_config["extra"] = "forbid"
        arg_model.model_rebuild(force=True)
        registered.parameters = arg_model.model_json_schema(by_alias=True)
    return mcp


def _open_app(catalog: Path, *, served: bool) -> PhaseSweepMCP | None:
    """Configure stderr logging, load the catalog and build the tools over its run store.

    Entries that fail to load are reported on stderr and refuse only their own ids; a
    catalog-level failure or a missing ``mcp`` package stops startup.

    :param Path catalog: Catalog file.
    :param bool served: Whether the tools are served over stdio, which also logs served
        entries at info; ``phasesweep mcp call`` logs warnings only.
    :return PhaseSweepMCP | None: The tools, or ``None`` after reporting a startup failure.
    """
    logging.basicConfig(
        level=logging.INFO if served else logging.WARNING,
        stream=sys.stderr,
        format=LOG_FORMAT,
        datefmt="%H:%M:%S",
    )
    if importlib.util.find_spec("mcp") is None:
        print(
            f"phasesweep mcp: MCP support is not installed; install with "
            f"`{MCP_EXTRA_INSTALL_COMMAND}`.",
            file=sys.stderr,
        )
        return None
    registry: Registry | None
    try:
        registry = Registry.load(catalog)
        failures = [(failure.error or "", failure.suggestion) for failure in registry.failures]
    except CatalogError as exc:
        registry, failures = None, [(str(exc), exc.suggestion)]
    for error, suggestion in failures:
        print(f"phasesweep mcp: {with_fix(error, suggestion)}", file=sys.stderr)
    if registry is None:
        return None
    for experiment in registry:
        log.info(
            "serving experiment %s: trainer cwd %s",
            experiment.id,
            experiment.experiment.execution.resolved_cwd(),
        )
    return PhaseSweepMCP(registry, RunStore(registry.state_dir))


def serve(catalog: Path) -> int:
    """Load the catalog and serve the tools over stdio.

    :param Path catalog: Catalog file.
    :return int: Exit code; 2 when startup failed before the server could run.
    """
    app = _open_app(catalog, served=True)
    if app is None:
        return 2
    build_server(app).run(transport="stdio")
    return 0


def call(catalog: Path, tool: str, arguments: JsonObject) -> int:
    """Run one tool through the FastMCP server and print its result.

    :param Path catalog: Catalog file.
    :param str tool: Registered tool name.
    :param JsonObject arguments: Tool arguments, validated by the tool's schema.
    :return int: Exit code: 0 with the result on stdout, 1 with a tool error on stderr, 2
        when startup failed.
    """
    app = _open_app(catalog, served=False)
    if app is None:
        return 2

    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.types import TextContent

    server = build_server(app)
    try:
        result = asyncio.run(server.call_tool(tool, arguments))
    except ToolError as exc:
        # The text a client receives in its ``isError`` result.
        print(str(exc), file=sys.stderr)
        return 1
    if isinstance(result, tuple):
        # A tool with structured output returns (unstructured, structured).
        print(json_text(json_object(result[1]), indent=2, sort_keys=False), end="")
    else:
        # get_guide returns text blocks.
        text = "".join(block.text for block in result if isinstance(block, TextContent))
        print(text)
    return 0


#: ``phasesweep-mcp --help``; the module docstring describes the adapter to developers instead.
_SERVE_DESCRIPTION = (
    "Serve PhaseSweep's MCP tools over stdio for the experiments a catalog lists. An MCP client "
    "starts this command; check the catalog first with phasesweep mcp check --catalog PATH. "
    "Exit status 2 means the catalog or the MCP package could not be loaded, as stderr says."
)


def main(argv: list[str] | None = None) -> int:
    """Serve the catalog given on the ``phasesweep-mcp`` command line.

    :param list[str] | None argv: Arguments, defaults to ``sys.argv``.
    :return int: Exit code.
    """
    parser = argparse.ArgumentParser(prog="phasesweep-mcp", description=_SERVE_DESCRIPTION)
    parser.add_argument(
        "--catalog",
        required=True,
        type=Path,
        metavar="PATH",
        help="operator-written MCP catalog that maps experiment ids to config files",
    )
    args = parser.parse_args(argv)
    return serve(args.catalog)
