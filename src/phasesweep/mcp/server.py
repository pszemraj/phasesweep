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
    _VERDICT_DESCRIPTION,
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
            "names its newest run, a sweep started outside MCP included."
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
            "ok; absent: nothing published yet; failed, permission_denied or unknown: winners are "
            "withheld and failure says why."
        )
    ),
]
ResultContext = Annotated[
    ResultContextLiteral,
    Field(
        description=(
            "Whether the labels come from the run's recorded config or from the current one."
        )
    ),
]
PublishedConfigMatchesCurrent = Annotated[
    bool | None,
    Field(
        description=(
            "False when the config changed since, so the labels are historical; null when unknown."
        )
    ),
]
ResultSourceField = Annotated[
    ResultSource,
    Field(
        description=(
            "The live study, the run's frozen result, or no result (counts and winners unknown)."
        )
    ),
]
RepresentedGenerationId = Annotated[
    str | None,
    Field(description="The generation whose winners these are; null when there is none."),
]
RunWroteGeneration = Annotated[
    bool | None,
    Field(
        description=(
            "False when the run wrote no generation, so any winners are an earlier run's; null "
            "when unknown."
        )
    ),
]
_FAILURE_DESCRIPTION = (
    "What failed, with the next step when there is one; null when nothing failed."
)
Failure = Annotated[FailurePayload | None, Field(description=_FAILURE_DESCRIPTION)]
MaybePhaseName = Annotated[
    str | None,
    Field(
        description=(
            "Phase to start at. The earlier phases that the remaining phases inherit need "
            "published winners."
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
    description: str = Field(description="Description from the catalog.")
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
            "General notes on the config file, one line per paragraph. Returned only when key is "
            "omitted; otherwise empty."
        )
    )


class PhaseValidationPayload(_ToolPayload):
    """Agent-safe phase structure."""

    name: PhaseName
    n_trials: int = Field(
        ge=1,
        description=(
            "Target number of finished trials. COMPLETE, INFEASIBLE and FAIL count; INTERRUPTED "
            "does not."
        ),
    )
    sampler: str = Field(description="Sampler type only; its settings stay in the config.")
    inherits: list[PhaseName] = Field(description="Parent phases inherited by this phase.")
    search_space: list[str] = Field(description="Search-space keys only, never ranges or values.")
    repeats: int | None = Field(
        ge=2, description="Runs per configuration, one per repeat value; null without repeats."
    )


class InspectExperimentResult(_ToolPayload):
    """Structured output for inspect_experiment."""

    experiment_id: ExperimentId
    catalog_status: CatalogStatusPayload
    metric: MetricSnapshot
    capabilities: CapabilitiesPayload
    phases: list[PhaseValidationPayload]
    warnings: list[str] = Field(description="Plan warnings, which do not block a launch.")


class RunPayload(_ToolPayload):
    """Agent-visible run process state."""

    run_id: RunId
    state: RunState
    started_at: str | None = Field(
        description=(
            "UTC ISO-8601 launch time; null for a sweep started outside MCP, which records none."
        )
    )
    recovery_required: bool = Field(
        description="True when the run needs recovery, which failure describes."
    )
    failure: Failure = None


class GetLatestRunResult(_ToolPayload):
    """Newest durable run handle for one experiment."""

    experiment_id: ExperimentId
    catalog_status: CatalogStatusPayload
    found: bool = Field(
        description="Whether this experiment has an MCP run or a sweep started outside MCP."
    )
    run: RunPayload | None


class PhaseStatusPayload(_ToolPayload):
    """Per-phase status without filesystem paths."""

    phase: PhaseName
    trials: dict[TrialStateName, int] | None = Field(
        description=(
            "Trials by state. INFEASIBLE trials finished outside a bound and cannot win; "
            "INTERRUPTED ones rerun and do not count as finished. Null when unavailable."
        )
    )
    target_finished_trials: int = Field(
        ge=0,
        description=(
            "Finished trials at which the phase is complete: the configured n_trials, less the "
            "retries that no failed trial needs. Higher when the retries already spent leave "
            "n_trials too few trials for every value of a search it covers, or for every "
            "repeat of a started group."
        ),
    )
    finished_trials_total: int | None = Field(
        ge=0,
        description="Finished trials: COMPLETE, INFEASIBLE and FAIL; null when unavailable.",
    )
    finished_trials_before_run: int | None = Field(
        ge=0,
        description=(
            "Finished trials an earlier run trained. With finished_trials_this_run and "
            "taken_trials it adds up to finished_trials_total; null when unavailable."
        ),
    )
    attempts_this_run: int | None = Field(
        ge=0,
        description=(
            "Attempts this run started, in any state, without taken trials; null when unavailable."
        ),
    )
    finished_trials_this_run: int | None = Field(
        ge=0,
        description="Finished attempts owned by the queried run; null when unavailable.",
    )
    remaining_trials: int | None = Field(
        ge=0,
        description=(
            "Trials short of target_finished_trials, including reruns. An accepted partial "
            "winner can leave a gap even when a replay launches nothing. Null when unavailable."
        ),
    )
    target_already_satisfied: bool | None = Field(
        description=(
            "Whether earlier finished trials and trials taken from other phases met the "
            "target without training in this run. Null when unavailable."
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
            "Finished trials that another phase of the experiment, or this one under a former "
            "name, had trained, taken in this run or an earlier one; null when unavailable."
        ),
    )
    winner_present: bool = Field(description="Whether this phase has a winner.")
    published_study_unavailable: bool | None = Field(
        description=(
            "True when the ledger no longer holds a published winner's trial; null when unchecked."
        )
    )
    trial_data_available: bool = Field(
        description="False when the counts could not be read; they are then null."
    )
    reread_pending: RereadPendingSnapshot | None = Field(
        default=None,
        description=(
            "Set when an edit, such as changed reading settings, a changed search or a new phase "
            "name, leaves the counts empty until the next run; null otherwise."
        ),
    )


class TrackingDeliveryPayload(_ToolPayload):
    """Mutable path-free tracking counts, separate from accepted scientific facts."""

    pending: int
    delivered: int
    remedy: str | None = Field(
        description=(
            "The command that retries pending MLflow results; null when none are pending or the "
            "run is live."
        )
    )


class _ResultContextPayload(_ToolPayload):
    """Study and generation context shared by status and winner responses."""

    experiment_id: ExperimentId
    catalog_status: CatalogStatusPayload
    result_source: ResultSourceField
    published_generation_id: str | None = Field(
        description="Published generation at this read or snapshot capture; null if unavailable."
    )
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
            "Newest generation at this read, which can belong to another run; null before any "
            "generation starts."
        )
    )
    is_published: bool = Field(
        description="Whether the represented generation is the published one."
    )
    result_phase_plan: list[PhaseName] = Field(
        description="Phase plan of the represented generation, in execution order."
    )
    phases: list[PhaseStatusPayload]
    summary_present: bool
    run: RunPayload
    tracking_delivery: TrackingDeliveryPayload | None = Field(
        default=None,
        description=(
            "This run's MLflow results, pending and delivered; null without an mlflow block, for a "
            "sweep started outside MCP, or when the run's config cannot be read."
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
            "Why the wait returned: the run needs recovery, it ended, a phase gained a winner, or "
            "the timeout passed."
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
            "Whether the winner's trial belongs to the represented generation or to an earlier "
            "one; unknown when there is none to compare."
        )
    )
    metric: float = Field(
        description="The winner's metric; with repeats, repeats.reduce over the group."
    )
    params: dict[str, object] = Field(
        description="Sampled winning parameters; hidden values read <redacted>."
    )
    params_redacted: bool = Field(
        description="True when the catalog's visible_params hides a value."
    )
    gates_passed: bool | None = Field(
        description="True/false when gates were declared; null when the phase has no gates."
    )
    incomplete: bool = Field(description="Whether a timeout ended the phase before its target.")
    cost_advisory: str | None = Field(
        default=None,
        description=(
            "Cheaper configuration within the winner's standard error; null when there is none."
        ),
    )
    cost_advisory_status: CostAdvisoryStatus = Field(
        description="Whether cost_key is unset, comparison unavailable, no cheaper configuration qualifies, or advice is available."
    )
    tie_groups: list[TieGroupSnapshot] | None = Field(
        description=(
            "Repeat configurations within the winner's noise band; with reduce: median, those "
            "with the same median. Null when the trials cannot be read."
        )
    )
    edge_advisory: str | None = Field(
        description=(
            "Searched parameter with no trial beyond the winner's value; null when there is none."
        )
    )
    edge_advisory_status: EdgeAdvisoryStatus = Field(
        description="unavailable when the trials or the producing config cannot be read, no_warning when no parameter qualifies, available with an edge_advisory."
    )
    inherited_advisory: str | None = Field(
        description=(
            "Set when no trial beat the configuration the phase inherited; it never carries values."
        )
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
        description=(
            "Checks on the trials this winner was chosen from, made at selection. "
            f"{_VERDICT_DESCRIPTION}"
        )
    )
    observed: dict[str, float] = Field(
        description=(
            "Observed values by name, which never affect selection; with repeats, the mean over "
            "members."
        )
    )
    repeats: RepeatsSpread | None = Field(
        description="Reducer, spread and member trials of the winning group; null without repeats."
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
            "Set when this server runs in a sandbox, whose end also ends the run; null otherwise."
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
    recovery_required: bool = Field(description="True when the run still needs recovery.")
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
                f"internal server error in {name}; the server's own output has the cause"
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
        "Return the PhaseSweep guide: the order of calls, when to stop, and what to report with a "
        "winner.",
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
        "List the catalog's experiments and the actions it permits. Entries that failed to load "
        "are named in catalog_status.remediation. Read-only.",
    )
    async def list_experiments() -> ListExperimentsResult:
        """List the catalog; it may reread an edited catalog, so it runs on a worker thread.

        :return ListExperimentsResult: The catalog.
        """
        return ListExperimentsResult.model_validate(await asyncio.to_thread(app.list_experiments))

    @tool(
        TOOL_EXPLAIN_CONFIG,
        "Explain Config",
        "Explain the config schema: one key and every key below it with the rules that govern "
        "them, or the top-level keys and general notes when key is omitted. Read-only.",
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
        "Show one experiment's metric, permissions, phases and plan warnings, as launch_run would "
        "start it now. Read-only.",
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
        "Return an experiment's newest run: its newest MCP run, or a newer sweep started outside "
        "MCP, whose run_id is the experiment id. Read-only.",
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
        "Read one run's state and progress once; use await_run to wait. Read-only.",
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
        "Wait up to timeout_seconds for a run to gain a phase winner, end or need recovery. Trial "
        "progress alone does not end the wait. Read-only.",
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
        "Return a run's winner per phase, with its metric, gates, checks and the parameters the "
        "catalog shows. Pass published_generation_id to read the last successful publication "
        "if a later run failed or was cancelled. Read-only.",
    )
    async def get_run_results(
        run_id: RunId,
        published_generation_id: Annotated[
            str | None,
            Field(
                description="Read this generation if it is still the experiment's publication.",
                pattern=SAFE_NAME_JSON_PATTERN,
            ),
        ] = None,
    ) -> GetRunResultsResult:
        """Read one run's winners.

        :param RunId run_id: Run id.
        :param str | None published_generation_id: Last successful generation to read instead.
        :return GetRunResultsResult: The run's winners.
        """
        return GetRunResultsResult.model_validate(
            await asyncio.to_thread(
                app.winners, run_id, published_generation_id=published_generation_id
            )
        )

    @tool(
        TOOL_LAUNCH_RUN,
        "Launch Run",
        "Launch one experiment as a detached run and return its run_id. Call only after "
        "inspect_experiment and the user's explicit go; a failed or cancelled run is not a go for "
        "another.",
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
        "Stop one run. Call only when the user asks.",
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
            f"phasesweep mcp: the MCP package is not installed: {MCP_EXTRA_INSTALL_COMMAND}",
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
    "starts this command. Exit status 2 means the catalog or the MCP package could not be loaded."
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
        help="MCP catalog that maps experiment ids to config files",
    )
    args = parser.parse_args(argv)
    return serve(args.catalog)
