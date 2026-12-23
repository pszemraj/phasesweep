"""MCP errors for agents and operators.

``McpToolError`` messages hold no host path, trainer command, environment value, sampled value
or storage URL.
``CatalogError`` messages are operator-facing and may include paths.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Literal, TypeAlias

from phasesweep.mcp.runs import UnreadableRecord
from phasesweep.runtime.reaper import in_initial_pid_namespace
from phasesweep.runtime.terminal import command_line

_MAX_LISTED_UNREADABLE_RECORDS = 5

CatalogReloadRefusal: TypeAlias = Literal["invalid", "state_dir_changed"]

#: What the next launch does with an experiment whose run ended early, for a run that stopped.
NEW_RUN_RESUMES = "a new run of this experiment keeps its finished trials"


def sweeps_running_text(blockers: Sequence[tuple[str | None, str]]) -> str:
    """Name the sweeps a launch would run beside and the key that refuses it.

    :param Sequence[tuple[str | None, str]] blockers: Each running sweep's MCP run id, if it is
        one of this state's runs, and its experiment.
    :return str: The refusal.
    """
    named = "; ".join(
        f"experiment {experiment!r}" + ("" if run_id is None else f", run_id {run_id!r}")
        for run_id, experiment in blockers
    )
    return (
        f"Another sweep is running on this machine{f' ({named})' if named else ''}, and this "
        "config's allow_concurrent_sweeps is false."
    )


#: The refusal when the launch lock is held: a launch, ``mcp check`` and recover-run.
LAUNCH_LOCK_BUSY = "another launch or recovery is in progress on this server"
#: What a runner that finds the experiment lock held reports, with no experiment id at hand.
EXPERIMENT_LOCK_HELD = "Another phasesweep process is using this experiment."

#: The operator's step for a published result an agent cannot use, by ``publication_integrity``
#: verdict, after "ask the operator to".
PUBLICATION_STEPS = {
    "failed": f"inspect it with `{command_line('status', 'CONFIG')}` and restore it",
    "permission_denied": "read it as the publishing user or restore the server's read permission",
}


#: The user's command for a catalog that does not load, for an agent that never sees the
#: catalog's path, which the command refuses to run without.
CHECK_CATALOG_COMMAND = (
    f"`{command_line('mcp', 'check', '--catalog', 'CATALOG')}` (CATALOG is this server's "
    "catalog file)"
)


def recover_run_step(run_id: str) -> str:
    """Return the user's ``recover-run`` step for one run, to follow "ask the user to".

    A host shell outside any sandbox settles a run wherever it was launched: it observes a
    host-launched runner and alone can prove a sandbox-launched run's processes gone.

    :param str run_id: Run to recover.
    :return str: A lower-case clause ending without a full stop.
    """
    command = command_line(
        "mcp", "recover-run", "--state-dir", "STATE_DIR", "--run-id", run_id, "--catalog", "CATALOG"
    )
    return (
        f"run `{command}` in a host shell (CATALOG is this server's catalog file, STATE_DIR the "
        "`state_dir` in it)"
    )


def run_log_reference(run_id: str) -> str:
    """Name a run's own log, which holds its errors, for an agent that never sees the state path.

    :param str run_id: Run whose runner log is named.
    :return str: A noun phrase locating the log under the catalog's ``state_dir``.
    """
    return f"`logs/{run_id}.log` under the catalog's `state_dir`"


def live_runner_step(pid: int | None, pgid: int | None, run_id: str) -> str:
    """Return the host step for a runner that cancellation or recovery found still alive.

    Recorded numbers mean the same in a host shell only in the host's initial PID namespace,
    so elsewhere the step names the run to find the runner by.

    :param int | None pid: The runner's recorded PID, if any.
    :param int | None pgid: The runner's recorded process group, if any.
    :param str run_id: The run, to find the runner by when no number is named.
    :return str: One sentence naming the runner and what to clear on the host.
    """
    if pid is not None and pgid is not None and in_initial_pid_namespace():
        who = f"runner PID {pid} (process group {pgid})"
    else:
        who = (
            f"the runner (the `runner.py --run-id {run_id}` line of `pgrep -af {run_id}` "
            "from a host shell)"
        )
    return (
        f"If {who} is still running on the host, clear what blocks SIGKILL; a process in "
        "uninterruptible I/O ignores it."
    )


def foreign_runner_step(run_id: str) -> str:
    """Refuse, in recover-run, to signal a live runner started in another PID namespace, naming the way to stop it.

    Its recorded PID is numbered in that namespace, so nothing here may signal it. The runner
    may be in a sandbox while recovery runs on the host, or on the host while recovery runs in
    a sandbox, so the sentence names both.

    :param str run_id: Run whose runner holds its lease in another PID namespace.
    :return str: One sentence.
    """
    return (
        f"Run {run_id!r} was started in a different sandbox or on the host, so its runner cannot "
        "be signalled from here; to stop it, the operator can find the PID of "
        f"`runner.py --run-id {run_id}` in `ps -A -o pid=,args=` and run `kill -TERM PID` from a "
        "host shell."
    )


class CatalogError(Exception):
    """Catalog could not be loaded or validated; an entry error fails only that entry."""

    def __init__(self, message: str, *, suggestion: str | None = None) -> None:
        """Create an operator-facing catalog error.

        :param str message: Failure description; may reference paths.
        :param str | None suggestion: Optional concrete fix, surfaced by ``phasesweep mcp check``.
        """
        super().__init__(message)
        self.suggestion = suggestion


class StateDirChangedError(CatalogError):
    """Raised when a reloaded catalog names another state directory than the server serves."""


class CatalogAliasError(CatalogError):
    """Raised for an entry whose engine namespace another catalog id already governs.

    Which of the two ids fails depends on catalog order, so the refusal covers the catalog.
    """


class McpToolError(Exception):
    """Base for agent-facing tool failures with redacted messages."""


class UnknownExperimentError(McpToolError):
    """Raised when a tool references an experiment id absent from the catalog."""

    def __init__(self, experiment_id: str) -> None:
        """Create an unknown-experiment tool error.

        :param str experiment_id: Agent-supplied catalog id that is not served.
        """
        super().__init__(
            f"unknown experiment id {experiment_id!r}; call "
            "list_experiments and use an id from its response"
        )


class CatalogEntryInvalidError(UnknownExperimentError):
    """Raised when a tool references a catalog entry that failed to load.

    Run reads that fall back to a saved snapshot for an unserved id treat a failed entry alike.
    """

    def __init__(self, experiment_id: str) -> None:
        """Say that the entry failed to load, without paths or validation detail.

        :param str experiment_id: Agent-supplied catalog id whose entry failed to load.
        """
        McpToolError.__init__(
            self,
            f"experiment {experiment_id!r} failed to load from the catalog. Ask the user to run "
            f"{CHECK_CATALOG_COMMAND}, which says why.",
        )


class UnknownRunError(McpToolError):
    """Raised when a tool references a run id with no on-disk handle."""

    def __init__(self, run_id: str) -> None:
        """Create an unknown-run tool error.

        :param str run_id: Agent-supplied run id that did not match a persisted handle.
        """
        super().__init__(
            f"unknown run id {run_id!r}; get_latest_run returns an experiment's newest run"
        )


class OutsideSweepCancelRefusedError(McpToolError):
    """Raised when cancellation names an experiment's sweep on disk, which no MCP run started."""

    def __init__(self, experiment_id: str, *, running: bool) -> None:
        """Refuse to stop a sweep this server did not start.

        :param str experiment_id: Catalog id passed as the run id.
        :param bool running: Whether something holds the experiment's lock now.
        """
        super().__init__(
            f"{experiment_id!r} is running outside this server, which cannot stop it. Nothing was "
            "signalled."
            if running
            else f"{experiment_id!r} is not running, so there is nothing to cancel."
        )


class RunOfAnotherProjectError(McpToolError):
    """Raised when cancellation names a run whose catalog entry names a copy of the run's project."""

    def __init__(self, run_id: str) -> None:
        """Refuse to stop a run from a catalog that serves only a copy of its project.

        :param str run_id: The run, whose launch tree still stands.
        """
        super().__init__(
            f"run {run_id!r} belongs to another copy of this project, so this server does not "
            "cancel it. Nothing was signalled."
        )


class NeverRunError(McpToolError):
    """Raised when a read names an experiment whose sweep never ran, by MCP or outside it."""

    def __init__(self, experiment_id: str) -> None:
        """Say there is nothing to read.

        :param str experiment_id: Catalog id passed as the run id.
        """
        super().__init__(f"experiment {experiment_id!r} has never run.")


class RunsUnderAnotherRootError(McpToolError):
    """Raised when an experiment has nothing at its current root but MCP runs under another."""

    def __init__(self, experiment_id: str, newest_run_id: str) -> None:
        """Say the ID's earlier runs wrote somewhere else, and name the newest to read.

        :param str experiment_id: Catalog id whose earlier runs used another artifact root.
        :param str newest_run_id: The newest of those runs.
        """
        super().__init__(
            f"experiment {experiment_id!r} has no run at the output location its catalog entry "
            f"names now; its MCP runs, newest {newest_run_id!r}, wrote to another one and stay "
            "readable by run ID."
        )


class LockProbeUnavailableError(McpToolError):
    """Raised when a read or a launch cannot probe whether a process holds an experiment's lock."""

    def __init__(self, experiment_id: str) -> None:
        """Name the lock file the server cannot read.

        :param str experiment_id: Catalog id whose lock could not be probed.
        """
        super().__init__(f"This server cannot read the lock file of experiment {experiment_id!r}.")


class InvalidPhaseError(McpToolError):
    """Raised when a ``from_phase`` is not a declared phase of the experiment."""

    def __init__(self, experiment_id: str, phase: str) -> None:
        """Create an invalid-phase tool error.

        :param str experiment_id: Catalog id whose phase list was checked.
        :param str phase: Agent-supplied phase name that was not declared.
        """
        super().__init__(
            f"phase {phase!r} is not a phase of experiment {experiment_id!r}; call "
            "inspect_experiment and use a phase name from its response"
        )


class PermissionDeniedError(McpToolError):
    """Raised when the catalog forbids an action (launch/cancel/from_phase)."""

    def __init__(self, action: str, experiment_id: str) -> None:
        """Create a permission-denied tool error.

        :param str action: Forbidden action name.
        :param str experiment_id: Catalog id whose permissions denied the action.
        """
        super().__init__(
            f"the catalog does not permit {action} for experiment {experiment_id!r} "
            f"(allow.{action} is false)."
        )


class UnservedRunCancelDeniedError(PermissionDeniedError):
    """Raised for a cancel the run's launch did not permit, when no entry serves the run now.

    Setting the permission does not grant the cancel as the catalog stands, so the refusal names
    the launch and not ``allow.cancel``.
    """

    def __init__(self, run_id: str, entry: Literal["gone", "failed"]) -> None:
        """Say that the permission recorded at launch decided.

        :param str run_id: The run.
        :param Literal["gone", "failed"] entry: Whether the run's entry left the catalog or names
            another experiment's output (``gone``), or does not load (``failed``).
        """
        now = {"gone": "is gone or names another output", "failed": "no longer loads"}[entry]
        McpToolError.__init__(
            self,
            f"run {run_id!r} was launched without permission to cancel, and its catalog entry "
            f"{now}.",
        )


class ConfigChangedError(McpToolError):
    """Raised when a cataloged config changes between the server's reread and its use."""

    def __init__(self, experiment_id: str) -> None:
        """Create a config-changed tool error.

        :param str experiment_id: Catalog id whose config bytes changed during the call.
        """
        super().__init__(
            f"the config for experiment {experiment_id!r} changed on disk during this call."
        )


class CatalogReloadRefusedError(McpToolError):
    """Raised by launch while the catalog itself refuses every launch.

    That is the case when the catalog file does not validate, when it names another
    ``state_dir``, and when two entries share one engine namespace, from startup or from
    the latest refused reread. An entry that fails alone refuses only its own id.
    """

    def __init__(self, reason: CatalogReloadRefusal, failed_ids: Sequence[str]) -> None:
        """Create a refused-reload tool error.

        Launch is refused for every experiment, so the error names the entries that fail;
        otherwise an agent reads the healthy entries' ``launch: false`` as their own fault.

        :param CatalogReloadRefusal reason: ``invalid`` when the catalog file fails
            validation or two entries share a namespace; ``state_dir_changed`` when it names
            another state directory than the one this server was started with.
        :param Sequence[str] failed_ids: Catalog ids of the entries that failed to load;
            empty when the catalog file itself does not validate.
        """
        if reason == "state_dir_changed":
            super().__init__(
                "the catalog names a different state_dir than this server started with, so "
                "launches are refused."
            )
            return
        names = ", ".join(repr(experiment_id) for experiment_id in failed_ids)
        failed = f" ({'entry' if len(failed_ids) == 1 else 'entries'} {names})" if names else ""
        super().__init__(
            f"the catalog does not load{failed}, so launches are refused. Ask the user to run "
            f"{CHECK_CATALOG_COMMAND}, which says why."
        )


class RunSnapshotUnavailableError(McpToolError):
    """Raised when a persisted run cannot be matched to its config snapshot."""

    def __init__(self, run_id: str) -> None:
        """Create a run-snapshot tool error.

        :param str run_id: MCP run id whose saved config snapshot is unusable.
        """
        super().__init__(
            f"run {run_id!r} cannot be read: its saved config is missing, damaged or no longer "
            "matches its project."
        )


class RunPersistentStateUnavailableError(McpToolError):
    """Raised when a run's or an experiment's ledger or artifact tree cannot be read safely."""

    def __init__(self, kind: Literal["run", "experiment"], name: str) -> None:
        """Create a redacted persistent-state read failure.

        :param Literal["run", "experiment"] kind: Whether the read named an MCP run or an
            experiment's sweep on disk.
        :param str name: The run id or the experiment id.
        """
        super().__init__(
            f"{kind} {name!r} cannot be read; `{command_line('status', 'CONFIG')}` says why."
        )


class JournalLeftBehindByMoveError(McpToolError):
    """Raised when a sweep on disk recorded its journal where its project stood before a move.

    A generation's config records the journal's absolute place and re-roots only the tree
    (:func:`phasesweep.engine.provenance._load_generation_provenance`), so a journal that moved
    with its project is missing at that place, while CLI ``status`` finds it from the config.
    """

    def __init__(self, experiment_id: str) -> None:
        """Say why the read refuses and where the user reads the sweep.

        :param str experiment_id: Catalog id passed as the run id.
        """
        super().__init__(
            f"experiment {experiment_id!r} cannot be read by its ID: its project moved after its "
            "last sweep, which recorded its journal at the old place. Ask the user to read it "
            f"with `{command_line('status', 'CONFIG')}`."
        )


class ExperimentBusyError(McpToolError):
    """Raised when a launch is attempted while a run is live or another process holds the lock."""

    def __init__(
        self, experiment_id: str, run_id: str | None, *, recovery_required: bool = False
    ) -> None:
        """Create an experiment-busy tool error.

        :param str experiment_id: Catalog id that already has a live run.
        :param str | None run_id: Existing live MCP run id blocking a new launch, or ``None``
            when no MCP run of this server holds the experiment's lock, such as a CLI sweep.
        :param bool recovery_required: Whether the blocking run needs recovery.
        """
        if run_id is None:
            message = f"Another phasesweep process is using experiment {experiment_id!r}."
        elif recovery_required:
            message = (
                f"experiment {experiment_id!r} has a run that needs recovery (run_id {run_id!r}). "
                f"Ask the user to {recover_run_step(run_id)}."
            )
        else:
            message = (
                f"experiment {experiment_id!r} already has a running sweep (run_id {run_id!r})."
            )
        super().__init__(message)


class SweepsRunningError(McpToolError):
    """Raised when a launch would start beside another sweep and its config does not opt in."""

    def __init__(self, blockers: Sequence[tuple[str | None, str]]) -> None:
        """Name the running sweeps.

        :param Sequence[tuple[str | None, str]] blockers: Each running sweep's MCP run id, if
            it is one of this state's runs, and its experiment.
        """
        super().__init__(sweeps_running_text(blockers))


class RunStateUnknownError(McpToolError):
    """Raised when persisted run records cannot show which runs are live."""

    def __init__(self, unreadable: Collection[UnreadableRecord]) -> None:
        """Create a fail-closed launch refusal without exposing state paths.

        An unreadable record may belong to a dead runner whose trials still run, which neither
        the experiment lock nor a sweep marker shows, so no launch may start beside it.

        :param Collection[UnreadableRecord] unreadable: Distinct malformed or orphaned records
            that are not abandoned launch preparations.
        """
        labels = sorted(record.label for record in unreadable)
        shown = ", ".join(f"`{label}`" for label in labels[:_MAX_LISTED_UNREADABLE_RECORDS])
        more = len(labels) - _MAX_LISTED_UNREADABLE_RECORDS
        if more > 0:
            shown = f"{shown} and {more} more"
        records, are = ("record", "is") if len(labels) == 1 else ("records", "are")
        super().__init__(
            f"cannot tell which runs are live: the run {records} {shown} in the MCP state "
            f"directory {are} unreadable or orphaned."
        )


class LaunchInProgressError(McpToolError):
    """Raised when another launch or recovery holds the shared launch lock."""

    def __init__(self) -> None:
        """Create a transient launch-in-progress tool error."""
        super().__init__(LAUNCH_LOCK_BUSY)


class RunnerExitedBeforeReceiptError(McpToolError):
    """Raised when the detached runner exits before it records its launch receipt."""

    def __init__(self, run_id: str, returncode: int) -> None:
        """Create a path-free launch error naming the runner's exit code.

        :param str run_id: Run id whose runner exited.
        :param int returncode: The runner's exit code, negative for the signal that ended it.
        """
        super().__init__(
            f"run {run_id!r} did not start: its runner exited with code {returncode}. "
            f"{run_log_reference(run_id)} says why."
        )


class RunLaunchUnsettledError(McpToolError):
    """Raised when cancellation has no verified runner identity to target."""

    def __init__(self, run_id: str) -> None:
        """Create an unsettled-launch cancellation error.

        :param str run_id: Run id whose launch has not published process identity.
        """
        super().__init__(
            f"Run {run_id} has no recorded runner: it is still starting, or its server stopped "
            "before any trial ran."
        )


class RunNamespaceMismatchError(McpToolError):
    """Raised when cancellation targets a live runner started in another PID namespace."""

    def __init__(self, run_id: str) -> None:
        """Create the cancellation refusal for a runner this server cannot signal.

        :param str run_id: Run id whose runner holds its lease in another PID namespace.
        """
        super().__init__(
            f"Run {run_id!r} was started in another sandbox or on the host, so it cannot be "
            "signalled from here. Nothing was signalled."
        )


class ResumeNotReadyError(McpToolError):
    """Raised when ``from_phase`` resume is requested but an earlier winner is unusable."""

    def __init__(
        self,
        experiment_id: str,
        from_phase: str,
        missing_phase: str,
        reason: str,
        *,
        restart: bool,
    ) -> None:
        """Create a resume-not-ready tool error.

        :param str experiment_id: Catalog id being resumed.
        :param str from_phase: Requested resume phase.
        :param str missing_phase: Earlier phase whose winner could not be loaded.
        :param str reason: Safe explanation of why the earlier winner is unusable.
        :param bool restart: Whether a launch from the earlier phase is certain to get past this
            refusal, so the text names it.
        """
        step = f" Call launch_run with from_phase={missing_phase!r}." if restart else ""
        super().__init__(
            f"cannot start {experiment_id!r} at phase {from_phase!r}: phase {missing_phase!r} "
            f"{reason}.{step}"
        )


class ResumePublicationUnusableError(McpToolError):
    """Raised when ``from_phase`` resume is requested over a publication that cannot be used."""

    def __init__(
        self,
        experiment_id: str,
        from_phase: str,
        publication_integrity: Literal["failed", "permission_denied"],
    ) -> None:
        """Create a resume-over-unusable-publication tool error.

        :param str experiment_id: Catalog id being resumed.
        :param str from_phase: Requested resume phase.
        :param Literal["failed", "permission_denied"] publication_integrity: Whether
            the recorded publication no longer validates or cannot be read by this server.
        """
        fact = (
            "the experiment's published result is damaged; "
            f"`{command_line('status', 'CONFIG')}` says why"
            if publication_integrity == "failed"
            else "this server cannot read the experiment's published result"
        )
        super().__init__(f"cannot start {experiment_id!r} at phase {from_phase!r}: {fact}.")
