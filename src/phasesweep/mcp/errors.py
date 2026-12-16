"""MCP errors for agents and operators.

``McpToolError`` messages exclude commands, environment values and storage URLs. Paths appear only
in a launch refusal naming a file that blocks a required directory.
``CatalogError`` messages are operator-facing and may include paths.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Literal, TypeAlias

from phasesweep.errors import recover_run_command
from phasesweep.mcp.runs import UnreadableRecord
from phasesweep.runtime.reaper import in_initial_pid_namespace
from phasesweep.runtime.terminal import command_line, plural

_MAX_LISTED_UNREADABLE_RECORDS = 5

CatalogReloadRefusal: TypeAlias = Literal["invalid", "state_dir_changed"]

#: What the next launch does with an experiment whose run ended early, for a run that stopped.
NEW_RUN_RESUMES = "a new run of this experiment keeps its finished trials"


def sweeps_running_text(
    blockers: Sequence[tuple[str | None, str]], *, recovery_required: Collection[str] = ()
) -> str:
    """Name the sweeps a launch would compete with and the two ways out, for the agent.

    :param Sequence[tuple[str | None, str]] blockers: Each running sweep's MCP run id, if it is
        one of this state's runs, and its experiment.
    :param Collection[str] recovery_required: Run ids among the blockers whose runner died
        before its cleanup was confirmed, which only operator recovery ends.
    :return str: The refusal.
    """
    named = ", ".join(
        f"experiment {experiment!r}" if run_id is None else f"run_id {run_id!r} ({experiment!r})"
        for run_id, experiment in blockers
    )
    one = len(blockers) <= 1
    follow = " await_run follows a run_id." if any(run_id for run_id, _ in blockers) else ""
    recover = ", ".join(repr(run_id) for run_id, _ in blockers if run_id in recovery_required)
    if recover:
        follow += (
            f" For a run that needs recovery ({recover}), ask the operator to "
            f"{recover_run_step('RUN_ID')}."
        )
    return (
        f"Another sweep is running on this machine{f': {named}' if named else ''}; two sweeps "
        f"compete for the same GPUs and memory. Launch again once "
        f"{'it ends' if one else 'they end'}.{follow} Or ask the operator to set "
        "`allow_concurrent_sweeps: true` in this experiment's config; never edit the config yourself."
    )


#: The operator-side refusal when the launch lock is held: ``mcp check`` and recover-run.
LAUNCH_LOCK_BUSY = "another MCP launch or recovery holds the launch lock"
#: The agent's way out of an experiment lock another process holds, which the launch's probe and
#: the runner's own acquisition both report.
EXPERIMENT_LOCK_HELD = (
    "Another process holds this experiment's lock. Launch again once it ends: get_latest_run "
    "finds it, whether an MCP run or a sweep started outside MCP, and await_run follows it; MCP "
    "cannot cancel a CLI operation. If get_latest_run finds nothing, a sweep in another "
    "directory shares this experiment's storage journal: ask the operator to check."
)

#: The operator's step for a published result an agent cannot use, by ``publication_integrity``
#: verdict, after "ask the operator to".
PUBLICATION_STEPS = {
    "failed": f"inspect it with `{command_line('status', 'CONFIG')}` and restore it",
    "permission_denied": "read it as the publishing user or restore the server's read permission",
}


#: The operator's command for a catalog that does not load, for an agent that never sees the
#: catalog's path, which the command refuses to run without.
CHECK_CATALOG_COMMAND = (
    f"`{command_line('mcp', 'check', '--catalog', 'CATALOG')}` (CATALOG is this server's "
    "catalog file)"
)


def recover_run_step(run_id: str) -> str:
    """Return the operator's whole ``recover-run`` step for one run, to follow "ask the operator to".

    A host shell outside any sandbox settles a run wherever it was launched: it observes a
    host-launched runner and alone can prove a sandbox-launched run's processes gone.

    :param str run_id: Run to recover, or the placeholder ``RUN_ID`` for several.
    :return str: A lower-case clause ending without a full stop.
    """
    return (
        f"run {recover_run_command(run_id)} on the server host, outside any sandbox, then "
        "repeat it with `--confirm`"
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


def _runner_stop_clause(run_id: str, pid: int | None) -> str:
    """Name the host command that signals a run's runner, by PID only where that number holds.

    :param str run_id: Run id to verify in the runner's command line.
    :param int | None pid: Recorded runner PID, if observable in this namespace.
    :return str: A lower-case clause naming the operator and the command.
    """
    runner = f"runner.py --run-id {run_id}"
    if pid is not None and in_initial_pid_namespace():
        step = f"check that `ps -p {pid} -o args=` shows `{runner}`, then run `kill -TERM {pid}`"
    else:
        step = f"find the PID of `{runner}` in `ps -A -o pid=,args=` and run `kill -TERM PID`"
    return f"the operator can {step} from a host shell"


def runner_stop_step(run_id: str, pid: int | None) -> str:
    """Give the operator a host command that signals the runner handling cancellation.

    :param str run_id: Run id to verify in the runner's command line.
    :param int | None pid: Recorded runner PID, if observable in this namespace.
    :return str: The operator's stop instruction.
    """
    return f"To stop this run, {_runner_stop_clause(run_id, pid)}."


def foreign_runner_step(run_id: str) -> str:
    """Refuse to signal a live runner started in another PID namespace, naming the operator's way to stop it.

    Its recorded PID is numbered in that namespace, so nothing here may signal it. The runner
    may be in a sandbox while this server is on the host, or on the host while this server is in
    a sandbox, so the sentence names both. Cancel, a refused cancel's stop step and recover-run
    all give this sentence for such a runner.

    :param str run_id: Run whose runner holds its lease in another PID namespace.
    :return str: One sentence.
    """
    return (
        f"Run {run_id!r} was started in a different sandbox or on the host, so its runner cannot "
        f"be signalled from here; to stop it, {_runner_stop_clause(run_id, None)}."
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
            f"experiment {experiment_id!r} failed to load from the catalog. Ask the operator to "
            f"run {CHECK_CATALOG_COMMAND} and fix what it reports; do not retry until they do.",
        )


class UnknownRunError(McpToolError):
    """Raised when a tool references a run id with no on-disk handle."""

    def __init__(self, run_id: str) -> None:
        """Create an unknown-run tool error.

        :param str run_id: Agent-supplied run id that did not match a persisted handle.
        """
        super().__init__(
            f"unknown run id {run_id!r}; use the run_id launch_run returned, or call "
            "get_latest_run with the experiment id if it was lost."
        )


class OutsideSweepCancelRefusedError(McpToolError):
    """Raised when cancellation names an experiment's sweep on disk, which no MCP run started."""

    def __init__(self, experiment_id: str, *, running: bool) -> None:
        """Refuse to stop a sweep this server did not start.

        :param str experiment_id: Catalog id passed as the run id.
        :param bool running: Whether something holds the experiment's lock now.
        """
        named = f"{experiment_id!r} names the experiment's sweep on disk, which this server did not"
        if not running:
            super().__init__(f"{named} start. It is not running, so there is nothing to cancel.")
            return
        super().__init__(
            f"{named} start and cannot stop. Nothing was signalled; do not retry. The operator "
            "stops it with Ctrl-C in the shell that runs it, or SIGTERM to its `phasesweep run` "
            "process."
        )


class RunOfAnotherProjectError(McpToolError):
    """Raised when cancellation names a run whose catalog entry names a copy of the run's project."""

    def __init__(self, run_id: str, experiment_id: str) -> None:
        """Refuse to stop a run from a catalog that serves only a copy of its project.

        :param str run_id: The run, whose launch tree still stands.
        :param str experiment_id: Catalog id whose entry names a copy of that tree's project.
        """
        super().__init__(
            f"run {run_id!r} belongs to the project it was launched in, which still stands; "
            f"catalog entry {experiment_id!r} names a copy of that project, so this server "
            "does not cancel that run. Nothing was signalled; do not retry. If it is still "
            "running, cancel it through the server whose catalog names its own project."
        )


class NeverRunError(McpToolError):
    """Raised when a read names an experiment whose sweep never ran, by MCP or outside it."""

    def __init__(self, experiment_id: str) -> None:
        """Say there is nothing to read.

        :param str experiment_id: Catalog id passed as the run id.
        """
        super().__init__(
            f"experiment {experiment_id!r} has never run: it has no MCP run and no sweep on "
            "disk. Report that; launch it only at the user's request."
        )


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
            "readable by run ID. If that location changed by mistake, the operator restores the "
            "config's `experiment` name and `workdir`."
        )


class LockProbeUnavailableError(McpToolError):
    """Raised when a read cannot probe whether a sweep outside MCP holds an experiment's lock."""

    def __init__(self, experiment_id: str) -> None:
        """Name the access the server needs to the experiment's lock file.

        :param str experiment_id: Catalog id whose lock could not be probed.
        """
        super().__init__(
            f"cannot tell whether experiment {experiment_id!r} has a sweep running outside MCP: "
            "this server cannot read the experiment's lock file. Ask the operator to restore "
            "this server's access to the experiment's `workdir` and `storage` journal; do not "
            "retry until they do."
        )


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

    def __init__(
        self,
        action: str,
        experiment_id: str,
        *,
        stop_step: str | None = None,
        unserved: Literal["gone", "failed"] | None = None,
    ) -> None:
        """Create a permission-denied tool error.

        :param str action: Forbidden action name.
        :param str experiment_id: Catalog id whose permissions denied the action.
        :param str | None stop_step: For a refused cancel of a running run, the operator's
            route to stop it from :func:`runner_stop_step` or :func:`foreign_runner_step`, or
            the run's recovery step when its runner is gone.
        :param Literal["gone", "failed"] | None unserved: Why the refusal recorded at launch
            stands, when the catalog's own policy did not decide: the run's entry left the
            catalog or names another experiment's output (``gone``), or does not load
            (``failed``). Setting the permission does not grant the action as the catalog
            stands, so the text must not offer that. Defaults to None.
        """
        stop = f" {stop_step}" if stop_step is not None else ""
        if unserved is None:
            denial = (
                f"action {action!r} is not permitted for experiment {experiment_id!r} by "
                f"catalog policy; only the operator can enable it (allow.{action}: true)."
            )
        else:
            entry = {
                "gone": "has since been removed or pointed at another output location, so the "
                "catalog cannot grant it now.",
                "failed": f"fails to load, so allow.{action} cannot grant it until the operator "
                f"runs {CHECK_CATALOG_COMMAND} and fixes what it reports.",
            }[unserved]
            denial = (
                f"action {action!r} was not permitted for experiment {experiment_id!r} when "
                f"this run launched, and its catalog entry {entry}"
            )
        super().__init__(f"{denial}{stop} Do not retry.")


class ConfigChangedError(McpToolError):
    """Raised when a cataloged config changes between the server's reread and its use."""

    def __init__(self, experiment_id: str) -> None:
        """Create a config-changed tool error.

        :param str experiment_id: Catalog id whose config bytes changed during the call.
        """
        super().__init__(
            f"the config for experiment {experiment_id!r} changed on disk during this call; "
            "retry once, and report it to the operator if it happens again."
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
            message = (
                "the catalog names a different state_dir than this server started with, so "
                "launches are refused until the operator restarts it. Report this to the "
                "operator; do not retry."
            )
        else:
            if failed_ids:
                names = ", ".join(repr(experiment_id) for experiment_id in failed_ids)
                failing = (
                    f"catalog entry {names} failed to load"
                    if len(failed_ids) == 1
                    else f"catalog entries {names} failed to load"
                ) + " and two catalog entries share one experiment's output or study"
                them = "it" if len(failed_ids) == 1 else "them"
            else:
                failing, them = "the catalog file does not validate", "it"
            message = (
                f"{failing}, so launches and inspection of a changed config are refused until "
                f"the operator fixes {them}; {CHECK_CATALOG_COMMAND} shows why. Do not retry "
                "until they report the fix."
            )
        super().__init__(message)


class RunSnapshotUnavailableError(McpToolError):
    """Raised when a persisted run cannot be matched to its config snapshot."""

    def __init__(self, run_id: str) -> None:
        """Create a run-snapshot tool error.

        :param str run_id: MCP run id whose saved config snapshot is unusable.
        """
        super().__init__(
            f"saved config snapshot for run {run_id!r} is unavailable or invalid, so the run "
            f"cannot be monitored. Ask the operator to restore `logs/{run_id}.config.yaml` under "
            "the catalog's `state_dir` from a backup; do not retry until they do."
        )


class RunPersistentStateUnavailableError(McpToolError):
    """Raised when a live run's configured persistent state cannot be read safely."""

    def __init__(self, run_id: str) -> None:
        """Create a redacted persistent-state read failure.

        :param str run_id: MCP run id whose configured study state is unreadable.
        """
        super().__init__(
            f"run {run_id!r} cannot be read: its persistent study state is unavailable or "
            "incompatible. Ask the operator to restore the ledger and artifact tree the "
            "experiment's `storage` and `workdir` name; do not retry until they do."
        )


class JournalLeftBehindByMoveError(McpToolError):
    """Raised when a sweep on disk recorded its journal where its project stood before a move.

    A generation's config records the journal's absolute place and re-roots only the tree
    (:func:`phasesweep.engine.provenance._load_generation_provenance`), so a journal that moved
    with its project is missing at that place, while CLI ``status`` finds it from the config.
    """

    def __init__(self, experiment_id: str) -> None:
        """Say why the read refuses, where the operator reads the sweep, and what restores it.

        :param str experiment_id: Catalog id passed as the run id.
        """
        super().__init__(
            f"experiment {experiment_id!r} cannot be read by its ID: its project moved after its "
            "last sweep, which recorded its journal at the old place. Ask the operator to read "
            "it with `phasesweep status CONFIG`. This read works again after a run with trials "
            "left to train; a rerun with nothing left to run does not restore it."
        )


class ExperimentBusyError(McpToolError):
    """Raised when a launch is attempted while a run is live or another process holds the lock."""

    def __init__(
        self,
        experiment_id: str,
        run_id: str | None,
        *,
        recovery_required: bool = False,
        in_original: bool = False,
    ) -> None:
        """Create an experiment-busy tool error.

        :param str experiment_id: Catalog id that already has a live run.
        :param str | None run_id: Existing live MCP run id blocking a new launch, or ``None``
            when no MCP run of this server holds the experiment's lock, such as a CLI sweep.
        :param bool recovery_required: Whether the blocker requires operator recovery.
        :param bool in_original: Whether the run is in the project the entry's tree is a copy of.
        """
        if run_id is None:
            super().__init__(f"experiment {experiment_id!r} is busy. {EXPERIMENT_LOCK_HELD}")
            return
        if in_original:
            # The state directory, shared with the original or copied from it, records the
            # original's run, and runs one sweep per experiment id.
            then = (
                "This server's record of it needs operator recovery: ask the operator to "
                f"{recover_run_step(run_id)}."
                if recovery_required
                else "Wait for it to end with await_run before launching here."
            )
            super().__init__(
                f"experiment {experiment_id!r} has an unfinished run (run_id {run_id!r}) "
                f"in the project it was launched in; entry {experiment_id!r} names a copy of that "
                f"project, and this server's state directory records that run. {then}"
            )
            return
        if recovery_required:
            advice = (
                f" that needs operator recovery: ask the operator to {recover_run_step(run_id)}."
            )
        else:
            advice = (
                ". If you just launched and lost the response, this is likely that run; "
                "monitor it with await_run."
            )
        super().__init__(
            f"experiment {experiment_id!r} already has a running sweep (run_id {run_id!r}){advice}"
        )


class SweepsRunningError(McpToolError):
    """Raised when a launch would start beside another sweep and its config does not opt in."""

    def __init__(
        self, blockers: Sequence[tuple[str | None, str]], *, recovery_required: Collection[str] = ()
    ) -> None:
        """Name the running sweeps and the two ways out.

        :param Sequence[tuple[str | None, str]] blockers: Each running sweep's MCP run id, if
            it is one of this state's runs, and its experiment.
        :param Collection[str] recovery_required: Blocking run ids that need operator recovery.
        """
        super().__init__(sweeps_running_text(blockers, recovery_required=recovery_required))


class RunStateUnknownError(McpToolError):
    """Raised when persisted run records cannot show which runs are live."""

    def __init__(self, unreadable: Collection[UnreadableRecord]) -> None:
        """Create a fail-closed launch refusal without exposing state paths.

        An unreadable record may belong to a dead runner whose trials still run, which neither
        the experiment lock nor a sweep marker shows, so no launch may start beside it.

        :param Collection[UnreadableRecord] unreadable: Distinct malformed or orphaned records
            that are not abandoned launch preparations.
        """
        listed = sorted((record.label, record.run_id is None) for record in unreadable)
        remaining = ""
        if listed:
            shown_records = listed[:_MAX_LISTED_UNREADABLE_RECORDS]
            shown = ", ".join(f"`{label}`" for label, _is_file in shown_records)
            more = len(listed) - _MAX_LISTED_UNREADABLE_RECORDS
            more_note = f" and {more} more" if more > 0 else ""
            file_note = (
                "; move a listed `runs/` file as it is"
                if any(is_file for _label, is_file in shown_records)
                else ""
            )
            # A trial's directory name carries no generation, so a trial carries the run id
            # only in its environment, as PHASESWEEP_GENERATION_ID. The
            # listing prints PIDs alone: its input holds each process's whole environment,
            # credentials included, and only for the processes of the user who runs it.
            remaining = (
                f" Unreadable or orphaned: {shown}{more_note}. For each run id, ask the operator, "
                "on the server host as the server's user, to wait for or stop every process "
                "that `pgrep -af <run-id>` (its runner) and "
                "`ps axeww | awk '/[P]HASESWEEP_GENERATION_ID=<run-id>/ {print $1}'` (its "
                "trials) list, then move `runs/<run-id>.json` and `logs/<run-id>.*` out of the "
                f"state directory{file_note}."
            )
        super().__init__(
            "cannot tell which runs are live: the MCP state has "
            f"{plural(len(unreadable), 'unreadable or orphaned run record')}.{remaining} "
            "Do not retry."
        )


class LaunchInProgressError(McpToolError):
    """Raised when another launch holds the shared launch lock; retry the request."""

    def __init__(self) -> None:
        """Create a transient launch-in-progress tool error."""
        super().__init__("another launch is in progress on this server; retry in a moment")


class RunnerExitedBeforeReceiptError(McpToolError):
    """Raised when the detached runner exits before it records its launch receipt."""

    def __init__(self, run_id: str, returncode: int) -> None:
        """Create a path-free launch error naming the runner's exit code.

        :param str run_id: Run id whose runner exited.
        :param int returncode: The runner's exit code, negative for the signal that ended it.
        """
        super().__init__(
            f"run {run_id!r} did not start: its runner exited with code {returncode} before "
            "recording a launch receipt, and no trial ran. Do not retry; ask the operator to "
            f"read {run_log_reference(run_id)}."
        )


class RunLaunchUnsettledError(McpToolError):
    """Raised when cancellation has no verified runner identity to target."""

    def __init__(self, run_id: str) -> None:
        """Create an unsettled-launch cancellation error.

        :param str run_id: Run id whose launch has not published process identity.
        """
        super().__init__(
            f"run {run_id!r} has not finished publishing its runner identity, so it cannot be "
            "cancelled yet. Retry once after a short delay; if get_run_status reports "
            "recovery_required, stop retrying: the run needs operator recovery."
        )


class RunNamespaceMismatchError(McpToolError):
    """Raised when cancellation targets a live runner started in another PID namespace."""

    def __init__(self, run_id: str) -> None:
        """Create the cancellation refusal for a runner this server cannot signal.

        :param str run_id: Run id whose runner holds its lease in another PID namespace.
        """
        super().__init__(
            f"{foreign_runner_step(run_id)} Nothing was signalled; do not retry cancellation, "
            "and keep monitoring it with await_run."
        )


class ResumeNotReadyError(McpToolError):
    """Raised when ``from_phase`` resume is requested but an earlier winner is unusable."""

    def __init__(
        self,
        experiment_id: str,
        from_phase: str,
        missing_phase: str,
        reason: str = "has no winner yet",
        *,
        step: str | None = None,
    ) -> None:
        """Create a resume-not-ready tool error.

        :param str experiment_id: Catalog id being resumed.
        :param str from_phase: Requested resume phase.
        :param str missing_phase: Earlier phase whose winner could not be loaded.
        :param str reason: Safe explanation of why the earlier winner is unusable.
        :param str | None step: The launch that gets past the refusal, from
            :func:`relaunch_step`; ``None`` points the agent at the published winners instead.
        """
        step = step or (
            f"To see which winners exist, call get_latest_run({experiment_id!r}), then "
            "get_run_results with its run_id"
        )
        super().__init__(
            f"cannot resume {experiment_id!r} from phase {from_phase!r}: "
            f"earlier phase {missing_phase!r} {reason}. {step}."
        )


def relaunch_step(start: str | None, purpose: str) -> str:
    """Spell the ``launch_run`` call that resumes from the phase a refusal names.

    :param str | None start: Phase to resume from, from
        :func:`phasesweep.engine.resume.resume_start`; ``None`` for a launch without one.
    :param str purpose: What the launch does, such as ``so that phase runs first``.
    :return str: The step, without a full stop.
    """
    call = "without from_phase" if start is None else f"with from_phase={start!r}"
    return f"Call launch_run {call} {purpose}"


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
            "the recorded publication no longer validates"
            if publication_integrity == "failed"
            else "this server cannot read the recorded publication"
        )
        super().__init__(
            f"cannot resume {experiment_id!r} from phase {from_phase!r}: {fact} "
            f"(publication_integrity: {publication_integrity}). Ask the operator to "
            f"{PUBLICATION_STEPS[publication_integrity]}; do not retry."
        )
