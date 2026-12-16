"""Operator-facing failure classes, their actions, and the shared wording of their steps."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import ClassVar, Self

from phasesweep.runtime.terminal import command_line


class OperatorAction(StrEnum):
    """The kind of step an expected failure asks the operator for.

    The CLI exits 75 for ``RETRY``, which means the same command can be rerun unchanged.
    """

    FRESH_NAMESPACE = "fresh_namespace"
    RESTORE_LEDGER = "restore_ledger"
    RESTORE_TREE = "restore_tree"
    PROVISION_LOCK_DIR = "provision_lock_dir"
    RUN_RECOVER_RUN = "run_recover_run"
    FIX_CONFIG = "fix_config"
    RETRY = "retry"
    INSPECT_LOGS = "inspect_logs"


class PhaseSweepError(RuntimeError):
    """Expected operational failure, reported without a traceback, with its operator step."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
    ) -> None:
        """Create the failure.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        """
        super().__init__(*args)
        self.action: OperatorAction = action if action is not None else type(self).default_action
        self.remediation = remediation

    @classmethod
    def rewrap(
        cls,
        cause: BaseException,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
    ) -> Self:
        """Build a translated failure that keeps a PhaseSweepError cause's action and step.

        :param BaseException cause: Failure being translated.
        :param object args: Arguments for the new error; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the cause's.
        :param str | None remediation: Concrete step, defaults to the cause's.
        :return Self: The new error, for the caller to raise ``from cause``.
        """
        if action is None and isinstance(cause, PhaseSweepError):
            action = cause.action
        if remediation is None and isinstance(cause, PhaseSweepError):
            remediation = cause.remediation
        return cls(*args, action=action, remediation=remediation)


def recover_run_command(run_id: str = "RUN_ID") -> str:
    """Spell the ``phasesweep mcp recover-run`` command in backticks and what its placeholders mean.

    The command names the catalog, so recovery finds the run's project and artifact tree where
    its entry names them, moved or not. Without one, a first run killed before its claim leaves
    nothing that tells its unmoved project from a new one at a renamed project's old path, and
    is refused.

    :param str run_id: Run to recover, defaults to the placeholder ``RUN_ID``.
    :return str: The command, then a parenthesis naming ``CATALOG``, ``STATE_DIR`` and any
        ``RUN_ID``.
    """
    command = command_line(
        "mcp", "recover-run", "--state-dir", "STATE_DIR", "--run-id", run_id, "--catalog", "CATALOG"
    )
    run = ", RUN_ID the run's id" if run_id == "RUN_ID" else ""
    return (
        f"`{command}` (CATALOG is the MCP catalog whose entry names the run's project and "
        f"`workdir` where they are now, STATE_DIR its `state_dir`{run})"
    )


RERUN_CLEANUP_RECOVERY = (
    "run `phasesweep run` again with the same config for a CLI run, or for an MCP run "
    f"{recover_run_command()}"
)

FRESH_STUDY = "set a new `experiment` name to start a fresh study"

NEW_STUDY_STEP = f"{FRESH_STUDY[0].upper()}{FRESH_STUDY[1:]}."

REJUDGE_BOUNDS_STEP = (
    "A corrected metric.min, metric.max or constraint bound re-judges the recorded trials on "
    "the next run without retraining them."
)


def grown_grid_step(n_trials: str) -> str:
    """Name how a grid whose every cell was measured tries other configurations.

    Validation refuses a grown grid below a target that covers its new cells, and that target
    is also above any target the phase aborted at, so added values alone never run.

    :param str n_trials: The ``n_trials`` key as the reader sees it, such as ``phases[p].n_trials``.
    :return str: A lower-case step ending without punctuation.
    """
    return f"add values to the search space and raise {n_trials} to cover the new cells"


def new_configuration_step(name: str) -> str:
    """Name how a measured fixed configuration tries another.

    Changed overrides under the phase's own name are refused as a fingerprint mismatch.

    :param str name: The phase's ``name`` key as the reader sees it.
    :return str: A lower-case step ending without punctuation.
    """
    return f"give the phase a new {name} to try a different configuration"


def restore_or_new_study(recorded: str) -> str:
    """Offer restoring what changed, or starting a fresh study.

    :param str recorded: What to restore, such as ``the recorded value(s)``.
    :return str: The step.
    """
    return f"Restore {recorded}, or {FRESH_STUDY}."


STORAGE_NULL_KEEPS_NOTHING = "storage: null keeps no completed trials between runs"

START_AGAIN_STEP = f"Rerun the same config to start the run again; {STORAGE_NULL_KEEPS_NOTHING}."

ABORT_START_AGAIN_STEP = (
    f"Fix the failure, then {START_AGAIN_STEP[0].lower()}{START_AGAIN_STEP[1:]}"
)

PERSISTENT_STUDY_KEEPS_TRIALS = "completed trials are kept"


def phase_names(names: Sequence[str]) -> str:
    """List phase names in backticks.

    :param Sequence[str] names: Phase names, in order.
    :return str: The names, comma-separated.
    """
    return ", ".join(f"`{name}`" for name in names)


def rename_step(name: str) -> str:
    """Say how to start a phase over under a new name, which gives it a new study.

    :param str name: The phase to rename.
    :return str: A clause, such as ``give `a` a new `name`, which runs it again from scratch``.
    """
    return f"give `{name}` a new `name`, which runs it again from scratch"


def timeout_step(phase_name: str) -> str:
    """Say how to give a phase whose trials timed out a longer per-trial timeout.

    :param str phase_name: Phase whose trials timed out.
    :return str: The clause a step leads with.
    """
    return f"Raise phases[{phase_name}].timeout_seconds_per_trial for the timed-out trials"


def unreadable_objective_step(*, persistent: bool) -> str:
    """Say what to fix when a trainer ran but its objective could not be read.

    :param bool persistent: Whether the study is recorded, so corrected ``metric`` settings
        re-read its finished trials.
    :return str: One sentence.
    """
    if not persistent:
        return (
            "A trainer ran but its objective could not be read: fix the trainer's output or the "
            "`metric` settings, then rerun."
        )
    return (
        "A trainer ran but its objective could not be read; if the `metric` settings are wrong, "
        "correct them and rerun: the finished trials are re-read from their kept evidence, "
        "not retrained."
    )


# A ledger the config names holds every experiment's studies, so a new `experiment` name alone
# leaves the unsupported study in it, and a new ledger alone leaves the tree bound to the old one.
FRESH_FORMAT_STUDY = "set a new `experiment` name, and a new ledger if `storage` names one"
OTHER_FORMAT_STEP = f"{FRESH_FORMAT_STUDY[0].upper()}{FRESH_FORMAT_STUDY[1:]}."


def as_sentence(text: object) -> str:
    """End recorded text as a sentence.

    :param object text: A recorded cause or diagnostic.
    :return str: ``text`` stripped, with a period added unless it ends in ``.``, ``!`` or ``?``.
    """
    ended = str(text).rstrip()
    return ended if ended.endswith((".", "!", "?")) else f"{ended}."


def uncounted_records(cause: object) -> str:
    """Say that pending MLflow records could not be counted, and why.

    :param object cause: The failure that stopped the count.
    :return str: A clause without a final period.
    """
    return f"pending records could not be counted ({str(cause).rstrip('.')})"


def short_digest(digest: str) -> str:
    """Shorten a SHA-256 digest for a message.

    :param str digest: Hex digest.
    :return str: Its first 12 characters followed by ``...``.
    """
    return f"{digest[:12]}..."


def format_found(version: object) -> str:
    """Word the format version a record carries.

    :param object version: The recorded version, or ``None``.
    :return str: ``uses format 14``, or ``has no format version``.
    """
    return "has no format version" if version is None else f"uses format {version!r}"


def format_reads(current: int) -> str:
    """Word the format version this PhaseSweep reads.

    :param int current: The version.
    :return str: ``this PhaseSweep reads format 15``.
    """
    return f"this PhaseSweep reads format {current}"


def format_mismatch(version: int, current: int) -> str:
    """Word how a record's format differs from the one this PhaseSweep reads.

    :param int version: The recorded version.
    :param int current: The version this PhaseSweep reads.
    :return str: Such as ``uses format 14; this PhaseSweep reads format 15``.
    """
    return f"{format_found(version)}; {format_reads(current)}"


# Generic step clauses; the CLI and MCP boundaries frame them.
OPERATOR_STEPS: dict[OperatorAction, str] = {
    OperatorAction.FRESH_NAMESPACE: FRESH_STUDY,
    OperatorAction.RESTORE_LEDGER: "restore or repair the storage ledger and access to it",
    OperatorAction.RESTORE_TREE: "restore the files and permissions identified in the error",
    OperatorAction.PROVISION_LOCK_DIR: (
        "point PHASESWEEP_LOCK_DIR at the absolute path of an existing directory this user can "
        "write, a symlink to one included, and use that one path in every shell, MCP server, and "
        "sandbox on the host, or run on the host"
    ),
    OperatorAction.RUN_RECOVER_RUN: RERUN_CLEANUP_RECOVERY,
    OperatorAction.FIX_CONFIG: "correct the experiment configuration or the environment it runs in",
    OperatorAction.RETRY: "retry once the reported blocker clears",
    OperatorAction.INSPECT_LOGS: "inspect the PhaseSweep run log and the logs its error points to",
}


def operator_step(error: PhaseSweepError) -> str:
    """Give an error's concrete step, or its action's generic step.

    :param PhaseSweepError error: The failure.
    :return str: The step.
    """
    return error.remediation or f"{OPERATOR_STEPS[error.action]}."


def with_fix(message: object, step: str | None) -> str:
    """Follow a failure's message with its ``fix:`` line, when it has a step.

    :param object message: The failure or its text.
    :param str | None step: What the operator does next, if anything.
    :return str: The message, then ``fix: <step>`` on a line of its own.
    """
    return f"{message}\nfix: {step}" if step else str(message)


class ProcessCleanupUncertainError(PhaseSweepError):
    """A subprocess group may still be alive."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RUN_RECOVER_RUN


class UnsafeProcessCleanupError(ProcessCleanupUncertainError):
    """A trial's trainer or evidence worker may still be alive.

    It is absent from Optuna's ``catch`` tuple, so it stops the phase and run until recovery.
    """


class ForeignPidNamespaceError(ProcessCleanupUncertainError):
    """A recorded process belongs to another PID namespace, so its PIDs cannot be signalled."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


class GpuConfigurationError(PhaseSweepError):
    """Configured GPU isolation cannot be honored."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        opt_in_cures: bool = False,
        nvidia_smi_blind: bool = False,
    ) -> None:
        """Create the refusal with the agent-safe facts its MCP remediation names.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param bool opt_in_cures: ``allow_no_gpu_isolation: true`` admits the phase; the pool
            consults it only when nothing configures a device, defaults to False.
        :param bool nvidia_smi_blind: nvidia-smi listed no GPUs the check needs, as in a sandbox
            that hides them, defaults to False.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.opt_in_cures = opt_in_cures
        self.nvidia_smi_blind = nvidia_smi_blind


UNSET_CUDA_VISIBILITY_STEP = "unset `CUDA_VISIBLE_DEVICES` or set it to `nvidia-smi` indices"


class AmbientCudaVisibilityError(GpuConfigurationError):
    """The controller's CUDA mask cannot be resolved on a GPU host."""
