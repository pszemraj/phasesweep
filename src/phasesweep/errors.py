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
    """Expected operational failure, reported without a traceback, with its step if it has one."""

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
        :param str | None remediation: The one next step that is right wherever this is raised,
            defaults to none.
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


FRESH_STUDY = "set a new `experiment` name"

NEW_STUDY_STEP = f"{FRESH_STUDY[0].upper()}{FRESH_STUDY[1:]}."


def restore_or_new_study(recorded: str) -> str:
    """Offer restoring what changed, or starting a fresh study.

    :param str recorded: What to restore, such as ``the recorded value(s)``.
    :return str: The step.
    """
    return f"Restore {recorded}, or {FRESH_STUDY}."


STORAGE_NULL_KEEPS_NOTHING = "storage: null keeps no completed trials between runs"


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
    return f"pending results could not be counted ({str(cause).rstrip('.')})"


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
        :param str | None remediation: The one next step, defaults to none.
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
