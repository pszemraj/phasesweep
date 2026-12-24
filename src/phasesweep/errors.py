"""Operator-facing failure classes, their actions, and the shared wording of their steps."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import ClassVar, Self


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
        cls, cause: BaseException, *args: object, action: OperatorAction | None = None
    ) -> Self:
        """Build a translated failure that keeps a PhaseSweepError cause's action and step.

        :param BaseException cause: Failure being translated.
        :param object args: Arguments for the new error; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the cause's.
        :return Self: The new error, for the caller to raise ``from cause``.
        """
        if not isinstance(cause, PhaseSweepError):
            return cls(*args, action=action)
        return cls(*args, action=action or cause.action, remediation=cause.remediation)


class PathFreeStep(str):
    """A step that names no host path, environment value or sampled value.

    The raise site says so by using this type, and MCP gives an agent no other step.
    """


NEW_PHASE = "train the phase again under a new `name`"
#: Where a refused change goes, so that the recorded trials and the phase's other values stay.
PHASE_COPY = "a copy of the phase under a new `name`"
FRESH_STUDY = "train everything again under a new `experiment` name"
NEW_PHASE_STEP = PathFreeStep(f"{NEW_PHASE[0].upper()}{NEW_PHASE[1:]}.")


def continue_or_new_phase(how: str) -> PathFreeStep:
    """Offer the edit that continues a refused study, or a phase of its own for the change.

    :param str how: The edit, such as ``Restore the recorded value(s)``, without any value.
    :return PathFreeStep: The step.
    """
    return PathFreeStep(f"{how} to continue this study, or make the change in {PHASE_COPY}.")


def changed_variables_step(otherwise: str) -> PathFreeStep:
    """Offer the ways on when a trainer variable changed.

    A variable the config passes through is not compared, so its study continues.

    :param str otherwise: What trains again under the new value, :data:`NEW_PHASE` or
        :data:`FRESH_STUDY`.
    :return PathFreeStep: The step.
    """
    return PathFreeStep(
        "Restore the recorded value(s) to continue this study, pass a variable that cannot change "
        f"results through `execution.passthrough_env`, or {otherwise}."
    )


#: The step where the recorded trials differ among themselves, so no one value continues them.
MIXED_VARIABLES_STEP = PathFreeStep(
    f"Pass a variable that cannot change results through `execution.passthrough_env`, or {NEW_PHASE}."
)


def restore_or_new_study(recorded: str) -> PathFreeStep:
    """Offer restoring what the whole tree is bound to, or starting a fresh experiment.

    :param str recorded: What to restore, such as ``the recorded value(s)``, never its value.
    :return PathFreeStep: The step.
    """
    return PathFreeStep(f"Restore {recorded}, or {FRESH_STUDY}.")


STORAGE_NULL_KEEPS_NOTHING = "storage: null keeps no completed trials between runs"


def phase_names(names: Sequence[str]) -> str:
    """List phase names in backticks.

    :param Sequence[str] names: Phase names, in order.
    :return str: The names, comma-separated.
    """
    return ", ".join(f"`{name}`" for name in names)


# A ledger the config names holds every experiment's studies, so a new `experiment` name alone
# leaves the unsupported study in it, and a new ledger alone leaves the tree bound to the old one.
FRESH_FORMAT_STUDY = f"{FRESH_STUDY}, and in a new ledger if `storage` names one"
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


class AmbientCudaVisibilityError(GpuConfigurationError):
    """The controller's CUDA mask cannot be resolved on a GPU host."""
