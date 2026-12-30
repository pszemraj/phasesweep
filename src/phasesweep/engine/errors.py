"""Engine failure classes, each with the operator action it routes to."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, TypeAlias

from phasesweep.errors import (
    STORAGE_NULL_KEEPS_NOTHING,
    OperatorAction,
    PathFreeStep,
    PhaseSweepError,
)
from phasesweep.runtime.terminal import param_text

if TYPE_CHECKING:
    from phasesweep.config.models import Experiment, Phase


class StudyFingerprintMismatchError(PhaseSweepError):
    """A recorded study or winner was produced under a different config."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FRESH_NAMESPACE

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        changed_keys: tuple[str, ...] = (),
    ) -> None:
        """Create a refusal that can report config keys without its private values.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Override the refusal's default action.
        :param str | None remediation: The next step for the operator, defaults to none.
        :param tuple[str, ...] changed_keys: Config keys or environment variable names that differ.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.changed_keys = changed_keys


class ResumeSelectionChangedError(StudyFingerprintMismatchError):
    """A resume would skip a phase whose winner was selected under a config that has since changed."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG

    def __init__(
        self,
        *args: object,
        remediation: str | None = None,
        changed: tuple[str, ...],
    ) -> None:
        """Create the refusal with what changed, which its MCP wording names as the message does.

        :param object args: Exception arguments; the first is the message.
        :param str | None remediation: The one next step, defaults to none.
        :param tuple[str, ...] changed: Each selection input the config changed since the
            selection, as a clause after "selected under" that names no path or environment
            value, such as ``different metric or constraint bounds``.
        """
        super().__init__(*args, remediation=remediation)
        self.changed = changed

    @property
    def selected_under(self) -> str:
        """Join the changed selection inputs into the one clause the CLI and MCP both state.

        :return str: Such as ``repeats.reduce 'mean', not the configured 'median'``.
        """
        return " and ".join(self.changed)


class StudySchemaMismatchError(PhaseSweepError):
    """Populated storage uses a PhaseSweep format this version does not read."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FRESH_NAMESPACE


#: What a copy of a standing tree would reach through a write: the running trainers its
#: records may name, the journal outside it that holds the original's studies, or the
#: original's MLflow runs its tracking records name, or the same experiment lock.
CopyShares: TypeAlias = Literal["trainers", "journal", "mlflow_runs", "lock"]

#: Ends the refusal of a tree or study that a standing tree elsewhere owns.
CONTINUES_THERE = "While that tree stands, the sweep continues only there."

#: How a refused copy's text ends, after "shares its": what it shares and where or when the
#: sweep goes on. A new `experiment` name is no step, since it trains every finished trial again.
COPY_SHARES_TEXT: dict[CopyShares, str] = {
    "trainers": "running trainers. This copy can run once that sweep ends.",
    "journal": f"journal. {CONTINUES_THERE}",
    "mlflow_runs": f"MLflow runs. {CONTINUES_THERE}",
    "lock": f"experiment lock. {CONTINUES_THERE}",
}


class ArtifactRootConflictError(PhaseSweepError):
    """A study or artifact tree names a different owner or format."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FRESH_NAMESPACE

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        copy_shares: CopyShares | None = None,
    ) -> None:
        """Create the conflict, marking a refused copy of a standing tree for its MCP wording.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: The one next step, defaults to none.
        :param CopyShares | None copy_shares: For a copy of a tree that still stands, what a
            write from it would reach; ``None`` for any other conflict.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.copy_shares = copy_shares


class LaunchEnvironmentError(PhaseSweepError):
    """No trial could start in the configured environment."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


class PublicationIntegrityError(PhaseSweepError):
    """A recorded publication exists but fails validation."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_TREE


class PublicationAccessError(PhaseSweepError):
    """The current user cannot read a publication to validate it."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_TREE


class PublicationCommitError(PhaseSweepError):
    """A completed generation failed its validation before the pointer moved."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RETRY


class WinnerIntegrityError(PhaseSweepError):
    """A saved winner is unreadable, malformed, or cannot be reused."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_TREE


class ResumeWinnerMissingError(PhaseSweepError):
    """A resume skips a phase whose winner the publication does not hold."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


class RunRequestError(PhaseSweepError):
    """A caller requested an unsupported or conflicting run identity."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


class TrialEvidenceMissingError(PhaseSweepError):
    """A trial cannot be selected because its recorded evidence is missing."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_TREE


class NoFeasibleTrialError(PhaseSweepError):
    """Raised when no trial in a completed phase satisfies all constraints."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class PhaseTrialsFailedError(NoFeasibleTrialError):
    """A counted trial failed, so the phase holds no winner."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class PhaseTrialsInfeasibleError(NoFeasibleTrialError):
    """Only infeasible trials kept the phase from a winner."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class ReplayWithoutFeasibleTrialError(NoFeasibleTrialError):
    """The run launched no trial and the recorded trials it replayed hold no feasible one."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS


class PhaseAbortRefusedError(PhaseSweepError):
    """Raised when a phase's recorded abort or failure streak stops a run before any trial."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        path_free: str | None = None,
    ) -> None:
        """Create the refusal, with the text MCP reports when the message quotes an error.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: The one next step, defaults to none.
        :param str | None path_free: The message without the recorded error it quotes, which can
            name a host path; ``None`` when it quotes none.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.path_free = path_free


class StudyStorageUnavailableError(PhaseSweepError):
    """Persistent study state could not be read or written."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_LEDGER


class IncompleteJournalRecordError(StudyStorageUnavailableError):
    """A journal's incomplete final record could not be repaired before a write."""


class PublishedStudyMissingError(PhaseSweepError):
    """A published phase's trial is absent from its study, or replaced."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_LEDGER


class ActiveAttemptPersistenceError(PhaseSweepError):
    """Recovery state could not be written before a launch or GPU lease."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RESTORE_TREE


class ExperimentLockBusyError(PhaseSweepError):
    """Another process holds an experiment lock."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RETRY


class ConcurrentSweepError(PhaseSweepError):
    """Another sweep holds its marker on this machine, and this config does not opt in."""

    default_action: ClassVar[OperatorAction] = OperatorAction.RETRY

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        experiments: tuple[str, ...] = (),
    ) -> None:
        """Create the refusal with the running experiments its MCP remediation names.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: The one next step, defaults to none.
        :param tuple[str, ...] experiments: Experiment of each running sweep, as its marker
            names it.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.experiments = experiments

    @classmethod
    def naming(cls, experiments: tuple[str, ...]) -> ConcurrentSweepError:
        """Name the running sweeps and the setting that refuses to start beside them.

        :param tuple[str, ...] experiments: Experiment of each running sweep.
        :return ConcurrentSweepError: The refusal.
        """
        named = ", ".join(repr(name) for name in experiments)
        return cls(
            "Another sweep or its trainer is running on this machine "
            f"({'experiment' if len(experiments) == 1 else 'experiments'} {named}), and this "
            "config's allow_concurrent_sweeps is false.",
            experiments=experiments,
        )


class PhaseTimeoutError(PhaseSweepError, TimeoutError):
    """A phase or whole-run wallclock budget stopped phase work."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


class BudgetBelowOneTrialError(PhaseTimeoutError):
    """The budget ran out without a finished trial or saved training to continue."""


def phase_timeout(
    progress: str,
    *,
    scope: str | None,
    experiment: Experiment,
    phase: Phase,
    finished: bool,
    saved_training: bool = False,
) -> PhaseTimeoutError:
    """Build the failure of a phase whose budget ran out, or the run's before it was done.

    Every run starts with a fresh budget. A trainer that can resume its checkpoint
    may finish in several runs even if a single trial exceeds the budget.

    :param str progress: How far the phase came, such as ``before it launched a trial``.
    :param str | None scope: ``run`` for the run budget, otherwise the phase budget.
    :param Experiment experiment: Config whose storage decides what a rerun continues.
    :param Phase phase: The phase the deadline stopped.
    :param bool finished: Whether this run finished a trial within the budget.
    :param bool saved_training: Whether a pending rerun has trainer files it may resume, defaults to False.
    :return PhaseTimeoutError: The failure, with a required raise only when no progress can carry over.
    """
    key, seconds = (
        ("timeout_seconds_per_run", experiment.timeout_seconds_per_run)
        if scope == "run"
        else ("timeout_seconds_per_phase", phase.timeout_seconds_per_phase)
    )
    reached = f"Phase {phase.name!r} reached {key}={param_text(seconds)}"
    if not finished:
        stopped = f"{reached} before it finished a trial in this run."
        if saved_training:
            return PhaseTimeoutError(
                f"{stopped} Rerun if the trainer can resume from its saved files. Otherwise raise `{key}`."
            )
        return BudgetBelowOneTrialError(stopped, remediation=PathFreeStep(f"Raise `{key}`."))
    rerun = (
        "A rerun continues it with a fresh budget"
        if experiment.persistent
        else STORAGE_NULL_KEEPS_NOTHING
    )
    return PhaseTimeoutError(f"{reached} {progress}. {rerun}.")


class TrackingTargetUnavailableError(PhaseSweepError):
    """A tracker gave no answer that new work or finished training needs, or is not where the tree's runs are."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


def tracker_unreadable(message: str) -> TrackingTargetUnavailableError:
    """Build the retryable refusal for a launch or finished training whose tracker gave no answer.

    :param str message: The tracker's failure, with the trials it leaves pending, if any.
    :return TrackingTargetUnavailableError: The refusal.
    """
    return TrackingTargetUnavailableError(message, action=OperatorAction.RETRY)


class TrackingSyncRefusedError(PhaseSweepError):
    """``sync-tracking`` found no MLflow delivery it may retry."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG
