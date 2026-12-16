"""Engine failure classes, each with the operator action it routes to."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, TypeAlias

from phasesweep.errors import (
    FRESH_STUDY,
    PERSISTENT_STUDY_KEEPS_TRIALS,
    STORAGE_NULL_KEEPS_NOTHING,
    OperatorAction,
    PhaseSweepError,
)

if TYPE_CHECKING:
    from phasesweep.config.models import Experiment
    from phasesweep.config.search import TargetCeilingRefusal


class StudyFingerprintMismatchError(PhaseSweepError):
    """A recorded study or winner was produced under a different config."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FRESH_NAMESPACE


class ResumeSelectionChangedError(StudyFingerprintMismatchError):
    """A resume would skip a phase whose winner was selected under bounds, a ``repeats.reduce`` or reading settings the config has since changed."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        changed: tuple[str, ...],
    ) -> None:
        """Create the refusal with what changed, which its MCP wording names as the message does.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param tuple[str, ...] changed: Each selection input the config changed since the
            selection, as a clause after "selected under" that names no path or environment
            value, such as ``different metric or constraint bounds``.
        """
        super().__init__(*args, action=action, remediation=remediation)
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
        :param str | None remediation: Concrete step, defaults to the action's generic step.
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

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        other_format: bool = False,
    ) -> None:
        """Create the refusal with the agent-safe fact its MCP remediation names.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param bool other_format: Another PhaseSweep record format wrote the evidence, so only a
            fresh experiment and ledger clear it, defaults to False.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.other_format = other_format


ExhaustedTarget: TypeAlias = Literal["fixed", "grid"]
#: The phase key whose raise retires a recorded abort.
RetiringRaise: TypeAlias = Literal["n_trials", "max_consecutive_failures"]


class NoFeasibleTrialError(PhaseSweepError):
    """Raised when no trial in a completed phase satisfies all constraints."""

    default_action: ClassVar[OperatorAction] = OperatorAction.INSPECT_LOGS

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        phase: str | None = None,
        abort_policy: str | None = None,
        retiring_raise: RetiringRaise | None = None,
        exhausted_target: ExhaustedTarget | None = None,
        raised_n_trials: int | None = None,
    ) -> None:
        """Create the failure with the agent-safe facts its MCP remediation names.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param str | None phase: The phase left without a winner, if known.
        :param str | None abort_policy: The recorded policy of the abort that stopped the phase,
            such as ``"unsafe_process_cleanup"``; ``None`` when none stopped it.
        :param RetiringRaise | None retiring_raise: The key whose raise retires the abort that
            stopped the phase; ``None`` when none stopped it or no raise buys a trial.
        :param ExhaustedTarget | None exhausted_target: The kind of target already measured in full, if any.
        :param int | None raised_n_trials: The ``n_trials`` to raise to, as the operator advice
            names it; ``None`` when any larger target runs trials or no raised ``n_trials`` does.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.phase = phase
        self.abort_policy = abort_policy
        self.retiring_raise = retiring_raise
        self.exhausted_target = exhausted_target
        self.raised_n_trials = raised_n_trials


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
        phase: str | None = None,
        abort_policy: str | None = None,
        retiring_raise: RetiringRaise | None = None,
        exhausted_target: ExhaustedTarget | None = None,
        raised_n_trials: int | None = None,
    ) -> None:
        """Create the refusal with the phase its MCP remediation names.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param str | None phase: The refused phase, if known.
        :param str | None abort_policy: The recorded abort's policy, such as
            ``"unsafe_process_cleanup"``, if known.
        :param RetiringRaise | None retiring_raise: The key whose raise retires the abort;
            ``None`` when no raise buys a trial.
        :param ExhaustedTarget | None exhausted_target: The kind of target already measured in full, if any.
        :param int | None raised_n_trials: The ``n_trials`` to raise to, as the operator advice
            names it; ``None`` when any larger target runs trials or no raised ``n_trials`` does.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.phase = phase
        self.abort_policy = abort_policy
        self.retiring_raise = retiring_raise
        self.exhausted_target = exhausted_target
        self.raised_n_trials = raised_n_trials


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


#: Why one sweep at a time is the default, which every refusal of a second sweep states.
CONCURRENT_SWEEPS_COMPETE = "two sweeps compete for the same GPUs and memory"
#: The config change that lets a sweep start beside others, after "set".
CONCURRENT_SWEEPS_OPT_IN = "`allow_concurrent_sweeps: true` in this config"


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
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param tuple[str, ...] experiments: Experiment of each running sweep, as its marker
            names it.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.experiments = experiments

    @classmethod
    def naming(cls, experiments: tuple[str, ...]) -> ConcurrentSweepError:
        """Name the running sweeps and the two ways out.

        :param tuple[str, ...] experiments: Experiment of each running sweep.
        :return ConcurrentSweepError: The refusal.
        """
        named = ", ".join(repr(name) for name in experiments)
        one = len(experiments) == 1
        return cls(
            f"Another sweep is running on this machine "
            f"({'experiment' if one else 'experiments'} {named}); {CONCURRENT_SWEEPS_COMPETE}.",
            remediation=(
                f"Wait for {'it' if one else 'them'} to finish, or set {CONCURRENT_SWEEPS_OPT_IN}."
            ),
            experiments=experiments,
        )


TimeoutBudgetKey: TypeAlias = Literal["timeout_seconds_per_run", "timeout_seconds_per_phase"]


class PhaseTimeoutError(PhaseSweepError, TimeoutError):
    """A phase or whole-run wallclock budget stopped phase work."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        budget_key: TimeoutBudgetKey | None = None,
        partial_selection: bool = False,
    ) -> None:
        """Create the failure with the budget key and the opt-in its MCP remediation names.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param TimeoutBudgetKey | None budget_key: The config key of the budget that ran out.
        :param bool partial_selection: The phase's ``allow_incomplete_on_timeout`` would turn
            this timeout into a selection from its finished trials, defaults to False.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.budget_key = budget_key
        self.partial_selection = partial_selection


def phase_timeout(
    message: str, *, scope: str | None, experiment: Experiment, partial_selection: bool = False
) -> PhaseTimeoutError:
    """Build a timeout refusal whose step names the budget key and what a rerun keeps.

    :param str message: Where the deadline stopped work.
    :param str | None scope: ``run`` for the run budget, otherwise the phase budget.
    :param Experiment experiment: Config whose storage decides what a rerun keeps.
    :param bool partial_selection: The phase's ``allow_incomplete_on_timeout`` would select a
        winner from the trials that finished, defaults to False.
    :return PhaseTimeoutError: The refusal.
    """
    key: TimeoutBudgetKey = (
        "timeout_seconds_per_run" if scope == "run" else "timeout_seconds_per_phase"
    )
    kept = PERSISTENT_STUDY_KEEPS_TRIALS if experiment.persistent else STORAGE_NULL_KEEPS_NOTHING
    return PhaseTimeoutError(
        message,
        remediation=f"Raise {key} and rerun; {kept}.",
        budget_key=key,
        partial_selection=partial_selection,
    )


class TrialTargetRefusedError(PhaseSweepError):
    """A phase's ``n_trials`` contradicts its recorded study."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG

    def __init__(
        self,
        *args: object,
        action: OperatorAction | None = None,
        remediation: str | None = None,
        phase: str | None = None,
        n_trials_at_least: int | None = None,
        n_trials_at_most: int | None = None,
    ) -> None:
        """Create the refusal with the agent-safe facts its MCP remediation names.

        :param object args: Exception arguments; the first is the message.
        :param OperatorAction | None action: Action for this raise, defaults to the class's.
        :param str | None remediation: Concrete step, defaults to the action's generic step.
        :param str | None phase: The refused phase, if known.
        :param int | None n_trials_at_least: The lowest ``n_trials`` the study accepts, when the
            refusal is a target set too low, or the one target left when it equals the most.
        :param int | None n_trials_at_most: The most trials a grid or fixed configuration can
            run, when the refusal is a target set above it.
        """
        super().__init__(*args, action=action, remediation=remediation)
        self.phase = phase
        self.n_trials_at_least = n_trials_at_least
        self.n_trials_at_most = n_trials_at_most


def target_above_ceiling(refusal: TargetCeilingRefusal, phase: str) -> TrialTargetRefusedError:
    """Build the refusal of a target above what a grid or fixed configuration can run.

    :param TargetCeilingRefusal refusal: The diagnosis, remedy and ceiling.
    :param str phase: The refused phase.
    :return TrialTargetRefusedError: The refusal, carrying the ceiling and, when it equals the
        lowest target the study's records allow, that target as its lower bound too.
    """
    return TrialTargetRefusedError(
        refusal.diagnosis,
        remediation=refusal.remedy,
        phase=phase,
        n_trials_at_least=refusal.at_most if refusal.exact else None,
        n_trials_at_most=refusal.at_most,
    )


class TrackingTargetUnavailableError(PhaseSweepError):
    """A tracker gave no answer that new work or finished training needs, or is not where the tree's runs are."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG


TRACKER_UNREADABLE_STEP = (
    "Run the same config again once the tracker serves the evidence. Finished training is kept. "
    "If access failed, check credentials and SDK installation. If the tracker's records are gone "
    "for good, run without the reading change that needs them, or, for training whose only "
    f"result was there, {FRESH_STUDY}."
)


def tracker_unreadable(message: str) -> TrackingTargetUnavailableError:
    """Build the retryable refusal for finished training whose tracker could not be read.

    :param str message: The pending trials and the tracker's failure.
    :return TrackingTargetUnavailableError: The refusal.
    """
    return TrackingTargetUnavailableError(
        message, action=OperatorAction.RETRY, remediation=TRACKER_UNREADABLE_STEP
    )


class TrackingSyncRefusedError(PhaseSweepError):
    """``sync-tracking`` found no MLflow delivery it may retry."""

    default_action: ClassVar[OperatorAction] = OperatorAction.FIX_CONFIG
