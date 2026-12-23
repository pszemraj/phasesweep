"""Run a single trial as a supervised subprocess and extract its result.

Split into two phases:
  launch_trial  — needs GPU lease, runs subprocess
  extract_trial_result — no GPU needed, reads result files
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import signal
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from stat import S_ISDIR
from typing import Literal, NamedTuple, TypedDict

import optuna
from optuna.trial import FrozenTrial

from phasesweep.config.models import (
    BASE_INHERITED_ENV,
    BUILTIN_PASSTHROUGH_ENV,
    TRIAL_BOUND_ENV,
    ExecutionContext,
    Experiment,
    Observation,
    looks_like_credential,
)
from phasesweep.engine.errors import LaunchEnvironmentError, TrialEvidenceMissingError
from phasesweep.engine.evidence import (
    _measured_files,
    _preserve_attempt_files,
    _preserve_shared_measurements,
)
from phasesweep.engine.locking import held_sweep_marker_fds
from phasesweep.engine.progress import _warn_once
from phasesweep.engine.state import (
    CONSTRAINT_PREFIX,
    DURATION_ATTR,
    EARLIER_ATTEMPT_RESULT_ATTR,
    FAILURE_REASON_ATTR,
    GATES_ATTR,
    LEFT_NOTHING_TO_SCORE_ATTR,
    METRIC_EXTRACTOR_LABEL,
    OBJECTIVE_PROVENANCE_ATTR,
    OBSERVED_PREFIX,
    RETURN_CODE_ATTR,
    constraint_attr,
    observed_attr,
)
from phasesweep.evidence.baseline import trial_read_paths, write_evidence_baseline
from phasesweep.evidence.evaluation import (
    DeadlineExceededError,
    EvidenceUnreadableError,
    ExtractorError,
    GateResult,
    MlflowObjectiveMissingError,
    NothingToScoreError,
    TrialContext,
    evaluate_gates,
    locate_objective_position,
    run_extractor,
)
from phasesweep.evidence.mlflow import compile_query as compile_mlflow_query
from phasesweep.evidence.models import (
    WANDB_DESTINATION_ENV,
    Gate,
    JsonEnvelopeExtractor,
    LocalExtractor,
    ObjectiveExtractor,
    compile_wandb_query,
    compose_wandb_environment,
)
from phasesweep.formats import TRAINER_INPUT_SCHEMA_VERSION
from phasesweep.runtime.commands import (
    TRAINER_INPUTS,
    encode_overrides_json,
    render_command,
)
from phasesweep.runtime.files import atomic_write_text, private_atomic_write_text
from phasesweep.runtime.json import JsonObject, JsonValue, json_text
from phasesweep.runtime.process import (
    TIMEOUT_REASON_PREFIX,
    AttemptEnd,
    AttemptLifecycle,
    ProcessResult,
    run_supervised,
)
from phasesweep.runtime.terminal import PhaseWarning, and_list
from phasesweep.tracking.models import MLFLOW_TARGET_ENV, compose_mlflow_environment

log = logging.getLogger("phasesweep.engine.trial")

# Endings in which PhaseSweep stopped a running trainer: by cancelling it, or after its guardian
# died, when the trainer's own ending is unknown and PhaseSweep terminates what is left of it.
_STOPPED_BY_PHASESWEEP: frozenset[AttemptEnd] = frozenset({"cancelled", "guardian_lost"})
# Endings that leave the trial interrupted: PhaseSweep stopped the trainer, or it never ran.
_STOPPED_OR_NEVER_STARTED: frozenset[AttemptEnd] = _STOPPED_BY_PHASESWEEP | {"not_started"}


@dataclass
class ExecutedTrial:
    """Result of launching a trial subprocess. Does NOT yet contain metrics."""

    ctx: TrialContext
    process: ProcessResult


class TrainerInputRecord(TypedDict):
    """Persisted identity of the exact trainer input file."""

    schema_version: int
    format: str
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class PreparedTrainerInput:
    """A launch command and its recorded trainer input."""

    command: str
    run_name: str
    record: TrainerInputRecord


@dataclass
class TrialResult:
    """Final result after extraction. metric is None when the trial failed."""

    metric: float | None
    constraints: dict[str, float]
    return_code: int
    duration_seconds: float
    failure_reason: str | None = None
    gate_results: list[GateResult] | None = None
    # Evidence captured at metric extraction; absent when extraction failed.
    objective_provenance: JsonObject | None = None
    # True only when the phase/run deadline caused the failure.
    deadline_exhausted: bool = False
    # True only when every failure is a tracker that gave no answer, so a persistent
    # study's finished training waits for a later read instead of being recorded as failed.
    evidence_unreadable: bool = False
    # Report-only values read after acceptance, by observation name. A name
    # whose extraction failed or came out non-finite is absent.
    observed: dict[str, float] = field(default_factory=dict)
    # True only when every failure is a :class:`NothingToScoreError` or a gate marked
    # ``nothing_to_score``: the attempt is interrupted and reruns in a fresh directory.
    nothing_to_score: bool = False
    # True on a measured result whose objective, constraints or gates read a file an earlier
    # attempt of the trial wrote and this one did not rewrite.
    earlier_attempt_result: bool = False


def _fresh_rerun_reason(reason: str) -> str:
    """Add the fresh-directory rerun that a launch or its recovery owes an attempt that left nothing to score.

    :param str reason: Why no value could be read.
    :return str: The reason, then that the attempt is unscored and its rerun starts afresh.
    """
    return (
        f"{reason.removesuffix('.')}; the trainer exited 0 in a directory an earlier attempt "
        "used and left nothing to score there, so its rerun starts from step 0 in a fresh "
        "directory."
    )


def record_trial_result(previous: Mapping[str, object], result: TrialResult) -> JsonObject:
    """Return the extracted evidence attributes that differ from what the trial already records.

    Each attribute set is a journal record taken under the journal lock, and the launch (or the
    recovery that settles it) records the return code and duration as soon as the trainer exits,
    so only a changed value is written again. An earlier extraction's optional values that this
    one lacks are cleared.

    :param Mapping[str, object] previous: The trial's attributes recorded so far.
    :param TrialResult result: Canonical extraction result.
    :return JsonObject: Attributes to set, in recording order, before the terminal outcome.
    """
    attrs: JsonObject = {
        RETURN_CODE_ATTR: result.return_code,
        DURATION_ATTR: result.duration_seconds,
    }
    optional: dict[str, str | float | None] = {}
    if result.objective_provenance is not None:
        optional[OBJECTIVE_PROVENANCE_ATTR] = json.dumps(
            result.objective_provenance, sort_keys=True
        )
    if result.gate_results is not None:
        optional[GATES_ATTR] = json.dumps(
            [
                {"type": gate.gate_type, "passed": gate.passed, "detail": gate.detail}
                for gate in result.gate_results
            ],
            sort_keys=True,
        )
    if result.failure_reason is None:
        optional.update(
            {constraint_attr(name): value for name, value in result.constraints.items()}
        )
        optional.update({observed_attr(name): value for name, value in result.observed.items()})
        if result.earlier_attempt_result:
            optional[EARLIER_ATTEMPT_RESULT_ATTR] = True
    if result.nothing_to_score:
        optional[LEFT_NOTHING_TO_SCORE_ATTR] = True
    for key, value in previous.items():
        if (
            (
                key
                in {
                    OBJECTIVE_PROVENANCE_ATTR,
                    GATES_ATTR,
                    LEFT_NOTHING_TO_SCORE_ATTR,
                    EARLIER_ATTEMPT_RESULT_ATTR,
                }
                or key.startswith((CONSTRAINT_PREFIX, OBSERVED_PREFIX))
            )
            and key not in optional
            and value is not None
        ):
            optional[key] = None
    attrs.update(optional)
    return {
        key: value for key, value in attrs.items() if key not in previous or previous[key] != value
    }


class ResultVerdict(NamedTuple):
    """What the ledger records for an extraction: ``success`` (COMPLETE, or INFEASIBLE out of bounds) with its metric, or ``failure`` or ``interrupted`` (FAIL) with its cause."""

    outcome: str
    metric: float | None
    cause: str | None


def result_verdict(result: TrialResult, *, can_wait: bool = True) -> ResultVerdict | None:
    """Decide the verdict of a finished trainer's extraction, for a launch, its recovery and a re-read alike.

    The verdict reads only the extraction: a trainer that failed carries its failure in
    ``result`` and is never rescued into a measurement here. An attempt that left nothing to
    score is owed a fresh rerun; a re-read, which launches nothing, clears that flag first.

    :param TrialResult result: The extraction result.
    :param bool can_wait: Whether the ledger can keep finished training while its tracker gives
        no answer, defaults to True; an in-memory study cannot.
    :return ResultVerdict | None: The verdict, or None while the tracker gives no answer.
    """
    cause = result.failure_reason
    if cause is None:
        assert result.metric is not None
        return ResultVerdict("success", result.metric, None)
    if result.evidence_unreadable and not result.deadline_exhausted and can_wait:
        return None
    if result.deadline_exhausted:
        return ResultVerdict("interrupted", None, cause)
    if result.nothing_to_score:
        return ResultVerdict("interrupted", None, _fresh_rerun_reason(cause))
    return ResultVerdict("failure", None, cause)


# How far back from the end of ``stderr.log`` a failed trial's reason reads.
_STDERR_TAIL_BYTES = 4096

# Longest stderr quote in a failure reason, the ``...`` that marks a cut included.
_STDERR_QUOTE_CHARS = 200

# A terminal color or cursor sequence, which would otherwise leave its ``[31m`` residue.
_ANSI_SEQUENCE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

# Stderr patterns eligible for the narrowed-environment hint. ``sh: 1: NAME: not found``
# is dash's wording for a program missing from PATH.
_MISSING_ENVIRONMENT_STDERR = re.compile(
    r"ModuleNotFoundError|ImportError|No module named"
    r"|command not found|sh: \d+: .+: not found|No such file or directory"
    r"|KeyError: ['\"](?P<name>[A-Z][A-Z0-9_]*)['\"]"
    r"|(?i:environment variable|is not set)"
)


def _received_ambient_names(
    execution: ExecutionContext, ambient: Mapping[str, str] | None = None
) -> tuple[str, ...] | None:
    """List the ambient variables the trainer receives: admitted or passed through, and set here.

    :param ExecutionContext execution: Environment contract of the experiment.
    :param Mapping[str, str] | None ambient: The environment phasesweep runs in, defaults to this process's.
    :return tuple[str, ...] | None: Sorted names set in the environment, or None when ``inherit_env`` is ``all`` and every variable is inherited.
    """
    admitted = execution.inherited_env_names()
    if admitted is None:
        return None
    source = os.environ if ambient is None else ambient
    names = {*admitted, *execution.effective_passthrough_env()}
    return tuple(sorted(name for name in names if name in source))


class UnsetListedNames(NamedTuple):
    """Names a config lists that its trainer would start without.

    :ivar tuple[str, ...] inherit: Sorted ``execution.inherit_env`` names.
    :ivar tuple[str, ...] passthrough: Sorted ``execution.passthrough_env`` names.
    """

    inherit: tuple[str, ...]
    passthrough: tuple[str, ...]


def _unset_listed_names(
    execution: ExecutionContext, composed: Mapping[str, str]
) -> UnsetListedNames:
    """Find the listed variables the trainer's composed environment lacks.

    A name ``env`` or a tracker supplies is in ``composed``, and the built-in names are inherited
    when set and never expected, so neither is reported. Nor is a name PhaseSweep sets for each
    trial, or ``CUDA_VISIBLE_DEVICES``, which a lease sets and which otherwise means every GPU
    when it is unset. Under ``inherit_env: all`` only the pass-through names are judged: ``all``
    lists none.

    :param ExecutionContext execution: Environment contract of the experiment.
    :param Mapping[str, str] composed: The trainer's environment, as in :attr:`EnvironmentIdentity.values`.
    :return UnsetListedNames: The listed names that are not in ``composed``.
    """
    exempt = {
        *BASE_INHERITED_ENV,
        *BUILTIN_PASSTHROUGH_ENV,
        *TRIAL_BOUND_ENV,
        "CUDA_VISIBLE_DEVICES",
    }

    def missing(names: Sequence[str]) -> tuple[str, ...]:
        """Sort the names that a launch has to supply and does not.

        :param Sequence[str] names: One key's listed names.
        :return tuple[str, ...]: The unset ones.
        """
        return tuple(sorted(name for name in names if name not in exempt and name not in composed))

    return UnsetListedNames(
        missing(execution.tracked_env_names()), missing(execution.passthrough_env)
    )


def unset_listed_sentence(
    unset: UnsetListedNames, *, where: Literal["launch", "mcp", "mcp-stripped"]
) -> str | None:
    """Word the warning that a listed variable is unset, naming its key and never a value.

    :param UnsetListedNames unset: The names found unset.
    :param Literal["launch", "mcp", "mcp-stripped"] where: ``launch`` for a run started from a shell, ``mcp`` for one an MCP server starts, ``mcp-stripped`` for names the MCP server's runner never receives.
    :return str | None: The sentence, or None when nothing is unset.
    """
    clauses = [
        f"{key} lists {and_list([f'`{name}`' for name in names])}"
        for key, names in (
            ("execution.inherit_env", unset.inherit),
            ("execution.passthrough_env", unset.passthrough),
        )
        if names
    ]
    if not clauses:
        return None
    one = len(unset.inherit) + len(unset.passthrough) == 1
    it, name = ("it", "the name") if one else ("them", "the names")
    if where == "launch":
        reason = f"which {'is' if one else 'are'} not set where phasesweep is launched"
        remedy = f"set {it} there"
    elif where == "mcp":
        reason = (
            f"which {'is' if one else 'are'} not set in the environment the MCP server runs "
            "trials with"
        )
        remedy = f"set {it} in the client's server entry"
    else:
        reason = "which the MCP server's runner never receives"
        remedy = f"set {it} in the config's env"
    return (
        f"{' and '.join(clauses)}, {reason}, so the trainer starts without {it}; {remedy}, or "
        f"remove {name} if the trainer does not need {it}."
    )


@dataclass(frozen=True)
class EnvironmentIdentity:
    """Trainer environment and its persistent-study identity.

    :ivar str digest: Hash of ``tracked``.
    :ivar dict[str, str] tracked: Semantic environment values, the study cohort.
    :ivar dict[str, str] values: Launch environment, including pass-through and ambient values.
    :ivar frozenset[str] compared: Names whose values the config compares, set or not.
    :ivar frozenset[str] passed_through: Names the config passes through, whose values it
        declares never matter, in a recorded environment as in this one.
    """

    digest: str
    tracked: dict[str, str]
    values: dict[str, str]
    compared: frozenset[str]
    passed_through: frozenset[str]

    def comparable(self, recorded: Mapping[str, str]) -> dict[str, str]:
        """Return a recorded tracked mapping without the names this config passes through.

        :param Mapping[str, str] recorded: The mapping a trial recorded.
        :return dict[str, str]: The values this config compares with :attr:`tracked`.
        """
        return {name: value for name, value in recorded.items() if name not in self.passed_through}

    def extends(self, recorded: Mapping[str, str]) -> bool:
        """Say whether this environment keeps every value a recorded one has, and at most adds names.

        :param Mapping[str, str] recorded: The mapping a trial recorded.
        :return bool: Whether training started under ``recorded`` can continue under this one.
        """
        return self.comparable(recorded).items() <= self.tracked.items()

    def comparable_digest(self, recorded: Mapping[str, str]) -> str:
        """Hash a recorded mapping as this config compares it, to set beside :attr:`digest`.

        :param Mapping[str, str] recorded: The mapping a trial recorded.
        :return str: The digest of :meth:`comparable`.
        """
        return environment_digest(self.comparable(recorded))

    def cohort_digest(self, digest: str, recorded: Mapping[str, str] | None) -> str:
        """Return the digest a recorded environment has as this config compares it, to set beside :attr:`digest`.

        A recorded mapping is compared without the names this config passes through; with no mapping only the recorded digest is known.

        :param str digest: The digest a trial or winner recorded.
        :param Mapping[str, str] | None recorded: The mapping recorded with it, or ``None``.
        :return str: :meth:`comparable_digest` of the mapping, else ``digest``.
        """
        return digest if recorded is None else self.comparable_digest(recorded)


def environment_digest(tracked: Mapping[str, str]) -> str:
    """Hash a tracked environment mapping, the identity a study's cohort compares.

    :param Mapping[str, str] tracked: Tracked values by name.
    :return str: SHA-256 hex digest of the sorted name-value pairs.
    """
    encoded = json.dumps(sorted(tracked.items()), separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _is_search_path(name: str) -> bool:
    """Tell whether an environment variable holds a list of directories to search.

    :param str name: Variable name.
    :return bool: Whether the name ends in ``PATH``, as ``PATH`` and ``PYTHONPATH`` do.
    """
    return name.endswith("PATH")


def _environment_identity(
    experiment: Experiment,
    phase_name: str,
    *,
    require_wandb_online: bool = True,
    ambient: Mapping[str, str] | None = None,
) -> EnvironmentIdentity:
    """Hash the trainer environment's semantic values, without pass-through or per-trial bindings, for the study cohort.

    :param Experiment experiment: Experiment supplying the environment contract.
    :param str phase_name: Phase whose remote consumers normalize W&B defaults.
    :param bool require_wandb_online: Reject offline or disabled W&B for new remote work.
    :param Mapping[str, str] | None ambient: The environment phasesweep runs in, defaults to this process's; an MCP inspection passes the one its runner will have.
    :raises LaunchEnvironmentError: The managed W&B bindings conflict with the configured
        environment, or W&B logging is offline or disabled.
    :return EnvironmentIdentity: Tracked values, their digest, the full launch environment, and
        the names the config compares and passes through.
    """
    # Only names the config gives join the cohort; the base set reaches the trainer uncompared.
    cohort_names = set(experiment.execution.tracked_env_names()) | set(experiment.env)
    source = os.environ if ambient is None else ambient
    received = _received_ambient_names(experiment.execution, source)
    env = dict(source) if received is None else {name: source[name] for name in received}
    env.update(experiment.env)
    # Ambient copies cannot affect the trainer or its study cohort; each trial
    # receives its own bindings at launch.
    for name in TRIAL_BOUND_ENV:
        env.pop(name, None)
    phase = experiment.phase(phase_name)
    query = compile_wandb_query(experiment, phase.gates)
    if query is not None:
        cohort_names.difference_update(WANDB_DESTINATION_ENV)
        try:
            env = compose_wandb_environment(
                query,
                experiment.env,
                env,
                require_online=require_wandb_online,
            )
        except ValueError as exc:
            raise LaunchEnvironmentError(str(exc)) from exc
    elif "WANDB_RUN_ID" not in experiment.env:
        # Track explicit trainer-owned W&B identities, but exclude inherited ids from the cohort.
        env.pop("WANDB_RUN_ID", None)
    if experiment.mlflow is not None:
        env = compose_mlflow_environment(experiment.mlflow, experiment.env, env)
        # The target check at launch holds these to the tree's runs by what they resolve to.
        cohort_names.difference_update(MLFLOW_TARGET_ENV)
    passthrough = frozenset(experiment.execution.effective_passthrough_env())
    # A lookup stops at an entry's first occurrence, so a later repeat never changes what
    # resolves; order and empty entries can, so both are kept.
    tracked = {
        name: os.pathsep.join(dict.fromkeys(value.split(os.pathsep)))
        if _is_search_path(name)
        else value
        for name, value in sorted(env.items())
        if name in cohort_names and name not in passthrough
    }
    return EnvironmentIdentity(
        digest=environment_digest(tracked),
        tracked=tracked,
        values=env,
        compared=frozenset(cohort_names - passthrough),
        passed_through=passthrough,
    )


def _record_trainer_environment(
    experiment: Experiment,
    identity: EnvironmentIdentity,
    env: Mapping[str, str],
    attempt_dir: Path,
) -> None:
    """Write the trainer's exact environment and its contracts to an owner-only file when record_env is enabled.

    :param Experiment experiment: Experiment supplying the environment contract.
    :param EnvironmentIdentity identity: Composed environment and tracked identity.
    :param Mapping[str, str] env: Final environment passed to the trainer process.
    :param Path attempt_dir: Existing attempt directory.
    :raises OSError: The record could not be written.
    """
    if not experiment.execution.record_env:
        return
    payload = {
        "digest": identity.digest,
        "inherit_env": experiment.execution.inherit_env_contract(),
        "passthrough_env": list(experiment.execution.effective_passthrough_env()),
        "env": dict(env),
    }
    private_atomic_write_text(
        attempt_dir / "environment.json", json_text(payload, indent=2), private_dir=False
    )


def _stderr_last_line(attempt_dir: Path) -> str | None:
    """Return the last printable line in the tail of an attempt's ``stderr.log``, cut to quote length.

    :param Path attempt_dir: Attempt directory holding ``stderr.log``.
    :return str | None: The line, or ``None`` when the file is missing, unreadable
        or has no printable line.
    """
    try:
        with (attempt_dir / "stderr.log").open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - _STDERR_TAIL_BYTES))
            tail = handle.read(_STDERR_TAIL_BYTES)
    except OSError:
        return None
    for raw in reversed(tail.decode("utf-8", errors="replace").splitlines()):
        # Drop escape sequences, control characters and decoding replacements; collapse spaces.
        line = " ".join(
            "".join(
                ch
                for ch in _ANSI_SEQUENCE.sub("", raw)
                if ch.isspace() or (ch.isprintable() and ch != "\N{REPLACEMENT CHARACTER}")
            ).split()
        )
        if not line:
            continue
        if len(line) > _STDERR_QUOTE_CHARS:
            return line[: _STDERR_QUOTE_CHARS - 3].rstrip() + "..."
        return line
    return None


#: Appended to a SIGKILL reason: the signal has many senders, so it only says where to look.
_OOM_KILLER_CLAUSE = "the kernel's out-of-memory killer is a common sender"


def _shell_reported_signal(return_code: int) -> signal.Signals | None:
    """Read a return code as the ``/bin/sh -c`` shell's ``128 + N`` report of a command killed by signal ``N``.

    :param int return_code: Trainer return code.
    :return signal.Signals | None: The signal ``return_code - 128`` names, or ``None`` when
        the code is outside 129 to 159 or that number is no signal on this host.
    """
    # Only standard signals 1 to 31: Python names just the first and last real-time signals.
    if not 129 <= return_code <= 159:
        return None
    try:
        return signal.Signals(return_code - 128)
    except ValueError:
        return None


def _nonzero_exit_reason(return_code: int) -> str:
    """Name how a trainer ended abnormally, reading signal deaths as such.

    :param int return_code: Nonzero trainer return code. A negative value is ``-N`` for a
        process killed by signal ``N``, which is how the trial shell reports its own death.
        A value from 129 to 159 naming a signal is the shell's report of its command's death.
    :return str: The failure reason without any stderr quote.
    """
    if return_code < 0:
        try:
            killer = signal.Signals(-return_code)
        except ValueError:
            return f"killed by signal {-return_code}"
        reason = f"killed by signal {killer.value} ({killer.name})"
    elif (reported := _shell_reported_signal(return_code)) is not None:
        killer = reported
        reason = (
            f"non-zero exit code {return_code}: the shell's report of a command "
            f"killed by {reported.name}"
        )
    else:
        return f"non-zero exit code {return_code}"
    if killer == signal.SIGKILL:
        reason += f"; {_OOM_KILLER_CLAUSE}"
    return reason


def _trainer_failure_reason(
    trial: FrozenTrial | optuna.Trial, lifecycle: AttemptLifecycle | None, attempt_dir: Path
) -> str | None:
    """Return the failure a trainer's own ending earned, including a kill PhaseSweep did not send, for a trial it did not finish.

    :param FrozenTrial | optuna.Trial trial: The trial, with any exit attributes the ledger holds.
    :param AttemptLifecycle | None lifecycle: Its attempt's lifecycle record, if one was read.
    :param Path attempt_dir: Directory holding the attempt's ``stderr.log``.
    :return str | None: The failure reason, or ``None`` when the trainer was interrupted,
        never started, or exited 0.
    """
    ended_by = None if lifecycle is None else lifecycle.ended_by
    if ended_by in _STOPPED_OR_NEVER_STARTED:
        return None
    # The ledger's exit attributes outrank the lifecycle, whose slot an evidence worker reuses.
    # An OOM kill is not an interruption: rerunning it would OOM again.
    recorded_code = trial.user_attrs.get(RETURN_CODE_ATTR)
    if type(recorded_code) is not int and ended_by is None:
        return None
    recorded_reason = trial.user_attrs.get(FAILURE_REASON_ATTR)
    if isinstance(recorded_reason, str) and recorded_reason:
        return recorded_reason
    if type(recorded_code) is int:
        return_code = recorded_code
    elif lifecycle is not None and ended_by == "trainer" and lifecycle.return_code is not None:
        return_code = lifecycle.return_code
    elif ended_by == "timed_out":
        # The live timeout names its budget in seconds, which no attempt record keeps.
        return f"{TIMEOUT_REASON_PREFIX}the phase's timeout_seconds_per_trial"
    else:
        return None
    if return_code == 0:
        return None
    return _with_stderr(_nonzero_exit_reason(return_code), _stderr_last_line(attempt_dir))


def _with_stderr(reason: str, stderr_line: str | None) -> str:
    """Append the trainer's last stderr line to the reason its exit code gives.

    :param str reason: The failure reason the trainer's exit code gives.
    :param str | None stderr_line: The attempt's last printable stderr line, if any.
    :return str: The reason, followed by ``; stderr: <line>`` when there is a line.
    """
    return reason if stderr_line is None else f"{reason}; stderr: {stderr_line}"


class TrialExecutionError(RuntimeError):
    """Raised when a trial subprocess crashes or extraction fails, for ``study.optimize`` to record FAIL."""


def _missing_trainer_cwd(experiment: Experiment) -> str | None:
    """Describe a configured trainer directory that is not a directory on this host.

    :param Experiment experiment: Experiment whose ``execution.cwd`` is checked.
    :raises OSError: The directory cannot be inspected for a reason other than absence.
    :return str | None: The diagnostic, or ``None`` when ``execution.cwd`` is unset or names
        a directory.
    """
    trainer_cwd = experiment.execution.resolved_cwd()
    if trainer_cwd is None:
        return None
    try:
        is_directory = S_ISDIR(trainer_cwd.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        is_directory = False
    if is_directory:
        return None
    configured = experiment.execution.cwd
    if configured == str(trainer_cwd):
        return f"execution.cwd is {configured!r}, which is not a directory on this host."
    return (
        f"execution.cwd {configured!r} resolves to {trainer_cwd}, which is not a "
        "directory on this host."
    )


def trial_run_name(experiment: Experiment, phase_name: str, trial_id: int, attempt_id: str) -> str:
    """Name one attempt the same way for its trainer and its tracking run.

    :param Experiment experiment: Experiment whose name leads the run name.
    :param str phase_name: Running phase.
    :param int trial_id: Optuna trial number.
    :param str attempt_id: Attempt identity.
    :return str: The ``{run_name}`` placeholder and ``PHASESWEEP_RUN_NAME`` value.
    """
    return f"{experiment.experiment}-{phase_name}-{trial_id}-{attempt_id}"


def prepare_trainer_input(
    *,
    experiment: Experiment,
    phase_name: str,
    trial_id: int,
    attempt_id: str,
    trial_dir: Path,
    overrides: JsonObject,
) -> PreparedTrainerInput:
    """Atomically write the exact input one trainer will consume, and digest the same bytes.

    :param Experiment experiment: Experiment supplying format and base config.
    :param str phase_name: Phase label used for runtime placeholders.
    :param int trial_id: Numeric trial identifier used for placeholders.
    :param str attempt_id: Attempt identity used in ``run_name`` placeholders.
    :param Path trial_dir: Per-trial artifact directory.
    :param JsonObject overrides: Fully composed trial overrides.
    :return PreparedTrainerInput: Command, trainer-visible run name, and input record.
    """
    run_name = trial_run_name(experiment, phase_name, trial_id, attempt_id)
    filename = TRAINER_INPUTS[experiment.override_format].filename
    command, composed = render_command(
        experiment.trial_command,
        overrides,
        experiment.override_format,
        trial_dir=trial_dir,
        trial_id=trial_id,
        phase=phase_name,
        run_name=run_name,
        trainer_config=experiment.trainer_config,
    )
    text = composed if isinstance(composed, str) else encode_overrides_json(composed) + "\n"

    resolved_text = (
        encode_overrides_json(overrides) + "\n"
        if experiment.override_format in ("yaml_file", "json_file")
        else text
    )
    resolved_path = trial_dir / "overrides_resolved.json"
    atomic_write_text(resolved_path, resolved_text)
    if filename != resolved_path.name:
        atomic_write_text(trial_dir / filename, text)
    encoded = text.encode("utf-8")
    return PreparedTrainerInput(
        command=command,
        run_name=run_name,
        record={
            "schema_version": TRAINER_INPUT_SCHEMA_VERSION,
            "format": experiment.override_format,
            "filename": filename,
            "size_bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        },
    )


def launch_trial(
    *,
    experiment: Experiment,
    phase_name: str,
    trial_id: int,
    generation_id: str,
    attempt_id: str,
    trial_dir: Path,
    attempt_dir: Path,
    opened_by: tuple[int, str] | None = None,
    earlier_attempts: tuple[tuple[str, str], ...] = (),
    timeout_seconds: float | None,
    wallclock_deadline: float | None = None,
    gpu_id: str | None = None,
    gpu_lease_fds: tuple[int, ...] = (),
    prepared_input: PreparedTrainerInput,
    environment_identity: EnvironmentIdentity,
) -> ExecutedTrial:
    """Launch a trial while the caller holds its GPU lease and has persisted its trial directory.

    :param Experiment experiment: Experiment defining command, input format, and environment.
    :param str phase_name: Phase label for runtime placeholders and logs.
    :param int trial_id: Optuna trial number.
    :param str generation_id: Invocation identity.
    :param str attempt_id: Immutable subprocess attempt identity.
    :param Path trial_dir: Allocated trainer directory.
    :param Path attempt_dir: The attempt's records directory: command, streams, environment
        record, tracker bindings and process slot.
    :param tuple[int, str] | None opened_by: Trial number and attempt that opened
        ``trial_dir``, whose names ``{trial_id}``, ``{run_name}``, ``PHASESWEEP_TRIAL_ID`` and
        ``PHASESWEEP_RUN_NAME`` carry so a rerun continuing in it runs the same command;
        defaults to this trial and attempt.
    :param tuple[tuple[str, str], ...] earlier_attempts: ``(generation_id, attempt_id)`` of
        the earlier attempts that trained in ``trial_dir``, oldest first, whose tracker
        histories the objective is read over; defaults to none.
    :param float | None timeout_seconds: Optional per-trial wallclock budget.
    :param float | None wallclock_deadline: Absolute phase/run deadline including launch
        preparation.
    :param str | None gpu_id: ``CUDA_VISIBLE_DEVICES`` for the trainer: leased indices, comma-joined, or a pinned ``""``/``-1`` disable sentinel; None leaves it unbound.
    :param tuple[int, ...] gpu_lease_fds: Lock descriptors held by the supervisor guardian until
        the trainer group exits, including after an orchestrator exit.
    :param PreparedTrainerInput prepared_input: Exact input materialized before acquiring the GPU
        lease.
    :param EnvironmentIdentity environment_identity: Base environment validated before
        allocating trials.
    :return ExecutedTrial: Trial context and supervised process result.
    :raises TrialExecutionError: Configured execution.cwd is not a directory.
    :raises OSError: A pre-launch artifact or output stream could not be written.
    """
    opener_number, opener_attempt = opened_by or (trial_id, attempt_id)
    run_name = prepared_input.run_name
    cmd = prepared_input.command
    overrides_sha256 = prepared_input.record["sha256"]
    (attempt_dir / "command.txt").write_text(cmd + "\n", encoding="utf-8")

    env = dict(environment_identity.values)
    phase = experiment.phase(phase_name)
    wandb_query = compile_wandb_query(experiment, phase.gates)
    wandb_destination = None
    # Every attempt logs to a new run of its own, a rerun from its trial's checkpoint
    # included; the reader assembles a rerun's result from its trial's runs. Without a W&B
    # query, the trainer keeps its own WANDB_RUN_ID.
    if wandb_query is not None:
        wandb_destination = wandb_query.source.destination
        env["WANDB_RUN_ID"] = attempt_id
        env["WANDB_RESUME"] = "never"
    if experiment.mlflow is not None:
        from phasesweep.runtime.json import json_required
        from phasesweep.tracking.session import (
            EXPECTED_BINDING_FILE,
            attempt_tracking_dir,
            read_binding,
            read_record,
        )

        tracking_dir = attempt_tracking_dir(trial_dir.parent.parent, generation_id, attempt_id)
        expected = read_record(tracking_dir / EXPECTED_BINDING_FILE)
        env.pop("MLFLOW_EXPERIMENT_NAME", None)
        env["MLFLOW_EXPERIMENT_ID"] = json_required(
            expected["experiment_id"], str, label="experiment_id"
        )
        if experiment.mlflow.run_mode == "managed":
            env["MLFLOW_RUN_ID"] = read_binding(tracking_dir)["run_id"]
    # The launch preflight checked this directory, but it can vanish while a phase runs.
    missing_cwd = _missing_trainer_cwd(experiment)
    if missing_cwd is not None:
        raise TrialExecutionError(missing_cwd)
    trainer_cwd = experiment.execution.resolved_cwd()
    env["PHASESWEEP_TRIAL_DIR"] = str(trial_dir)
    env["PHASESWEEP_TRIAL_ID"] = str(opener_number)
    env["PHASESWEEP_PHASE"] = phase_name
    env["PHASESWEEP_RUN_NAME"] = run_name
    env["PHASESWEEP_GENERATION_ID"] = generation_id
    env["PHASESWEEP_ATTEMPT_ID"] = attempt_id
    env["PHASESWEEP_OVERRIDES_SHA256"] = overrides_sha256
    if isinstance(experiment.metric.extractor, JsonEnvelopeExtractor):
        env["PHASESWEEP_OBJECTIVE_PATH"] = str(trial_dir / experiment.metric.extractor.path)
    else:
        # This is a reserved, extractor-dependent value. Do not let an ambient
        # variable direct a log-backed trial to an unrelated path.
        env.pop("PHASESWEEP_OBJECTIVE_PATH", None)

    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        # Leased indices are nvidia-smi's, which number GPUs in PCI bus order, and the host
        # lock is named by that index; any other order would bind a card the lease does not hold.
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        log.debug("[%s/trial_%d] GPU assigned: %s", phase_name, trial_id, gpu_id)

    ambient_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if (
        gpu_id is None
        and not gpu_lease_fds
        and "CUDA_VISIBLE_DEVICES" not in env
        and ambient_devices is not None
    ):
        # Narrowed inheritance dropped the parent's restriction and no lease or binding replaces it.
        _warn_once(
            log,
            ("dropped-cuda-visibility", experiment.experiment, phase_name, ambient_devices),
            PhaseWarning(
                phase_name,
                f"ambient CUDA_VISIBLE_DEVICES={ambient_devices!r} is dropped by "
                f"execution.inherit_env={experiment.execution.inherit_env!r} and this phase "
                "leases no device, so trials see every host GPU. Set a top-level "
                "env.CUDA_VISIBLE_DEVICES to bind them.",
            ),
        )
    _record_trainer_environment(experiment, environment_identity, env, attempt_dir)
    # Before the trainer starts: what an earlier attempt left in this directory is refused.
    baseline = write_evidence_baseline(
        experiment,
        phase,
        trial_dir,
        attempt_dir,
        reused=opener_attempt != attempt_id,
        wandb_destination=wandb_destination,
    )

    log.info("[%s/trial_%d] %s", phase_name, trial_id, cmd)

    with (
        (attempt_dir / "stdout.log").open("w") as fout,
        (attempt_dir / "stderr.log").open("w") as ferr,
    ):
        proc_result = run_supervised(
            cmd,
            env=env,
            stdout=fout,
            stderr=ferr,
            timeout=timeout_seconds,
            attempt_dir=attempt_dir,
            attempt_id=attempt_id,
            wallclock_deadline=wallclock_deadline,
            cwd=None if trainer_cwd is None else str(trainer_cwd),
            held_lock_fds=(*gpu_lease_fds, *held_sweep_marker_fds(experiment)),
        )
    for notice in proc_result.notices:
        log.warning(PhaseWarning(phase_name, notice, trial=trial_id))

    ctx = TrialContext(
        phase=phase_name,
        trial_id=trial_id,
        generation_id=generation_id,
        attempt_id=attempt_id,
        overrides_sha256=overrides_sha256,
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        environment=env,
        wandb_query=wandb_query,
        mlflow_settings=None if experiment.mlflow is None else experiment.mlflow.target(),
        mlflow_query=compile_mlflow_query(experiment, phase.gates),
        baseline=baseline,
        earlier_attempts=earlier_attempts,
    )

    return ExecutedTrial(ctx=ctx, process=proc_result)


def extract_trial_result(
    *,
    experiment: Experiment,
    executed: ExecutedTrial,
    gates: list[Gate] | None = None,
    rereading: bool = False,
    deadline: float | None = None,
) -> TrialResult:
    """Extract a trial's metric, constraints and then observations after releasing the GPU lease.

    :param Experiment experiment: Experiment defining extractors.
    :param ExecutedTrial executed: Trial context and supervised process result.
    :param list[Gate] | None gates: Evidence gates required for acceptance.
    :param bool rereading: Reading a finished trial under a sibling study's settings.
    :param float | None deadline: Absolute monotonic phase/run deadline, checked at stage
        boundaries. Local stages may overrun by their duration; W&B requests use the remaining
        budget. Objective evaluation-position reads use the remainder without changing
        acceptance.
    :return TrialResult: Finite metric and feasibility, or no metric and a failure reason.
    """
    ctx = replace(executed.ctx, earlier_files=[])
    rc = executed.process.return_code
    failure_reason = executed.process.failure_reason
    result = TrialResult(
        metric=None,
        constraints={},
        return_code=rc,
        duration_seconds=executed.process.duration_seconds,
    )

    def deadline_reached(stage: str) -> bool:
        """Record a deadline failure before an evidence stage starts.

        :param str stage: Human-readable stage for the reason.
        :return bool: Whether the deadline has passed.
        """
        if deadline is None or time.monotonic() < deadline:
            return False
        result.failure_reason = (
            f"phase/run wallclock deadline exceeded before {stage}; the trainer finished"
        )
        result.deadline_exhausted = True
        return True

    if rc != 0 and failure_reason is None:
        stderr_line = _stderr_last_line(ctx.attempt_dir)
        failure_reason = _with_stderr(_nonzero_exit_reason(rc), stderr_line)
        # A signal death is not a missing-environment failure: the trainer never chose
        # to exit, so the inheritance hint would send the operator the wrong way.
        # A stderr line naming another cause rules the hint out; no line still permits it.
        received = _received_ambient_names(experiment.execution)
        stderr_match = (
            None if stderr_line is None else _MISSING_ENVIRONMENT_STDERR.search(stderr_line)
        )
        if (
            rc > 0
            and _shell_reported_signal(rc) is None
            and received is not None
            and (stderr_line is None or stderr_match is not None)
        ):
            last_line = "" if stderr_line is None else f' Last stderr line: "{stderr_line}".'
            quoted = None if stderr_match is None else stderr_match.group("name")
            unset = _unset_listed_names(experiment.execution, {**os.environ, **experiment.env})
            if quoted in unset.inherit or quoted in unset.passthrough:
                key = "inherit_env" if quoted in unset.inherit else "passthrough_env"
                advice = (
                    f"execution.{key} lists {quoted}, which is not set in that environment; set "
                    "it there."
                )
            elif quoted is None:
                advice = (
                    "If it needs another ambient variable, list it in execution.inherit_env, or "
                    "in execution.passthrough_env when it is a credential or its value never "
                    "changes results."
                )
            elif looks_like_credential(quoted):
                advice = (
                    f"If it needs {quoted}, list it in execution.passthrough_env, which hands it "
                    "over without recording its value."
                )
            else:
                advice = (
                    f"If it needs {quoted}, list it in execution.inherit_env, which records its "
                    "value with each trial, or in execution.passthrough_env if its value never "
                    "changes results."
                )
            _warn_once(
                log,
                ("narrowed-environment-exit", experiment.experiment, ctx.phase),
                PhaseWarning(
                    ctx.phase,
                    f"the trainer exited with code {rc}. From the environment phasesweep runs in "
                    f"it received only {', '.join(received)}, plus the config's env values."
                    f"{last_line} {advice} See `phasesweep explain execution.inherit_env`.",
                    trial=ctx.trial_id,
                ),
            )

    if failure_reason is not None:
        result.failure_reason = failure_reason
        result.deadline_exhausted = (
            executed.process.timeout_capped_by_wallclock and executed.process.timed_out
        )
        return result

    if deadline_reached("metric extraction"):
        return result

    objective_provenance: JsonObject = {}

    def extract_required(
        extractor: ObjectiveExtractor,
        *,
        label: str,
        log_label: str,
        provenance: JsonObject | None = None,
    ) -> float | None:
        """Read one required scalar, retaining prior constraints on failure.

        :param ObjectiveExtractor extractor: Configured scalar extractor.
        :param str label: Extractor label used in the persisted failure reason.
        :param str log_label: Metric or constraint label used in warning messages.
        :param JsonObject | None provenance: Frozen evidence sink for the scalar.
        :return float | None: Finite scalar, or None with the failure recorded in result.
        """
        try:
            value = run_extractor(ctx, extractor, deadline=deadline, provenance=provenance)
        except ExtractorError as exc:
            exhausted = isinstance(exc, DeadlineExceededError)
            unreadable = isinstance(exc, EvidenceUnreadableError)
            # A failed trial prints the same cause as its ``reason:``; only a trial left
            # pending by an unreadable tracker has no progress line to carry it.
            outcome = (
                "exceeded deadline"
                if exhausted
                else "got no answer from the tracker"
                if unreadable
                else "failed"
            )
            log.log(
                logging.WARNING if unreadable else logging.INFO,
                PhaseWarning(
                    ctx.phase, f"{log_label} extraction {outcome}: {exc}", trial=ctx.trial_id
                ),
            )
            if isinstance(exc, MlflowObjectiveMissingError):
                _warn_once(
                    log,
                    ("mlflow-objective-missing", experiment.experiment, ctx.phase),
                    PhaseWarning(
                        ctx.phase,
                        "the managed MLflow run finished without the objective metric. Log the "
                        "configured metric key into the run PhaseSweep supplies (MLFLOW_RUN_ID); "
                        "see `phasesweep explain mlflow.run_mode`.",
                        trial=ctx.trial_id,
                    ),
                )
            # Gates run only on a result that has its objective. A trial left pending by an
            # unreadable tracker meets them when a later read answers, with the same verdict.
            result.failure_reason = f"{label}: {exc}"
            result.deadline_exhausted = exhausted
            result.evidence_unreadable = unreadable
            result.nothing_to_score = isinstance(exc, NothingToScoreError)
            return None
        if not math.isfinite(value):
            # The failed trial's ``reason:`` says the same on the console.
            log.info(
                "[%s/trial_%d] %s returned non-finite value: %r",
                ctx.phase,
                ctx.trial_id,
                label if label == METRIC_EXTRACTOR_LABEL else log_label,
                value,
            )
            result.failure_reason = f"{label} returned non-finite value: {value!r}"
            return None
        return value

    metric_value = extract_required(
        experiment.metric.extractor,
        label=METRIC_EXTRACTOR_LABEL,
        log_label="metric",
        provenance=objective_provenance,
    )
    if metric_value is None:
        return result
    # Only the objective uses the trainer's managed output path.
    ctx.managed_envelope_path = None
    primary_source = objective_provenance.get("source")
    constraint_files: list[JsonValue] = []
    for c in experiment.constraints:
        if deadline_reached(f"constraint extractor {c.name!r}"):
            return result
        provenance: JsonObject | None = {} if isinstance(c.extractor, LocalExtractor) else None
        v = extract_required(
            c.extractor,
            label=f"constraint extractor {c.name!r}",
            log_label=f"constraint {c.name}",
            provenance=provenance,
        )
        if v is None:
            return result
        result.constraints[c.name] = v
        if provenance is not None:
            source = provenance["source"]
            assert isinstance(source, dict) and isinstance(source["path"], str)
            fields = ("path", "sha256", "size_bytes")
            if isinstance(primary_source, dict) and all(
                primary_source.get(field) == source[field] for field in fields
            ):
                continue
            file = {field: source[field] for field in fields}
            if file not in constraint_files:
                constraint_files.append(file)

    if constraint_files:
        objective_provenance["local_constraint_files"] = constraint_files

    gate_results = evaluate_gates(ctx, gates or [], deadline=deadline)
    if "remote_capture" not in objective_provenance:
        capture = ctx.remote_capture()
        if capture is not None:
            objective_provenance["remote_capture"] = capture
    failed_gates = [gate for gate in gate_results if not gate.passed]
    if failed_gates:
        detail = "; ".join(gate.detail for gate in failed_gates)
        unreadable = all(gate.evidence_unreadable for gate in failed_gates)
        # As for an extractor: only a trial left pending by an unreadable tracker lacks a
        # progress line that carries the failure.
        log.log(
            logging.WARNING if unreadable else logging.INFO,
            PhaseWarning(ctx.phase, f"evidence gate(s) failed: {detail}", trial=ctx.trial_id),
        )
        result.failure_reason = f"evidence gates failed: {detail}"
        result.objective_provenance = objective_provenance
        result.gate_results = gate_results
        result.deadline_exhausted = any(gate.deadline_exhausted for gate in failed_gates)
        # A definite gate failure fails the trial whatever the tracker would answer.
        result.evidence_unreadable = unreadable
        result.nothing_to_score = all(gate.nothing_to_score for gate in failed_gates)
        return result

    result.gate_results = gate_results
    if deadline_reached("the trial result could be accepted"):
        return result

    # Accepted. Where the objective was logged is advisory, so it is read
    # only now and can never spend the budget acceptance needed. Report-only observations
    # read afterwards never mark the result as an earlier attempt's.
    earlier = bool(ctx.earlier_files)
    locate_objective_position(
        ctx,
        experiment.metric.extractor,
        objective_provenance,
        metric_value,
        deadline=deadline,
    )
    result.metric = metric_value
    result.objective_provenance = objective_provenance
    # A later launch can look up this reading's objective, constraints and gates in the
    # ledger. It cannot look up the files behind report-only observations there.
    observation_files: list[JsonObject] = []
    values: set[str] = set()
    result.observed = _observe(
        ctx,
        experiment.observe,
        deadline=deadline,
        files=observation_files if rereading else None,
        omitted=values if rereading else None,
    )
    if ctx.next_launch is not None or observation_files:
        recorded = objective_provenance if ctx.next_launch is not None else None
        measured = _measured_files(ctx.attempt_id, recorded, observation_files)
        _preserve_shared_measurements(ctx.trial_dir, measured)
    if ctx.next_launch is not None:
        # A re-read can be the first measurement of an attempt after its directory was
        # reused. Keep the bytes before recording the row, while the launch stamps still
        # identify the JSON gate files. A copy of the tree changes those stamps.
        values.update(
            path.relative for path in trial_read_paths(gates or []) if path.kind == "value"
        )
    if values:
        changed = _preserve_attempt_files(ctx.trial_dir, ctx.attempt_id, values, ctx.next_launch)
        if changed:
            raise TrialEvidenceMissingError(f"{changed[0]} changed while retaining the re-read.")
    result.earlier_attempt_result = earlier
    return result


def _observe(
    ctx: TrialContext,
    observations: list[Observation],
    *,
    deadline: float | None,
    files: list[JsonObject] | None = None,
    omitted: set[str] | None = None,
) -> dict[str, float]:
    """Read the advisory observations of an accepted trial, warning on and omitting any unreadable one.

    :param TrialContext ctx: Trial context of the accepted attempt.
    :param list[Observation] observations: Configured report-only observations.
    :param float | None deadline: Optional absolute ``time.monotonic()`` deadline.
    :param list[JsonObject] | None files: Collect successful sources for a re-read.
    :param set[str] | None omitted: Collect files read without a usable scalar.
    :return dict[str, float]: Finite value of each observation that was read.
    """
    observed: dict[str, float] = {}
    for observation in observations:
        try:
            provenance: JsonObject | None = {} if files is not None else None
            value = run_extractor(
                ctx, observation.extractor, deadline=deadline, provenance=provenance
            )
        except ExtractorError as exc:
            cause = str(exc)
            read = not isinstance(exc, DeadlineExceededError) and not isinstance(
                exc.__cause__, OSError
            )
        else:
            if math.isfinite(value):
                observed[observation.name] = value
                if files is not None and provenance is not None:
                    source = provenance["source"]
                    assert isinstance(source, dict)
                    files.append(source)
                continue
            cause = f"extractor returned non-finite value {value!r}"
            read = True
        if omitted is not None and read:
            # A corrected key or pattern can still score the file this reading opened.
            omitted.update(path.relative for path in trial_read_paths([observation.extractor]))
        log.warning(
            PhaseWarning(
                ctx.phase,
                f"observation {observation.name} not recorded: {cause}",
                trial=ctx.trial_id,
            )
        )
    return observed
