"""Shared test fixtures and helpers for phasesweep tests."""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import shutil
import signal
import stat
import struct
import subprocess
import sys
import termios
import textwrap
import threading
import time
import tty
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Literal, NoReturn, Protocol

import optuna
import pytest
import yaml
from click.testing import CliRunner, Result

import phasesweep.engine.artifacts as artifact_io
import phasesweep.engine.generation as generation_ops
from phasesweep.cli import cli
from phasesweep.cli import main as cli_boundary
from phasesweep.config.models import (
    Constraint,
    ExecutionContext,
    Experiment,
    Metric,
    Observation,
    Phase,
)
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.artifact_roots import (
    _check_artifact_root_binding,
    _write_artifact_root_binding,
)
from phasesweep.engine.errors import StudyFingerprintMismatchError
from phasesweep.engine.fingerprints import _judge_record, _verify_fingerprint, phase_study_name
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.optuna import _measured_trial_count
from phasesweep.engine.paths import _last_successful_generation_path, _run_log_path
from phasesweep.engine.read import EngineStatus, _read_status
from phasesweep.engine.state import (
    ARTIFACT_ROOT_ATTR,
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    PHASE_DECISION_ATTR,
    STUDY_SCHEMA_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
    PhaseIdentityRecord,
    _finished_trials,
    constraint_attr,
)
from phasesweep.engine.study_policy import _recorded_outcome_sequence
from phasesweep.engine.trial import EnvironmentIdentity, ExecutedTrial
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.evaluation import TrialContext
from phasesweep.evidence.models import (
    JsonEnvelopeExtractor,
    JsonExtractor,
    LogRegexExtractor,
    WandbExtractor,
    WandbQuery,
    WandbSummaryRequiredGate,
)
from phasesweep.formats import (
    CONFOUND_SCHEMA_VERSION,
    EVIDENCE_PROVENANCE_SCHEMA_VERSION,
    PHASE_DECISION_SCHEMA_VERSION,
    STUDY_SCHEMA_VERSION,
    TRIAL_OUTCOME_SCHEMA_VERSION,
)
from phasesweep.next_steps import refusal_lines
from phasesweep.runtime.files import file_url_path
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.runtime.process import ProcessResult
from phasesweep.runtime.reaper import process_info

if TYPE_CHECKING:
    from phasesweep.engine.confound import ConfoundBlock
    from tests.recovery_helpers import RerunHarness

# Repository root, derived from the conftest location. Tests that copy/edit
# the example experiment.yaml read this so they don't hard-code paths.
REPO = Path(__file__).resolve().parent.parent

#: Skip marker for a test or parametrized case that needs the kernel to deny a
#: permission. Root bypasses file modes, so there the denial never happens.
requires_nonroot = pytest.mark.skipif(
    os.geteuid() == 0, reason="root bypasses file permissions, so no denial can be provoked"
)


def read_status(experiment: Experiment, *, generation_id: str | None = None) -> EngineStatus:
    """Return the full status payload, which no command prints whole.

    :param Experiment experiment: Experiment whose artifacts and trials are inspected.
    :param str | None generation_id: Generation to represent, or the latest.
    :return EngineStatus: The status payload.
    """
    return _read_status(
        experiment,
        generation_id=generation_id,
        trial_generation_id=None,
        comparison_experiment=None,
    ).payload()


def patch_directory_fsync_failure(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    """Make directory fsync fail while preserving regular-file fsync calls."""
    real_fsync = os.fsync

    def fail_directory_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(message)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_directory_fsync)


def patch_path_method_failure(
    monkeypatch: pytest.MonkeyPatch,
    target: Path,
    method_name: str,
    error: OSError,
) -> None:
    """Make one ``Path`` method fail only for ``target``."""
    original_method = getattr(Path, method_name)

    def fail_target(self: Path, *args: object, **kwargs: object):
        if self == target:
            raise error
        return original_method(self, *args, **kwargs)

    monkeypatch.setattr(Path, method_name, fail_target)


def lose_record_writes(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException | None = None,
    *,
    only: Path | None = None,
) -> None:
    """Fail generation-record creation while forwarding other writes.

    :param pytest.MonkeyPatch monkeypatch: Patch scope for the write failure.
    :param BaseException | None error: Injected error, or an OSError by default.
    :param Path | None only: Restrict the failure to this record path.
    """
    original = generation_ops.atomic_create_text
    failure = OSError("simulated record write failure") if error is None else error

    def flaky(path: Path, text: str) -> bool:
        if path.name == "generation.yaml" and (only is None or path == only):
            raise failure
        return original(path, text)

    monkeypatch.setattr(generation_ops, "atomic_create_text", flaky)


def fail_pointer_commit(
    monkeypatch: pytest.MonkeyPatch,
    experiment: Experiment,
    error: BaseException | None = None,
) -> None:
    """Fail writing the experiment's last-success pointer.

    :param pytest.MonkeyPatch monkeypatch: Patch scope for the write failure.
    :param Experiment experiment: Experiment whose pointer must fail.
    :param BaseException | None error: Injected error, or an OSError by default.
    """
    pointer_path = _last_successful_generation_path(experiment)
    original_write = artifact_io._write_yaml_atomic
    failure = OSError("simulated pointer commit failure") if error is None else error

    def flaky_write(path: Path, payload: object) -> None:
        if path == pointer_path:
            raise failure
        original_write(path, payload)

    monkeypatch.setattr(artifact_io, "_write_yaml_atomic", flaky_write)


def patch_rejected_trial_user_attr(
    monkeypatch: pytest.MonkeyPatch,
    rejected_key: str,
    message: str,
) -> Callable[[optuna.Trial, str, object], None]:
    """Make one Optuna trial-user-attribute key fail to persist."""
    real_set_user_attr = optuna.Trial.set_user_attr

    def reject_key(trial: optuna.Trial, key: str, value: object) -> None:
        if key == rejected_key:
            raise RuntimeError(message)
        real_set_user_attr(trial, key, value)

    monkeypatch.setattr(optuna.Trial, "set_user_attr", reject_key)
    return real_set_user_attr


@contextlib.contextmanager
def temporary_umask(mask: int) -> Iterator[None]:
    """Set the process umask for one test and restore it afterward."""
    previous = os.umask(mask)
    try:
        yield
    finally:
        os.umask(previous)


def is_pid_zombie(pid: int) -> bool:
    """Return whether a test subprocess has exited but awaits parent reaping."""
    info = process_info(pid)
    return info is not None and info.state == "Z"


# Bound at import, so a test that patches ``subprocess.Popen`` or ``os.waitpid``
# for the code under test still gets a real, reaped child from ``reaped_pid``.
_spawn_child = os.posix_spawnp
_reap_child = os.waitpid


def reaped_pid() -> int:
    """Return the PID of a child this process spawned and has already reaped.

    It stands in for a runner or trainer that has exited. Linux assigns PIDs in
    increasing order, so this one stays unused until the PID space wraps, while
    a fixed "dead" number such as 999999 is below the default 64-bit
    ``pid_max`` and can belong to a live process on a busy host.
    """
    pid = _spawn_child("true", ["true"], os.environ)
    _reap_child(pid, 0)
    return pid


def file_mode(path: Path) -> int:
    """Return the permission bits for a test path."""
    return stat.S_IMODE(path.stat().st_mode)


#: Optuna journal op codes this helper needs. Mirrors
#: ``optuna.storages.journal._storage.JournalOperation`` and
#: ``tests/fixtures/make_ledger_fixtures.py``'s own local copies.
JOURNAL_CREATE_STUDY = 0
_JOURNAL_SET_STUDY_USER_ATTR = 2


def drop_artifact_root_binding(storage: str, study_name: str) -> None:
    """Reconstruct a pre-binding study by deleting its artifact-root user attr.

    A journal ledger has no row to delete in place, so this replays the study
    id assignment the same way Optuna's journal replay does -- sequentially,
    in ``CREATE_STUDY`` record order -- then rewrites the ledger without the
    ``SET_STUDY_USER_ATTR`` record(s) that set ``ARTIFACT_ROOT_ATTR`` for that
    study id.

    :param str storage: ``journal:///`` storage URL for the study's ledger.
    :param str study_name: Study whose artifact-root user attribute is dropped.
    :raises RuntimeError: No matching attribute record was found to drop.
    """
    ledger = Path(file_url_path(storage))
    records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
    study_id = None
    next_id = 0
    for record in records:
        if record.get("op_code") == JOURNAL_CREATE_STUDY:
            if record.get("study_name") == study_name:
                study_id = next_id
            next_id += 1
    kept = [
        record
        for record in records
        if not (
            record.get("op_code") == _JOURNAL_SET_STUDY_USER_ATTR
            and record.get("study_id") == study_id
            and ARTIFACT_ROOT_ATTR in record.get("user_attr", {})
        )
    ]
    if len(kept) == len(records):
        raise RuntimeError(f"no {ARTIFACT_ROOT_ATTR!r} record found for study {study_name!r}")
    body = "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in kept)
    ledger.write_text(body, encoding="utf-8")


def mark_current_format(experiment: Experiment, *studies: optuna.Study) -> None:
    """Stamp hand-built test studies and claim their artifact tree.

    A test that constructs studies through Optuna directly skips the engine's
    own create path, so nothing stamps the study schema and nothing records the
    tree's ownership. Every read path then correctly refuses the state as
    unmarked. This helper stamps the current study schema and records tree
    ownership before read paths inspect the state.

    The tree is only claimed when it has no owner yet, matching what the engine
    does: an already-bound tree is verified and left alone.

    :param Experiment experiment: Experiment whose artifact root is claimed.
    :param optuna.Study studies: Studies to stamp with the current study schema.
    """
    for study in studies:
        study.set_user_attr(STUDY_SCHEMA_ATTR, STUDY_SCHEMA_VERSION)
    if _check_artifact_root_binding(experiment).recorded_root is None:
        _write_artifact_root_binding(experiment)


def stamped_environment_attrs(
    identity: EnvironmentIdentity, *, mapping: bool = True
) -> dict[str, object]:
    """Return the trainer-environment attributes a run stamps on an allocated trial.

    :param EnvironmentIdentity identity: Environment identity the trial was launched under.
    :param bool mapping: Whether to include the tracked mapping, which a trial recorded before
        it existed lacks.
    :return dict[str, object]: The digest attribute, plus the tracked mapping when requested.
    """
    attrs: dict[str, object] = {TRAINER_ENV_DIGEST_ATTR: identity.digest}
    if mapping:
        attrs[TRAINER_ENV_ATTR] = dict(identity.tracked)
    return attrs


def add_synthetic_trial(
    study: optuna.Study,
    value: float | None = None,
    *,
    params: Mapping[str, int | float | str | bool | None] | None = None,
    distributions: Mapping[str, optuna.distributions.BaseDistribution] | None = None,
    state: optuna.trial.TrialState | None = None,
    constraint_vals: Mapping[str, float] | None = None,
    allocated: bool = False,
    generation_id: str | None = None,
    attempt_id: str | None = None,
    trial_dir: str | None = None,
    provenance: JsonObject | None = None,
    outcome: str | None = None,
    user_attrs: Mapping[str, object] | None = None,
) -> None:
    """Add a synthetic trial, preserving absent attributes unless requested.

    :param optuna.Study study: Study receiving the next numbered trial.
    :param float | None value: Objective value; absence defaults the state to FAIL.
    :param Mapping[str, int | float | str | bool | None] | None params: Trial parameters; integers use singleton distributions when none are supplied.
    :param Mapping[str, optuna.distributions.BaseDistribution] | None distributions: Explicit parameter distributions.
    :param optuna.trial.TrialState | None state: State overriding the value-based default.
    :param Mapping[str, float] | None constraint_vals: Measured constraint values, which determine feasibility.
    :param bool allocated: Stamp a phase-p allocation with numbered attempt and directory, local provenance and trainer input attributes.
    :param str | None generation_id: Recorded generation overriding the allocation default.
    :param str | None attempt_id: Recorded attempt overriding the allocation default.
    :param str | None trial_dir: Recorded training directory overriding the allocation default.
    :param JsonObject | None provenance: Objective provenance serialized as the engine records it.
    :param str | None outcome: Outcome label recorded at the next completion sequence.
    :param Mapping[str, object] | None user_attrs: Extra attributes overriding the generated attributes.
    """
    number = len(study.get_trials(deepcopy=False)) if allocated or outcome is not None else 0
    attrs: dict[str, object] = {}
    if allocated:
        attrs.update(
            {
                GENERATION_ID_ATTR: "generation-test",
                ATTEMPT_ID_ATTR: f"attempt-{number}",
                TRIAL_DIR_ATTR: f"/runs/p/trial-{number}",
                OBJECTIVE_PROVENANCE_ATTR: json.dumps(log_regex_provenance()),
                TRAINER_ENV_DIGEST_ATTR: "a" * 64,
                TRAINER_INPUT_ATTR: {"schema_version": 1},
            }
        )
    for key, attr in (
        (GENERATION_ID_ATTR, generation_id),
        (ATTEMPT_ID_ATTR, attempt_id),
        (TRIAL_DIR_ATTR, trial_dir),
    ):
        if attr is not None:
            attrs[key] = attr
    if provenance is not None:
        attrs[OBJECTIVE_PROVENANCE_ATTR] = json.dumps(provenance)
    if outcome is not None:
        attrs[TRIAL_OUTCOME_ATTR] = trial_outcome(number + 1, outcome)
    attrs.update(user_attrs or {})
    attrs.update(
        {constraint_attr(name): measured for name, measured in (constraint_vals or {}).items()}
    )
    trial_params = dict(params or {})
    trial_distributions = dict(distributions or {})
    if distributions is None:
        for name, parameter in trial_params.items():
            assert isinstance(parameter, int)
            trial_distributions[name] = optuna.distributions.IntDistribution(parameter, parameter)
    study.add_trial(
        optuna.trial.create_trial(
            value=value,
            state=state
            if state is not None
            else (
                optuna.trial.TrialState.FAIL if value is None else optuna.trial.TrialState.COMPLETE
            ),
            params=trial_params,
            distributions=trial_distributions,
            user_attrs=attrs,
        )
    )


def study_with_stamped_environment(
    identity: EnvironmentIdentity, *, mapping: bool = True
) -> optuna.Study:
    """Return an in-memory study ``t::p`` holding one trial stamped as a run stamps it.

    :param EnvironmentIdentity identity: Environment identity the trial was launched under.
    :param bool mapping: Whether the trial records the tracked mapping beside its digest.
    :return optuna.Study: The study with its one completed trial.
    """
    study = optuna.create_study(study_name="t::p")
    add_synthetic_trial(
        study, value=1.0, user_attrs=stamped_environment_attrs(identity, mapping=mapping)
    )
    return study


def bounded_metric(**bounds: float) -> Metric:
    """Return a log_regex ``x=<value>`` metric with the given viability bounds."""
    return Metric(
        extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.eE+-]+)"),
        **bounds,
    )


def eval_loss_metric(goal: str = "minimize") -> Metric:
    """Build the starter's ``eval_loss`` metric, read from a log_regex ``x=<value>`` line."""
    return Metric(
        name="eval_loss",
        goal="maximize" if goal == "maximize" else "minimize",
        extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.eE+-]+)"),
    )


def study_name(
    experiment: Experiment,
    phase_name: str = "p",
    inherited: Mapping[str, object] | None = None,
) -> str:
    """Return the name of the study that holds a phase's trials, given the values it inherits."""
    return phase_study_name(experiment, experiment.phase(phase_name), inherited or {})


def new_phase_study(experiment: Experiment, phase_name: str) -> optuna.Study:
    """Create one phase's minimizing study."""
    study = optuna.create_study(
        study_name=study_name(experiment, phase_name),
        storage=_resolve_storage(experiment.resolved_storage),
        direction="minimize",
    )
    mark_current_format(experiment, study)
    return study


def addressed_phase_study(experiment: Experiment, phase_name: str = "p") -> optuna.Study:
    """Open the configured reading of a phase with no inherited values, even among sibling studies."""
    return optuna.load_study(
        study_name=study_name(experiment, phase_name),
        storage=_resolve_storage(experiment.resolved_storage),
    )


def phase_study(experiment: Experiment, phase_name: str = "p") -> optuna.Study:
    """Read a phase's one study from the experiment's ledger.

    A phase that inherits has one study per set of inherited values, named after the phase's
    namespace; this reads the only one.

    :param Experiment experiment: Experiment whose ledger is read.
    :param str phase_name: Phase whose study is read.
    :return optuna.Study: Its recorded study.
    :raises AssertionError: The phase has no study or more than one.
    """
    storage = _resolve_storage(experiment.resolved_storage)
    namespace = f"{experiment.experiment}::{phase_name}"
    (name,) = [
        name
        for name in optuna.get_all_study_names(storage=storage)
        if name == namespace or name.startswith(f"{namespace}::")
    ]
    return optuna.load_study(study_name=name, storage=storage)


def phase_trials(experiment: Experiment, phase_name: str = "p") -> list[optuna.trial.FrozenTrial]:
    """Read one phase's trials from the experiment's ledger.

    :param Experiment experiment: Experiment whose ledger is read.
    :param str phase_name: Phase whose study is read.
    :return list[optuna.trial.FrozenTrial]: Its trials in number order.
    """
    return phase_study(experiment, phase_name).get_trials(deepcopy=False)


def fingerprint_refusal(
    study: optuna.Study, experiment: Experiment
) -> StudyFingerprintMismatchError:
    """Return the fingerprint refusal for the experiment's first phase.

    :param optuna.Study study: Study already bound to a phase.
    :param Experiment experiment: Offered configuration for that phase.
    :return StudyFingerprintMismatchError: The refusal for the offered fingerprint.
    """
    with pytest.raises(StudyFingerprintMismatchError) as caught:
        _verify_fingerprint(study, experiment, experiment.phases[0], {})
    return caught.value


def record_accepted_partial_timeout(study: optuna.Study, target: int) -> None:
    """Record a phase timeout decision at the study's current outcome boundary.

    :param optuna.Study study: Study containing the completed partial run.
    :param int target: Requested trial target accepted by the timeout decision.
    """
    trials = study.get_trials(deepcopy=False)
    study.set_user_attr(TRIAL_TARGET_ATTR, target)
    study.set_user_attr(
        PHASE_DECISION_ATTR,
        {
            "schema_version": PHASE_DECISION_SCHEMA_VERSION,
            "decision": "accepted_partial_timeout",
            "grid_cells": None,
            "trial_target": target,
            "outcome_sequence": _recorded_outcome_sequence(study),
            "finished_trials": len(_finished_trials(trials)),
            "measured_trials": _measured_trial_count(trials),
            "timeout_scope": "phase",
        },
    )


@pytest.fixture(autouse=True, scope="session")
def disable_mlflow_telemetry() -> Iterator[None]:
    """Keep every MLflow process a test starts from sending usage telemetry.

    Session scope covers the tracking servers that module fixtures start before any test's own
    fixtures. Test servers, the PhaseSweep workers and command-line runs inherit the opt-out; a
    trainer, which inherits no other ambient variable, gets it through
    ``execution.passthrough_env`` as a user's trainer would.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
        yield


@pytest.fixture(autouse=True)
def isolate_phasesweep_homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep scaffold state and default caches inside test-owned directories."""
    monkeypatch.delenv("PHASESWEEP_HOME", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state-home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache-home"))


@pytest.fixture(autouse=True)
def isolate_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test from its own empty directory, so a default relative ``./runs`` stays out of the repo."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)


@pytest.fixture(autouse=True)
def isolate_phasesweep_lock_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep host-wide test locks inside each test's temp directory."""
    lock_dir = tmp_path / "phasesweep-locks"
    lock_dir.mkdir(mode=0o700)
    lock_dir.chmod(0o700)
    monkeypatch.setenv("PHASESWEEP_LOCK_DIR", str(lock_dir))


@pytest.fixture(autouse=True)
def isolate_host_gpu_detection(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Keep ordinary tests independent of the host's CUDA and MPS device state.

    Live-marked tests opt out and may explicitly exercise the real host.
    GPU behavior tests replace these defaults with the inventory and driver
    state required by each case.
    """
    if request.node.get_closest_marker("live") is not None:
        return
    # The empty CUDA sentinel also reaches runner/trainer subprocesses, where
    # this process's monkeypatches cannot. Individual GPU tests replace or
    # delete it when exercising ambient visibility and auto-detection.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr("phasesweep.runtime.gpu.sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr("phasesweep.runtime.gpu.platform.machine", lambda: "x86_64")
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: [])
    monkeypatch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: False)


@contextlib.contextmanager
def restored_signal_ownership() -> Iterator[None]:
    """Give the process back its shutdown-signal state when the block exits.

    Restores, in order: the shutdown signals blocked, so none is delivered to
    a half-restored handler set; the prior OS handlers; the prior kernel mask;
    and ``phasesweep.runtime.shutdown``'s ownership tokens, the owned signal set
    the first ownership fixed, the signal its handler is servicing, and the
    shutdown owed to the next run.

    :return Iterator[None]: Context in which PhaseSweep may take signal ownership.
    """
    import phasesweep.runtime.shutdown as shutdown

    # Bound at entry so a replacement a test installs cannot do the restoring.
    restore_signal = signal.signal
    restore_mask = signal.pthread_sigmask
    prior_owner = shutdown._process_lifetime_owner
    prior_depth = shutdown._scope_depth
    prior_owned = shutdown._owned_signals
    prior_servicing = shutdown._servicing_signum
    prior_owed = shutdown._owed_shutdown
    prior_handlers = {sig: signal.getsignal(sig) for sig in shutdown._SHUTDOWN_SIGNALS}
    prior_mask = restore_mask(signal.SIG_BLOCK, set())
    try:
        yield
    finally:
        restore_mask(signal.SIG_BLOCK, set(shutdown._SHUTDOWN_SIGNALS))
        for sig, handler in prior_handlers.items():
            restore_signal(sig, handler)
        restore_mask(signal.SIG_SETMASK, prior_mask)
        shutdown._process_lifetime_owner = prior_owner
        shutdown._scope_depth = prior_depth
        shutdown._owned_signals = prior_owned
        shutdown._servicing_signum = prior_servicing
        shutdown._owed_shutdown = prior_owed


@contextlib.contextmanager
def isolated_module_build(root: Path) -> Iterator[None]:
    """Give a module-scoped fixture's build the isolation the autouse fixtures give each test.

    A module-scoped fixture is set up before any function-scoped autouse
    fixture of its first test, so the build would otherwise run against the
    real homes, caches, lock directory, GPU inventory and signal state.

    :param Path root: Directory receiving the build's homes, caches and lock directory.
    :return Iterator[None]: Context in which the shared tree is built.
    """
    locks = root / "locks"
    locks.mkdir(mode=0o700, parents=True)
    locks.chmod(0o700)
    with pytest.MonkeyPatch.context() as patch, restored_signal_ownership():
        patch.delenv("PHASESWEEP_HOME", raising=False)
        patch.setenv("XDG_STATE_HOME", str(root / "state-home"))
        patch.setenv("XDG_CACHE_HOME", str(root / "cache-home"))
        patch.setenv("PHASESWEEP_LOCK_DIR", str(locks))
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        patch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: [])
        patch.setattr("phasesweep.runtime.gpu._nvidia_driver_reports_gpus", lambda: False)
        yield


@pytest.fixture(autouse=True)
def isolate_signal_ownership_tokens() -> Iterator[None]:
    """Snapshot and restore PhaseSweep's process-level signal state per test.

    ``phasesweep.runtime.shutdown._process_lifetime_owner``, ``_scope_depth`` and
    ``_owned_signals`` are plain module globals, deliberately not re-derived from
    OS ground truth the way the actual signal handlers are. Restoring
    ``_owned_signals`` lets each test's first ownership decide the set afresh.
    A test that calls ``install_signal_handlers()`` (or drives a CLI/MCP main
    in-process) would otherwise permanently replace pytest's SIGTERM/SIGINT/
    SIGHUP handlers and unblock those signals, as well as flipping the private
    ownership tokens. Later Ctrl-C and CI timeout signals would then enter
    PhaseSweep's shutdown handler instead of pytest's. Restore the kernel mask,
    OS handlers, and ownership bookkeeping as one fixture-level transaction.
    """
    with restored_signal_ownership():
        yield


#: Marker for a test that signals its own process on purpose, to drive a
#: shutdown handler. It lifts only that one target from the runner guard.
SIGNALS_OWN_PID = "signals_own_pid"


class RunnerSignalGuard:
    """``os.kill``/``os.killpg`` replacements that refuse to signal the test runner.

    Protected: pytest's PID and its parent's PID, and the process groups of
    both. Signal 0 only probes liveness and always passes through.
    """

    def __init__(self, *, allow_own_pid: bool) -> None:
        """Record the protected targets as they are when the test starts.

        :param bool allow_own_pid: Let signals reach pytest's own PID, but no
            other protected target.
        """
        own_pid, parent_pid = os.getpid(), os.getppid()
        self.pids = frozenset({parent_pid} if allow_own_pid else {own_pid, parent_pid})
        groups = {os.getpgrp()}
        with contextlib.suppress(OSError):
            groups.add(os.getpgid(parent_pid))
        self.groups = frozenset(groups)
        self.refused: list[str] = []
        # The guard's own tests swap these for recorders, so a regressed guard
        # still cannot deliver the signal it was meant to refuse.
        self.send_kill: Callable[[int, int], None] = os.kill
        self.send_killpg: Callable[[int, int], None] = os.killpg

    def _refuse(self, call: str) -> NoReturn:
        self.refused.append(call)
        # ``pytest.fail`` raises a BaseException, so the broad ``except
        # Exception`` around kills in the code under test cannot swallow it.
        pytest.fail(f"{call} would signal the test runner, its parent, or their process group")

    def kill(self, pid: int, sig: int) -> None:
        """Forward ``os.kill`` unless it would signal a protected target."""
        # 0 addresses the caller's own group, -1 every process, -N group N.
        if sig != 0 and (pid in self.pids or pid in (0, -1) or -pid in self.groups):
            self._refuse(f"os.kill({pid}, {sig!r})")
        self.send_kill(pid, sig)

    def killpg(self, pgid: int, sig: int) -> None:
        """Forward ``os.killpg`` unless it would signal a protected group."""
        if sig != 0 and (pgid == 0 or pgid in self.groups):
            self._refuse(f"os.killpg({pgid}, {sig!r})")
        self.send_killpg(pgid, sig)


@pytest.fixture(autouse=True)
def guard_runner_signals(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Iterator[RunnerSignalGuard]:
    """Fail any test whose code would send a real signal to the test runner.

    A default ``make_run_handle`` names pytest's live PID, and
    ``patch_popen_capture`` names pytest's parent, each with a matching start
    time. ``kill_stale_group`` trusts such an identity and signals
    the process group of ``pid``: pytest's real process group. Tests patch the reaper out
    of those paths; this guard catches the one that forgets. A refusal also
    fails the test at teardown, in case a ``BaseException`` boundary in the code
    under test swallowed the in-call failure. A test that signals itself on
    purpose opts out with ``@pytest.mark.signals_own_pid``.
    """
    guard = RunnerSignalGuard(
        allow_own_pid=request.node.get_closest_marker(SIGNALS_OWN_PID) is not None
    )
    monkeypatch.setattr(os, "kill", guard.kill)
    monkeypatch.setattr(os, "killpg", guard.killpg)
    yield guard
    if guard.refused:
        pytest.fail("refused signals to the test runner: " + ", ".join(guard.refused))


def copy_fake_train(tmp_path: Path) -> Path:
    trainer = tmp_path / "examples" / "fake_train.py"
    trainer.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "src" / "phasesweep" / "examples" / "fake_train.py", trainer)
    return trainer


def console_script(name: str) -> Path:
    """Locate a console script installed beside the test interpreter.

    The environment's script directory need not be on ``PATH``, so tests name the script by
    path and never depend on the ambient lookup.

    :param str name: Console script name, for example ``phasesweep``.
    :return Path: Path of the script.
    """
    script = Path(sys.executable).with_name(name)
    if not script.is_file():
        pytest.fail(f"console script {name!r} is not installed beside {sys.executable}")
    return script


#: The names of a short trial directory and of an arbitrary one wider than an 80-column line, which
#: the layout tests of the report and the trial table put under their own parent. The wide name
#: is not a name PhaseSweep builds; it only has to overrun the terminal.
SHORT_TRIAL_NAME = "trial_00001"
ATTEMPT_TRIAL_NAME = (
    "trial_00001__generation_6413d5c1edd5475998cfadd4d3b59980"
    "__attempt_0f1e2d3c4b5a69788796a5b4c3d2e1f0"
)

#: The objective the packaged ``fake_train`` example writes to ``result.json``.
FAKE_TRAIN_METRIC = Metric(
    name="eval_loss",
    extractor=JsonEnvelopeExtractor(
        type="json_envelope",
        objective_name="eval_loss",
        split="validation",
        policy="synthetic",
    ),
)

#: The command every runnable-trainer experiment uses, ``trainer`` still to fill in.
_RUNNABLE_TRIAL_COMMAND = "python {trainer} --out {{trial_dir}}/r.json {{overrides}}"


def make_experiment(
    *,
    experiment: str = "t",
    workdir: str | Path | None = None,
    storage: str | None = None,
    persistent: Path | None = None,
    trainer: Path | None = None,
    trial_command: str | None = None,
    override_format: str = "argparse",
    trainer_config: JsonObject | None = None,
    metric: Metric | None = None,
    constraints: list[Constraint] | None = None,
    observe: list[Observation] | None = None,
    phases: list[Phase] | None = None,
    env: dict[str, str] | None = None,
    execution: ExecutionContext | None = None,
    provenance: dict[str, str] | None = None,
    **phase_overrides: object,
) -> Experiment:
    """Build a minimal valid Experiment for testing.

    If ``phases`` is not given, a single phase named ``"p"`` is created with
    ``search_space={"x": IntParam(0..10)}``. Extra ``**phase_overrides`` are
    forwarded to that default phase (e.g. ``n_trials=4``, ``gpu_ids=[0]``).
    With persistent ``storage`` and no caller-supplied sampler, that default
    phase uses ``Sampler(type="random", seed=0)`` so it satisfies the
    persistent-storage sampler policy.

    ``persistent`` names a directory that holds the journal ledger
    ``studies.journal`` and the workdir ``runs/``; an explicit ``workdir`` or
    ``storage`` overrides that half. ``trainer`` makes each trial run that
    script as ``python <trainer> --out {trial_dir}/r.json {overrides}``.

    :raises TypeError: ``trainer`` and ``trial_command`` are both given, or
        ``phases`` is given with phase keywords it would silently drop.
    """
    if trainer is not None and trial_command is not None:
        raise TypeError("pass trainer= or trial_command=, not both")
    if phases is not None and phase_overrides:
        raise TypeError(
            f"phase keywords {sorted(phase_overrides)} apply only to the default phase, "
            "not to explicit phases="
        )
    if persistent is not None:
        if workdir is None:
            workdir = persistent / "runs"
        if storage is None:
            storage = f"journal:///{persistent / 'studies.journal'}"
    if trial_command is None:
        trial_command = (
            "echo {overrides}"
            if trainer is None
            else _RUNNABLE_TRIAL_COMMAND.format(trainer=trainer)
        )
    if phases is None:
        base: dict[str, object] = dict(
            name="p",
            n_trials=2,
            search_space={"x": IntParam(type="int", low=0, high=10)},
        )
        base.update(phase_overrides)
        if storage is not None and "sampler" not in base:
            # Persistent storage rejects an unseeded stochastic sampler, so the
            # default unseeded tpe sampler cannot be the fixture default here.
            base["sampler"] = Sampler(type="random", seed=0)
        phases = [Phase.model_validate(base)]

    kwargs: dict[str, object] = dict(
        experiment=experiment,
        trial_command=trial_command,
        override_format=override_format,
        metric=metric or bounded_metric(),
        phases=phases,
    )
    if trainer_config is not None:
        kwargs["trainer_config"] = trainer_config
    if workdir is not None:
        kwargs["workdir"] = str(workdir)
    if storage is not None:
        kwargs["storage"] = storage
        kwargs["provenance"] = provenance or {"revision": "test-fixture-v1"}
    elif provenance is not None:
        kwargs["provenance"] = provenance
    if constraints is not None:
        kwargs["constraints"] = constraints
    if observe is not None:
        kwargs["observe"] = observe
    if env is not None:
        kwargs["env"] = env
    if execution is not None:
        kwargs["execution"] = execution

    return Experiment.model_validate(kwargs)


def grid_experiment(name: str = "phasesweep_starter") -> Experiment:
    """Build the starter's shape: two grid phases of two trials each on the CPU."""
    grid = {"x": CategoricalParam(type="categorical", choices=[1, 2])}
    return make_experiment(
        experiment=name,
        metric=FAKE_TRAIN_METRIC,
        storage="auto",
        phases=[
            Phase(
                name=phase,
                n_trials=2,
                gpu_policy="none",
                sampler=Sampler(type="grid"),
                search_space=grid,
            )
            for phase in ("depth", "learning_rate")
        ],
    )


def count_launches(path: Path) -> int:
    """Count the trainer's launches so far.

    :param Path path: The file the trainer appends one line to per launch.
    :return int: The number of lines, or 0 before the first launch.
    """
    return len(path.read_text().splitlines()) if path.exists() else 0


def json_key_metric(key: str, goal: str = "minimize") -> Metric:
    """Read ``key`` from the trainer's ``r.json``.

    :param str key: The JSON key that holds the objective.
    :param str goal: The optimization direction, defaults to "minimize".
    :return Metric: The metric.
    """
    return Metric(
        name="loss", goal=goal, extractor=JsonExtractor(type="json", path="r.json", key=key)
    )


def three_cell_grid(*, child: bool = False) -> list[Phase]:
    """A three-cell grid over x, and optionally a child that inherits it and searches y.

    :param bool child: Whether to add the child phase "c", defaults to False.
    :return list[Phase]: The phases.
    """
    phases = [
        Phase(
            name="p",
            n_trials=3,
            gpu_policy="none",
            max_consecutive_failures=5,
            sampler=Sampler(type="grid"),
            search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 4])},
        )
    ]
    if child:
        phases.append(
            Phase(
                name="c",
                inherits=["p"],
                n_trials=2,
                gpu_policy="none",
                max_consecutive_failures=5,
                sampler=Sampler(type="grid"),
                search_space={"y": CategoricalParam(type="categorical", choices=[0, 1])},
            )
        )
    return phases


def write_xy_trainer(
    tmp_path: Path,
    *,
    fail_x: float | None = None,
    fail_y: float | None = None,
    hold_x: float | None = None,
    hold_y: float | None = None,
) -> tuple[Path, Path]:
    """Drop a trainer that logs each launch's ``x y seed`` and writes ``loss`` and ``loss2`` for them.

    The loss is lowest at x=2.5 and y=0, so a parent over x selects the x nearest 2.5 and a child over y selects its starting cell y=0.

    :param Path tmp_path: Directory for the trainer, its launch log and its start flag.
    :param float | None fail_x: An x whose launches exit 1, defaults to none.
    :param float | None fail_y: A y whose launches exit 1, defaults to none.
    :param float | None hold_x: An x whose first launch announces itself in ``started`` and waits a minute, defaults to none.
    :param float | None hold_y: The same for a y, defaults to none.
    :return tuple[Path, Path]: The trainer script and its launch log.
    """
    launches = tmp_path / "launches.txt"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, sys, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1.0)
        ap.add_argument("--y", type=float, default=0.0)
        ap.add_argument("--seed", type=float, default=0.0)
        args, _ = ap.parse_known_args()
        with open({str(launches)!r}, "a") as handle:
            handle.write(f"{{args.x}} {{args.y}} {{args.seed}}\\n")
        if args.x == {fail_x!r} or args.y == {fail_y!r}:
            sys.exit(1)
        held = args.x == {hold_x!r} or args.y == {hold_y!r}
        if held and not Path({str(started)!r}).exists():
            {announce_start(started)}
            time.sleep(60)
        loss = (args.x - 2.5) ** 2 + args.y + 0.01 * args.seed
        Path(args.out).write_text(json.dumps({{"loss": loss, "loss2": 2 * loss}}))
        """,
    )
    return trainer, launches


def write_launching_trainer(tmp_path: Path, body: str) -> tuple[Path, Path]:
    """Drop a trainer that logs each launch, then runs ``body`` with ``args.y``, the objective file ``out``, the 1-based ``launch`` and whether the ``saves`` file exists."""
    launches = tmp_path / "launches.txt"
    head = f"""
import argparse, json, os, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--y", type=float, default=0.0)
args, _ = ap.parse_known_args()
with open({str(launches)!r}, "a+") as handle:
    handle.write("launch\\n")
    handle.seek(0)
    launch = len(handle.readlines())
out = Path(args.out)
saves = Path({str(tmp_path / "saves")!r}).exists()
"""
    return write_trainer(tmp_path / "trainer.py", head + textwrap.dedent(body)), launches


def write_counting_trainer(tmp_path: Path) -> tuple[Path, Path]:
    """Drop a trainer whose every launch scores better than the one before it and records its number in ``other.json``; it writes ``model.bin`` once ``saves`` exists."""
    return write_launching_trainer(
        tmp_path,
        """
        loss = args.y + 1 / launch
        out.write_text(json.dumps({"loss": loss, "loss2": 2 * loss}))
        (out.parent / "other.json").write_text(json.dumps({"size": launch}))
        if saves:
            (out.parent / "model.bin").write_text(str(launch))
        """,
    )


@contextlib.contextmanager
def held_run(tmp_path: Path, config: Path) -> Iterator[list[str]]:
    """Run a config in its own process until the launch its trainer holds has started, then stop it with SIGINT.

    The body runs while that launch trains. The trainer announces itself as :func:`write_xy_trainer` does.

    :param Path tmp_path: The directory holding the trainer's ``started`` flag.
    :param Path config: The config to run.
    :return Iterator[list[str]]: The command, to run again.
    """
    command = [str(console_script("phasesweep")), "run", str(config)]
    started = tmp_path / "started"
    runner = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ)
    )
    try:
        deadline = time.monotonic() + 60
        while not started.exists():
            assert runner.poll() is None, "the run ended before the held launch started"
            assert time.monotonic() < deadline, "the held launch never started"
            time.sleep(0.05)
        yield command
        runner.send_signal(signal.SIGINT)
        assert runner.wait(timeout=60) != 0
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait()


def parent_child_phases(parent: JsonObject | None, child: JsonObject | None) -> list[Phase]:
    """Build ``three_cell_grid(child=True)`` with field updates on the parent ``p`` and the child ``c``."""
    measuring, inheriting = three_cell_grid(child=True)
    return [
        Phase.model_validate({**measuring.model_dump(exclude_unset=True), **(parent or {})}),
        Phase.model_validate({**inheriting.model_dump(exclude_unset=True), **(child or {})}),
    ]


def parent_child_experiment(
    root: Path,
    trainer: Path,
    *,
    parent: JsonObject | None = None,
    child: JsonObject | None = None,
    parent_only: bool = False,
    key: str = "loss",
    trainer_config: JsonObject | None = None,
    execution: ExecutionContext | None = None,
    tag_phase: bool = False,
) -> Experiment:
    """Build the parent-and-child grid under ``root``, whose base config sets the child's ``y`` to 0.

    :param Path root: Directory holding the ledger and the runs.
    :param Path trainer: The trainer script, from :func:`write_xy_trainer`.
    :param JsonObject | None parent: Field updates on the parent ``p``, defaults to none.
    :param JsonObject | None child: Field updates on the child ``c``, defaults to none.
    :param bool parent_only: Configure the parent alone, defaults to False.
    :param str key: The JSON key the objective is read from, defaults to ``loss``.
    :param JsonObject | None trainer_config: The base config, defaults to ``{"y": 0}``.
    :param ExecutionContext | None execution: The environment contract, defaults to the default.
    :param bool tag_phase: Pass the phase name on the trial command, defaults to False.
    :return Experiment: The experiment.
    """
    phases = parent_child_phases(parent, child)
    command = f"python {trainer} --out {{trial_dir}}/r.json {{overrides}}"
    return make_experiment(
        persistent=root,
        trial_command=command + (" --tag={phase}" if tag_phase else ""),
        metric=json_key_metric(key),
        trainer_config={"y": 0} if trainer_config is None else trainer_config,
        phases=phases[:1] if parent_only else phases,
        execution=execution,
    )


def reading_experiment(
    tmp_path: Path, trainer: Path, metric: Metric, **extra: object
) -> Experiment:
    """The experiment under ``tmp_path`` with the given reading settings.

    :param Path tmp_path: The persistent root.
    :param Path trainer: The trainer script.
    :param Metric metric: How the objective is read.
    :param object extra: Further ``make_experiment`` fields; ``phases`` defaults to the grid.
    :return Experiment: The experiment.
    """
    phases = extra.pop("phases", None) or three_cell_grid()
    return make_experiment(
        persistent=tmp_path, trainer=trainer, metric=metric, phases=phases, **extra
    )


def write_experiment_config(path: Path, experiment: Experiment) -> Path:
    """Write an experiment model to a YAML config file.

    :param Path path: Output config path.
    :param Experiment experiment: Experiment model to serialize.
    :return Path: The written config path.
    """
    path.write_text(
        yaml.safe_dump(experiment.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    return path


def run_log_text(experiment: Experiment) -> str:
    """Read the ``run.log`` the experiment's runs wrote.

    :param Experiment experiment: The experiment whose artifact root holds the log.
    :return str: The log's text.
    """
    return _run_log_path(experiment).read_text(encoding="utf-8")


def write_yaml(tmp_path: Path, body: str) -> Path:
    """Write a YAML body, dedented, to ``tmp_path/exp.yaml``; return the path.

    Body is passed through ``textwrap.dedent`` so callers can use indented
    triple-quoted strings naturally. No ``.format()`` magic — if a test
    needs ``{tmp}`` substituted, it does so at the call site via
    ``body.format(tmp=tmp_path)`` before calling this helper.
    """
    p = tmp_path / "exp.yaml"
    p.write_text(textwrap.dedent(body))
    return p


def after_banner(console: str) -> str:
    """Return what a live ``phasesweep run`` printed after its banner, which ends at a blank line."""
    return console.split("\n\n", 2)[2]


def cli_refusal_text(refusal: PhaseSweepError) -> str:
    """Return a refusal as the CLI prints it redirected, without the ``phasesweep:`` label."""
    return "\n".join(refusal_lines(refusal, None))


def invoke_cli(
    argv: list[str],
    *,
    runner: CliRunner | None = None,
    terminal_width: int | None = None,
    env: Mapping[str, str | None] | None = None,
) -> Result:
    """Invoke the Click CLI and include its output when the exit status differs.

    :param list[str] argv: CLI arguments without the program name.
    :param CliRunner | None runner: Existing runner, including its isolated filesystem.
    :param int | None terminal_width: Width used to render command output.
    :param Mapping[str, str | None] | None env: Environment overrides for the invocation.
    :return Result: Captured output, exception and exit status.
    """
    result = (runner or CliRunner()).invoke(cli, argv, terminal_width=terminal_width, env=env)
    assert result.exit_code == 0, result.output
    return result


def invoke_cli_boundary(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    """Run the console-script entry point exactly as the installed command does; return its exit status."""
    # ``CliRunner`` invokes the Click group directly and so bypasses the
    # process-level error boundary under test; a patched ``sys.argv`` reaches it.
    monkeypatch.setattr(sys, "argv", ["phasesweep", *argv])
    logger = logging.getLogger()
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    try:
        with pytest.raises(SystemExit) as excinfo:
            cli_boundary()
    finally:
        logger.setLevel(previous_level)
    code = excinfo.value.code
    return 0 if code is None else int(code)


@dataclass
class TerminalOutput:
    """What a pseudo-terminal's reader collected, complete once the ``terminal_stream`` block exits."""

    text: str = ""


@contextlib.contextmanager
def terminal_stream(name: Literal["stdout", "stderr"], columns: int) -> Iterator[TerminalOutput]:
    """Make ``sys.stdout`` or ``sys.stderr`` a pseudo-terminal ``columns`` wide and collect its text.

    ``COLUMNS`` is removed so the width is the terminal's own, the way a person's shell has it, and
    output processing is off so the text reads back exactly as written. Both are restored on exit.

    :param Literal["stdout", "stderr"] name: The ``sys`` stream to replace.
    :param int columns: Window width the terminal reports.
    :return Iterator[TerminalOutput]: The collector; its ``text`` is filled when the block exits.
    """
    master, slave = os.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, columns, 0, 0))
    tty.setraw(slave)
    chunks: list[bytes] = []

    def drain() -> None:
        while True:
            try:
                data = os.read(master, 65536)
            except OSError:
                return
            if not data:
                return
            chunks.append(data)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    stream = os.fdopen(slave, "w", encoding="utf-8")
    output = TerminalOutput()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.delenv("COLUMNS", raising=False)
            patch.setattr(sys, name, stream)
            yield output
    finally:
        stream.close()
        reader.join(timeout=5)
        os.close(master)
        output.text = b"".join(chunks).decode("utf-8")


def stub_run_command(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    *,
    config: Experiment | None = None,
    writes_log: bool = False,
) -> Path:
    """Make ``phasesweep run`` load ``config`` and fail with ``error`` once it reaches the engine.

    :param pytest.MonkeyPatch monkeypatch: Fixture used to replace the CLI's collaborators.
    :param BaseException error: Exception ``run_experiment`` raises.
    :param Experiment | None config: Experiment the stubbed loader returns; defaults to
        :func:`make_experiment`'s.
    :param bool writes_log: Have the stubbed engine write ``run.log`` before it fails.
    :return Path: The experiment's ``run.log`` path, which exists only when ``writes_log``.
    """
    experiment = make_experiment() if config is None else config
    log = _run_log_path(experiment)
    monkeypatch.setattr("phasesweep.cli.install_signal_handlers", lambda: None)
    monkeypatch.setattr("phasesweep.cli.load_experiment", lambda _path, **_: experiment)

    def fail(*_args: object, **_kwargs: object) -> None:
        if writes_log:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("the engine's log\n", encoding="utf-8")
        raise error

    monkeypatch.setattr("phasesweep.cli.run_experiment", fail)
    return log


def trial_outcome(sequence: int, outcome: str, **extra: JsonValue) -> JsonObject:
    """Build a current-schema outcome record.

    :param int sequence: Completion sequence.
    :param str outcome: Outcome label.
    :param JsonValue extra: Further fields, such as ``cause`` or an abort record.
    :return JsonObject: The record as the objective writes it.
    """
    return {
        "schema_version": TRIAL_OUTCOME_SCHEMA_VERSION,
        "sequence": sequence,
        "outcome": outcome,
        **({"metric": 0.0} if outcome == "success" else {}),
        **extra,
    }


def log_regex_provenance() -> JsonObject:
    """Return a current-format ``log_regex`` objective provenance record."""
    return {
        "schema_version": EVIDENCE_PROVENANCE_SCHEMA_VERSION,
        "extractor": {"kind": "log_regex", "config_sha256": "0" * 64},
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "source": {"kind": "file", "path": "stdout.log", "size_bytes": 0, "sha256": "0" * 64},
    }


def fresh_identity(
    experiment: Experiment, phase: Phase, inherited: Mapping[str, object]
) -> PhaseIdentityRecord:
    """Return the identity a study with no trials is bound to under ``experiment``.

    :param Experiment experiment: Current experiment config.
    :param Phase phase: Phase whose identity is built.
    :param Mapping[str, object] inherited: The parent layer.
    :return PhaseIdentityRecord: The record.
    """
    record = _judge_record(
        None, (), "fresh", experiment, phase, inherited, recorded_root=None
    ).record
    assert record is not None
    return record


def single_trial_confound(trial_number: int) -> ConfoundBlock:
    """Return the confound block selection records for a one-trial population."""
    return {
        "schema_version": CONFOUND_SCHEMA_VERSION,
        "ranked_trials": [trial_number],
        "ranked_groups": None,
        "checks": {
            "evaluation_point": {"verdict": "n/a", "reason": "only one configuration was ranked"},
            "survivorship": {
                "verdict": "ok",
                "detail": {
                    "ranked": 1,
                    "infeasible": 0,
                    "failed": 0,
                    "failed_trials": [],
                },
            },
            "tie": {"verdict": "n/a", "reason": "only one configuration was ranked"},
            "code_revision": {"verdict": "n/a", "reason": "only one configuration was ranked"},
        },
    }


def write_linked_checkpoint_trainer(tmp_path: Path) -> Path:
    """Write a trainer whose second trial links through a shared directory to the first trial's weights.

    :param Path tmp_path: Trainer and shared directory root.
    :return Path: The trainer script. Phase q fails to allow a stop before publication.
    """
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        from pathlib import Path
        trial = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        if trial.parent.name == "q":
            raise SystemExit(1)
        number = int(os.environ["PHASESWEEP_TRIAL_ID"])
        checkpoint = trial / "checkpoint"
        if number == 0:
            checkpoint.mkdir()
            (checkpoint / "weights").write_bytes(b"model")
        else:
            shared = Path(__file__).parent / "shared"
            shared.mkdir()
            weights = next(trial.parent.glob("trial_00000__*/checkpoint/weights"))
            (shared / "weights").symlink_to(weights)
            checkpoint.symlink_to(shared, target_is_directory=True)
        print(f"x={1 - number}")
        """,
    )


def write_trainer(path: Path, body: str) -> Path:
    """Write an executable Python trainer script to ``path``.

    ``path`` may be a directory (the trainer is placed at ``path/trainer.py``)
    or a file path. Returns the resolved file path. Body is dedented and
    given a ``#!/usr/bin/env python3`` shebang.
    """
    if path.is_dir():
        path = path / "trainer.py"
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body))
    path.chmod(0o755)
    return path


def assert_descendant_dies(pid: int, *, on_timeout_msg: str) -> None:
    """Poll until ``pid`` is gone; if it outlives the deadline, SIGKILL it and fail.

    :param int pid: Descendant PID expected to be reaped by supervisor cleanup.
    :param str on_timeout_msg: ``pytest.fail`` message used if still alive at the deadline.
    """
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    # Kill before failing so the test run does not leak the process.
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    pytest.fail(on_timeout_msg)


def use_guardian_timing(
    monkeypatch: pytest.MonkeyPatch,
    directory: Path,
    *,
    settle_seconds: float,
    term_grace_seconds: float,
    patch: str = "",
) -> Path:
    """Run every lease guardian this test spawns with shortened post-root timing.

    The guardian runs under ``python -I -S`` without the package, so the wrapper loads
    the real supervisor by file path, sets its helper settle and SIGTERM grace, runs
    ``patch`` (dedented statements that see the loaded module as ``guardian``), and
    calls its ``main``. This process's supervisor module takes the same two values, so
    the controller's reason text and settle-aware shutdown window match the guardian.

    :param pytest.MonkeyPatch monkeypatch: Undoes both overrides after the test.
    :param Path directory: Where the wrapper script is written.
    :param float settle_seconds: Replacement for ``_HELPER_SETTLE_SECONDS``.
    :param float term_grace_seconds: Replacement for ``_GROUP_TERM_GRACE_SECONDS``.
    :param str patch: Extra statements run against ``guardian`` before ``main``.
    :return Path: The wrapper script the guardian now runs.
    """
    from phasesweep.runtime import process, supervisor

    wrapper = directory / "guardian_timing.py"
    loader = textwrap.dedent(
        f"""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "phasesweep_guardian", {process._SUPERVISOR_SCRIPT_PATH!r}
        )
        assert spec is not None and spec.loader is not None
        guardian = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guardian)
        guardian._HELPER_SETTLE_SECONDS = {settle_seconds!r}
        guardian._GROUP_TERM_GRACE_SECONDS = {term_grace_seconds!r}
        """
    )
    wrapper.write_text(loader + textwrap.dedent(patch) + "\nraise SystemExit(guardian.main())\n")
    monkeypatch.setattr(supervisor, "_HELPER_SETTLE_SECONDS", settle_seconds)
    monkeypatch.setattr(supervisor, "_GROUP_TERM_GRACE_SECONDS", term_grace_seconds)
    monkeypatch.setattr(process, "_SUPERVISOR_SCRIPT_PATH", str(wrapper))
    return wrapper


def write_flaky_trainer(tmp_path: Path, *, failures: int, value: float = 1.0) -> tuple[Path, Path]:
    """Write a trainer that fails its first ``failures`` calls, then logs ``x=<value>``.

    :param Path tmp_path: Directory holding the trainer and its call log.
    :param int failures: How many leading invocations exit nonzero.
    :param float value: The objective value every later invocation logs.
    :return tuple[Path, Path]: The trainer script and the log that gains one line per call.
    """
    calls = tmp_path / "calls.log"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import sys
        from pathlib import Path

        calls = Path({str(calls)!r})
        seen = len(calls.read_text().splitlines()) if calls.exists() else 0
        with calls.open("a") as log:
            log.write("run\\n")
        if seen < {failures}:
            sys.exit(1)
        print("x={value}")
        """,
    )
    return trainer, calls


def write_constant_trainer(tmp_path: Path, *, key: str = "x", value: float = 0.5) -> Path:
    """Drop a trainer that writes ``{key: value}`` to ``--out`` and logs ``key=value``."""
    logged = f"{key}={value!r}"
    return write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        args, _ = ap.parse_known_args()
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({{{key!r}: {value!r}}}))
        print({logged!r})
        """,
    )


def write_param_echo_trainer(tmp_path: Path) -> Path:
    """Drop a trainer that logs ``x=<--x>``, so each trial's objective is its own sampled value."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--out")
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        print(f"x={args.x}")
        """,
    )


def write_trial_zero_trainer(tmp_path: Path, *, otherwise: str) -> Path:
    """Drop a trainer whose trial 0 writes and logs ``x=1.0`` and whose other trials run ``otherwise``."""
    return write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, os, sys, time
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        args, _ = ap.parse_known_args()
        if os.environ["PHASESWEEP_TRIAL_ID"] == "0":
            with open(args.out, "w") as f:
                json.dump({{"x": 1.0}}, f)
            print("x=1.0")
        else:
            {otherwise}
        """,
    )


class ManualClock:
    """Control module-local monotonic time and record requested sleeps."""

    def __init__(
        self,
        now: float = 0.0,
        *,
        base: Literal["manual", "real"] = "manual",
        sleep: Literal["advance", "noop", "real"] = "advance",
    ) -> None:
        """Set the clock's base and sleep behavior.

        :param float now: Manual time or offset from the real monotonic clock.
        :param Literal["manual", "real"] base: Source of the monotonic base.
        :param Literal["advance", "noop", "real"] sleep: Whether sleeps advance, return immediately or wait.
        """
        self.now = now
        self.sleeps: list[float] = []
        self._base = base
        self._sleep_mode = sleep
        self._real_monotonic = time.monotonic
        self._real_sleep = time.sleep

    def monotonic(self) -> float:
        """Read manual time or real time plus the mutable offset.

        :return float: Monotonic time in seconds.
        """
        return self.now + (self._real_monotonic() if self._base == "real" else 0.0)

    def sleep(self, seconds: float) -> None:
        """Record the requested pause and apply the chosen sleep behavior.

        :param float seconds: Requested pause in seconds.
        """
        self.sleeps.append(seconds)
        if self._sleep_mode == "advance":
            self.now += seconds
        elif self._sleep_mode == "real":
            self._real_sleep(seconds)


def install_manual_clock(
    monkeypatch: pytest.MonkeyPatch,
    *modules: ModuleType,
    now: float = 0.0,
    base: Literal["manual", "real"] = "manual",
    sleep: Literal["advance", "noop", "real"] = "advance",
) -> ManualClock:
    """Replace named modules' time objects with one controllable clock.

    :param pytest.MonkeyPatch monkeypatch: Patch scope restoring the module clocks.
    :param ModuleType modules: Modules that share this clock.
    :param float now: Manual time or offset from the real monotonic clock.
    :param Literal["manual", "real"] base: Source of the monotonic base.
    :param Literal["advance", "noop", "real"] sleep: Whether sleeps advance, return immediately or wait.
    :return ManualClock: Mutable time and recorded sleep durations.
    """
    clock = ManualClock(now, base=base, sleep=sleep)
    replacement = SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep, time=time.time)
    for module in modules:
        monkeypatch.setattr(module, "time", replacement)
    return clock


class ClockFactory(Protocol):
    """A module clock installer bound to a test's monkeypatch scope."""

    def __call__(
        self,
        *modules: ModuleType,
        now: float = 0.0,
        base: Literal["manual", "real"] = "manual",
        sleep: Literal["advance", "noop", "real"] = "advance",
    ) -> ManualClock:
        """Install a shared module-local clock.

        :param ModuleType modules: Modules that share this clock.
        :param float now: Manual time or real-clock offset.
        :param Literal["manual", "real"] base: Source of the monotonic base.
        :param Literal["advance", "noop", "real"] sleep: Sleep behavior.
        :return ManualClock: Mutable time and recorded sleep durations.
        """
        ...


@pytest.fixture
def manual_clock(monkeypatch: pytest.MonkeyPatch) -> ClockFactory:
    """Supply the shared clock installer in the test's patch scope.

    :param pytest.MonkeyPatch monkeypatch: Fixture restoring module-local clocks.
    :return ClockFactory: Clock installer bound to the fixture's patch scope.
    """
    return partial(install_manual_clock, monkeypatch)


def announce_start(started: Path) -> str:
    """Return the trainer statement that tells :func:`cut_trial_at_phase_deadline` it runs.

    :param Path started: File the trainer creates once its own code is running.
    :return str: One Python statement, to put before the trainer's long wait.
    """
    return f"open({str(started)!r}, 'w').close()"


#: Poll slice of the supervisor's waits while a cut trial runs, so they read the clock again.
_CUT_POLL_MILLISECONDS = 20


def cut_trial_at_phase_deadline(
    monkeypatch: pytest.MonkeyPatch, *, started: Path, trial_id: int | None = None
) -> list[ProcessResult]:
    """Let the phase deadline fall while one trial trains, without waiting out the budget.

    While that one trial runs, the supervisor module's clock reads the real time until the
    trainer creates ``started`` (see :func:`announce_start`), then reads its phase deadline. The
    real supervisor then kills the real, running trainer through its phase/run deadline cap.
    Its waits poll in ``_CUT_POLL_MILLISECONDS`` slices meanwhile, since one long poll would
    not see the clock move. When the launch returns, the phase clock jumps past the phase
    deadline, so the engine's own checks agree the budget is spent. A run deadline cuts the same
    way, since the phase turns the remaining run time into its budget on the phase clock. Trials
    before it keep the whole phase budget on the real clock. A later run in the test gets a
    whole phase budget on the shifted phase clock, which the supervisor sees as hours away, so
    its trainers end by themselves; a later run with ``timeout_seconds_per_run`` would instead
    find its run deadline, set on the real clock, already past.

    :param pytest.MonkeyPatch monkeypatch: Fixture that restores the phase module.
    :param Path started: File the cut trial's trainer creates once it runs; must not exist yet.
    :param int | None trial_id: Optuna number of the trial the deadline cuts, once; defaults to the
        first trial of a phase with a budget that creates ``started``.
    :return list[ProcessResult]: Filled with the cut trial's supervised result, for
        :func:`killed_while_training`.
    """
    import phasesweep.engine.phase as phase_mod
    import phasesweep.runtime.process as process_mod

    clock = install_manual_clock(monkeypatch, phase_mod, base="real", sleep="noop")
    real_launch_trial = phase_mod.launch_trial
    cut: list[ProcessResult] = []

    def launch(**kwargs: object) -> ExecutedTrial:
        deadline = kwargs["wallclock_deadline"]
        if cut or (deadline is None if trial_id is None else kwargs["trial_id"] != trial_id):
            return real_launch_trial(**kwargs)
        assert isinstance(deadline, float) and not started.exists()
        real_monotonic = time.monotonic
        jump: list[float] = []

        def supervisor_now() -> float:
            if not jump and started.exists():
                jump.append(deadline - real_monotonic())
            return real_monotonic() + (jump[0] if jump else 0.0)

        with pytest.MonkeyPatch.context() as during_launch:
            during_launch.setattr(
                process_mod, "time", SimpleNamespace(monotonic=supervisor_now, sleep=time.sleep)
            )
            during_launch.setattr(process_mod, "_POLL_MAX_MILLISECONDS", _CUT_POLL_MILLISECONDS)
            executed = real_launch_trial(**kwargs)
        if trial_id is None and not jump:
            return executed
        cut.append(executed.process)
        clock.now = 10_000.0
        return executed

    monkeypatch.setattr(phase_mod, "launch_trial", launch)
    return cut


def killed_while_training(cut: list[ProcessResult]) -> bool:
    """Whether the one cut trial's trainer ran and the phase/run deadline cap killed it.

    The reason excludes the variant the supervisor gives when the deadline passed before the
    trainer started.

    :param list[ProcessResult] cut: What :func:`cut_trial_at_phase_deadline` recorded.
    :return bool: True for exactly one capped kill of a running trainer.
    """
    return [(p.timed_out, p.timeout_capped_by_wallclock, p.failure_reason) for p in cut] == [
        (True, True, "stopped at the phase or run deadline")
    ]


def write_flag_gated_trainer(tmp_path: Path, flag: Path) -> Path:
    """Drop a trainer that exits 1 until ``flag`` exists, then logs ``x=0.5``."""
    return write_trainer(
        tmp_path / "trainer.py",
        f"""
        import pathlib, sys
        if not pathlib.Path({str(flag)!r}).exists():
            sys.exit(1)
        print("x=0.5")
        """,
    )


def await_later_tick(directory: Path) -> None:
    """Return once a new change is stamped later than every change under a directory.

    A filesystem whose clock advances in ticks (one second on some) gives writes within one
    tick the same time, so a test that orders writes by their stamps lets a tick pass between
    them, as the hours between real attempts do. At least 5 ms pass on a fine-grained clock,
    so a time between the two stamps survives rounding to a float of seconds.

    :param Path directory: Directory holding the earlier writes; it briefly holds a probe file.
    """
    newest = max(path.lstat().st_ctime_ns for path in (directory, *directory.rglob("*")))
    probe = directory / ".clock-probe"
    deadline = time.monotonic() + 5
    while True:
        time.sleep(0.005)
        probe.touch()
        if probe.stat().st_ctime_ns > newest:
            break
        assert time.monotonic() < deadline, "the filesystem clock did not advance in 5 s"
    probe.unlink()


def make_trial_context(
    tmp_path: Path,
    *,
    phase: str = "p",
    trial_id: int = 0,
    wandb: WandbExtractor | WandbSummaryRequiredGate | None = None,
) -> TrialContext:
    """Build a minimal extractor trial context for unit tests.

    A ``wandb`` consumer gets the query a phase with that one W&B consumer compiles.
    """
    query = None
    if isinstance(wandb, WandbExtractor):
        merged = (wandb.metric_key,) if wandb.merge_attempts else ()
        query = WandbQuery(
            wandb, (wandb.metric_key,), (), objective_key=wandb.metric_key, merged_keys=merged
        )
    elif wandb is not None:
        query = WandbQuery(wandb, (), tuple(sorted(set(wandb.keys))))
    return TrialContext(
        wandb_query=query,
        phase=phase,
        trial_id=trial_id,
        generation_id="generation-test",
        attempt_id="attempt-test",
        overrides_sha256="a" * 64,
        trial_dir=tmp_path,
        attempt_dir=tmp_path,
    )


@pytest.fixture
def wandb_worker_sdk(tmp_path, monkeypatch):
    """Supply controlled API responses to the real supervised evidence worker."""
    import sys
    from types import ModuleType

    # Availability preflight is independent of the worker fixtures and must
    # also work in the core-only test environment.
    monkeypatch.setitem(sys.modules, "wandb.apis.public", ModuleType("wandb.apis.public"))
    root = tmp_path / "sdk"
    apis = root / "wandb" / "apis"
    apis.mkdir(parents=True)
    (root / "wandb" / "__init__.py").write_text("")
    (root / "wandb" / "errors.py").write_text(
        "class CommError(Exception): pass\n"
        "class AuthenticationError(CommError): pass\n"
        "class UsageError(Exception): pass\n"
    )
    (apis / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))

    def install(source):
        (apis / "public.py").write_text(textwrap.dedent(source))

    return install


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[RerunHarness]:
    """Yield a harness and kill whatever its runs leave alive.

    :param Path tmp_path: The test's scratch directory.
    :return Iterator[RerunHarness]: The harness.
    """
    # recovery_helpers imports this module, so the class is imported at call time.
    from tests.recovery_helpers import RerunHarness

    built = RerunHarness(tmp_path)
    try:
        yield built
    finally:
        built.kill_survivors()
        built.release()
