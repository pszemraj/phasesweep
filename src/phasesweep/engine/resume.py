"""Resume winner, replay and continuation decisions, and persistent-study top-up preflight."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import optuna

import phasesweep.engine.artifacts as artifact_io
import phasesweep.engine.evidence as evidence_ops
import phasesweep.engine.fingerprints as fingerprint_ops
import phasesweep.engine.paths as path_ops
import phasesweep.engine.publication as publication_ops
import phasesweep.engine.study_policy as study_policy_ops
from phasesweep.config.composition import winner_overrides
from phasesweep.config.io import load_experiment_bytes
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import draws_discrete_cells, trial_target_refusal
from phasesweep.engine.bounds import selection_bounds
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseTimeoutError,
    ReplayWithoutFeasibleTrialError,
    ResumeSelectionChangedError,
    ResumeWinnerMissingError,
    StudyFingerprintMismatchError,
    StudySchemaMismatchError,
    WinnerIntegrityError,
    phase_timeout,
    target_above_ceiling,
)
from phasesweep.engine.fingerprints import _inherited_override_payload
from phasesweep.engine.optuna import (
    _measured_trial_count,
    _trial_target,
    study_named,
    winning_trial,
)
from phasesweep.engine.publication import ValidatedPublication
from phasesweep.engine.repeats import _check_repeats_axis
from phasesweep.engine.selection import _phase_refusal, select_winner
from phasesweep.engine.state import (
    TRAINER_ENV_ATTR,
    Winner,
    WinnerSource,
    _finished_trials,
    _recorded_identity,
)
from phasesweep.engine.study_policy import (
    _AcceptedPartialDecision,
    _at_accepted_partial_target,
    _load_accepted_partial_decision,
    _PhasePolicyState,
    _standing_abort,
    _validate_trial_target,
)
from phasesweep.errors import REJUDGE_BOUNDS_STEP, OperatorAction, grown_grid_step, short_digest
from phasesweep.runtime.json import JsonObject, json_map

# The only way past a skipped phase's published winner when no study outlives the run.
_WITHOUT_FROM_PHASE_IN_MEMORY = "without --from-phase to start every phase again"


def _run_deadline_refusal(experiment: Experiment, phase_name: str) -> PhaseTimeoutError:
    """Refuse a phase that the whole-run deadline passed before it could start.

    :param Experiment experiment: Experiment whose storage decides the rerun step.
    :param str phase_name: Phase the deadline reached before it started.
    :return PhaseTimeoutError: The routed refusal, for the caller to raise.
    """
    return phase_timeout(
        f"Run wallclock deadline reached before phase {phase_name!r} could start.",
        scope="run",
        experiment=experiment,
    )


def _preflight_skipped_winners(
    experiment: Experiment,
    *,
    from_phase: str | None,
    run_deadline: float | None,
    studies: Mapping[str, Sequence[optuna.Study]] | None,
    error_mapper: Callable[[str, Exception], Exception] | None = None,
) -> dict[str, Winner]:
    """Validate required ancestors and carried published winners before any phase runs.

    :param Experiment experiment: Experiment whose resume prefix is checked.
    :param str | None from_phase: Validated first phase that this invocation will execute.
    :param float | None run_deadline: Whole-run monotonic deadline, when configured.
    :param Mapping[str, Sequence[optuna.Study]] | None studies: Every recorded study of each
        phase, which hold the trials the winners ran; ``None`` from a check that read no ledger,
        which leaves the environment comparison to the run that follows (:func:`_load_winner`).
    :param Callable[[str, Exception], Exception] | None error_mapper: Optional
        frontend adapter receiving the phase whose winner was being checked
        and its refusal. Publication-resolution failures name the first skipped
        phase. Adapted refusals suppress the internal cause; without an adapter
        every exception is re-raised unchanged.
    :return dict[str, Winner]: Compatible required or published winners in declaration order.
    :raises TimeoutError: The whole-run wallclock deadline expired before a
        skipped phase could be validated.
    :raises ResumeWinnerMissingError: A required skipped phase has no persisted ``winner.yaml``.
    :raises WinnerIntegrityError: A skipped phase's persisted winner is invalid
        or incomplete.
    :raises StudyFingerprintMismatchError: A skipped phase's winner fingerprint
        disagrees with the current config.
    :raises ResumeSelectionChangedError: The current bounds, ``repeats.reduce`` or reading
        settings require reselecting a skipped winner.
    :raises TrialEvidenceMissingError: A skipped winner's source trial evidence
        is missing or changed.
    :raises PublicationAccessError: The recorded publication cannot be read as
        the current user.
    :raises PublicationIntegrityError: The recorded publication is unreadable,
        malformed, or fails validation.
    """
    if from_phase is None:
        return {}

    required = {phase.name for _index, phase in experiment.phases_from(from_phase)}
    # One validated immutable generation supplies every skipped winner. The
    # engine holds _experiment_lock; the MCP gate retains the same publication
    # snapshot while checking skipped winners before spawning its runner.
    phase = experiment.phases[0]
    try:
        publication = publication_ops.usable_publication(experiment)
        if publication is not None:
            required.update(publication.winners)
        for candidate in reversed(experiment.phases):
            if candidate.name in required:
                required.update(candidate.inherits)
        winners: dict[str, Winner] = {}
        for phase in experiment.phases:
            if run_deadline is not None and time.monotonic() >= run_deadline:
                raise _run_deadline_refusal(experiment, phase.name)
            if phase.name == from_phase:
                break
            if phase.name not in required:
                continue
            winners[phase.name] = _load_winner(
                experiment, phase, winners, publication=publication, studies=studies
            )

        return winners
    except Exception as exc:
        if error_mapper is None:
            raise
        mapped = error_mapper(phase.name, exc)
        if mapped is exc:
            raise
        raise mapped from None


def resume_start(experiment: Experiment, phase_name: str) -> str | None:
    """Name the phase to resume from after a resume refused a skipped phase's winner.

    :param Experiment experiment: The experiment being resumed.
    :param str phase_name: The skipped phase whose winner was refused.
    :return str | None: That phase, or ``None`` when it is the first phase, where a run with
        no resume point is the same step.
    """
    return None if phase_name == experiment.phases[0].name else phase_name


def selection_restart(experiment: Experiment, phase_name: str) -> tuple[str | None, str]:
    """Name where to resume after a changed selection input refused a skipped winner, and what that does.

    :param Experiment experiment: The experiment being resumed.
    :param str phase_name: The skipped phase whose winner the change refused.
    :return tuple[str | None, str]: The phase to resume from, ``None`` for a run with no resume
        point, and a clause saying what that run does.
    """
    if experiment.persistent:
        return phase_name, "to reselect from the phase's recorded trials"
    start = resume_start(experiment, phase_name)
    if start is None:
        return None, "to start every phase again"
    return start, "to run it and the phases after it again"


def _load_winner(
    experiment: Experiment,
    phase: Phase,
    winners: Mapping[str, Winner],
    *,
    publication: ValidatedPublication | None,
    studies: Mapping[str, Sequence[optuna.Study]] | None,
) -> Winner:
    """Load one skipped phase's published winner and prove the resume may build on it.

    The winner's environment is compared through the mapping its trial recorded, as a replayed
    winner's is, so a name the config now passes through draws no warning. A check that read no
    ledger leaves the warning to the run after it, which repeats this check with its studies.

    :param Experiment experiment: Experiment being resumed.
    :param Phase phase: Skipped phase whose winner is loaded.
    :param Mapping[str, Winner] winners: Winners already accepted for earlier phases, which
        supply ``phase``'s inherited values.
    :param ValidatedPublication | None publication: The last-success publication, resolved once
        for the whole resume; ``None`` when nothing is published.
    :param Mapping[str, Sequence[optuna.Study]] | None studies: Every recorded study of each
        phase, or ``None`` from a check that read no ledger and warns about nothing.
    :raises ResumeWinnerMissingError: The publication holds no winner for the phase.
    :raises WinnerIntegrityError: The winner is incomplete, incompatible with the current
        partial-result policy, or carries a ``repeats`` block that is not the phase's axis.
    :raises StudyFingerprintMismatchError: The winner was produced by a different config.
    :raises ResumeSelectionChangedError: The current bounds, ``repeats.reduce`` or reading
        settings require reselecting the winner.
    :raises TrialEvidenceMissingError: The winner's source trial evidence is missing or changed.
    :return Winner: The accepted winner; a copy fingerprinted in the current trainer directory
        when it was accepted in the recorded one that moved.
    """
    inherited_winners = {parent: winners[parent] for parent in phase.inherits}
    if publication is None or phase.name not in publication.winners:
        absent = (
            "no generation has been published."
            if publication is None
            else "The last published generation holds no winner for it."
        )
        start = resume_start(experiment, phase.name)
        if start is not None:
            step = f"Run with `--from-phase {start}` so the phase missing its winner runs first."
        elif experiment.persistent:
            step = "Run without --from-phase so the earlier phases run first."
        else:
            step = f"Run {_WITHOUT_FROM_PHASE_IN_MEMORY}."
        raise ResumeWinnerMissingError(
            f"Winner file missing for phase {phase.name!r}: {absent}", remediation=step
        )
    path = path_ops._generation_winner_path(experiment, publication.generation_id, phase.name)
    winner = publication.winners[phase.name]

    current_fp = fingerprint_ops._phase_fingerprint(experiment, phase, inherited_winners)
    # The fingerprint the winner carries into this run's generation, whose snapshot names the
    # current trainer directory.
    carried_fp = current_fp
    stored_fp, stored_env_digest = winner.phase_fingerprint, winner.trainer_env_digest
    assert stored_fp is not None and stored_env_digest is not None, "publication decoding sets both"
    previous: Experiment | None = None
    recorded_root: str | None = None
    if stored_fp != current_fp:
        # A snapshot that no longer loads as a config says nothing about the mismatch.
        snapshot_path = path_ops._generation_config_snapshot_path(
            path_ops._experiment_dir(experiment), publication.generation_id
        )
        with contextlib.suppress(ValueError):
            snapshot = load_experiment_bytes(
                publication.config_snapshot,
                snapshot_path,
                config_dir=fingerprint_ops.project_directory(experiment),
            )
            # The root the snapshot's own run used anchors its relative trainer directory.
            recorded_root = path_ops._artifact_root_identity(snapshot)
            previous = snapshot.model_copy(update={"workdir": experiment.workdir})
    judge = experiment
    if previous is not None:
        # The winner is judged in the trainer directory it ran in when that one moved since,
        # named as today's layout or the generation's own names it, whichever it recorded.
        recorded_directory = fingerprint_ops._execution_identity(previous)["cwd"]
        judge = fingerprint_ops.judged_as_recorded(experiment, recorded_directory, recorded_root)
        current_fp = fingerprint_ops.fingerprint_as_recorded(
            judge,
            recorded_root,
            stored_fp,
            lambda config: fingerprint_ops._phase_fingerprint(config, phase, inherited_winners),
        )
    if stored_fp != current_fp:
        reading_changed = False
        if previous is not None and experiment.persistent:
            # A persistent study can re-read its trials when restoring the published reading
            # accounts for the whole mismatch.
            reader, read_phase = fingerprint_ops.with_reading_of(judge, phase, previous)
            reading_changed = (
                fingerprint_ops.fingerprint_as_recorded(
                    reader,
                    recorded_root,
                    stored_fp,
                    lambda config: fingerprint_ops._phase_fingerprint(
                        config, read_phase, inherited_winners
                    ),
                )
                == stored_fp
            )
        if reading_changed:
            raise ResumeSelectionChangedError(
                f"Skipped phase {phase.name!r} was selected under different reading settings.",
                remediation=f"Run with `--from-phase {phase.name}` to re-read the phase's kept trials.",
                changed=("different reading settings",),
            )
        # A winner file records only the hash, so the refusal can name no changed key. MCP shows
        # the step without the message, so the step names the winner it means.
        produced = f"the config that produced the winner of `{phase.name}`"
        raise StudyFingerprintMismatchError(
            f"Winner file {path} was produced by a different config (stored fingerprint "
            f"{short_digest(stored_fp)} != current {short_digest(current_fp)}).",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                f"{fingerprint_ops.restore_or_rename_step(phase, recorded=produced)} "
                "If its search_space only gained values or an `env` name moved to "
                f"`execution.passthrough_env`, run from `{phase.name}` "
                f"(`--from-phase {phase.name}`)."
                if experiment.persistent
                else f"Restore {produced}, or run {_WITHOUT_FROM_PHASE_IN_MEMORY}."
            ),
        )

    if winner.completion.get("incomplete") is True and not phase.allow_incomplete_on_timeout:
        # Without the opt-in, running the phase continues the work its deadline left
        # (study_policy._at_accepted_partial_target), so that step leads.
        finish = (
            "finish its interrupted trials" if experiment.persistent else "run it again in full"
        )
        raise WinnerIntegrityError(
            f"Winner file {path} records an incomplete result for skipped phase {phase.name!r}.",
            action=OperatorAction.FIX_CONFIG,
            remediation=(
                f"Run from `{phase.name}` (`--from-phase {phase.name}`) to {finish}, or set "
                "allow_incomplete_on_timeout: true to use the incomplete result."
            ),
        )

    try:
        _check_repeats_axis(winner.repeats, phase.repeats, ranking=False)
    except ValueError as exc:
        raise WinnerIntegrityError(
            f"Winner file {path} is invalid or incomplete for skipped phase {phase.name!r}: {exc}"
        ) from exc
    if studies is not None:
        # A skipped winner's environment drift only warns; ordinary top-ups refuse it.
        study = study_named(studies.get(phase.name, ()), winner.study_name)
        trial = winning_trial(
            () if study is None else study.get_trials(deepcopy=False),
            winner.trial_number,
            winner.attempt_id,
        )
        artifact_io._warn_environment_drift(
            experiment,
            phase.name,
            stored_env_digest,
            None if trial is None else json_map(trial.user_attrs.get(TRAINER_ENV_ATTR), str),
        )
    # Bounds and the reducer only rank finished trials, so a change to either reselects. Each
    # clause holds only config literals, because MCP states it to the agent as the CLI does.
    changed = []
    if publication.bounds != selection_bounds(experiment.metric, experiment.constraints):
        changed.append("different metric or constraint bounds")
    if winner.repeats is not None and phase.repeats is not None:
        recorded, configured = winner.repeats["reduce"], phase.repeats.reduce
        if recorded != configured:
            changed.append(f"repeats.reduce {recorded!r}, not the configured {configured!r}")
    if changed:
        start, purpose = selection_restart(experiment, phase.name)
        step = (
            f"Run without --from-phase {purpose}."
            if start is None
            else f"Run with `--from-phase {start}` {purpose}."
        )
        raise ResumeSelectionChangedError(
            f"Skipped phase {phase.name!r} was selected under {' and '.join(changed)}.",
            remediation=step,
            changed=tuple(changed),
        )
    evidence_ops._verify_winner_evidence(experiment, phase, winner)
    if stored_fp != carried_fp:
        # Accepted in the trainer directory it moved from. A later resume judges the winner in
        # the directory named by the snapshot of the generation it is carried into, the current
        # one, so it carries that directory's fingerprint, as the studies record the move. Only
        # the run that publishes writes this copy; a check before it discards it.
        return replace(winner, phase_fingerprint=carried_fp)
    return winner


def _preflight_missing_reached_phase_environments(
    experiment: Experiment,
    existing_studies: Mapping[str, Sequence[optuna.Study]],
    *,
    from_phase: str | None,
) -> None:
    """Check new phases before recovery unless a parent winner could fill the entire target.

    When ``execution.inherit_env`` lists PATH, so the other phases recorded the one the shell
    supplied, and theirs has the missing program, the first refusal offers that recorded
    environment as the remedy.

    :param Experiment experiment: Parsed experiment supplying phase environments.
    :param Mapping[str, Sequence[optuna.Study]] existing_studies: Durable studies found under
        the lock, or in the dry run's capture.
    :param str | None from_phase: Optional first phase this invocation can execute.
    :raises LaunchEnvironmentError: A missing reached phase has an invalid launch environment, a
        missing trainer directory or a trial program its trainer cannot find; see
        :func:`phasesweep.engine.study_policy._launch_preflight`.
    """
    recorded = [study for studies in existing_studies.values() for study in studies]
    for _index, phase in experiment.phases_from(from_phase):
        if phase.name in existing_studies:
            continue
        # A parent can supply at most one configuration. The phase checks any remaining
        # launches once recovery and parent selection settle which draws it can take.
        if recorded and phase.inherits and draws_discrete_cells(phase):
            members = 1 if phase.repeats is None else len(phase.repeats.values)
            if _trial_target(phase, ()) == members:
                continue
        study_policy_ops._launch_preflight(
            experiment, phase.name, None, later=(), recorded=recorded
        )


def _reject_fixed_targets_without_study(
    experiment: Experiment,
    *,
    from_phase: str | None,
    existing_studies: Mapping[str, object],
) -> None:
    """Reject the oversized fixed-configuration target of each reached phase with no study, before any phase launches.

    :param Experiment experiment: Parsed experiment whose phase chain is scanned
        from ``from_phase`` (or the start) onward.
    :param str | None from_phase: Optional resume point; phases before it are skipped.
    :param Mapping[str, object] existing_studies: Every existing study of each phase, keyed by
        phase name, as returned by :func:`phasesweep.engine.guards._preflight_existing_studies`.
        A phase with any study is left to the check of the study it addresses.
    :raises TrialTargetRefusedError: A reached fixed configuration without a
        study asks for more than one trial.
    """
    for _index, phase in experiment.phases_from(from_phase):
        if phase.name not in existing_studies:
            refusal = trial_target_refusal(phase, finished=0, measured=0, floor=0)
            if refusal is not None:
                raise target_above_ceiling(refusal, phase.name)


def _preflight_reached_fingerprint(
    experiment: Experiment,
    *,
    from_phase: str | None,
    preloaded_winners: dict[str, Winner],
    existing_studies: Mapping[str, Sequence[optuna.Study]],
) -> None:
    """Verify the first reached study before any phase runs.

    :param Experiment experiment: Parsed experiment whose first reached phase
        (``from_phase``, or the first declared phase) is checked.
    :param str | None from_phase: Optional resume point identifying the first
        phase that will actually execute.
    :param dict[str, Winner] preloaded_winners: Validated skipped-phase winners,
        used to resolve the reached phase's inherited values and so its study.
    :param Mapping[str, Sequence[optuna.Study]] existing_studies: Every existing study of each
        phase, keyed by phase name; a no-op if the reached phase addresses none yet, or one that
        records no identity, which the phase's run stamps before it adopts kept attempts
        (:mod:`phasesweep.engine.reread`).
    :raises StudyFingerprintMismatchError: The reached study's stored
        fingerprint does not match the current config.
    """
    phase = experiment.phases[0]
    if from_phase is not None:
        phase = experiment.phase(from_phase)
    inherited = {name: preloaded_winners[name] for name in phase.inherits}
    study = study_named(
        existing_studies.get(phase.name, ()),
        fingerprint_ops.phase_study_name(
            experiment, phase, fingerprint_ops._inherited_override_payload(phase, inherited)
        ),
    )
    if study is None or _recorded_identity(study) is None:
        return
    fingerprint_ops._verify_fingerprint(study, experiment, phase, inherited)


def _winner_completion(
    *,
    requested_trials: int,
    finished_trials: int,
    measured_trials: int,
    incomplete: bool,
    reason: str | None,
    timeout_scope: str | None,
) -> JsonObject:
    """Build the completion metadata a phase's winner persists.

    :param int requested_trials: Trial target the phase was configured to reach.
    :param int finished_trials: Finished trial count backing this completion.
    :param int measured_trials: Finished trials that measured their values, feasible or not.
    :param bool incomplete: Whether the phase stopped short of its trial target.
    :param str | None reason: Why the phase is incomplete, or ``None`` when complete.
    :param str | None timeout_scope: Timeout guard that stopped the phase, or ``None``.
    :return JsonObject: Completion metadata in the shape ``Winner.completion`` expects.
    """
    return {
        "requested_trials": requested_trials,
        "finished_trials": finished_trials,
        "measured_trials": measured_trials,
        "incomplete": incomplete,
        "reason": reason,
        "timeout_scope": timeout_scope,
    }


def _select_phase_winner(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    study: optuna.Study,
    *,
    phase_fingerprint: str,
    completion: JsonObject,
    study_outcome_sequence: int,
    deadline_scope: str | None,
    verify_evidence: bool = True,
) -> Winner:
    """Select the phase winner and preserve its execution identity.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: Phase whose winner is selected.
    :param dict[str, Winner] inherited_winners: Winners from earlier phases in the chain.
    :param optuna.Study study: Study whose completed trials supply the winner.
    :param str phase_fingerprint: Verified semantic fingerprint for the phase.
    :param JsonObject completion: Completion metadata persisted with the winner.
    :param int study_outcome_sequence: Last durable outcome sequence that stood at selection.
    :param str | None deadline_scope: The deadline that cut the phase short, if one did.
    :param bool verify_evidence: Whether this is the run's own selection, which verifies the winner's evidence and environment and reports its advisories, rather than a preview's or a read's.
    :raises NoFeasibleTrialError: No trial is complete, feasible and inside the metric's bounds.
    :raises PhaseTimeoutError: No trial is feasible and ``deadline_scope`` is set.
    :raises TrialEvidenceMissingError: The selected trial's evidence is missing or altered.
    :return Winner: The selected winner with composed overrides and source identity.
    """
    try:
        winner = select_winner(
            study,
            experiment,
            phase_name=phase.name,
            inherited=inherited_winners,
            emit_advisories=verify_evidence,
            verify_evidence=verify_evidence,
        )
    except NoFeasibleTrialError as exc:
        if deadline_scope is None:
            raise
        raise phase_timeout(
            f"Phase {phase.name!r} hit its {deadline_scope} deadline before any trial completed "
            "inside the metric bounds and constraints; no winner can be selected.",
            scope=deadline_scope,
            experiment=experiment,
        ) from exc
    winner.effective_overrides = winner_overrides(
        phase,
        _inherited_override_payload(phase, inherited_winners),
        phase.fixed_overrides,
        winner.params,
    )
    winner.completion = completion
    winner.phase_fingerprint = phase_fingerprint
    winner.study_name = study.study_name
    winner.study_outcome_sequence = study_outcome_sequence
    assert winner.generation_id is not None and winner.attempt_id is not None
    winner.source = WinnerSource(
        kind="phase_trial",
        phase=phase.name,
        trial_number=winner.trial_number,
        generation_id=winner.generation_id,
        attempt_id=winner.attempt_id,
    )
    return winner


@dataclass(frozen=True)
class _PhaseResume:
    """A live phase's durable state, validated before it may launch new work."""

    policy_state: _PhasePolicyState
    phase_fingerprint: str
    partial_decision: _AcceptedPartialDecision | None
    recovery_abort: JsonObject | None


def _judge_recorded_phase(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    study: optuna.Study,
    *,
    policy_state: _PhasePolicyState,
    phase_fingerprint: str,
    verify_evidence: bool,
) -> _PhaseResume | Winner:
    """Apply the trial-target, partial-decision and abort rules to a phase's recorded study.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase being judged.
    :param dict[str, Winner] inherited_winners: Winners for phases earlier in the chain.
    :param optuna.Study study: The phase's study, live or a read-only snapshot.
    :param _PhasePolicyState policy_state: The study's replayed failure-policy state.
    :param str phase_fingerprint: Fingerprint carried on a replayed winner.
    :param bool verify_evidence: Whether this is the run's own judgement, which re-proves a replayed winner's evidence and reports its advisories, rather than a preview's.
    :raises TrialTargetRefusedError: ``phase.n_trials`` is below what the study's records allow.
    :raises PhaseAbortRefusedError: A recorded abort or failure streak still stops the phase.
    :raises TimeoutError: An accepted partial-timeout decision replays with no feasible trial.
    :raises StudySchemaMismatchError: Durable phase state contradicts the study's trials.
    :raises TrialEvidenceMissingError: A replayed winner's evidence is missing or altered.
    :return _PhaseResume | Winner: The validated state, or the replayed partial-timeout winner.
    """
    _validate_trial_target(study, phase, experiment)
    partial_decision = _load_accepted_partial_decision(study)
    if _at_accepted_partial_target(partial_decision, phase):
        trials = study.get_trials(deepcopy=False)
        if (
            policy_state.max_sequence != partial_decision.outcome_sequence
            or len(_finished_trials(trials)) != partial_decision.finished_trials
            or _measured_trial_count(trials) != partial_decision.measured_trials
        ):
            raise StudySchemaMismatchError(
                f"Study {study.study_name!r} changed after its accepted partial-timeout "
                "decision was committed."
            )
        return _select_phase_winner(
            experiment,
            phase,
            inherited_winners,
            study,
            phase_fingerprint=phase_fingerprint,
            completion=_winner_completion(
                requested_trials=partial_decision.trial_target,
                finished_trials=partial_decision.finished_trials,
                measured_trials=partial_decision.measured_trials,
                incomplete=True,
                reason="timeout",
                timeout_scope=partial_decision.timeout_scope,
            ),
            study_outcome_sequence=policy_state.max_sequence,
            deadline_scope=partial_decision.timeout_scope,
            verify_evidence=verify_evidence,
        )
    refusal = _phase_refusal(experiment, phase, study, policy_state)
    if refusal is not None:
        raise refusal
    return _PhaseResume(
        policy_state=policy_state,
        phase_fingerprint=phase_fingerprint,
        partial_decision=partial_decision,
        recovery_abort=_standing_abort(phase, study, policy_state)[0],
    )


def _replay_met_target(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    study: optuna.Study,
    resume: _PhaseResume,
    *,
    verify_evidence: bool,
) -> Winner:
    """Select the winner of a phase whose trial target is already met, launching nothing.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase whose recorded trials meet its target.
    :param dict[str, Winner] inherited_winners: Winners from earlier phases in the chain.
    :param optuna.Study study: The phase's study, live or a read-only snapshot.
    :param _PhaseResume resume: The phase's validated durable state.
    :param bool verify_evidence: Whether this is the run's own replay, which re-proves the winner's evidence and reports its advisories like a fresh selection, rather than a preview's.
    :raises StudySchemaMismatchError: An abort recovery target was accepted with no slots left.
    :raises ReplayWithoutFeasibleTrialError: No recorded trial is complete, feasible and in bounds.
    :raises TrialEvidenceMissingError: The selected winner's evidence is missing or altered.
    :return Winner: The winner the recorded trials select.
    """
    if resume.recovery_abort is not None:
        raise StudySchemaMismatchError(
            f"Phase {phase.name!r} accepted an abort recovery target but has no "
            "remaining trial slots."
        )
    trials = study.get_trials(deepcopy=False)
    try:
        return _select_phase_winner(
            experiment,
            phase,
            inherited_winners,
            study,
            phase_fingerprint=resume.phase_fingerprint,
            completion=_winner_completion(
                requested_trials=phase.n_trials,
                finished_trials=len(_finished_trials(trials)),
                measured_trials=_measured_trial_count(trials),
                incomplete=False,
                reason=None,
                timeout_scope=None,
            ),
            study_outcome_sequence=resume.policy_state.max_sequence,
            deadline_scope=None,
            verify_evidence=verify_evidence,
        )
    except NoFeasibleTrialError as exc:
        raise ReplayWithoutFeasibleTrialError(
            f"Phase {phase.name!r} launched no trial: its recorded trials already meet "
            f"n_trials={phase.n_trials}. {exc}",
            action=exc.action,
            remediation=(
                f"{REJUDGE_BOUNDS_STEP} To try other configurations, "
                f"{grown_grid_step(f'phases[{phase.name}].n_trials')}."
                if exc.exhausted_target == "grid"
                else exc.remediation
            ),
            phase=phase.name,
            exhausted_target=exc.exhausted_target,
            raised_n_trials=exc.raised_n_trials,
        ) from exc
