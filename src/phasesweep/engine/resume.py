"""Resume winner and persistent-study top-up preflight."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence

import optuna

import phasesweep.engine.artifacts as artifact_io
import phasesweep.engine.evidence as evidence_ops
import phasesweep.engine.fingerprints as fingerprint_ops
import phasesweep.engine.paths as path_ops
import phasesweep.engine.publication as publication_ops
import phasesweep.engine.study_policy as study_policy_ops
from phasesweep.config.io import load_experiment_bytes
from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.bounds import selection_bounds
from phasesweep.engine.errors import (
    PhaseTimeoutError,
    ResumeBoundsChangedError,
    ResumeWinnerMissingError,
    StudyFingerprintMismatchError,
    WinnerIntegrityError,
    phase_timeout,
)
from phasesweep.engine.optuna import study_named
from phasesweep.engine.paths import _experiment_dir, _parse_trial_dir_name
from phasesweep.engine.publication_validation import ValidatedPublication
from phasesweep.engine.repeats import _check_repeats_axis
from phasesweep.engine.state import Winner, _recorded_identity
from phasesweep.errors import OperatorAction, short_digest
from phasesweep.runtime.json import json_number_map, json_object, json_text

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
    error_mapper: Callable[[str, Exception], Exception] | None = None,
) -> dict[str, Winner]:
    """Validate required ancestors and carried published winners before any phase runs.

    :param Experiment experiment: Experiment whose resume prefix is checked.
    :param str | None from_phase: Validated first phase that this invocation will execute.
    :param float | None run_deadline: Whole-run monotonic deadline, when configured.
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
    :raises ResumeBoundsChangedError: The current bounds require reselecting a skipped winner.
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
        publication = _published_for_resume(experiment)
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
            winners[phase.name] = _accept_skipped_winner(experiment, phase, winners, publication)

        return winners
    except Exception as exc:
        if error_mapper is None:
            raise
        mapped = error_mapper(phase.name, exc)
        if mapped is exc:
            raise
        raise mapped from None


def _published_for_resume(experiment: Experiment) -> ValidatedPublication | None:
    """Resolve the publication a resume builds on, refusing one that does not validate.

    An unusable publication never reads as absent: a pointer, summary, or
    manifest that cannot be read or fails validation is a refusal, so the
    callers' "no winner yet" answers only a tree that published nothing.

    :param Experiment experiment: Experiment being resumed.
    :raises PublicationAccessError: The pointer, summary, or published manifest
        cannot be read as the current user.
    :raises PublicationIntegrityError: The pointer, summary, or published
        manifest is unreadable, malformed, or fails validation.
    :return ValidatedPublication | None: Everything the validation read, or
        ``None`` when nothing was ever published.
    """
    pointer = publication_ops._resolve_publication_pointer(
        experiment,
        raise_on_manifest_error=True,
    )
    publication_ops.raise_for_unusable_publication(
        experiment.experiment, pointer.state, pointer.error, _experiment_dir(experiment)
    )
    return pointer.validated


def bounds_restart(experiment: Experiment, phase_name: str) -> tuple[str | None, str]:
    """Name where to resume after changed bounds refused a skipped winner, and what that does.

    Only a persistent study keeps the trials to reselect from. In memory the phase trains
    again from :func:`phasesweep.engine.artifacts.resume_start`, which still skips the earlier
    phases the resume needs no winner of.

    :param Experiment experiment: The experiment being resumed.
    :param str phase_name: The skipped phase whose winner the changed bounds refused.
    :return tuple[str | None, str]: The phase to resume from, ``None`` for a run with no resume
        point, and a clause saying what that run does.
    """
    if experiment.persistent:
        return phase_name, "to reselect from the phase's recorded trials"
    start = artifact_io.resume_start(experiment, phase_name)
    if start is None:
        return None, "to start every phase again"
    return start, "to run it and the phases after it again"


def _accept_skipped_winner(
    experiment: Experiment,
    phase: Phase,
    winners: Mapping[str, Winner],
    publication: ValidatedPublication | None,
) -> Winner:
    """Load one skipped phase's published winner and prove the resume may build on it.

    :param Experiment experiment: Experiment being resumed.
    :param Phase phase: Skipped phase whose winner is accepted.
    :param Mapping[str, Winner] winners: Winners already accepted for earlier
        phases, which supply ``phase``'s inherited context.
    :param ValidatedPublication | None publication: The publication resolved
        once for the whole resume.
    :raises ResumeWinnerMissingError: The publication holds no winner for the phase.
    :raises WinnerIntegrityError: The winner is incompatible with the current
        partial-result policy.
    :raises StudyFingerprintMismatchError: The winner was produced by a
        different config.
    :raises ResumeBoundsChangedError: The current bounds require reselecting the winner.
    :raises TrialEvidenceMissingError: The winner's source trial evidence is
        missing or changed.
    :return Winner: The accepted winner.
    """
    inherited = {parent: winners[parent] for parent in phase.inherits}
    winner = _load_winner(experiment, phase, inherited, publication=publication)
    assert publication is not None
    if publication.bounds != selection_bounds(experiment.metric, experiment.constraints):
        start, purpose = bounds_restart(experiment, phase.name)
        step = (
            f"Run without --from-phase {purpose}."
            if start is None
            else f"Run with `--from-phase {start}` {purpose}."
        )
        raise ResumeBoundsChangedError(
            f"Skipped phase {phase.name!r} was selected under different metric or constraint bounds.",
            remediation=step,
        )
    evidence_ops._verify_winner_evidence(experiment, phase, winner)
    return winner


def _load_winner(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    *,
    publication: ValidatedPublication | None,
) -> Winner:
    """Load validated winner bytes and check reuse against the current config.

    Recompute the phase fingerprint with the current inherited overrides. A skipped
    winner's recorded environment drift warns; ordinary top-ups refuse that drift.
    Publication validation already checked persisted identities and structure, so
    this function checks only current-config-dependent requirements.

    :param Experiment experiment: Parsed experiment config.
    :param Phase phase: The phase whose winner is being loaded.
    :param dict[str, Winner] inherited_winners: Winners loaded for phases earlier in the chain;
        contribute to the recomputed fingerprint.
    :param ValidatedPublication | None publication: The last-success publication the caller
        resolved with ``raise_on_manifest_error=True``; ``None`` when nothing is published. A
        caller loading several phases resolves it once.
    :raises ResumeWinnerMissingError: The publication holds no winner for the phase.
    :raises WinnerIntegrityError: The winner is incomplete, incompatible with the current
        partial-result policy, or carries a ``repeats`` block that is not the phase's
        configured repeat axis.
    :raises StudyFingerprintMismatchError: The stored fingerprint disagrees with the freshly
        computed one.
    :return Winner: The reconstructed winner for ``phase``.
    """
    if publication is None or phase.name not in publication.winners:
        absent = (
            "no generation has been published."
            if publication is None
            else "The last published generation holds no winner for it."
        )
        start = artifact_io.resume_start(experiment, phase.name)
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
    validated = publication.winners[phase.name]
    data = validated.payload

    current_fp = fingerprint_ops._phase_fingerprint(experiment, phase, inherited_winners)
    stored_fp = data["phase_fingerprint"]
    assert isinstance(stored_fp, str)  # manifest validation admitted only a SHA-256 hex digest
    if stored_fp != current_fp:
        if experiment.persistent and _matches_with_previous_reading(
            experiment, phase, inherited_winners, publication, stored_fp
        ):
            raise StudyFingerprintMismatchError(
                f"Skipped phase {phase.name!r} was selected under different reading settings.",
                action=OperatorAction.FIX_CONFIG,
                remediation=f"Run with `--from-phase {phase.name}` to re-read the phase's kept trials.",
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
                f"If its search_space only gained values, run from `{phase.name}` "
                f"(`--from-phase {phase.name}`)."
                if experiment.persistent
                else f"Restore {produced}, or run {_WITHOUT_FROM_PHASE_IN_MEMORY}."
            ),
        )

    completion = data["completion"]
    assert isinstance(completion, Mapping)  # manifest validation refuses any other shape
    if completion.get("incomplete") is True and not phase.allow_incomplete_on_timeout:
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
        stored_env_digest = json_text(data, "trainer_env_digest")
        _check_repeats_axis(validated.repeats, phase.repeats)
        constraints = json_number_map(data.get("constraints") or {})
        if constraints is None:
            raise TypeError("constraints must map names to numbers")
        gates = data.get("gates") or []
        if not isinstance(gates, list):
            raise TypeError("gates must be a list")
        # Manifest validation proved trial_number, generation_id and attempt_id equal to the
        # parsed winner_source's.
        winner = Winner(
            trial_number=validated.source.trial_number,
            params=json_object(data["params"]),
            effective_overrides=json_object(data["effective_overrides"]),
            metric=validated.metric,
            constraints={k: float(v) for k, v in constraints.items()},
            gates=[json_object(item) for item in gates if isinstance(item, dict)],
            completion=json_object(completion),
            phase_fingerprint=stored_fp,
            study_name=validated.study_name,
            study_outcome_sequence=validated.study_outcome_sequence,
            generation_id=validated.source.generation_id,
            attempt_id=validated.source.attempt_id,
            trial_dir=_parse_trial_dir_name(data["trial_dir"], label="winner trial_dir")[0],
            source=validated.source,
            objective_provenance=json_object(data["objective_provenance"]),
            trainer_input=json_object(data["trainer_input"]),
            trainer_env_digest=stored_env_digest,
            confound=validated.confound.copy(),
            observed=dict(validated.observed),
            repeats=validated.repeats,
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise WinnerIntegrityError(
            f"Winner file {path} is invalid or incomplete for skipped phase {phase.name!r}: {exc}"
        ) from exc
    artifact_io._warn_environment_drift(experiment, phase.name, stored_env_digest)
    return winner


def _matches_with_previous_reading(
    experiment: Experiment,
    phase: Phase,
    inherited_winners: dict[str, Winner],
    publication: ValidatedPublication,
    stored_fingerprint: str,
) -> bool:
    """Test whether restoring the published reading accounts for the whole mismatch.

    :param Experiment experiment: Current experiment supplying training inputs.
    :param Phase phase: Skipped phase whose fingerprint differs.
    :param dict[str, Winner] inherited_winners: Current parent winners.
    :param ValidatedPublication publication: The captured publication supplying the old reading.
    :param str stored_fingerprint: Fingerprint on the published winner.
    :return bool: Whether the previous reading restores the fingerprint.
    """
    path = path_ops._generation_config_snapshot_path(
        path_ops._experiment_dir(experiment), publication.generation_id
    )
    try:
        previous = load_experiment_bytes(publication.config_snapshot, path, config_dir=path.parent)
    except ValueError:
        # The snapshot may support publication inspection without loading as a full config.
        return False
    previous_reader, previous_phase = fingerprint_ops.with_reading_of(experiment, phase, previous)
    return (
        fingerprint_ops._phase_fingerprint(previous_reader, previous_phase, inherited_winners)
        == stored_fingerprint
    )


def _preflight_missing_reached_phase_environments(
    experiment: Experiment,
    existing_studies: Mapping[str, object],
    *,
    from_phase: str | None,
) -> None:
    """Check that each reached phase with no durable study could start its trials.

    A phase absent from an otherwise bound tree has no completed trial to replay, so it must
    be able to launch before this invocation tops up an earlier phase. A run calls this before
    its recovery and its dry run before its study checks, so both refuse it first. Existing
    studies are checked after recovery
    (:func:`phasesweep.engine.study_policy._reached_study_refusals`), which can tell new work
    from an offline-safe no-op.

    :param Experiment experiment: Parsed experiment supplying phase environments.
    :param Mapping[str, object] existing_studies: Durable studies found under the lock, or in the
        dry run's capture.
    :param str | None from_phase: Optional first phase this invocation can execute.
    :raises LaunchEnvironmentError: A missing reached phase has an invalid launch environment, a
        missing trainer directory or a trial program its trainer cannot find; see
        :func:`phasesweep.engine.study_policy._launch_preflight`.
    """
    for _index, phase in experiment.phases_from(from_phase):
        if phase.name not in existing_studies:
            study_policy_ops._launch_preflight(experiment, phase.name, None)


def _reject_fixed_targets_without_study(
    experiment: Experiment,
    *,
    from_phase: str | None,
    existing_studies: Mapping[str, object],
) -> None:
    """Reject a fixed configuration's oversized target before any phase launches.

    A reached phase with no durable study has no failed attempt to replace, so
    it counts zero finished and zero completed trials. Reached phases that do
    have a study were already checked against their trials by the recovery
    preflight (:func:`phasesweep.engine.study_policy._validate_trial_target`).
    Checking the missing ones here keeps a later phase's refusal from arriving
    after an earlier phase has already run.

    :param Experiment experiment: Parsed experiment whose phase chain is scanned
        from ``from_phase`` (or the start) onward.
    :param str | None from_phase: Optional resume point; phases before it are skipped.
    :param Mapping[str, object] existing_studies: Every existing study of each phase, keyed by
        phase name, as returned by :func:`phasesweep.engine.guards._preflight_existing_studies`.
        A phase with any study is left to the check of the study it addresses.
    :raises TrialTargetRefusedError: A reached fixed configuration without a
        study asks for more than one trial; delegated to
        :func:`phasesweep.engine.study_policy._validate_fixed_configuration_target`.
    """
    for _index, phase in experiment.phases_from(from_phase):
        if phase.name not in existing_studies:
            study_policy_ops._validate_fixed_configuration_target(
                phase, finished=0, measured=0, accepted=0
            )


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
