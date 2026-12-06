"""Status notices for a phase whose next run settles something without training it again."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine.errors import TrialEvidenceMissingError
from phasesweep.engine.evidence import _selection_evidence
from phasesweep.engine.fingerprints import (
    READING_KEY,
    _changed_payload_keys,
    _recorded_inheritance,
    format_changed_keys,
    phase_study_name,
    reading_settings,
)
from phasesweep.engine.optuna import study_named
from phasesweep.engine.reread import plan_adoption
from phasesweep.engine.state import _recorded_identity
from phasesweep.runtime.terminal import plural


@dataclass(frozen=True)
class PendingNotice:
    """A status notice that a run settles: its diagnosis, its ``fix:`` step, and what it waits on."""

    message: str
    remediation: str
    #: Parents whose next winner the phase waits for.
    parents: tuple[str, ...]

    def __str__(self) -> str:
        """Return the diagnosis, as a refusal's text reads.

        :return str: :attr:`message`.
        """
        return self.message


@dataclass(frozen=True)
class PendingRereadNotice(PendingNotice):
    """A phase not started under the current reading settings, which a run re-reads, not retrains."""

    #: The value-free sentence the status payload carries (:func:`_pending_notice`).
    statement: str
    #: Finished trials the next run re-reads or keeps as recorded, retraining none.
    finished_trials: int


def _pending_notice(
    rereads: int,
    changes: Sequence[tuple[str, object, object]],
    phase: str,
    unsettled: Sequence[str],
) -> PendingRereadNotice:
    """Build both texts of a :class:`PendingRereadNotice` from one description of the re-read.

    :param int rereads: Finished trials the next run re-reads or keeps as recorded.
    :param Sequence[tuple[str, object, object]] changes: Each changed reading setting, with its
        recorded and current value.
    :param str phase: The phase's name.
    :param Sequence[str] unsettled: Parents whose winner the next run selects again first.
    :return PendingRereadNotice: The notice, with its :attr:`PendingRereadNotice.statement`.
    """
    opening = f"Phase {phase!r} has not started under the current reading settings"
    trials = plural(rereads, "finished trial")
    settings = ", ".join(path for path, _old, _new in changes) or "reading settings"
    if unsettled:
        names = " and ".join(repr(name) for name in unsettled)
        keeps = "keeps its winner" if len(unsettled) == 1 else "keep their winners"
        remediation = (
            f"Run the same configuration. If {names} {keeps}, this phase reuses {trials} "
            "without retraining them. Different inherited values select a different study."
        )
        statement = (
            f"{opening} ({settings} changed); the next run reuses {trials} "
            f"if {names} {keeps}. Different inherited values select a different study."
        )
    else:
        remediation = (
            f"Run the same configuration to reuse {trials} without retraining those trials."
        )
        statement = (
            f"{opening} ({settings} changed); the next run reuses {trials} without retraining them."
        )
    return PendingRereadNotice(
        message=f"{opening} ({format_changed_keys(changes) or 'reading settings'}).",
        remediation=remediation,
        statement=statement,
        finished_trials=rereads,
        parents=tuple(unsettled),
    )


def pending_reread(
    experiment: Experiment,
    phase: Phase,
    study_name: str,
    studies: Sequence[optuna.Study],
    *,
    unsettled: Sequence[str] = (),
) -> PendingRereadNotice | TrialEvidenceMissingError | None:
    """Say that a phase's addressed study holds no rows yet and would re-read kept attempts.

    :param Experiment experiment: Current config.
    :param Phase phase: The phase.
    :param str study_name: The study it addresses (:func:`phase_study_name`).
    :param Sequence[optuna.Study] studies: Every study of the phase, oldest first.
    :param Sequence[str] unsettled: Parents whose winner the next run selects again first,
        defaults to none.
    :raises StudyFingerprintMismatchError: A study with these inherited values has another
        training identity (:func:`phasesweep.engine.reread.adoption_identity`).
    :return PendingRereadNotice | TrialEvidenceMissingError | None: The notice, the run's refusal
        when the recorded winner's evidence is gone or changed, or ``None`` when nothing re-reads.
    """
    addressed = study_named(studies, study_name)
    if addressed is not None and addressed.get_trials(deepcopy=False):
        return None
    for study in reversed(studies):
        record = _recorded_identity(study)
        if study is addressed or record is None:
            continue
        inherited = _recorded_inheritance(record)
        if phase_study_name(experiment, phase, inherited) != study_name:
            continue
        plan = plan_adoption(
            experiment, phase, inherited, addressed, studies, study_name=study_name
        )
        if plan is None or not plan.adoption.total:
            return None
        if not plan.adoption.rereads and not unsettled:
            # Every score is recorded, so the run selects from the carried rows and refuses as
            # ``run --dry-run`` does when the winner's evidence is gone or changed.
            try:
                _selection_evidence(experiment, phase, plan.failed)
            except TrialEvidenceMissingError as exc:
                return exc
        recorded = record["payload"].get(READING_KEY)
        changes = _changed_payload_keys(
            recorded if isinstance(recorded, dict) else {}, reading_settings(experiment, phase)
        )
        return _pending_notice(
            plan.adoption.rereads + plan.adoption.carried, tuple(changes), phase.name, unsettled
        )
    return None
