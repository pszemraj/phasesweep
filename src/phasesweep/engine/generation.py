"""Experiment generation claims, lifecycle records, and publication writes."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import uuid4

import yaml

import phasesweep.engine.artifacts as artifact_io
import phasesweep.engine.paths as path_ops
import phasesweep.engine.provenance as provenance_ops
import phasesweep.engine.publication as publication_ops
from phasesweep._metadata import __version__
from phasesweep.config.common import VisibleParamsPolicy
from phasesweep.config.models import Experiment, _metric_semantics_payload
from phasesweep.engine.code_state import CodeStateReader
from phasesweep.engine.errors import (
    PublicationCommitError,
    PublicationIntegrityError,
    RunRequestError,
)
from phasesweep.engine.fingerprints import _recorded_config_matches
from phasesweep.engine.state import PhaseCounts, Winner
from phasesweep.formats import PUBLICATION_POINTER_SCHEMA_VERSION
from phasesweep.runtime.files import atomic_create_text
from phasesweep.runtime.shutdown import absorb_shutdown_signals, signal_name

if TYPE_CHECKING:
    from phasesweep.engine.run import PublicationHook

log = logging.getLogger(__name__)


class InvocationGeneration:
    """One invocation's generation: an id from the start, a namespace only once work needs it.

    Winners saved before :meth:`claim` are held in memory and written by it, so an invocation
    that launches and publishes nothing leaves no generation.
    """

    def __init__(
        self,
        experiment: Experiment,
        *,
        requested_id: str | None,
        from_phase: str | None,
        config_file: Path | None,
        visible_params_at_launch: VisibleParamsPolicy | None = None,
    ) -> None:
        """Hold an unclaimed generation.

        :param Experiment experiment: Experiment the generation belongs to.
        :param str | None requested_id: Caller-supplied generation id, or ``None`` to mint one.
        :param str | None from_phase: Resume point recorded on the lifecycle state.
        :param Path | None config_file: The sweep config the run was launched from, left out of
            the trainer code state, or ``None``.
        :param VisibleParamsPolicy | None visible_params_at_launch: MCP launch policy, or
            ``None`` for an invocation without one.
        :raises RunRequestError: ``requested_id`` already names a generation.
        """
        if (
            requested_id is not None
            and path_ops._generation_dir(
                path_ops._experiment_dir(experiment), requested_id
            ).exists()
        ):
            raise RunRequestError(f"Generation id {requested_id!r} already exists.")
        self.experiment = experiment
        self.generation_id = uuid4().hex if requested_id is None else requested_id
        self.claimed = False
        self.replayed_generation_id: str | None = None
        #: Whether the invocation claimed its generation only to publish, launching no trial.
        self.published_without_launch = False
        #: Trial counts of each phase this invocation ran, recorded as the phase ends.
        self.phase_counts: dict[str, PhaseCounts] = {}
        #: Reads the trainer's code state at each trial launch.
        self.code_state = CodeStateReader(experiment, config_file)
        self._caller_owned_id = requested_id is not None
        self._from_phase = from_phase
        self._visible_params_at_launch = visible_params_at_launch
        self._pending_winners: dict[str, Winner] = {}

    def claim(self) -> str:
        """Create the namespace, its provenance and running state, and held winners, once.

        :return str: The generation id.
        :raises OSError: The namespace already exists, or it, its provenance, its
            running state or a held winner could not be written.
        """
        if not self.claimed:
            artifact_root = path_ops._experiment_dir(self.experiment)
            path_ops._generations_dir(artifact_root).mkdir(parents=True, exist_ok=True)
            path_ops._generation_dir(artifact_root, self.generation_id).mkdir()
            provenance_ops._write_generation_provenance(
                self.experiment,
                self.generation_id,
                caller_owned_id=self._caller_owned_id,
                visible_params_at_launch=self._visible_params_at_launch,
            )
            self.claimed = True
            _write_generation_state(
                self.experiment,
                generation_id=self.generation_id,
                state="running",
                from_phase=self._from_phase,
                publish_current=True,
            )
            for phase_name, winner in self._pending_winners.items():
                artifact_io._save_winner(
                    self.experiment, phase_name, winner, generation_id=self.generation_id
                )
            self._pending_winners.clear()
        return self.generation_id

    def replay(self, published_id: str) -> None:
        """Make the verified publication current after a replay of all its winners.

        :param str published_id: Matching publication from :func:`_publication_holds`.
        """
        current = artifact_io.read_yaml_or_none(path_ops._generation_path(self.experiment))
        if not (
            isinstance(current, dict)
            and current.get("generation_id") == published_id
            and current.get("state") == "published"
        ):
            # The lifecycle record can be missing after a crash that followed the pointer commit.
            record = artifact_io.read_yaml_or_none(
                path_ops._generation_record_path(self.experiment, published_id)
            )
            from_phase = record.get("from_phase") if isinstance(record, dict) else None
            _write_generation_state(
                self.experiment,
                generation_id=published_id,
                state="published",
                from_phase=from_phase if isinstance(from_phase, str) else None,
                publish_current=True,
                write_record=False,
            )
        self.replayed_generation_id = published_id

    def save_winner(self, phase_name: str, winner: Winner) -> None:
        """Write a phase winner into the claimed namespace, or hold it until the claim.

        :param str phase_name: Phase the winner belongs to.
        :param Winner winner: The phase's winner.
        """
        if self.claimed:
            artifact_io._save_winner(
                self.experiment, phase_name, winner, generation_id=self.generation_id
            )
        else:
            self._pending_winners[phase_name] = winner

    def record_failure(self, error_class: str) -> None:
        """Record a claimed generation as failed unless its terminal record already exists.

        :param str error_class: Class name of the error that ended the invocation.
        """
        if (
            not self.claimed
            or path_ops._generation_record_path(self.experiment, self.generation_id).is_file()
        ):
            return
        # The run reports its own error, which a failed write must not replace.
        with suppress(BaseException):
            _write_generation_state(
                self.experiment,
                generation_id=self.generation_id,
                state="failed",
                from_phase=self._from_phase,
                publish_current=True,
                error_class=error_class,
            )


def _publication_holds(experiment: Experiment, winners: Mapping[str, Winner]) -> str | None:
    """Return the published generation that already holds these winners under this config.

    :param Experiment experiment: Experiment whose last-success pointer is resolved.
    :param Mapping[str, Winner] winners: Winners an invocation would publish.
    :return str | None: The published generation id when its publication validates, its
        recorded fingerprint, metric semantics and phase comments match ``experiment`` and its
        winner files hold exactly these phases with these payloads, else ``None``.
    """
    validated = publication_ops._resolve_publication_pointer(experiment).validated
    if validated is None or set(validated.winners) != set(winners):
        return None
    phase_count = len(validated.phase_plan)
    if not _recorded_config_matches(
        experiment, validated.summary.get("config_fingerprint"), phase_count=phase_count
    ):
        return None
    # The fingerprint leaves out the metric name and phase comments, and a decoded winner
    # carries neither, so the labels this run would write are compared with the recorded ones.
    planned = tuple(
        publication_ops.PlannedPhase(phase.name, phase.comment)
        for phase in experiment.phases[:phase_count]
    )
    if (
        validated.metric != _metric_semantics_payload(experiment.metric)
        or validated.phase_plan != planned
    ):
        return None
    for phase_name, winner in winners.items():
        proposed = artifact_io._winner_payload(experiment, phase_name, winner)
        published = artifact_io._winner_payload(
            experiment, phase_name, validated.winners[phase_name]
        )
        # A Python config may supply CLI overrides as tuples; winner.yaml reads them as lists.
        if yaml.safe_load(yaml.safe_dump(proposed)) != published:
            return None
    return validated.generation_id


_TERMINAL_GENERATION_STATES = frozenset({"published", "publication_failed", "failed"})


def _finish_recording(generation_id: str, action: Callable[[], None]) -> None:
    """Run one bookkeeping step after a commit, logging any failure, control-flow exceptions included.

    :param str generation_id: The published generation.
    :param Callable[[], None] action: The step.
    """
    try:
        action()
    except BaseException:
        log.exception(
            "Could not finish recording generation %s; its published result stands.",
            generation_id,
        )


@dataclass(frozen=True)
class _RecordedGeneration:
    """The terminal lifecycle state, or why a record that exists could not be read."""

    state: str | None
    error_class: str | None
    problem: str | None = None


def _recorded_generation(record_path: Path) -> _RecordedGeneration:
    """Read one lifecycle record's state label and failure class.

    :param Path record_path: Lifecycle record path.
    :return _RecordedGeneration: The state and error class; no state when the file is missing
        (no problem) or holds no valid terminal state (``unreadable`` or ``damaged``).
    """
    try:
        payload: object = yaml.safe_load(record_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _RecordedGeneration(None, None)
    except OSError:
        return _RecordedGeneration(None, None, "unreadable")
    except (ValueError, yaml.YAMLError):
        return _RecordedGeneration(None, None, "damaged")
    if isinstance(payload, dict) and "error_class" in payload:
        state, error_class = payload.get("state"), payload["error_class"]
        if (
            isinstance(state, str)
            and state in _TERMINAL_GENERATION_STATES
            and (error_class is None or isinstance(error_class, str))
        ):
            return _RecordedGeneration(state, error_class)
    return _RecordedGeneration(None, None, "damaged")


def _write_generation_state(
    experiment: Experiment,
    *,
    generation_id: str,
    state: str,
    from_phase: str | None,
    publish_current: bool,
    error_class: str | None = None,
    write_record: bool = True,
) -> None:
    """Write the current-generation pointer and/or a generation's write-once terminal record.

    A terminal record that exists is kept as it is.

    :param Experiment experiment: Experiment whose generation state is written.
    :param str generation_id: Generation being recorded.
    :param str state: ``"running"``, ``"published"``, ``"publication_failed"`` or ``"failed"``.
    :param str | None from_phase: Resume point for this invocation, or ``None``.
    :param bool publish_current: Also overwrite the current-generation pointer.
    :param str | None error_class: Exception class name for a failed state.
    :param bool write_record: Write the terminal record for a terminal state.
    """
    payload = {
        "experiment": experiment.experiment,
        "generation_id": generation_id,
        "state": state,
        "from_phase": from_phase,
        "error_class": error_class,
        "phasesweep_version": __version__,
    }
    if write_record and state in _TERMINAL_GENERATION_STATES:
        atomic_create_text(
            path_ops._generation_record_path(experiment, generation_id),
            yaml.safe_dump(payload, sort_keys=False),
        )
    if publish_current:
        artifact_io._write_yaml_atomic(path_ops._generation_path(experiment), payload)


def _record_superseded_publication(experiment: Experiment, *, superseding_id: str) -> None:
    """Write the pointer target's missing published record before the pointer moves off it.

    :param Experiment experiment: Experiment whose pointer is about to move.
    :param str superseding_id: Generation about to replace the pointer's target.
    :raises PublicationAccessError: The current pointer cannot be read by the current user.
    :raises OSError: The record could not be written.
    """
    target = publication_ops._read_pointer_target(experiment)
    if target is None or target.generation_id == superseding_id:
        return
    if path_ops._generation_record_path(experiment, target.generation_id).exists():
        return
    _write_generation_state(
        experiment,
        generation_id=target.generation_id,
        state="published",
        from_phase=None,
        publish_current=False,
    )


def _publish_generation(
    experiment: Experiment,
    generation_id: str,
    *,
    from_phase: str | None,
    winners: Mapping[str, Winner],
    publication_hook: PublicationHook | None,
) -> None:
    """Validate a generation and commit it as the last success by replacing the pointer.

    A failure before the pointer write keeps the old pointer and records
    ``publication_failed``; every step after it is best-effort. Shutdown signals absorbed
    during the commit are serviced at the next checkpoint.

    :param Experiment experiment: Experiment whose generation is being published.
    :param str generation_id: Generation to publish.
    :param str | None from_phase: Resume point recorded on the lifecycle state.
    :param Mapping[str, Winner] winners: Engine-selected winners for the publication sidecar.
    :param PublicationHook | None publication_hook: Optional detached-run sidecar.
    :raises Exception: Pre-commit failure, after best-effort failure bookkeeping.
    """
    with absorb_shutdown_signals() as absorbed:
        try:
            try:
                publication = publication_ops._validate_generation(experiment, generation_id)
            except PublicationIntegrityError as exc:
                # An access failure keeps its own class: no rerun publishes until the permission
                # is back.
                raise PublicationCommitError(f"This run's result was not published: {exc}") from exc
            _record_superseded_publication(experiment, superseding_id=generation_id)
            if publication_hook is not None:
                publication_hook.prepare(
                    experiment=experiment,
                    generation_id=generation_id,
                    winners=MappingProxyType(dict(winners)),
                    summary=MappingProxyType(publication.summary),
                )
            artifact_io._write_yaml_atomic(
                path_ops._last_successful_generation_path(experiment),
                {
                    "schema_version": PUBLICATION_POINTER_SCHEMA_VERSION,
                    "experiment": experiment.experiment,
                    "generation_id": generation_id,
                    "summary_size_bytes": len(publication.summary_bytes),
                    "summary_sha256": hashlib.sha256(publication.summary_bytes).hexdigest(),
                },
            )
        except BaseException as exc:
            # The run reports its own error, which a failed write must not replace.
            with suppress(BaseException):
                _write_generation_state(
                    experiment,
                    generation_id=generation_id,
                    state="publication_failed",
                    from_phase=from_phase,
                    publish_current=True,
                    error_class=type(exc).__name__,
                )
            raise

        if publication_hook is not None:
            _finish_recording(
                generation_id, lambda: publication_hook.committed(generation_id=generation_id)
            )
        _finish_recording(
            generation_id,
            lambda: _write_generation_state(
                experiment,
                generation_id=generation_id,
                state="published",
                from_phase=from_phase,
                publish_current=False,
            ),
        )
        _finish_recording(
            generation_id,
            lambda: _write_generation_state(
                experiment,
                generation_id=generation_id,
                state="published",
                from_phase=from_phase,
                publish_current=True,
                write_record=False,
            ),
        )

    if absorbed.signum is not None:
        log.warning(
            "Stopped by %s after publishing generation %s.",
            signal_name(absorbed.signum),
            generation_id,
        )
