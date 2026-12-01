"""Read and resolve authoritative experiment publication pointers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import phasesweep.engine.paths as path_ops
import phasesweep.engine.publication_validation as validation_ops
from phasesweep.config.models import Experiment
from phasesweep.engine.errors import PublicationAccessError, PublicationIntegrityError
from phasesweep.engine.state import PublicationState
from phasesweep.errors import as_sentence


def raise_for_unusable_publication(
    experiment_name: str, state: str, error: str | None, namespace_root: Path
) -> None:
    """Refuse a publication that could not be validated.

    :param str experiment_name: Experiment the verdict belongs to.
    :param str state: The verdict's publication state.
    :param str | None error: The verdict's diagnostic.
    :param Path namespace_root: Artifact directory to name in the step.
    :raises PublicationAccessError: Read permission prevents validation.
    :raises PublicationIntegrityError: The recorded publication no longer validates.
    """
    if state not in {"permission_denied", "failed"}:
        return
    detail = as_sentence(error)
    subject = f"Experiment {experiment_name!r}"
    if state == "permission_denied":
        raise PublicationAccessError(
            f"{subject} records a publication that cannot be validated as the current user: "
            f"{detail} Re-read it as the publishing user or restore read permission."
        )
    raise PublicationIntegrityError(
        f"{subject} records a publication that no longer validates: {detail} "
        f"Inspect or restore the generation namespace under {namespace_root} before "
        "running anything over this tree."
    )


@dataclass(frozen=True)
class PublicationPointer:
    """The verdict on an experiment's last-success pointer: ``ok``, ``absent``, ``failed`` or ``permission_denied``."""

    state: PublicationState
    #: The pointer's target, or ``None`` when there is no pointer or it names no generation.
    generation_id: str | None
    #: Path-free diagnostic for ``failed`` and ``permission_denied``.
    error: str | None
    #: Everything the validation read, set exactly when ``state`` is ``ok``.
    validated: validation_ops.ValidatedPublication | None = field(
        default=None, compare=False, repr=False
    )


def _resolve_publication_pointer(experiment: Experiment) -> PublicationPointer:
    """Resolve the last-success pointer and validate the generation it names.

    :param Experiment experiment: Experiment whose pointer is resolved.
    :return PublicationPointer: The verdict.
    """
    try:
        path_ops._last_successful_generation_path(experiment).lstat()
    except FileNotFoundError:
        return PublicationPointer(state="absent", generation_id=None, error=None)
    except OSError:
        pass
    try:
        target = validation_ops._read_pointer_target(experiment)
    except PublicationAccessError as exc:
        return PublicationPointer(state="permission_denied", generation_id=None, error=str(exc))
    if target is None:
        return PublicationPointer(
            state="failed",
            generation_id=None,
            error=(
                f"The last-success pointer for experiment {experiment.experiment!r} is "
                "unreadable, malformed, or does not name a generation this experiment published."
            ),
        )
    try:
        validated = validation_ops._validate_generation(
            experiment, target.generation_id, anchor=target
        )
    except PublicationAccessError as exc:
        return PublicationPointer("permission_denied", target.generation_id, str(exc))
    except PublicationIntegrityError as exc:
        return PublicationPointer("failed", target.generation_id, str(exc))
    return PublicationPointer("ok", target.generation_id, None, validated)


def usable_publication(experiment: Experiment) -> validation_ops.ValidatedPublication | None:
    """Return the experiment's validated publication, refusing one that does not validate.

    :param Experiment experiment: Experiment whose publication is read.
    :raises PublicationAccessError: The publication cannot be read as the current user.
    :raises PublicationIntegrityError: The publication is unreadable, malformed, or fails
        validation.
    :return validation_ops.ValidatedPublication | None: Everything the validation read, or
        ``None`` when nothing was ever published.
    """
    pointer = _resolve_publication_pointer(experiment)
    raise_for_unusable_publication(
        experiment.experiment, pointer.state, pointer.error, path_ops._experiment_dir(experiment)
    )
    return pointer.validated
