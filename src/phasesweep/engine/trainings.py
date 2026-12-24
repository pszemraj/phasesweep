"""The one rule for "this was already trained": a key of what a trial's trainer received, and the pool of an experiment's attempts under it.

A phase that draws a configuration some attempt of the experiment trained uses that attempt's result, whichever phase launched it. :func:`trained_input` keys what a trainer received from a study's identity payload and a trial's params, so a value counts the same whether the config sets, fixes, inherits, searches or repeats it. :func:`experiment_attempts` keys every attempt in the ledger, and :func:`drawn_params` finds the params under which a phase draws one.

The key holds everything PhaseSweep controls that can change a training and nothing that only names, orders, bounds or reads trials. The tracked environment is not in it: which variables count changes with ``execution.passthrough_env``, so it is compared per attempt (:func:`phasesweep.engine.launch_environment.same_cohort`). The code revision is not in it either, since a commit that leaves the trainer alone changes it too; ``provenance`` is, which is where a config says that the code changed.
"""

from __future__ import annotations

import json
import re
import string
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import optuna

from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    SearchParam,
    sampler_search_space,
    space_contains,
)
from phasesweep.engine.fingerprints import (
    _named_identity,
    _recorded_trainer_directory,
    _trainer_directory_identity,
    moved_trainer_directory,
    spelled_today,
    study_recorded_root,
)
from phasesweep.engine.launch_environment import _trainer_finished
from phasesweep.engine.optuna import _study_phase
from phasesweep.engine.state import _recorded_identity
from phasesweep.engine.trial_dirs import ProducingAttempt, producing_attempts
from phasesweep.runtime.commands import compose_trainer_input, flatten_trainer_config
from phasesweep.runtime.json import (
    JsonObject,
    JsonValue,
    canonical_json_sha256,
    json_object,
    json_path,
    json_value,
    strict_json_loads,
)

#: The shell variables that carry what ``{phase}`` and ``{trial_id}`` do.
_IDENTITY_VARIABLE = re.compile(r"\bPHASESWEEP_(?:PHASE|TRIAL_ID)\b")
_TRIAL_NUMBER = "__phasesweep_trial_id__"
#: What each trial's own values in the base config compare as: they say where it writes. An
#: override that spells one of the placeholders reaches the trainer as that text, so it compares
#: as another input.
_PER_TRIAL_STAND_INS = {
    "{trial_id}": _TRIAL_NUMBER,
    "{trial_dir}": "__phasesweep_trial_dir__",
    "{run_name}": "__phasesweep_run_name__",
}


class TrainedInput(NamedTuple):
    """What one trial's trainer received."""

    #: Equal for two trials exactly when training both is training one input twice.
    key: str
    #: The whole trainer config with the trial's overrides applied: nested as a config file holds
    #: it, or by dotted key for a command line.
    values: JsonObject


def trained_input(payload: JsonObject, params: JsonObject) -> TrainedInput | None:
    """Key the input a trial's trainer received.

    An input that carries the phase name or the trial number can be chosen by them, so the phase's name joins its key and only that phase's draws share it. A trainer script that reads either variable itself is not seen.

    :param JsonObject payload: The identity payload of the trial's study (:func:`phasesweep.engine.fingerprints._identity_payload`).
    :param JsonObject params: The trial's sampled values, its repeat value included.
    :return TrainedInput | None: The input, or ``None`` when these values cannot be composed.
    """
    phase = json_object(payload["phase"])
    name, command = str(phase["name"]), str(payload["trial_command"])
    fmt = str(payload["override_format"])
    to_command_line = fmt in ("argparse", "hydra")
    try:
        composed = compose_trainer_input(
            json_object(payload["trainer_config"]),
            {
                **json_object(payload["inherited_effective_overrides"]),
                **json_object(phase["fixed_overrides"]),
                **params,
            },
            # Both files hold the same values, and only JSON reads back as it was written.
            fmt if to_command_line else "json_file",
            substitutions={**_PER_TRIAL_STAND_INS, "{phase}": name},
        )
        values = json_object(strict_json_loads(composed) if isinstance(composed, str) else composed)
        if to_command_line:
            values = flatten_trainer_config(values)
    except ValueError:
        return None
    wire = json.dumps(values)
    owned = (
        _command_names_its_trial(command)
        or _TRIAL_NUMBER in wire
        or _IDENTITY_VARIABLE.search(wire) is not None
    )
    key = canonical_json_sha256(
        {
            "trial_command": command,
            "override_format": fmt,
            "execution": payload["execution"],
            "provenance": payload["provenance"],
            # A trainer spread over two GPUs trains differently from one on a single leased GPU.
            "devices": [phase["gpu_policy"], phase.get("whole_node_device_count")],
            "phase": name if owned else None,
            "input": _comparable(values),
        }
    )
    return TrainedInput(key, values)


def _command_names_its_trial(command: str) -> bool:
    """Say whether a trial command can choose its training by the phase or the trial number.

    :param str command: The ``trial_command`` template.
    :return bool: Whether it holds either placeholder or the variable that carries one.
    """
    placeholders = {name for _, name, _, _ in string.Formatter().parse(command)}
    return (
        not placeholders.isdisjoint({"phase", "trial_id"})
        or _IDENTITY_VARIABLE.search(command) is not None
    )


def _comparable(value: JsonValue) -> JsonValue:
    """Spell a trainer value so that values no trainer tells apart are equal.

    A float reached by arithmetic misses its decimal spelling by a rounding error. Every zero is one value, as in ``weight_decay: 0`` beside a searched ``0.0``. Other equal numbers of two types stay apart, because libraries read ``1`` as a count and ``1.0`` as a fraction.

    :param JsonValue value: A value, or a mapping or list of them.
    :return JsonValue: Its comparable spelling.
    """
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return value
    if value == 0:
        return 0
    return float(f"{value:.12g}") if isinstance(value, float) else value


def drawn_params(payload: JsonObject, phase: Phase, trained: TrainedInput) -> JsonObject | None:
    """Find the params under which a phase draws what an attempt trained.

    The searched and repeat values are read out of the attempt's input, so no search space is enumerated and an endless range matches like a list.

    :param JsonObject payload: The phase's current identity payload.
    :param Phase phase: The phase.
    :param TrainedInput trained: What the attempt's trainer received.
    :return JsonObject | None: The params as the phase's sampler spells them, or ``None`` when no draw of the phase trains this input.
    """
    params: JsonObject = {}
    by_dotted_key = payload["override_format"] in ("argparse", "hydra")
    for key, param in sampler_search_space(phase.search_space, phase.repeats).items():
        try:
            value = json_path(trained.values, *([key] if by_dotted_key else key.split(".")))
        except (KeyError, TypeError):
            return None
        drawn = _as_drawn(param, json_value(value))
        if drawn is None:
            return None
        params[key] = drawn[0]
    own = trained_input(payload, params)
    return params if own is not None and own.key == trained.key else None


def _as_drawn(param: SearchParam, value: JsonValue) -> tuple[JsonValue] | None:
    """Return a trained value as a search parameter spells it.

    :param SearchParam param: The searched parameter, or the repeat axis.
    :param JsonValue value: The value a trainer received at its key.
    :return tuple[JsonValue] | None: The drawn value alone, since a choice can be null, or ``None`` when the parameter does not hold it.
    """
    if isinstance(param, CategoricalParam):
        wanted = canonical_json_sha256(_comparable(value))
        return next(
            (
                (choice,)
                for choice in param.choices
                if canonical_json_sha256(_comparable(choice)) == wanted
            ),
            None,
        )
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not space_contains(param, value):
        return None
    if isinstance(param, FloatParam):
        point = param.inherited_point(float(value))
        return None if point is None else (point,)
    return (int(value),)


class ExperimentAttempt(NamedTuple):
    """An attempt of the experiment and what its trainer received."""

    owner: ProducingAttempt
    #: The phase name that launched it, in the config or not.
    phase: str
    trained: TrainedInput

    @property
    def finished(self) -> bool:
        """Say whether the attempt holds a finished trainer's result, which any phase can read."""
        return _trainer_finished(self.owner.trial)


def experiment_attempts(
    experiment: Experiment, studies: Sequence[optuna.Study], *, root: Path
) -> list[ExperimentAttempt]:
    """Key every settled attempt of the experiment, each from the study that launched it, oldest first.

    :param Experiment experiment: The current config, whose layout names a moved trainer directory.
    :param Sequence[optuna.Study] studies: Every study of every phase name in the ledger.
    :param Path root: The artifact root where the tree is now.
    :return list[ExperimentAttempt]: The attempts.
    """
    payloads = {study.study_name: _payload_today(experiment, study) for study in studies}
    attempts = []
    for owner in producing_attempts(studies, root=root).values():
        named = _study_phase(owner.study.study_name)
        payload = payloads[owner.study.study_name]
        if named is None or payload is None or not owner.trial.state.is_finished():
            continue
        trained = trained_input(payload, json_object(owner.trial.params))
        if trained is not None:
            attempts.append(ExperimentAttempt(owner, named[1], trained))
    return sorted(attempts, key=lambda attempt: _launched_at(attempt.owner.trial))


def _launched_at(trial: optuna.trial.FrozenTrial) -> tuple[datetime, int]:
    """Order trials of several studies by the time they were launched.

    :param optuna.trial.FrozenTrial trial: A trial.
    :return tuple[datetime, int]: Its start, then its number.
    """
    return trial.datetime_start or datetime.min, trial.number


def _payload_today(experiment: Experiment, study: optuna.Study) -> JsonObject | None:
    """Return the identity payload a study records, with its trainer directory named as today's config names it.

    A moved or renamed directory accounts for nothing a trial measured.

    :param Experiment experiment: The current config.
    :param optuna.Study study: A study of any phase.
    :return JsonObject | None: The payload, or ``None`` for a study without an identity.
    """
    identity = _recorded_identity(study)
    if identity is None:
        return None
    identity, root = spelled_today(identity, experiment, study_recorded_root(study))
    if moved_trainer_directory(experiment, _recorded_trainer_directory(identity), root) is not None:
        identity = _named_identity(identity, _trainer_directory_identity(experiment))
    return identity["payload"]
