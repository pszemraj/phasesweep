"""Whether an inherited parent's winner already measured the configuration a child phase starts from."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import NamedTuple

from phasesweep.config.composition import (
    inherited_baselines,
    trainer_default_keys,
    trial_overrides,
)
from phasesweep.config.models import Experiment, Phase, _trial_command_fields
from phasesweep.config.search import Repeats, inheritance_cell, respelled_number, space_contains
from phasesweep.engine.fingerprints import _inherited_override_payload, _semantic_phase_dump
from phasesweep.engine.state import Winner
from phasesweep.runtime.commands import compose_trainer_input
from phasesweep.runtime.json import JsonObject, JsonValue, canonical_json_sha256

#: The shell variables that carry what ``{phase}`` and ``{trial_id}`` do.
_IDENTITY_VARIABLE = re.compile(r"\bPHASESWEEP_(?:PHASE|TRIAL_ID)\b")
_TRIAL_NUMBER = "__phasesweep_trial_id__"
#: What each trial's own values in the base config compare as. An override that spells one of the placeholders reaches the trainer as that text, so it compares as another input.
PER_TRIAL_STAND_INS = {
    "{trial_id}": _TRIAL_NUMBER,
    "{trial_dir}": "__phasesweep_trial_dir__",
    "{run_name}": "__phasesweep_run_name__",
}


class InheritedMeasurement(NamedTuple):
    """A parent's winner that trained exactly the input a child phase's trials receive at the baselines."""

    #: The inherited phase whose winner measured the configuration.
    parent: str
    winner: Winner
    #: The searched keys' baseline values, matched to the child's stepped float axes.
    baselines: JsonObject
    #: Searched keys no config layer sets, which ran at the trainer's own defaults.
    defaults: list[str]
    #: The child's params at the measured configuration, one per repeat member; ``None`` when ``defaults`` is non-empty, since a trainer's default has no value to sample.
    cells: tuple[JsonObject, ...] | None

    def baselines_in_space(self, phase: Phase) -> bool:
        """Apply the same value and type checks as the plan warnings to every known baseline.

        :param Phase phase: The child phase.
        :return bool: Whether the sampler can draw each baseline with its original type.
        """
        return all(
            space_contains(phase.search_space[key], value)
            and respelled_number(phase.search_space[key], value) is None
            for key, value in self.baselines.items()
        )


def _trial_devices(phase: Phase) -> tuple[str, JsonValue]:
    """Return what decides the devices one of a phase's trials trains on.

    The GPU policy and a whole node's device count are part of what a trial means, as the phase fingerprint (:func:`phasesweep.engine.fingerprints._semantic_phase_dump`) records them: a trainer spread over two GPUs trains differently from one on a single leased GPU.

    :param Phase phase: The phase.
    :return tuple[str, JsonValue]: The GPU policy and the whole-node device count, ``None`` for another policy.
    """
    return phase.gpu_policy, _semantic_phase_dump(phase).get("whole_node_device_count")


def _same_repeats(parent: Repeats | None, child: Repeats | None) -> bool:
    """Say whether two phases repeat each configuration the same way, whatever order they list the values in.

    The values are a set of runs, so their order changes no member's measurement; each value compares by its canonical JSON, as a choice does (:func:`phasesweep.config.search.space_contains`), which keeps ``True`` and ``1`` apart. Every other field compares as written: a different ``reduce`` scores the group differently.

    :param Repeats | None parent: The parent phase's ``repeats``.
    :param Repeats | None child: The child phase's ``repeats``.
    :return bool: Whether both are unset, or both run the same values under the same key and reduction.
    """
    if parent is None or child is None:
        return parent is child
    return parent.model_dump(exclude={"values"}) == child.model_dump(exclude={"values"}) and sorted(
        map(canonical_json_sha256, parent.values)
    ) == sorted(map(canonical_json_sha256, child.values))


def _comparison_input(experiment: Experiment, phase: str, overrides: JsonObject) -> str | None:
    """Render the input with its known phase binding and require it to be the same for every trial.

    A trial's directory and run name say where it writes, so they compare alike: an output path under ``{trial_dir}`` is how a config hands the trainer its directory. A trial number can seed the trainer, so an input that depends on it is not comparable.

    :param Experiment experiment: Config supplying the trainer base and override format.
    :param str phase: Phase name to substitute.
    :param JsonObject overrides: Override layer for the compared trainer input.
    :return str | None: Comparable input, or None if it can depend on the trial's number.
    """
    composed = compose_trainer_input(
        experiment.trainer_config,
        overrides,
        experiment.override_format,
        substitutions={**PER_TRIAL_STAND_INS, "{phase}": phase},
    )
    wire = json.dumps(composed, sort_keys=True)
    return None if _TRIAL_NUMBER in wire or _IDENTITY_VARIABLE.search(wire) else wire


def measured_inheritance(
    experiment: Experiment,
    phase: Phase,
    inherited: Mapping[str, Winner],
    *,
    environment: Callable[[Winner], bool] | None,
) -> InheritedMeasurement | None:
    """Find the inherited parent whose winner trained exactly the configuration a phase's trials receive with every searched key at its baseline.

    The compared input is what such a trial receives: the parent layer, the phase's fixed overrides and the baselines, rendered with the phase's name. A parent's winner measured it when it trained on that same input under the same ``repeats`` (:func:`_same_repeats`), with every gate of the phase among its own, and on the same devices (:func:`_trial_devices`): a parent's winner passed all of its own phase's gates, so it passes any of them, which includes a phase with none, but a gate the parent does not have, or has with other bounds, may reject it; on other devices it trained differently. A searched key no config layer sets ran at the trainer's own default in the parent, which is the phase's starting point for it too, so it counts as at its baseline but leaves no cell to sample. A trial command that reads ``{phase}`` or ``{trial_id}``, or the variable that carries either, may choose its training input by them, so nothing is comparable under it. A script that reads such a variable itself is not seen.

    :param Experiment experiment: The config whose phase is judged.
    :param Phase phase: The inheriting phase.
    :param Mapping[str, Winner] inherited: The parents' winners by phase name.
    :param Callable[[Winner], bool] | None environment: Accepts a parent's winner trained under the phase's trainer environment. It is called last, only for a winner that trained the configuration, and the first it accepts is the one found. ``None`` judges the configuration alone, as for dry-run stand-ins before the parent has run.
    :return InheritedMeasurement | None: The first such parent in ``inherits`` order, or ``None`` when none measured the configuration or the input cannot be composed.
    """
    if not phase.search_space or any(name not in inherited for name in phase.inherits):
        return None
    layer = _inherited_override_payload(phase, inherited)
    try:
        baselines = inherited_baselines(experiment, phase, layer)
    except (TypeError, ValueError):
        return None
    defaults = trainer_default_keys(experiment, phase, layer)
    if len(baselines) + len(defaults) != len(phase.search_space):
        return None
    phases = {configured.name: configured for configured in experiment.phases}
    gates = {gate.model_dump_json() for gate in phase.gates}
    devices = _trial_devices(phase)
    try:
        fields = _trial_command_fields(experiment.trial_command, experiment.override_format)
        if fields & {"phase", "trial_id"} or _IDENTITY_VARIABLE.search(experiment.trial_command):
            return None
        # Winners export no repeat key, but each trial overrides that key in trainer_config.
        # _same_repeats checks the whole axis, so one common value suffices on both sides.
        repeat: JsonObject = {}
        if phase.repeats is not None:
            repeat[phase.repeats.key] = phase.repeats.values[0]
        wanted = _comparison_input(
            experiment,
            phase.name,
            trial_overrides(phase, layer, {**baselines, **repeat}),
        )
        if wanted is None:
            return None
        found = None
        for name in phase.inherits:
            winner = inherited[name]
            source = phases[name]
            # The configuration is judged first and the environment last: for a take the
            # environment check loads the parent's studies from storage, so it runs only for the
            # one parent whose winner trained this configuration, and accepting it ends the search.
            if (
                _same_repeats(source.repeats, phase.repeats)
                and gates <= {gate.model_dump_json() for gate in source.gates}
                and _trial_devices(source) == devices
                and _comparison_input(experiment, name, {**winner.effective_overrides, **repeat})
                == wanted
                and (environment is None or environment(winner))
            ):
                found = name, winner
                break
    except (TypeError, ValueError):
        return None
    if found is None:
        return None
    parent, winner = found
    # Compare the original trainer inputs above. Only matching them to the
    # child's draws allows roundoff on a searched axis.
    baselines = inheritance_cell(phase, baselines)
    return InheritedMeasurement(
        parent=parent,
        winner=winner,
        baselines=baselines,
        defaults=defaults,
        cells=None if defaults else _measured_cells(phase, winner, baselines),
    )


def _measured_cells(phase: Phase, winner: Winner, baselines: JsonObject) -> tuple[JsonObject, ...]:
    """Return the phase's params at the measured configuration, one per repeat member the winner ran.

    The parent ran under the same ``repeats``, so each of its members is a cell of the phase. A stand-in winner has run no members, so the configured repeat values stand for them.

    :param Phase phase: The inheriting phase.
    :param Winner winner: The parent's winner that measured the configuration.
    :param JsonObject baselines: The searched keys' baseline values.
    :return tuple[JsonObject, ...]: One params mapping per member, or the baselines alone without repeats.
    """
    if phase.repeats is None:
        return (dict(baselines),)
    values: list[JsonValue] = (
        [member["repeat"] for member in winner.repeats["members"]]
        if winner.repeats is not None
        else list(phase.repeats.values)
    )
    return tuple({**baselines, phase.repeats.key: value} for value in values)
