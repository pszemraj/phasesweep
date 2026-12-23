"""The order in which a grid phase draws its cells, across every search space it ran under.

Draw position ``p`` gets the cell at index ``p``, recorded as ``grid_id``; a drawn position's cell
never changes, and a grown grid appends only cells it has not drawn.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Sequence

from optuna.samplers._lazy_random_state import LazyRandomState
from pydantic import TypeAdapter

from phasesweep.config.common import StrictJsonScalar
from phasesweep.config.models import Phase
from phasesweep.config.search import (
    Repeats,
    SearchParam,
    grid_search_space,
    inheritance_cell,
    sampler_search_space,
)
from phasesweep.engine.state import SearchSpaceEntry
from phasesweep.runtime.json import JsonObject

GridCell = tuple[StrictJsonScalar, ...]
"""One grid point: a value per axis, in :func:`grid_axis_names` order."""

_SEARCH_PARAM: TypeAdapter[SearchParam] = TypeAdapter(SearchParam)


def recorded_search_space(space: JsonObject) -> dict[str, SearchParam]:
    """Rebuild the search parameters a recorded search space holds.

    :param JsonObject space: A phase ``search_space`` as its fingerprint payload holds it.
    :raises pydantic.ValidationError: An entry is not a valid search parameter.
    :return dict[str, SearchParam]: The parameters, by key.
    """
    return {name: _SEARCH_PARAM.validate_python(param) for name, param in space.items()}


def grid_axis_names(space: Sequence[str], repeats: Repeats | None) -> list[str]:
    """Return a grid's axis names sorted, the order its cells hold their values.

    :param Sequence[str] space: The phase's ``search_space`` keys.
    :param Repeats | None repeats: The phase's repeat axis, whose key is an axis too.
    :return list[str]: The axis names, repeat key included.
    """
    return sorted([*space, *([] if repeats is None else [repeats.key])])


def _json_text(value: object) -> str:
    """Render a value as compact JSON text, which keeps ``1``, ``1.0`` and ``true`` apart.

    :param object value: A configured value or a grid cell.
    :return str: Its JSON text.
    """
    return json.dumps(value, separators=(",", ":"))


def _grid_cells(space: JsonObject, repeats: Repeats | None, phase_name: str) -> list[GridCell]:
    """Enumerate every cell of one recorded search space, in Optuna's product order.

    :param JsonObject space: A recorded phase ``search_space``.
    :param Repeats | None repeats: The phase's repeat axis.
    :param str phase_name: Phase named in an enumeration error.
    :raises ValueError: The space cannot be enumerated as a grid.
    :return list[GridCell]: The cells, each in :func:`grid_axis_names` order.
    """
    params = sampler_search_space(recorded_search_space(space), repeats)
    axes = grid_search_space(params, phase_name=phase_name)
    return list(itertools.product(*(axes[name] for name in grid_axis_names(list(space), repeats))))


def grid_start(phase: Phase, baselines: JsonObject) -> JsonObject | None:
    """Find the configuration of a phase's grid that it inherits, which the grid draws first.

    :param Phase phase: The phase.
    :param JsonObject baselines: The values its parents ran at, by searched key.
    :return JsonObject | None: The configuration, or ``None`` without a grid that holds every baseline.
    """
    if phase.sampler.type != "grid" or not baselines:
        return None
    start = inheritance_cell(phase, baselines)
    held = all(
        key in start and _json_text(start[key]) in map(_json_text, values)
        for key, values in grid_search_space(phase.search_space, phase_name=phase.name).items()
    )
    return start if held else None


def _shuffled(cells: list[GridCell], seed: int) -> list[GridCell]:
    """Shuffle cells as Optuna's grid sampler shuffles its grid for the same seed.

    :param list[GridCell] cells: Cells to shuffle; left unchanged.
    :param int seed: Seed of the shuffle.
    :return list[GridCell]: The shuffled copy.
    """
    return [cells[int(index)] for index in LazyRandomState(seed).rng.permutation(len(cells))]


def _derived_seed(*material: int | str | None) -> int:
    """Derive a 32-bit seed from its inputs, the same in every process.

    :param int | str | None material: The inputs, such as a phase seed and a draw position.
    :return int: The seed.
    """
    encoded = json.dumps(list(material), separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")


def _configurations(cells: Sequence[GridCell], repeat_index: int) -> list[GridCell]:
    """List the distinct configurations of some cells, in order of first appearance.

    :param Sequence[GridCell] cells: Grid cells.
    :param int repeat_index: Position of the repeat value in a cell.
    :return list[GridCell]: Each cell with its repeat value removed, once.
    """
    seen: dict[str, GridCell] = {}
    for cell in cells:
        configuration = cell[:repeat_index] + cell[repeat_index + 1 :]
        seen.setdefault(_json_text(configuration), configuration)
    return list(seen.values())


def grid_cell_order(
    search_spaces: Sequence[SearchSpaceEntry],
    *,
    seed: int | None,
    repeats: Repeats | None,
    phase_name: str,
) -> list[GridCell]:
    """Return the cell each draw position of a grid study is assigned, across its history.

    Each later space keeps the first ``first_position`` cells and appends a seeded shuffle of
    its grid's other configurations, each followed by its repeat values in configured order. The
    configuration the phase inherits (:func:`grid_start`) comes first among those a space adds.

    :param Sequence[SearchSpaceEntry] search_spaces: The study's search-space history.
    :param int | None seed: The phase's ``sampler.seed``; None shuffles the first space as
        seed 0 does, and the cells later spaces append in an order of its own.
    :param Repeats | None repeats: The phase's repeat axis.
    :param str phase_name: Phase named in an enumeration error.
    :raises ValueError: The history is empty, a space cannot be enumerated, or a
        ``first_position`` lies past the order before it.
    :return list[GridCell]: Cells by draw position, each in :func:`grid_axis_names` order.
    """
    if not search_spaces:
        raise ValueError(f"Phase {phase_name!r} has no recorded search space.")
    names = grid_axis_names(list(search_spaces[0]["search_space"]), repeats)
    repeat_index = None if repeats is None else names.index(repeats.key)
    order: list[GridCell] = []
    for layer, entry in enumerate(search_spaces):
        first = entry["first_position"]
        if first > len(order):
            raise ValueError(
                f"Phase {phase_name!r} search space {layer} takes effect at draw position "
                f"{first}, past the {len(order)} cells before it."
            )
        kept = order[:first]
        cells = _grid_cells(entry["search_space"], repeats, phase_name)
        shuffle_seed = (seed or 0) if layer == 0 else _derived_seed(seed, layer)
        start = entry["start"]
        first_drawn = None if start is None else _json_text([start[n] for n in names if n in start])
        if repeats is None or repeat_index is None:
            drawn = {_json_text(cell) for cell in kept}
            fresh = [cell for cell in cells if _json_text(cell) not in drawn]
            order = kept + sorted(
                _shuffled(fresh, shuffle_seed), key=lambda cell: _json_text(cell) != first_drawn
            )
            continue
        if layer == 0:
            # Optuna shuffles whole cells; configurations follow their first appearance.
            configurations = _configurations(_shuffled(cells, shuffle_seed), repeat_index)
        else:
            drawn = {_json_text(item) for item in _configurations(kept, repeat_index)}
            configurations = _shuffled(
                [
                    item
                    for item in _configurations(cells, repeat_index)
                    if _json_text(item) not in drawn
                ],
                shuffle_seed,
            )
        order = kept + [
            configuration[:repeat_index] + (value,) + configuration[repeat_index:]
            for configuration in sorted(
                configurations, key=lambda item: _json_text(item) != first_drawn
            )
            for value in repeats.values
        ]
    return order
