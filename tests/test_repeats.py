"""Repeat groups: keys, statistics, and the winner's ``repeats`` block validator."""

from __future__ import annotations

import math
import statistics

import pytest

from phasesweep.engine.paths import _trial_dir_name
from phasesweep.engine.repeats import (
    _validate_repeats_block,
    noise_band,
    ranked_group,
    reduce_values,
    spread,
    t_critical,
)
from phasesweep.runtime.json import JsonObject


def _member(number: int, seed: int, metric: float, observed: dict[str, float]) -> JsonObject:
    """Return one ``repeats.members`` record."""
    return {
        "trial_number": number,
        "repeat": seed,
        "metric": metric,
        "generation_id": "generation-a" if number < 4 else "generation-b",
        "attempt_id": f"attempt-{number}",
        "trial_dir": f"p/{_trial_dir_name(number, f'attempt-{number}')}",
        "objective_provenance": {"schema_version": 1, "trial": number},
        "trainer_input": {"schema_version": 1, "sha256": f"{number:064d}"},
        "constraints": {"memory": 1.0 + number},
        "observed": dict(observed),
    }


def _payload(reduce: str = "mean") -> JsonObject:
    """Return a winner payload whose scalar fields describe its group's last member."""
    members = [
        _member(1, 0, 0.5, {"wer": 0.1}),
        _member(3, 1, 0.7, {}),
        _member(5, 2, 0.9, {"wer": 0.3}),
    ]
    values = [0.5, 0.7, 0.9]
    last = members[-1]
    return {
        "trial_number": last["trial_number"],
        "generation_id": last["generation_id"],
        "attempt_id": last["attempt_id"],
        "trial_dir": last["trial_dir"],
        "objective_provenance": last["objective_provenance"],
        "trainer_input": last["trainer_input"],
        "constraints": last["constraints"],
        "params": {"lr": 0.1},
        "effective_overrides": {"lr": 0.1, "model.depth": 4},
        "observed": {"wer": statistics.fmean([0.1, 0.3])},
        "repeats": {
            "key": "seed",
            "reduce": reduce,
            "spread": dict(spread(values)),
            "members": members,
        },
    }


# The confound block's ranked groups for the payload above: its own and one other.
_GROUPS = [[0, 2, 4], [1, 3, 5]]


def _metric(payload: JsonObject) -> float:
    """Reduce the member metrics of a pristine ``_payload`` with ``payload``'s reducer.

    The payload's own members are not read, so a test that edits them still passes the true aggregate.
    """
    repeats = payload["repeats"]
    assert isinstance(repeats, dict)
    reduce = repeats["reduce"]
    assert reduce in ("mean", "median")
    return reduce_values([0.5, 0.7, 0.9], reduce)


def test_noise_band_counts_each_configuration_seed_pair_once() -> None:
    """A configuration two seeded-random slots drew adds its seeds' degrees of freedom once.

    Drawn once, variances 0.04 and 0.01 pool to 0.025 on 4 df. A deterministic trainer repeats
    the slot exactly, which must leave that band as it is, not move it to 0.03 on 6 df. A
    nondeterministic trainer's second slot is another reading of the same three seeds: its
    variance 0.09 joins the configuration's mean variance 0.065, still on 2 df, so the band is
    sqrt((2 * 0.065 + 2 * 0.01) / 4) on 4 df.
    """
    once = ranked_group([(0, 1.0), (1, 1.2), (2, 1.4)], {"lr": 0.1}, "mean")
    other = ranked_group([(3, 2.0), (4, 2.1), (5, 2.2)], {"lr": 0.2}, "mean")
    repeated = ranked_group([(6, 1.0), (7, 1.2), (8, 1.4)], {"lr": 0.1}, "mean")
    reread = ranked_group([(6, 0.9), (7, 1.2), (8, 1.5)], {"lr": 0.1}, "mean")

    single = noise_band([once, other])
    duplicated = noise_band([once, other, repeated])
    nondeterministic = noise_band([once, other, reread])

    assert single is not None and duplicated is not None and nondeterministic is not None
    assert (single.df, duplicated.df, nondeterministic.df) == (4, 4, 4)
    assert single.pooled_sd == pytest.approx(math.sqrt(0.025))
    assert duplicated.pooled_sd == pytest.approx(math.sqrt(0.025))
    assert nondeterministic.pooled_sd == pytest.approx(math.sqrt(0.0375))


def test_t_critical_falls_smoothly_past_the_table_toward_the_normal_value() -> None:
    """The threshold keeps falling at the table's end, by less than t itself falls from 30 to 31."""
    assert 0 < t_critical(30) - t_critical(31) < 0.006
    values = [t_critical(df) for df in range(31, 20000)]
    assert values == sorted(values, reverse=True)
    assert values[-1] == pytest.approx(1.959964, rel=1e-4)


def test_repeats_block_and_confound_groups_agree_on_the_winning_group() -> None:
    """The members must be one of the groups the winner's confound block ranked."""
    with pytest.raises(ValueError, match="null though the confound block ranked repeat groups"):
        _validate_repeats_block({"repeats": None}, metric_value=0.5, ranked_groups=_GROUPS)
    for groups in (None, [[0, 2, 4], [6, 7, 8]], [[1, 3], [5, 6]]):
        with pytest.raises(ValueError, match="not one of the confound block's ranked groups"):
            _validate_repeats_block(
                _payload(), metric_value=_metric(_payload()), ranked_groups=groups
            )
