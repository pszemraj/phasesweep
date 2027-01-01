"""The statistics over repeat groups."""

from __future__ import annotations

import math

import pytest

from phasesweep.engine.repeats import (
    noise_band,
    ranked_group,
    t_critical,
)


def test_noise_band_counts_each_configuration_seed_pair_once() -> None:
    """A configuration two seeded-random slots drew adds its seeds' degrees of freedom once."""
    once = ranked_group([(0, 1.0), (1, 1.2), (2, 1.4)], {"lr": 0.1}, "mean")
    other = ranked_group([(3, 2.0), (4, 2.1), (5, 2.2)], {"lr": 0.2}, "mean")
    repeated = ranked_group([(6, 1.0), (7, 1.2), (8, 1.4)], {"lr": 0.1}, "mean")
    reread = ranked_group([(6, 0.9), (7, 1.2), (8, 1.5)], {"lr": 0.1}, "mean")

    # Variances 0.04 and 0.01 pool to 0.025 on 4 df, also when a slot repeats exactly. Another
    # reading of the same three seeds, variance 0.09, joins its configuration's mean, 0.065.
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
