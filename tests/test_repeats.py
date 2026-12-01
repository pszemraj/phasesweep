"""Repeat groups: keys, statistics, and the winner's ``repeats`` block validator."""

from __future__ import annotations

import copy
import math
import statistics
from types import SimpleNamespace

import pytest
import yaml

from phasesweep.config.search import Repeats
from phasesweep.engine.paths import _trial_dir_name
from phasesweep.engine.repeats import (
    RepeatAxis,
    _check_repeats_axis,
    _repeats_summary,
    _validate_repeats_block,
    group_key,
    group_labels_for,
    noise_band,
    observed_means,
    ranked_group,
    reduce_values,
    spread,
    t_critical,
)
from phasesweep.engine.state import RERUN_OF_ATTR
from phasesweep.runtime.json import JsonObject


def _member(number: int, seed: int, metric: float, observed: dict[str, float]) -> JsonObject:
    """Return one ``repeats.members`` record."""
    return {
        "trial_number": number,
        "repeat": seed,
        "metric": metric,
        "generation_id": "generation-a" if number < 4 else "generation-b",
        "attempt_id": f"attempt-{number}",
        "trial_dir": _trial_dir_name(number, f"attempt-{number}"),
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


def test_reducers_and_spread_use_sample_statistics() -> None:
    values = [1.0, 2.0, 6.0]
    assert reduce_values(values, "mean") == 3.0
    assert reduce_values(values, "median") == 2.0
    assert spread(values) == {
        "n": 3,
        "mean": 3.0,
        "sd": statistics.stdev(values),
        "min": 1.0,
        "max": 6.0,
    }


def test_group_key_keeps_seeded_random_slots_apart_and_ignores_the_repeat_key() -> None:
    random_axis = RepeatAxis(key="seed", values=(0, 1), reduce="mean", slot_size=2)
    grid_axis = RepeatAxis(key="seed", values=(0, 1), reduce="mean", slot_size=None)
    params = {"lr": 0.1, "seed": 0}

    assert group_key(0, params, random_axis) == group_key(1, {"lr": 0.1, "seed": 1}, random_axis)
    assert group_key(1, params, random_axis) != group_key(2, params, random_axis)
    assert group_key(1, params, grid_axis) == group_key(6, {"seed": 1, "lr": 0.1}, grid_axis)
    assert random_axis.index_of(1) == 1
    assert random_axis.index_of(7) is None


def test_group_labels_name_each_grid_configuration_by_its_last_member() -> None:
    """Grid groups have no slots, so interleaved configurations label by their params alone."""
    axis = RepeatAxis(key="seed", values=(0, 1), reduce="mean", slot_size=None)
    trials = [
        (0, 0, {"lr": 0.1, "seed": 0}),
        (1, 1, {"lr": 0.2, "seed": 1}),
        (2, 2, {"lr": 0.1, "seed": 1}),
        (3, 3, {"lr": 0.2, "seed": 0}),
        (4, 4, {"lr": 0.3}),
    ]

    recorded = [SimpleNamespace(number=n, params=params, user_attrs={}) for n, _, params in trials]
    assert group_labels_for(recorded, axis) == {0: 2, 1: 3, 2: 2, 3: 3}


def test_group_labels_put_a_seeded_random_rerun_in_its_source_slot() -> None:
    """A rerun shares its source's draw position, so it joins its source's slot, not the next one."""
    axis = RepeatAxis(key="seed", values=(0, 1), reduce="mean", slot_size=2)
    trials = [
        (0, 0, {"lr": 0.1, "seed": 0}),
        (1, 1, {"lr": 0.1, "seed": 1}),
        (2, 2, {"lr": 0.2, "seed": 0}),
        (3, 1, {"lr": 0.1, "seed": 1}),
        (4, 3, {"lr": 0.2, "seed": 1}),
    ]

    recorded = [
        SimpleNamespace(number=n, params=params, user_attrs={RERUN_OF_ATTR: 1} if n == 3 else {})
        for n, _, params in trials
    ]
    assert group_labels_for(recorded, axis) == {0: 3, 1: 3, 2: 4, 3: 3, 4: 4}


def test_noise_band_pools_every_group_and_compares_means_against_student_t() -> None:
    """Three groups of two seeds: variances 0.005, 0.005 and 0.00005 pool to 0.00335 on 3 df."""
    winner = ranked_group([(1, 0.50), (0, 0.60)], {"lr": 0.1}, "mean")
    close = ranked_group([(2, 0.52), (3, 0.62)], {"lr": 0.2}, "mean")
    far = ranked_group([(4, 0.90), (5, 0.91)], {"lr": 0.3}, "mean")

    band = noise_band([winner, close, far])

    assert winner.numbers == (0, 1)
    assert winner.representative == 1
    assert math.isclose(winner.aggregate, 0.55)
    assert band is not None
    assert band.df == 3
    assert band.pooled_sd == pytest.approx(math.sqrt(0.00335))
    assert band.standard_error(winner, close) == pytest.approx(math.sqrt(0.00335))
    assert band.threshold(winner, close) == pytest.approx(3.182446 * math.sqrt(0.00335))
    assert band.within(winner, close)
    assert not band.within(winner, far)
    assert band.within(winner, winner)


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


@pytest.mark.parametrize(("df", "critical"), [(1, 12.706205), (2, 4.302653), (30, 2.042272)])
def test_t_critical_reads_the_table_up_to_thirty_degrees_of_freedom(
    df: int, critical: float
) -> None:
    assert t_critical(df) == critical


@pytest.mark.parametrize(
    ("df", "student"), [(31, 2.039513), (40, 2.021075), (60, 2.000298), (120, 1.979930)]
)
def test_t_critical_past_the_table_stays_near_students_t(df: int, student: float) -> None:
    """The first correction to the normal value is within 0.15% of t from 31 on, never above it."""
    assert t_critical(df) == pytest.approx(student, rel=0.0015)
    assert t_critical(df) < student


def test_t_critical_falls_smoothly_past_the_table_toward_the_normal_value() -> None:
    """The threshold keeps falling at the table's end, by less than t itself falls from 30 to 31."""
    assert 0 < t_critical(30) - t_critical(31) < 0.006
    values = [t_critical(df) for df in range(31, 20000)]
    assert values == sorted(values, reverse=True)
    assert values[-1] == pytest.approx(1.959964, rel=1e-4)


def test_t_critical_refuses_zero_degrees_of_freedom() -> None:
    with pytest.raises(ValueError, match="at least one degree of freedom"):
        t_critical(0)


def test_median_groups_have_no_noise_band() -> None:
    """A median's sampling spread is not the mean's, so no band compares medians."""
    groups = [
        ranked_group([(0, 1.0), (1, 1.0), (2, 3.0)], {"lr": 0.1}, "median"),
        ranked_group([(3, 2.0), (4, 2.0), (5, 2.0)], {"lr": 0.2}, "median"),
    ]
    assert noise_band(groups) is None


def test_observed_means_average_only_the_members_that_recorded_a_name() -> None:
    assert observed_means([{"wer": 0.1}, {}, {"wer": 0.3, "cer": 0.2}]) == {
        "cer": 0.2,
        "wer": statistics.fmean([0.1, 0.3]),
    }


@pytest.mark.parametrize("reduce", ["mean", "median"])
def test_repeats_block_survives_yaml_and_validation(reduce: str) -> None:
    payload = yaml.safe_load(yaml.safe_dump(_payload(reduce)))
    record = _validate_repeats_block(payload, metric_value=_metric(payload), ranked_groups=_GROUPS)

    assert record is not None
    assert record == payload["repeats"]
    assert _repeats_summary(record) == {
        "reduce": reduce,
        "n": 3,
        "mean": statistics.fmean([0.5, 0.7, 0.9]),
        "sd": statistics.stdev([0.5, 0.7, 0.9]),
        "min": 0.5,
        "max": 0.9,
        "member_trials": [1, 3, 5],
    }


def test_repeats_block_is_null_without_repeats_and_required_as_a_key() -> None:
    assert _validate_repeats_block({"repeats": None}, metric_value=0.5, ranked_groups=None) is None
    with pytest.raises(ValueError, match="repeats block is missing"):
        _validate_repeats_block({}, metric_value=0.5, ranked_groups=None)


def test_repeats_block_and_confound_groups_agree_on_the_winning_group() -> None:
    """The members must be one of the groups the winner's confound block ranked."""
    with pytest.raises(ValueError, match="null though the confound block ranked repeat groups"):
        _validate_repeats_block({"repeats": None}, metric_value=0.5, ranked_groups=_GROUPS)
    for groups in (None, [[0, 2, 4], [6, 7, 8]], [[1, 3], [5, 6]]):
        with pytest.raises(ValueError, match="not one of the confound block's ranked groups"):
            _validate_repeats_block(
                _payload(), metric_value=_metric(_payload()), ranked_groups=groups
            )


def test_repeats_block_must_be_the_configured_axis() -> None:
    """The block's key, reducer and repeat values are compared with the phase's own."""
    payload = _payload()
    record = _validate_repeats_block(payload, metric_value=_metric(payload), ranked_groups=_GROUPS)
    assert record is not None

    _check_repeats_axis(None, None)
    _check_repeats_axis(record, Repeats(key="seed", values=[2, 0, 1]))
    mismatches = [
        (None, Repeats(key="seed", values=[0, 1, 2]), "records no repeats but the phase"),
        (record, None, "records repeats but the phase configures none"),
        (record, Repeats(key="shard", values=[0, 1, 2]), "key 'seed' is not the configured"),
        (
            record,
            Repeats(key="seed", values=[0, 1, 2], reduce="median"),
            "reduce 'mean' is not the configured repeats.reduce 'median'",
        ),
        (record, Repeats(key="seed", values=[0, 1]), "3 members but repeats.values configures 2"),
        (record, Repeats(key="seed", values=[0, 1, 3]), "not the configured repeats.values"),
        (record, Repeats(key="seed", values=[0, 1, 2.0]), "not the configured repeats.values"),
    ]
    for recorded, configured, error in mismatches:
        with pytest.raises(ValueError, match=error):
            _check_repeats_axis(recorded, configured)


def _tampered(edit: str) -> JsonObject:
    """Return a valid payload with one named field tampered."""
    payload = copy.deepcopy(_payload())
    repeats = payload["repeats"]
    assert isinstance(repeats, dict)
    members = repeats["members"]
    assert isinstance(members, list)
    first, last = members[0], members[-1]
    assert isinstance(first, dict) and isinstance(last, dict)
    if edit == "member-metric":
        first["metric"] = 0.4
    elif edit == "spread":
        stats = repeats["spread"]
        assert isinstance(stats, dict)
        stats["sd"] = 0.0
    elif edit == "representative-attempt":
        payload["attempt_id"] = "attempt-1"
    elif edit == "representative-trial-dir":
        payload["trial_dir"] = first["trial_dir"]
    elif edit == "representative-trial":
        payload["trial_number"] = 1
    elif edit == "order":
        members.reverse()
    elif edit == "repeat-value":
        last["repeat"] = 0
    elif edit == "observed":
        payload["observed"] = {"wer": 0.1}
    elif edit == "key-in-params":
        payload["effective_overrides"] = {"lr": 0.1, "seed": 2}
    elif edit == "reduce":
        repeats["reduce"] = "trimmed_mean"
    elif edit == "single-member":
        repeats["members"] = [last]
    elif edit == "member-keys":
        del first["observed"]
    return payload


@pytest.mark.parametrize(
    ("edit", "error"),
    [
        pytest.param("member-metric", "mean of the member metrics differs", id="aggregate"),
        pytest.param("spread", "spread differs", id="spread"),
        pytest.param("representative-attempt", "disagrees with the winner's attempt_id", id="rep"),
        pytest.param("representative-trial-dir", "winner's trial_dir", id="rep-trial-dir"),
        pytest.param("representative-trial", "winner's trial_number", id="rep-trial"),
        pytest.param("order", "ascending and distinct", id="order"),
        pytest.param("repeat-value", "repeat a repeat value", id="repeat-value"),
        pytest.param("observed", "observed means differ", id="observed"),
        pytest.param("key-in-params", "appears in the winner's effective_overrides", id="key"),
        pytest.param("reduce", "reduce is not one of mean, median", id="reduce"),
        pytest.param("single-member", "at least two", id="single-member"),
        pytest.param("member-keys", "member must have exactly", id="member-keys"),
    ],
)
def test_repeats_block_refuses_every_tamper(edit: str, error: str) -> None:
    payload = _tampered(edit)
    with pytest.raises(ValueError, match=error):
        _validate_repeats_block(payload, metric_value=_metric(_payload()), ranked_groups=_GROUPS)
