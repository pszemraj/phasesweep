"""Selection-time confound verdicts: the tri-state, each check, and the persisted block."""

from __future__ import annotations

import copy
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import optuna
import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.code_state import CodeState
from phasesweep.engine.confound import (
    CONFOUND_CHECKS,
    CONFOUND_VERDICTS,
    ConfoundBlock,
    PositionGroup,
    _assess_population,
    _confound_summary,
    _describe_flagged,
    _evaluation_point_remedy,
    _flagged_checks,
    _validate_confound_block,
)
from phasesweep.engine.fingerprints import _phase_fingerprint
from phasesweep.engine.paths import _generation_winner_path
from phasesweep.engine.repeats import (
    RankedGroup,
    ReduceName,
    RepeatAxis,
    ranked_group,
    tie_group_comparisons,
)
from phasesweep.engine.state import CODE_STATE_ATTR, Winner
from phasesweep.formats import EVIDENCE_PROVENANCE_SCHEMA_VERSION
from phasesweep.mcp.snapshots import capture_result_snapshot
from phasesweep.runtime.json import JsonObject
from tests.conftest import (
    add_synthetic_trial,
    invoke_cli,
    log_regex_provenance,
    make_experiment,
    phase_study,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id, winner_payload

_COMPLETE = optuna.trial.TrialState.COMPLETE
_FAIL = optuna.trial.TrialState.FAIL
# The tie remedy asks for coverage, never for seeds.
_NOISE_REMEDY = (
    "The tied configurations scored identically, so draw order chose the winner; compare more "
    "distinct values around them."
)
# The spread remedies name finalists only and price a repeat as the new value it displaces.
_REPEAT_SPREAD_REMEDY = (
    "Two runs of the winner's or the runner-up's configuration differed by at least the winner's "
    "lead, so the order of the leading configurations is within noise; this assumes similar noise "
    "among them. "
    "Read the choice from the trend across neighboring values; if it is flat, any of them will "
    "do. If the choice decides something expensive, run just those finalists in a new phase with "
    "repeats; each of its trials could have tried a new value near them instead."
)
_GROUP_SPREAD_REMEDY = (
    "Another configuration's mean is within the noise band of the winner's, so the order of the "
    "leading configurations is within noise; the band assumes the noise is similar across "
    "configurations. Read the choice from the trend across neighboring values; if it is flat, "
    "any of them will do. If the choice decides something expensive, run just those finalists in "
    "a new phase with more repeats; each of its trials could have tried a new value near them "
    "instead."
)
# A repeats phase judges its groups by the noise band and records no repeated-run fields.
_NO_REPEATED_RUNS: dict[str, object] = {
    "repeated_configurations": None,
    "widest_repeat": None,
    "widest_difference": None,
    "runner_up": None,
    "lead": None,
}


def _envelope(
    checkpoint: str = "final.pt", step: int = 1000, *, tokens: int | None = None
) -> JsonObject:
    """Return a current-format ``json_envelope`` objective provenance record.

    With ``tokens``, the extractor declared ``evaluation_axis: tokens`` and the
    trainer reported that position beside its step.
    """
    progress: JsonObject = (
        {"axis": "step", "value": step} if tokens is None else {"axis": "tokens", "value": tokens}
    )
    return {
        "schema_version": EVIDENCE_PROVENANCE_SCHEMA_VERSION,
        "extractor": {"kind": "json_envelope", "config_sha256": "0" * 64},
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "source": {
            "kind": "file",
            "path": "result.json",
            "size_bytes": 0,
            "sha256": "0" * 64,
            "evaluation": {
                "objective_name": "loss",
                "split": "validation",
                "policy": "final",
                "checkpoint": checkpoint,
                "step": step,
                "progress": progress,
            },
        },
    }


def _wandb(value: float | None = 1000, axis: str = "eval/step") -> JsonObject:
    """Return a current-format ``wandb`` objective provenance record."""
    located: JsonObject = {"axis": axis, "value": value}
    return {
        "schema_version": EVIDENCE_PROVENANCE_SCHEMA_VERSION,
        "extractor": {"kind": "wandb", "config_sha256": "0" * 64},
        "recorded_at": "2026-01-01T00:00:00+00:00",
        "source": {"kind": "wandb", "metric_key": "eval/loss", "evaluation": {"progress": located}},
        "remote_capture": {
            "kind": "wandb",
            "base_url": "https://api.wandb.ai",
            "entity": "e",
            "project": "p",
            "run_id": "attempt",
            "retrieved_at": "2026-01-01T00:00:00+00:00",
            "values": {"eval/loss": 0.5},
            "present_keys": [],
        },
    }


def _json() -> JsonObject:
    """Return a current-format ``json`` objective provenance record."""
    return {**log_regex_provenance(), "extractor": {"kind": "json", "config_sha256": "0" * 64}}


def _trials(
    *specs: tuple[optuna.trial.TrialState, float | None, int]
    | tuple[optuna.trial.TrialState, float | None, int, int],
) -> list[optuna.trial.FrozenTrial]:
    """Build numbered frozen trials from ``(state, value, x[, seed])`` specs."""
    study = optuna.create_study()
    for state, value, x, *seed in specs:
        params = {"x": x}
        distributions: dict[str, optuna.distributions.BaseDistribution] = {
            "x": optuna.distributions.IntDistribution(0, 100)
        }
        if seed:
            params["seed"] = seed[0]
            distributions["seed"] = optuna.distributions.CategoricalDistribution([0, 1, 2])
        add_synthetic_trial(
            study,
            value,
            state=state,
            params=params,
            distributions=distributions,
            generation_id="generation",
        )
    return study.get_trials(deepcopy=False)


def _assess(
    trials: list[optuna.trial.FrozenTrial],
    ranked: list[optuna.trial.FrozenTrial],
    *,
    provenance: Mapping[int, JsonObject] | None = None,
    code_sources: Mapping[int, Sequence[CodeState | None]] | None = None,
) -> ConfoundBlock:
    """Assess ``ranked`` with the lowest value winning and optional earlier code states."""
    winner = min(ranked, key=lambda trial: (trial.value, trial.number))
    records = provenance or {trial.number: log_regex_provenance() for trial in ranked}
    return _assess_population(
        trials, ranked, winner, provenance=records, code_sources=code_sources or {}
    )


def _state_trials(*states: CodeState | None) -> list[optuna.trial.FrozenTrial]:
    """Build one COMPLETE trial per entry, each launched under the given code state."""
    study = optuna.create_study()
    for number, state in enumerate(states):
        add_synthetic_trial(
            study,
            0.5 - number / 100,
            params={"x": number},
            distributions={"x": optuna.distributions.IntDistribution(0, 100)},
            user_attrs={} if state is None else {CODE_STATE_ATTR: dict(state)},
        )
    return study.get_trials(deepcopy=False)


_COMMIT_A = "a" * 40
_COMMIT_B = "b" * 40
_TREE_A = "1" * 64
_TREE_B = "2" * 64
_DIFF = "3" * 64


def test_code_revision_flags_only_code_that_differs_and_never_raises() -> None:
    """File or diff changes distinguish states, even when a launch has no recorded state."""
    clean: CodeState = {"commit": _COMMIT_A, "tree": _TREE_A, "diff": None}
    same_files: CodeState = {"commit": _COMMIT_B, "tree": _TREE_A, "diff": None}
    dirty: CodeState = {"commit": _COMMIT_A, "tree": _TREE_A, "diff": _DIFF}
    trials = _state_trials(clean, same_files, dirty, None, dirty)
    block = _assess(trials, trials)

    check = block["checks"]["code_revision"]
    assert check["verdict"] == "heterogeneous"
    assert [
        (state["commit"], state["diff"], state["trials"]) for state in check["detail"]["states"]
    ] == [
        (_COMMIT_A, None, [0, 1]),
        (_COMMIT_A, _DIFF, [2, 4]),
    ]
    (line,) = _describe_flagged(block, winner_trial=4)
    assert line == (
        f"code_revision: ranked trials ran under 2 code states: commit {_COMMIT_A[:12]} "
        f"(trials 0, 1); commit {_COMMIT_A[:12]} with uncommitted changes {_DIFF[:12]} "
        "(trials 2, 4)"
    )
    assert _validate_confound_block(block, winner_trial=4) == block
    summary = _confound_summary(
        block, winner_trial=4, extractor_kind="json_envelope", persistent=True
    )["code_revision"]
    assert (summary["verdict"], summary["states"], summary["uncommitted"]) == (
        "heterogeneous",
        2,
        1,
    )
    assert summary["remedy"] is not None and "rename" not in summary["remedy"]

    unchanged = _state_trials(clean, same_files)
    assert _assess(unchanged, unchanged)["checks"]["code_revision"]["verdict"] == "ok"
    unrecorded = _state_trials(None, None)
    assert _assess(unrecorded, unrecorded)["checks"]["code_revision"] == {
        "verdict": "n/a",
        "reason": "no ranked trial recorded a code state",
    }
    other_tree = _state_trials(clean, {"commit": _COMMIT_B, "tree": _TREE_B, "diff": None})
    assert _assess(other_tree, other_tree)["checks"]["code_revision"]["verdict"] == (
        "heterogeneous"
    )


def test_code_revision_is_inconclusive_for_mixed_recorded_and_unrecorded_launches() -> None:
    """A single state cannot account for unknown ranked launches, even with known ancestry."""
    clean: CodeState = {"commit": _COMMIT_A, "tree": _TREE_A, "diff": None}
    dirty: CodeState = {"commit": _COMMIT_A, "tree": _TREE_A, "diff": _DIFF}
    trials = _state_trials(clean, None, clean, None)

    block = _assess(trials, trials, code_sources={1: (clean,)})
    assert block["checks"]["code_revision"] == {
        "verdict": "n/a",
        "reason": "no code state recorded for ranked trials 1, 3",
    }
    assert _validate_confound_block(block, winner_trial=3) == block
    assert _confound_summary(
        block, winner_trial=3, extractor_kind="json_envelope", persistent=True
    )["code_revision"] == {"verdict": "n/a", "remedy": None, "states": None, "uncommitted": None}

    resumed = _assess(trials, trials[1::2], code_sources={1: (clean,)})
    assert resumed["checks"]["code_revision"] == {
        "verdict": "n/a",
        "reason": "no code state recorded for ranked trials 1, 3",
    }
    known = _assess(trials, trials[::2], code_sources={0: (None,)})
    assert known["checks"]["code_revision"]["verdict"] == "ok"
    distinct = _assess(trials, trials, code_sources={1: (dirty,)})
    assert distinct["checks"]["code_revision"]["verdict"] == "heterogeneous"


def test_verdicts_are_three_distinct_values_and_not_checked_is_never_ok() -> None:
    """``n/a`` means not checked; nothing may collapse it into ``ok``."""
    assert CONFOUND_VERDICTS == ("ok", "heterogeneous", "n/a")
    assert len(set(CONFOUND_VERDICTS)) == 3

    trials = _trials((_COMPLETE, 0.5, 1))
    block = _assess(trials, trials)

    assert block["checks"]["evaluation_point"]["verdict"] == "n/a"
    assert block["checks"]["tie"]["verdict"] == "n/a"
    assert _flagged_checks(block) == []
    assert _validate_confound_block(block, winner_trial=0)["checks"]["tie"]["verdict"] == "n/a"
    masquerading = copy.deepcopy(block)
    masquerading["checks"]["tie"]["detail"] = {"tied_trials": []}
    with pytest.raises(ValueError, match="n/a without a reason"):
        _validate_confound_block(masquerading, winner_trial=0)


def test_fixed_token_sweep_compares_tokens_not_steps_or_checkpoints() -> None:
    """Batch sizes differ, so steps and step-named checkpoints do; tokens match."""
    trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.4, 2), (_COMPLETE, 0.3, 3))
    records = {
        number: _envelope(f"checkpoint-{steps}", steps, tokens=2_000_000)
        for number, steps in enumerate([4000, 2000, 1000])
    }
    block = _assess(trials, trials, provenance=records)

    assert block["checks"]["evaluation_point"] == {
        "verdict": "ok",
        "detail": {"axis": "tokens", "values": [{"value": 2_000_000, "trials": [0, 1, 2]}]},
    }


def test_fixed_token_budget_reached_within_a_batch_is_one_point() -> None:
    """Each batch size stops within a batch of the budget; that is no confound."""
    trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.4, 2), (_COMPLETE, 0.3, 3))
    tokens = [1_990_656, 1_996_800, 1_992_704]
    records = {number: _envelope(tokens=count) for number, count in enumerate(tokens)}
    block = _assess(trials, trials, provenance=records)

    check = block["checks"]["evaluation_point"]
    assert check["verdict"] == "ok"
    assert [group["value"] for group in check["detail"]["values"]] == sorted(tokens)
    assert _validate_confound_block(block, winner_trial=2) == block


@pytest.mark.parametrize(
    ("records", "axis", "groups"),
    [
        pytest.param(
            {0: _envelope(step=1000), 1: _envelope(step=1000), 2: _envelope(step=400)},
            "step",
            [{"value": 400, "trials": [2]}, {"value": 1000, "trials": [0, 1]}],
            id="envelope-step",
        ),
        pytest.param(
            {0: _envelope(tokens=2000), 1: _envelope(tokens=2000), 2: _envelope(tokens=800)},
            "tokens",
            [{"value": 800, "trials": [2]}, {"value": 2000, "trials": [0, 1]}],
            id="truncated-token-budget",
        ),
        pytest.param(
            {0: _wandb(1000), 1: _wandb(1000), 2: _wandb(400)},
            "eval/step",
            [{"value": 400, "trials": [2]}, {"value": 1000, "trials": [0, 1]}],
            id="wandb-step-metric",
        ),
    ],
)
def test_evaluation_point_disagreement_is_heterogeneous(
    records: dict[int, JsonObject], axis: str, groups: list[PositionGroup]
) -> None:
    trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.4, 2), (_COMPLETE, 0.3, 3))
    block = _assess(trials, trials, provenance=records)

    check = block["checks"]["evaluation_point"]
    assert check == {"verdict": "heterogeneous", "detail": {"axis": axis, "values": groups}}
    assert _flagged_checks(block) == ["evaluation_point"]
    short, furthest = groups[0]["value"], groups[1]["value"]
    assert _describe_flagged(block, winner_trial=2)[0] == (
        f"evaluation_point: the winner, trial 2, was measured at {axis} {short}; 1 ranked trial "
        f"fell more than 1% short of the furthest, {furthest}: trial 2 at {short}"
    )


@pytest.mark.parametrize(
    ("records", "reason"),
    [
        pytest.param(
            None,
            "log_regex objectives record no evaluation position",
            id="log_regex",
        ),
        pytest.param(
            {number: _json() for number in range(3)},
            "json objectives record no evaluation position",
            id="json",
        ),
        pytest.param(
            {0: _wandb(1000), 1: _wandb(None), 2: _wandb(None)},
            "trial(s) 1, 2 recorded no eval/step position",
            id="wandb-unlocated",
        ),
    ],
)
def test_evaluation_point_is_not_checked_without_every_position(
    records: dict[int, JsonObject] | None, reason: str
) -> None:
    trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.4, 2), (_COMPLETE, 0.3, 3))
    block = _assess(trials, trials, provenance=records)

    check = block["checks"]["evaluation_point"]
    assert check["verdict"] == "n/a"
    assert reason in check["reason"]


def _ranked_groups(
    trials: list[optuna.trial.FrozenTrial], groups: list[list[int]], reduce: ReduceName = "mean"
) -> list[RankedGroup]:
    """Rank complete grid repeat groups over ``seed`` by ``reduce``."""
    by_number = {trial.number: trial for trial in trials}
    return [
        ranked_group(
            [(number, float(by_number[number].value or 0.0)) for number in members],
            {"x": by_number[members[0]].params["x"]},
            reduce,
        )
        for members in groups
    ]


def _assess_groups(
    trials: list[optuna.trial.FrozenTrial],
    groups: list[list[int]],
    *,
    incomplete: tuple[int, ...] = (),
    reduce: ReduceName = "mean",
) -> dict[str, object]:
    """Assess complete grid repeat groups over ``seed`` by ``reduce``, lowest aggregate winning."""
    by_number = {trial.number: trial for trial in trials}
    ranked_groups = _ranked_groups(trials, groups, reduce)
    best = min(ranked_groups, key=lambda group: (group.aggregate, group.numbers[0]))
    ranked = [by_number[number] for members in groups for number in members]
    return _assess_population(
        trials,
        ranked,
        by_number[best.representative],
        provenance={trial.number: log_regex_provenance() for trial in ranked},
        code_sources={},
        axis=RepeatAxis(key="seed", values=(0, 1, 2), reduce=reduce, slot_size=None),
        groups=ranked_groups,
        incomplete_group=incomplete,
    )


def test_repeats_tie_pools_the_spread_of_every_ranked_group() -> None:
    """Three groups of two seeds share one noise band, worked by hand.

    Variances 0.02, 0.02 and 0.005 pool to 0.015 on df = 3, so pooled_sd = sqrt(0.015) =
    0.122474. Student's t at 3 df is 3.182446 and the standard error of a difference of two
    two-seed means is pooled_sd * sqrt(1/2 + 1/2), so the threshold is 0.389768: the 0.1 gap to
    group 3 is within noise and the 0.55 gap to group 5 is not.
    """
    trials = _trials(
        (_COMPLETE, 1.0, 1, 0),
        (_COMPLETE, 1.2, 1, 1),
        (_COMPLETE, 1.1, 2, 0),
        (_COMPLETE, 1.3, 2, 1),
        (_COMPLETE, 1.6, 3, 0),
        (_COMPLETE, 1.7, 3, 1),
    )
    groups = [[0, 1], [2, 3], [4, 5]]
    block = _assess_groups(trials, groups)

    assert block["ranked_groups"] == groups
    tie = block["checks"]["tie"]
    assert tie["verdict"] == "heterogeneous"
    assert tie["detail"] == {
        "tied_trials": [],
        "within_noise": [3],
        "pooled_sd": pytest.approx(math.sqrt(0.015)),
        "df": 3,
        **_NO_REPEATED_RUNS,
    }
    ranked = _ranked_groups(trials, groups)
    (comparison,) = tie_group_comparisons(ranked[0], ranked)
    assert (comparison["trial_number"], comparison["gap"], comparison["threshold"]) == (
        3,
        pytest.approx(0.1),
        pytest.approx(3.182446 * math.sqrt(0.015)),
    )
    assert _validate_confound_block(block, winner_trial=1) == block
    (line,) = _describe_flagged(block, winner_trial=1, groups=ranked)
    assert line == (
        "tie: 1 group is within noise of the winner, threshold 0.389768 (sd 0.122474 pooled "
        "over 3 configurations, df 3): group 3 at gap 0.1"
    )
    assert _confound_summary(
        block, winner_trial=1, extractor_kind="json_envelope", persistent=True
    )["tie"] == {
        "verdict": "heterogeneous",
        "remedy": _GROUP_SPREAD_REMEDY,
        "tied_trials": 0,
        "within_noise": 1,
        "pooled_sd": pytest.approx(math.sqrt(0.015)),
        "df": 3,
        "repeated_configurations": None,
        "widest_difference": None,
        "lead": None,
    }


def test_repeats_median_reducer_flags_only_an_exact_tie_and_judges_no_noise() -> None:
    """A median's sampling spread is unknown at a few seeds, so median groups get no band.

    Equal medians are still an exact tie and flag the check. Without one the check is n/a,
    never ok, because seed noise was not judged. The same members ranked by mean compare
    against the pooled band.
    """
    trials = _trials(
        (_COMPLETE, 1.0, 1, 0),
        (_COMPLETE, 1.0, 1, 1),
        (_COMPLETE, 1.0, 1, 2),
        (_COMPLETE, 1.0, 2, 0),
        (_COMPLETE, 1.0, 2, 1),
        (_COMPLETE, 3.0, 2, 2),
    )
    groups = [[0, 1, 2], [3, 4, 5]]

    median = _assess_groups(trials, groups, reduce="median")
    assert median["checks"]["tie"] == {
        "verdict": "heterogeneous",
        "detail": {
            "tied_trials": [5],
            "within_noise": None,
            "pooled_sd": None,
            "df": None,
            **_NO_REPEATED_RUNS,
        },
    }
    assert _validate_confound_block(median, winner_trial=2) == median
    assert _describe_flagged(median, winner_trial=2) == [
        "tie: group 5 matched the winner's median exactly"
    ]
    assert _confound_summary(
        median, winner_trial=2, extractor_kind="json_envelope", persistent=True
    )["tie"] == {
        "verdict": "heterogeneous",
        "remedy": None,
        "tied_trials": 1,
        "within_noise": None,
        "pooled_sd": None,
        "df": None,
        "repeated_configurations": None,
        "widest_difference": None,
        "lead": None,
    }
    # The tied group is listed for show-winners and MCP at gap 0, without a band to judge it by.
    winner = ranked_group([(0, 1.0), (1, 1.0), (2, 1.0)], {"x": 1}, "median")
    tied = ranked_group([(3, 1.0), (4, 1.0), (5, 3.0)], {"x": 2}, "median")
    assert tie_group_comparisons(winner, [winner, tied]) == [
        {"trial_number": 5, "params": {"x": 2}, "gap": 0.0, "combined_se": None, "threshold": None}
    ]
    apart = _trials(
        (_COMPLETE, 1.0, 1, 0),
        (_COMPLETE, 1.0, 1, 1),
        (_COMPLETE, 1.0, 1, 2),
        (_COMPLETE, 1.0, 2, 0),
        (_COMPLETE, 2.0, 2, 1),
        (_COMPLETE, 3.0, 2, 2),
    )
    apart_tied = ranked_group([(3, 1.0), (4, 2.0), (5, 3.0)], {"x": 2}, "median")
    assert tie_group_comparisons(winner, [winner, apart_tied]) == []
    assert _assess_groups(apart, groups, reduce="median")["checks"]["tie"] == {
        "verdict": "n/a",
        "reason": "reduce: median has no noise band, and no group matched the winner's median "
        "exactly",
    }
    mean = _assess_groups(trials, groups)
    assert mean["checks"]["tie"]["detail"]["within_noise"] == [5]
    assert mean["checks"]["tie"]["detail"]["df"] == 4


def _winner_repeated() -> list[optuna.trial.FrozenTrial]:
    """Trials where the winner's configuration and the runner-up's each ran twice.

    x=3 ran trials 3 and 7 at 0.412 and 0.431; x=6 ran trials 5 and 8 at 0.420 and 0.425, so
    its best, trial 5, is the best other configuration, 0.008 behind the winner.
    """
    return _trials(
        (_COMPLETE, 0.50, 1),
        (_COMPLETE, 0.47, 2),
        (_COMPLETE, 0.46, 4),
        (_COMPLETE, 0.412, 3),
        (_COMPLETE, 0.45, 5),
        (_COMPLETE, 0.420, 6),
        (_COMPLETE, 0.44, 7),
        (_COMPLETE, 0.431, 3),
        (_COMPLETE, 0.425, 6),
    )


def test_lead_within_the_spread_of_repeated_runs_flags_the_tie() -> None:
    """The widest repeated-run difference, 0.019, is at least the winner's 0.008 lead.

    The narrower pair, trials 5 and 8 at 0.005 apart, is not the one stated. The warning
    needs the study's trials for the two scores.
    """
    trials = _winner_repeated()
    block = _assess(trials, trials)

    assert block["checks"]["tie"] == {
        "verdict": "heterogeneous",
        "detail": {
            "tied_trials": [],
            "within_noise": None,
            "pooled_sd": None,
            "df": None,
            "repeated_configurations": 2,
            "widest_repeat": [3, 7],
            "widest_difference": pytest.approx(0.019),
            "runner_up": 5,
            "lead": pytest.approx(0.008),
        },
    }
    assert _describe_flagged(block, winner_trial=3, trials=trials) == [
        "tie: trials 3 and 7 ran one configuration and scored 0.412 and 0.431, 0.019 apart, at "
        "least the winner's 0.008 lead over the best other configuration, trial 5"
    ]
    with pytest.raises(ValueError, match="described from the study's trials"):
        _describe_flagged(block, winner_trial=3)
    summary = _confound_summary(block, winner_trial=3, extractor_kind="log_regex", persistent=True)
    assert summary["flagged"] == ["tie"]
    assert summary["tie"] == {
        "verdict": "heterogeneous",
        "remedy": _REPEAT_SPREAD_REMEDY,
        "tied_trials": 0,
        "within_noise": None,
        "pooled_sd": None,
        "df": None,
        "repeated_configurations": 2,
        "widest_difference": pytest.approx(0.019),
        "lead": pytest.approx(0.008),
    }


def test_lead_beyond_the_spread_of_repeated_runs_records_it_without_flagging() -> None:
    """Runs of one configuration 0.003 apart leave the winner's 0.008 lead unflagged."""
    trials = _trials(
        (_COMPLETE, 0.412, 3),
        (_COMPLETE, 0.415, 3),
        (_COMPLETE, 0.420, 6),
    )
    block = _assess(trials, trials)

    tie = block["checks"]["tie"]
    assert tie["verdict"] == "ok"
    assert tie["detail"]["widest_repeat"] == [0, 1]
    assert (tie["detail"]["runner_up"], tie["detail"]["lead"]) == (2, pytest.approx(0.008))
    assert _describe_flagged(block, winner_trial=0, trials=trials) == []
    summary = _confound_summary(block, winner_trial=0, extractor_kind="log_regex", persistent=True)
    assert summary["flagged"] == []
    assert (summary["tie"]["remedy"], summary["tie"]["widest_difference"]) == (
        None,
        pytest.approx(0.003),
    )


@pytest.mark.parametrize("winner_ran_twice", [True, False], ids=["winner", "nearest"])
def test_a_diverged_configuration_never_sets_the_noise_of_the_leaders(
    winner_ran_twice: bool,
) -> None:
    """Two runs of a configuration near divergence score 3.1 and 9.8. The winner's lead of 0.05 is judged by its own two runs, or by the runner-up's, which agree within 0.003."""
    trials = _trials(
        (_COMPLETE, 0.500, 2),
        (_COMPLETE, 0.503, 2) if winner_ran_twice else (_COMPLETE, 0.550, 3),
        (_COMPLETE, 0.553, 3),
        (_COMPLETE, 3.1, 10),
        (_COMPLETE, 9.8, 10),
    )

    tie = _assess(trials, trials)["checks"]["tie"]

    assert tie["verdict"] == "ok"
    assert tie["detail"]["repeated_configurations"] == 2
    assert tie["detail"]["widest_repeat"] == ([0, 1] if winner_ran_twice else [1, 2])
    assert tie["detail"]["widest_difference"] == pytest.approx(0.003)


def test_repeats_of_a_configuration_far_from_the_leaders_flag_nothing() -> None:
    """Only a poor configuration ran twice, 4.1 apart. The winner leads the runner-up by 0.25, and nothing measured the noise of either, so the record counts the repeat and makes no claim about the lead."""
    trials = _trials(
        (_COMPLETE, 19.2, 10),
        (_COMPLETE, 2.07, 3),
        (_COMPLETE, 2.32, 2),
        (_COMPLETE, 15.1, 10),
    )
    block = _assess(trials, trials)

    tie = block["checks"]["tie"]
    assert tie["verdict"] == "ok"
    assert tie["detail"]["repeated_configurations"] == 1
    names = ("widest_repeat", "widest_difference", "runner_up", "lead")
    assert [tie["detail"][name] for name in names] == [None] * 4
    assert _validate_confound_block(block, winner_trial=1) == block


def test_lead_compares_against_the_closest_other_configuration_when_maximizing() -> None:
    """Under maximize the best other configuration is the highest one below the winner.

    x=2's best run, trial 1 at 0.88, trails the winner's 0.90 by 0.02, inside the 0.05
    between x=2's two runs; trial 3 at 0.50 is the lowest value and is not the runner-up.
    """
    trials = _trials(
        (_COMPLETE, 0.90, 1),
        (_COMPLETE, 0.88, 2),
        (_COMPLETE, 0.83, 2),
        (_COMPLETE, 0.50, 3),
    )
    block = _assess_population(
        trials,
        trials,
        trials[0],
        provenance={trial.number: log_regex_provenance() for trial in trials},
        code_sources={},
    )

    detail = block["checks"]["tie"]["detail"]
    assert block["checks"]["tie"]["verdict"] == "heterogeneous"
    assert (detail["widest_repeat"], detail["runner_up"]) == ([1, 2], 1)
    assert (detail["widest_difference"], detail["lead"]) == (
        pytest.approx(0.05),
        pytest.approx(0.02),
    )
    assert _describe_flagged(block, winner_trial=0, trials=trials) == [
        "tie: trials 1 and 2 ran one configuration and scored 0.88 and 0.83, 0.05 apart, at "
        "least the winner's 0.02 lead over the best other configuration, trial 1"
    ]


def test_exact_tie_is_the_statement_when_repeated_runs_also_hold() -> None:
    """An exact tie is a lead of zero, so it keeps its own warning and remedy."""
    trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.5, 2), (_COMPLETE, 0.6, 2))
    block = _assess(trials, trials)

    detail = block["checks"]["tie"]["detail"]
    assert (detail["tied_trials"], detail["lead"], detail["runner_up"]) == ([1], 0.0, 1)
    assert _describe_flagged(block, winner_trial=0, trials=trials) == [
        "tie: trial 1 matched the winner's value exactly with different params"
    ]
    summary = _confound_summary(block, winner_trial=0, extractor_kind="log_regex", persistent=True)
    assert summary["tie"]["remedy"] == _NOISE_REMEDY


def test_without_repeated_runs_the_tie_check_reports_as_before() -> None:
    """No configuration ran twice: the warning and remedy are the exact-tie ones or nothing.

    One configuration measured twice with no other one has no lead to compare, so it stays
    not checked.
    """
    tied = _all_checked()
    assert tied["checks"]["tie"]["detail"] == {
        "tied_trials": [1],
        "within_noise": None,
        "pooled_sd": None,
        "df": None,
        "repeated_configurations": 0,
        "widest_repeat": None,
        "widest_difference": None,
        "runner_up": None,
        "lead": None,
    }
    assert _describe_flagged(tied, winner_trial=0)[-1] == (
        "tie: trial 1 matched the winner's value exactly with different params"
    )
    apart = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.4, 2))
    clean = _assess(apart, apart)
    assert clean["checks"]["tie"]["verdict"] == "ok"
    assert _describe_flagged(clean, winner_trial=1, trials=apart) == []
    assert _confound_summary(clean, winner_trial=1, extractor_kind="log_regex", persistent=True)[
        "tie"
    ] == {
        "verdict": "ok",
        "remedy": None,
        "tied_trials": 0,
        "within_noise": None,
        "pooled_sd": None,
        "df": None,
        "repeated_configurations": 0,
        "widest_difference": None,
        "lead": None,
    }

    alone = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.7, 1))
    assert _assess(alone, alone)["checks"]["tie"] == {
        "verdict": "n/a",
        "reason": "only one configuration was ranked",
    }


def test_repeated_run_fields_round_trip_and_reject_a_partial_record() -> None:
    """The persisted fields survive YAML and validation; a half-set record does not read."""
    trials = _winner_repeated()
    block = _assess(trials, trials)
    reread = yaml.safe_load(yaml.safe_dump(json.loads(json.dumps(block))))
    assert _validate_confound_block(reread, winner_trial=3) == block

    with pytest.raises(ValueError, match="set without a repeated configuration"):
        _validate_confound_block(
            _mutated(("checks", "tie", "detail", "repeated_configurations"), 0, block),
            winner_trial=3,
        )
    with pytest.raises(ValueError, match="repeated-run fields are malformed"):
        _validate_confound_block(
            _mutated(("checks", "tie", "detail", "widest_repeat"), [7], _assess(trials, trials)),
            winner_trial=3,
        )


def _mutated(
    path: tuple[str, ...], value: object, block: ConfoundBlock | None = None
) -> Mapping[str, object]:
    """Return a valid block with the value at ``path`` replaced, or deleted for ``...``."""
    if block is None:
        trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.4, 2))
        block = _assess(trials, trials)
    target: object = block
    for key in path[:-1]:
        assert isinstance(target, dict)
        target = target[key]
    assert isinstance(target, dict)
    if value is ...:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return block


def _all_checked() -> ConfoundBlock:
    """Assess two ranked trials that tie on distinct params beside one failure."""
    trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.5, 2), (_FAIL, None, 3))
    return _assess(trials, trials[:2], provenance={0: _envelope(), 1: _envelope()})


def _evaluation(verdict: str, *groups: tuple[int, list[int]]) -> dict[str, object]:
    values = [{"value": value, "trials": trials} for value, trials in groups]
    return {"verdict": verdict, "detail": {"axis": "step", "values": values}}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        pytest.param(("checks", "evaluation_point", "verdict"), "heterogeneous", id="eval"),
        pytest.param(("checks", "survivorship", "verdict"), "ok", id="survivorship"),
        pytest.param(("checks", "tie", "verdict"), "ok", id="tie"),
        pytest.param(
            ("checks", "evaluation_point"), _evaluation("ok", (1000, [0])), id="eval-one-trial"
        ),
        pytest.param(("checks", "survivorship", "detail", "ranked"), 3, id="count"),
        pytest.param(("checks", "tie", "detail", "tied_trials"), [7], id="tie-unranked"),
        pytest.param(("checks", "tie"), {"verdict": "n/a", "reason": "skipped"}, id="tie-n/a"),
        pytest.param(("ranked_trials",), [0], id="single-ranked"),
    ],
)
def test_validator_reads_recorded_verdicts_without_rejudging_them(
    path: tuple[str, ...], value: object
) -> None:
    """A verdict another rule would reach, or counts that disagree with the ranked trials, still read.

    The winner file's manifest hash catches tampering, so a reader that re-judged the block
    would only turn a changed rule into an unreadable publication.
    """
    block = _mutated(path, value, _all_checked())
    assert _validate_confound_block(block, winner_trial=0) == block


def test_summary_exposes_the_evaluation_axis_without_checkpoint_paths() -> None:
    """The agent-visible projection retains the evaluation axis and excludes checkpoint paths."""
    trials = _trials((_COMPLETE, 0.5, 1), (_COMPLETE, 0.5, 2), (_FAIL, None, 3))
    block = _assess(
        trials,
        trials[:2],
        provenance={
            0: _envelope(checkpoint="/abs/ckpt.pt", tokens=2000),
            1: _envelope(tokens=1000),
        },
    )

    summary = _confound_summary(
        block, winner_trial=0, extractor_kind="json_envelope", persistent=True
    )

    assert summary == {
        "flagged": ["evaluation_point", "survivorship", "tie"],
        "evaluation_point": {
            "verdict": "heterogeneous",
            "axis": "tokens",
            "remedy": _evaluation_point_remedy("json_envelope", axis="tokens"),
            "distinct_values": 2,
            "winner_value": 2000,
        },
        "survivorship": {
            "verdict": "heterogeneous",
            "remedy": (
                "Fix the failure, then raise the phase's n_trials and rerun: a grid, a fixed "
                "configuration and seeded random repeats retry their failed attempts, and "
                "another sampler draws new configurations."
            ),
            "ranked": 2,
            "infeasible": 0,
            "failed": 1,
            "failed_trials": [2],
        },
        "tie": {
            "verdict": "heterogeneous",
            "remedy": _NOISE_REMEDY,
            "tied_trials": 1,
            "within_noise": None,
            "pooled_sd": None,
            "df": None,
            "repeated_configurations": 0,
            "widest_difference": None,
            "lead": None,
        },
        "code_revision": {
            "verdict": "n/a",
            "remedy": None,
            "states": None,
            "uncommitted": None,
        },
    }
    rendered = json.dumps(summary)
    assert "/abs/ckpt.pt" not in rendered
    assert summary["evaluation_point"]["axis"] == "tokens"


@pytest.mark.integration
def test_published_survivorship_remedy_keeps_compatible_dependent_studies(
    tmp_path: Path,
) -> None:
    """Following the CLI and MCP remedy reuses every study whose inherited values still match."""
    ready = tmp_path / "ready"
    trainer = write_trainer(
        tmp_path,
        f"""
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, required=True)
        args, _ = parser.parse_known_args()
        if args.x == 2 and not Path({str(ready)!r}).exists():
            raise SystemExit(1)
        print(f"x={{args.x}}")
        """,
    )
    parent = Phase(
        name="parent",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": IntParam(type="int", low=1, high=2)},
    )
    child = Phase(name="child", inherits=["parent"], n_trials=1, gpu_policy="none")
    grandchild = Phase(name="grandchild", inherits=["child"], n_trials=1, gpu_policy="none")
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[parent, child, grandchild]
    )
    winners = run_experiment(experiment)
    assert list(winners) == ["parent", "child", "grandchild"]
    assert winners["parent"].params == {"x": 1}
    remedy_part = "Dependent studies keep their trials if their inherited values still match."

    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    shown = invoke_cli(["show-winners", str(config)])
    parent_output = shown.output.split("=== parent ===", 1)[1].split("=== child ===", 1)[0]
    cli_remedy = yaml.safe_load(parent_output)["confound"]["survivorship"]["remedy"]
    assert remedy_part in cli_remedy

    generation = published_generation_id(experiment)
    mcp = capture_result_snapshot(experiment, generation_id=generation, engine_winners=winners)
    assert mcp["winners"][0]["confound"]["survivorship"]["remedy"] == cli_remedy

    ready.touch()
    enlarged = parent.model_copy(update={"n_trials": 3})
    topup = experiment.model_copy(update={"phases": [enlarged, child, grandchild]})
    result = run_experiment(topup)
    assert result["child"].source == winners["child"].source
    assert result["grandchild"].source == winners["grandchild"].source
    trials = phase_study(experiment, "parent").trials
    assert len(trials) == 3
    assert trials[-1].state == _COMPLETE
    assert trials[-1].params == {"x": 2}


def test_confound_block_never_moves_a_downstream_fingerprint() -> None:
    """An observation must never invalidate a study or block a top-up."""
    experiment = make_experiment(
        phases=[
            Phase(name="parent", n_trials=1),
            Phase(name="child", n_trials=1, inherits=["parent"]),
        ]
    )
    child = experiment.phases[1]
    trials = _trials((_COMPLETE, 0.5, 1), (_FAIL, None, 2))
    flagged = _assess(trials, trials[:1])
    clean = _assess(trials[:1], trials[:1])
    assert _flagged_checks(flagged) != _flagged_checks(clean)

    fingerprints = {
        _phase_fingerprint(
            experiment,
            child,
            {
                "parent": Winner(
                    trial_number=0,
                    params={"x": 1},
                    effective_overrides={"x": 1},
                    metric=0.5,
                    confound=block,
                )
            },
        )
        for block in (flagged, clean, None)
    }
    assert len(fingerprints) == 1


def _published_winner(experiment: Experiment) -> tuple[Path, JsonObject]:
    """Return the published winner path and payload for phase ``p``."""
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    path = _generation_winner_path(experiment, generation_id, "p")
    return path, winner_payload(experiment, generation_id)


@pytest.mark.integration
def test_top_up_reselection_publishes_a_fresh_block_for_its_larger_population(
    tmp_path: Path,
) -> None:
    """Verdicts belong to the selection, not to the trial it re-selects."""
    experiment = make_experiment(persistent=tmp_path, trainer=write_constant_trainer(tmp_path))
    run_experiment(experiment)
    _, first = _published_winner(experiment)

    phase = experiment.phases[0].model_copy(update={"n_trials": 3})
    run_experiment(experiment.model_copy(update={"phases": [phase]}))
    _, second = _published_winner(experiment)

    assert second["winner_source"] == first["winner_source"]
    assert first["confound"]["ranked_trials"] == [0, 1]
    assert second["confound"]["ranked_trials"] == [0, 1, 2]
    assert second["confound"]["checks"]["tie"]["detail"] == {
        "tied_trials": [1, 2],
        "within_noise": None,
        "pooled_sd": None,
        "df": None,
        "repeated_configurations": 0,
        "widest_repeat": None,
        "widest_difference": None,
        "runner_up": None,
        "lead": None,
    }


def _confound_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the selection confound warnings logged since the last clear."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "phasesweep.engine.selection"
        and any(f"{check}: " in record.getMessage() for check in CONFOUND_CHECKS)
    ]


@pytest.mark.integration
def test_inheriting_phases_keep_verdicts_without_repeating_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Inherited verdicts remain intact in both launch paths without repeated warnings."""
    caplog.set_level(logging.WARNING, logger="phasesweep")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        phases=[
            Phase(
                name="parent",
                n_trials=2,
                sampler=Sampler(type="random", seed=0),
                search_space={"x": IntParam(type="int", low=0, high=10)},
            ),
            Phase(
                name="child",
                n_trials=1,
                inherits=["parent"],
                sampler=Sampler(type="random", seed=0),
                search_space={"y": IntParam(type="int", low=0, high=10)},
            ),
        ],
    )
    first = run_experiment(experiment)
    in_process = _confound_warnings(caplog)
    caplog.clear()
    second = run_experiment(experiment, from_phase="child")
    resumed = _confound_warnings(caplog)

    # The constant trainer ties both parent trials with different params.
    assert first["parent"].confound is not None
    assert _flagged_checks(first["parent"].confound) == ["tie"]
    assert second["parent"].confound == first["parent"].confound
    assert set(CONFOUND_CHECKS) == set(second["parent"].confound["checks"])
    # Only the parent's own selection warns; the child inherits its winner silently, and the
    # resume that skips the parent replays its verdicts without warning again.
    assert len(in_process) == 1
    assert in_process[0].startswith("[parent] tie: trial 1 matched the winner's value exactly")
    assert resumed == []


@pytest.mark.integration
def test_seeded_random_over_a_small_categorical_reports_a_lead_within_repeated_runs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Three seeded draws from two choices repeat one, and its runs differ by more than the lead.

    Seed 3 draws widths 32, 16, 32. The trainer scores width 16 at 0.40 and width 32 at 0.41
    on a configuration's first run and 0.1 higher on any later run, so the winner, trial 1,
    leads trial 0 by 0.01 and trials 0 and 2 are 0.1 apart. The warning, the published
    record, show-winners and the MCP result all carry it.
    """
    caplog.set_level(logging.WARNING, logger="phasesweep")
    runs = tmp_path / "runs-seen"
    runs.mkdir()
    trainer = write_trainer(
        tmp_path,
        f"""
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--width", type=int, required=True)
        args, _ = parser.parse_known_args()
        seen = Path({str(runs)!r}) / str(args.width)
        later = seen.exists()
        seen.touch()
        print(f"x={{ {{16: 0.40, 32: 0.41}}[args.width] + (0.1 if later else 0.0) }}")
        """,
    )
    phase = Phase(
        name="p",
        n_trials=3,
        sampler=Sampler(type="random", seed=3),
        search_space={"width": CategoricalParam(type="categorical", choices=[16, 32])},
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[phase])
    winners = run_experiment(experiment)

    assert [trial.params["width"] for trial in phase_study(experiment, "p").trials] == [32, 16, 32]
    assert winners["p"].trial_number == 1
    assert _confound_warnings(caplog) == [
        "[p] tie: trials 0 and 2 ran one configuration and scored 0.41 and 0.51, 0.1 apart, at "
        "least the winner's 0.01 lead over the best other configuration, trial 0"
    ]

    _, published = _published_winner(experiment)
    detail = published["confound"]["checks"]["tie"]["detail"]
    assert (detail["repeated_configurations"], detail["widest_repeat"], detail["runner_up"]) == (
        1,
        [0, 2],
        0,
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    shown = yaml.safe_load(invoke_cli(["show-winners", str(config)]).output.split("=== p ===")[1])
    assert shown["confound"]["tie"]["remedy"] == _REPEAT_SPREAD_REMEDY
    mcp = capture_result_snapshot(
        experiment, generation_id=published_generation_id(experiment), engine_winners=winners
    )
    tie = mcp["winners"][0]["confound"]["tie"]
    assert (tie["repeated_configurations"], tie["widest_difference"], tie["lead"]) == (
        1,
        pytest.approx(0.1),
        pytest.approx(0.01),
    )
    assert not {"widest_repeat", "runner_up", "params"} & set(tie)
