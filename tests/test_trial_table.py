"""The ``status --trials`` tables: row order, progress, winners and repeat groups, built from trial tables directly."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Repeats, Sampler
from phasesweep.engine.read import RepeatGroupView, TrialTable, TrialTables
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.trial_table import render_trial_tables
from tests.conftest import (
    eval_loss_metric,
    invoke_cli_boundary,
    make_experiment,
    terminal_stream,
)

GENERATION = "6413d5c1edd5475998cfadd4d3b59980"


def _phase(name: str, **space: CategoricalParam | FloatParam | IntParam) -> Phase:
    """Build a phase whose search space is ``space``, in the given order."""
    return Phase(
        name=name, n_trials=6, sampler=Sampler(type="random", seed=0), search_space=dict(space)
    )


def _row(
    trial: int,
    value: float | None,
    params: JsonObject,
    *,
    state: str = "COMPLETE",
    winner: bool = False,
    **extra: JsonValue,
) -> JsonObject:
    """Build one trial row; ``extra`` carries the optional columns the row has."""
    return {
        "trial": trial,
        "state": state,
        "value": value,
        "params": params,
        "duration_s": 0.5,
        **extra,
        "winner": "*" if winner else "",
    }


def _table(
    phase: str,
    rows: list[JsonObject],
    *,
    groups: tuple[RepeatGroupView, ...] = (),
    uncounted: tuple[tuple[str, int], ...] = (),
) -> TrialTable:
    """Build a table of a six-trial target whose columns are the core ones plus every optional key a row carries."""
    core = ("trial", "state", "value", "params", "duration_s", "trial_dir")
    optional = {key for row in rows for key in row} - {*core, "winner"}
    columns = (*core, *sorted(optional), "winner")
    return TrialTable(
        phase=phase,
        available=True,
        columns=columns,
        rows=tuple({name: row.get(name) for name in columns} for row in rows),
        finished=len(rows) - sum(count for _state, count in uncounted),
        target=6,
        uncounted=uncounted,
        groups=groups,
        refusal=None,
    )


def _render(
    *phases: Phase, tables: tuple[TrialTable, ...], winners: dict[str, tuple[str, bool]]
) -> list[str]:
    """Render ``tables`` at 80 columns with these winner generations and return the lines."""
    view = TrialTables(
        experiment="t",
        published_generation_id=GENERATION,
        publication_integrity="ok",
        publication_error=None,
        phases=tables,
        represented_generation_id=GENERATION,
        winner_generations=winners,
    )
    experiment = make_experiment(phases=list(phases), metric=eval_loss_metric("minimize"))
    return render_trial_tables(view, experiment, csv_root=None, width=80, color=False).splitlines()


def test_repeat_groups_mark_every_member_of_the_winning_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeats phase marks every winning member, lists each one's directory, and shows an incomplete group without an aggregate."""
    monkeypatch.chdir(tmp_path)
    phase = _phase("r", x=IntParam(type="int", low=0, high=10)).model_copy(
        update={"repeats": Repeats(key="seed", values=[0, 1, 2])}
    )
    members = [
        _row(
            trial,
            value,
            {"x": x, "seed": seed},
            repeat_group=group,
            winner=x == 3,
            trial_dir=str(tmp_path / f"runs/r/trial_{trial:05d}"),
        )
        for trial, (x, seed, value, group) in enumerate(
            [(3, 0, 0.5, 2), (3, 1, 0.7, 2), (3, 2, 0.9, 2), (1, 0, 1.0, 5), (1, 1, 2.0, 5)]
        )
    ]
    groups = (
        RepeatGroupView(
            group=2, params={"x": 3}, n=3, expected=3, reduce="mean", aggregate=0.7, mean=0.7,
            sd=0.2, min=0.5, max=0.9, eligible=True, winner=True,
            observed={}, observed_n={},
        ),
        RepeatGroupView(
            group=5, params={"x": 1}, n=2, expected=3, reduce="mean", aggregate=None, mean=1.5,
            sd=0.7071, min=1.0, max=2.0, eligible=False, winner=False,
            observed={}, observed_n={},
        ),
    )  # fmt: skip

    lines = _render(
        phase, tables=(_table("r", members, groups=groups),), winners={"r": (GENERATION, True)}
    )

    assert [" ".join(line.split()) for line in lines[3:]] == [
        "r: 5 of 6 trials, eval_loss (lower is better)",
        "trial eval_loss x seed group state time",
        "3 1 1 0 5 COMPLETE 0.5s",
        "4 2 1 1 5 COMPLETE 0.5s",
        "winner 0 0.5 3 0 2 COMPLETE 0.5s",
        "winner 1 0.7 3 1 2 COMPLETE 0.5s",
        "winner 2 0.9 3 2 2 COMPLETE 0.5s",
        "winner trial 0 directory: runs/r/trial_00000",
        "winner trial 1 directory: runs/r/trial_00001",
        "winner trial 2 directory: runs/r/trial_00002",
        "",
        "Repeat groups:",
        "group x n/expected reduce aggregate mean sd min max eligible",
        "5 1 2/3 mean - 1.5 0.7071 1 2 no",
        "winner 2 3 3/3 mean 0.7 0.7 0.2 0.5 0.9 yes",
    ]


def test_rows_with_different_key_sets_show_a_dash_and_sort_by_value() -> None:
    """Rows sort by the searched values in config order, choices as listed and missing ones last, and an interrupted trial shows without counting."""
    phase = _phase(
        "p",
        act=CategoricalParam(type="categorical", choices=["silu", "relu"]),
        a=FloatParam(type="float", low=1e-5, high=1e-1, log=True),
    )
    rows = [
        _row(0, 1.0, {"a": 0.001, "act": "relu"}),
        _row(1, 2.0, {"a": 0.0001}),
        _row(2, 3.0, {"act": "silu", "a": 0.03162277}),
        _row(3, 4.0, {"act": "silu", "a": 0.0001, "extra": "z"}),
        _row(4, None, {"act": "silu", "a": 0.0001}, state="INTERRUPTED"),
    ]

    lines = _render(phase, tables=(_table("p", rows, uncounted=(("INTERRUPTED", 1),)),), winners={})

    assert lines[3:] == [
        "p: 4 of 6 trials (1 interrupted), eval_loss (lower is better)",
        "          trial  eval_loss  act         a  extra  state        time",
        "              3          4  silu   0.0001  z      COMPLETE     0.5s",
        "              4          -  silu   0.0001  -      INTERRUPTED  0.5s",
        "              2          3  silu  0.03162  -      COMPLETE     0.5s",
        "              0          1  relu    0.001  -      COMPLETE     0.5s",
        "              1          2  -      0.0001  -      COMPLETE     0.5s",
    ]


def test_winners_from_different_generations_name_each_phases_own() -> None:
    """When winner generations differ the header says so and each phase names its source."""
    space = {"x": IntParam(type="int", low=0, high=9)}
    other = "0123456789abcdef0123456789abcdef"
    tables = tuple(_table(name, [_row(0, 0.2, {"x": 1}, winner=True)]) for name in ("a", "b"))

    lines = _render(
        _phase("a", **space),
        _phase("b", **space),
        tables=tables,
        winners={"a": (GENERATION, True), "b": (other, False)},
    )

    assert lines[1].startswith("winners come from different generations")
    for heading, source in (("a: ", f"published generation {GENERATION}"), ("b: ", other)):
        (row,) = [index for index, line in enumerate(lines) if line.endswith(source)]
        assert lines[row - 1].startswith(heading)


@pytest.mark.integration
def test_status_trials_styles_the_winner_on_a_terminal_unless_no_color_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The winner is colored on a terminal, and ``NO_COLOR`` removes the color and nothing else."""
    config = tmp_path / "starter.yaml"
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert invoke_cli_boundary(["init", "-o", str(config)], monkeypatch) == 0
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    shown = []
    for no_color in ("", "1"):
        monkeypatch.setenv("NO_COLOR", no_color)
        with terminal_stream("stdout", 100) as out:
            assert invoke_cli_boundary(["status", str(config), "--trials"], monkeypatch) == 0
        shown.append(out.text)

    colored, plain = shown
    assert "\x1b[1;32mwinner\x1b[0m" in colored
    assert "\x1b" not in plain
    assert re.sub(r"\x1b\[[0-9;]*m", "", colored) == plain
