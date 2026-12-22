"""The closing summary of a run: exact text of its blocks at 80 and 60 columns."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from phasesweep.config.models import Phase
from phasesweep.engine.paths import _trials_csv_path
from phasesweep.engine.run import TerminalReport
from phasesweep.engine.state import PhaseCounts, Winner
from phasesweep.next_steps import closing_block, output_stamps
from phasesweep.run_report import phase_start, summary
from phasesweep.runtime.terminal import display_path
from tests.conftest import grid_experiment, make_experiment


def _counts(**counts: int) -> PhaseCounts:
    """Build phase counts from the state names a test names."""
    return PhaseCounts(**counts)


STARTER_WINNERS = {
    "depth": Winner(
        trial_number=0, params={"model.n_layers": 8}, effective_overrides={}, metric=0.3
    ),
    "learning_rate": Winner(
        trial_number=0, params={"optimizer.lr": 0.0003}, effective_overrides={}, metric=0.3
    ),
}


def test_summary_of_a_resumed_run_with_failures_and_a_skipped_phase() -> None:
    """Zero counts are omitted, earlier trials count in the headline, skipped phases say so."""
    block = summary(
        grid_experiment(),
        elapsed=125.4,
        counts={
            "learning_rate": _counts(complete=3, infeasible=1, failed=2, interrupted=1, earlier=4)
        },
        winners=STARTER_WINNERS,
        from_phase="learning_rate",
        written=["runs/phasesweep_starter/learning_rate/trials.csv"],
        next_command="phasesweep status 'my config.yaml' --set workdir=/data/x --trials",
        show_winners_command="phasesweep show-winners 'my config.yaml' --set workdir=/data/x",
        width=60,
        color=False,
    )
    assert block == [
        "",
        "Finished in 2m05s: 1 phase, 6 trials, 4 from a previous run",
        "",
        "  depth          skipped",
        "                 winner  trial 0  eval_loss 0.3",
        "                         model.n_layers=8",
        "  learning_rate  3 complete, 2 failed,",
        "                 1 infeasible (1 interrupted)",
        "                 winner  trial 0  eval_loss 0.3",
        "                         optimizer.lr=0.0003",
        "",
        "Written",
        "  runs/phasesweep_starter/learning_rate/trials.csv",
        "",
        # A command is pasted, so it is never broken, even past the width.
        "Next: phasesweep status 'my config.yaml' --set workdir=/data/x --trials",
    ]
    assert all(len(line) <= 60 for line in block[:-1])


def test_a_phase_line_keeps_its_taken_count_beside_the_complete_count_it_is_part_of() -> None:
    """With failures, the taken clause follows the complete count directly, so it never reads as a failed trial having been taken."""

    def line(width: int) -> list[str]:
        block = summary(
            grid_experiment(),
            elapsed=3.0,
            counts={"learning_rate": _counts(complete=2, failed=1, taken=1)},
            winners=STARTER_WINNERS,
            from_phase="learning_rate",
            written=[],
            next_command="n",
            show_winners_command="s",
            width=width,
            color=False,
        )
        start = next(i for i, text in enumerate(block) if text.startswith("  learning_rate"))
        end = next(i for i, text in enumerate(block) if "winner  trial" in text and i > start)
        return block[start:end]

    assert line(80) == [
        "  learning_rate  2 complete, 1 of them taken from a parent's winner, 1 failed"
    ]
    assert line(60) == [
        "  learning_rate  2 complete,",
        "                 1 of them taken from a parent's winner,",
        "                 1 failed",
    ]


def test_summary_counts_the_trials_a_parent_filled_apart_from_those_a_phase_trained() -> None:
    """The headline and the phase line say how many trials a parent's winner filled, and the taken ones are not in the previous run's count."""
    counts = {"depth": _counts(complete=2), "learning_rate": _counts(complete=2, taken=1)}

    def block(width: int) -> list[str]:
        return summary(
            grid_experiment(),
            elapsed=3.0,
            counts=counts,
            winners=STARTER_WINNERS,
            from_phase=None,
            written=[],
            next_command="phasesweep status c.yaml --trials",
            show_winners_command="phasesweep show-winners c.yaml",
            width=width,
            color=False,
        )

    assert block(80) == [
        "",
        "Finished in 3.0s: 2 phases, 4 trials (1 taken from a parent's winner), 0 from a",
        "previous run",
        "",
        "  depth          2 complete",
        "                 winner  trial 0  eval_loss 0.3  model.n_layers=8",
        "  learning_rate  2 complete, 1 of them taken from a parent's winner",
        "                 winner  trial 0  eval_loss 0.3  optimizer.lr=0.0003",
        "",
        "Next: phasesweep status c.yaml --trials",
    ]
    assert block(60) == [
        "",
        "Finished in 3.0s: 2 phases, 4 trials (1 taken from a",
        "parent's winner), 0 from a previous run",
        "",
        "  depth          2 complete",
        "                 winner  trial 0  eval_loss 0.3",
        "                         model.n_layers=8",
        "  learning_rate  2 complete,",
        "                 1 of them taken from a parent's winner",
        "                 winner  trial 0  eval_loss 0.3",
        "                         optimizer.lr=0.0003",
        "",
        "Next: phasesweep status c.yaml --trials",
    ]
    replayed = summary(
        grid_experiment(),
        elapsed=0.1,
        counts=counts,
        winners=STARTER_WINNERS,
        from_phase=None,
        written=[],
        next_command="n",
        show_winners_command="s",
        width=100,
        color=False,
        replayed_generation_id="g1",
    )
    assert " ".join(replayed[1:3]) == (
        "Finished in 0.1s: nothing to run, 4 trials (1 taken from a parent's winner) already "
        "finished, and generation g1 already publishes these winners."
    )


@pytest.mark.parametrize(
    ("facts", "reruns", "at_80", "at_60"),
    [
        (
            {"finished": 0, "remaining": 1, "taken": {"depth": 1}},
            0,
            ["learning_rate  1 trial to run, 1 at a time, 1 taken from depth"],
            ["learning_rate  1 trial to run, 1 at a time,", "               1 taken from depth"],
        ),
        (
            {"finished": 2, "remaining": 2, "taken": {"depth": 1}},
            1,
            [
                "learning_rate  2 trials to run, 1 of them a rerun, 1 at a time,",
                "               1 taken from depth, 2 already finished",
            ],
            [
                "learning_rate  2 trials to run, 1 of them a rerun,",
                "               1 at a time, 1 taken from depth,",
                "               2 already finished",
            ],
        ),
        (
            {"finished": 0, "remaining": 0, "taken": {"depth": 2}},
            0,
            ["learning_rate  nothing to run, 2 taken from depth, replaying the recorded result"],
            [
                "learning_rate  nothing to run, 2 taken from depth,",
                "               replaying the recorded result",
            ],
        ),
        (
            {"finished": 0, "remaining": 0, "taken": {"depth": 2}, "taking": True},
            0,
            ["learning_rate  nothing to run, 2 taken from depth"],
            ["learning_rate  nothing to run, 2 taken from depth"],
        ),
        (
            {"finished": 1, "remaining": 0, "taken": {"depth": 1}},
            0,
            [
                "learning_rate  nothing to run, 1 trial already finished, 1 taken from depth,",
                "               replaying the recorded result",
            ],
            [
                "learning_rate  nothing to run, 1 trial already finished,",
                "               1 taken from depth,",
                "               replaying the recorded result",
            ],
        ),
        (
            {"finished": 1, "remaining": 1, "taken": {}},
            0,
            ["learning_rate  1 trial to run, 1 at a time, 1 already finished"],
            ["learning_rate  1 trial to run, 1 at a time,", "               1 already finished"],
        ),
    ],
    ids=[
        "one-take-ahead",
        "reruns-and-finished",
        "takes-replayed",
        "takes-only",
        "finished-and-taken",
        "no-take",
    ],
)
def test_the_phase_start_line_counts_takes_apart_from_trained_trials(
    facts: dict[str, object], reruns: int, at_80: list[str], at_60: list[str]
) -> None:
    """A phase's opening line counts the trials a parent's winner fills as taken, never among those to run or already finished, and a phase with none reads as before."""
    experiment = grid_experiment()

    def lines(width: int) -> list[str]:
        block = phase_start(experiment, experiment.phases[1], reruns=reruns, study=None, **facts)
        return block.render(width, color=False)

    assert lines(80) == at_80
    assert lines(60) == at_60


def test_theclosing_block_lists_a_rewrite_whose_stamp_predates_the_run(tmp_path: Path) -> None:
    """A trials.csv the run replaced is listed even when its stamp is earlier than the run's start, as a filesystem with one-second timestamps dates a write in the run's first second, and an untouched one is not."""
    phases = [Phase(name=name, n_trials=1, gpu_policy="none") for name in ("p", "q")]
    experiment = make_experiment(persistent=tmp_path, phases=phases)
    for phase in phases:
        path = _trials_csv_path(experiment, phase.name)
        path.parent.mkdir(parents=True)
        path.write_text("old rows", encoding="utf-8")
    before = output_stamps(experiment)
    start = time.time()
    rewritten = _trials_csv_path(experiment, "p")
    replacement = rewritten.with_name("trials.csv.tmp")
    replacement.write_text("new rows", encoding="utf-8")
    replacement.replace(rewritten)
    second = int(start) * 1_000_000_000
    os.utime(rewritten, ns=(second, second))
    assert rewritten.stat().st_mtime <= start
    outcome = TerminalReport(
        generation_id="0" * 32,
        primary_error=None,
        cleanup_confirmed=True,
        recovered_attempt_ids=frozenset(),
        uncertain_attempt_ids=frozenset(),
        winners={},
    )
    block = closing_block(
        experiment,
        outcome,
        elapsed=1.0,
        before=before,
        config_path=Path("c.yaml"),
        settings=(),
        from_phase=None,
        width=80,
        color=False,
    )
    assert "  " + display_path(rewritten) in block
    assert "  " + display_path(_trials_csv_path(experiment, "q")) not in block
