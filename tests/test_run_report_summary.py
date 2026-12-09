"""The closing summary of a run: exact text of its blocks at 80 and 60 columns."""

from __future__ import annotations

import os
import time
from pathlib import Path

from phasesweep.config.models import Phase
from phasesweep.engine.paths import _trials_csv_path
from phasesweep.engine.run import TerminalReport
from phasesweep.engine.state import PhaseCounts, Winner
from phasesweep.next_steps import closing_block, output_stamps
from phasesweep.run_report import summary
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
