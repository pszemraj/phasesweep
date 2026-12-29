"""The live run's report: its trial lines, counts, closing summary and the commands it prints."""

from __future__ import annotations

import io
import logging
import re
import shlex
import signal
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

import optuna
import pytest
import yaml
from optuna.distributions import CategoricalDistribution

from phasesweep.config.models import ExecutionContext, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.progress import log_trial_line
from phasesweep.engine.state import FAILURE_REASON_ATTR, PhaseCounts, Winner
from phasesweep.run_report import banner, phase_start, summary, winner_facts
from phasesweep.runtime.console import ConsoleHandler
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.runtime.terminal import REPORT_LOGGER, ReportBlock, command_line
from tests.conftest import (
    grid_experiment,
    invoke_cli_boundary,
    make_experiment,
    stub_run_command,
    write_constant_trainer,
    write_experiment_config,
    write_param_echo_trainer,
)


def test_failed_trial_wraps_its_reason_to_the_terminal(caplog: pytest.LogCaptureFixture) -> None:
    """A failed trial's cause hangs under ``reason:`` on a narrow terminal and stays one line in the log."""
    reason = "non-zero exit code 1; stderr: torch.OutOfMemoryError: CUDA out of memory"
    experiment = grid_experiment()
    phase = experiment.phases[0]
    start = datetime(2026, 1, 1, 12)
    trial = optuna.trial.FrozenTrial(
        number=1,
        state=optuna.trial.TrialState.FAIL,
        value=None,
        datetime_start=start,
        datetime_complete=start + timedelta(seconds=0.5),
        params={"model.n_layers": 8},
        distributions={"model.n_layers": CategoricalDistribution([8])},
        user_attrs={FAILURE_REASON_ATTR: reason},
        system_attrs={},
        intermediate_values={},
        trial_id=1,
    )
    with caplog.at_level(logging.INFO, logger=REPORT_LOGGER):
        log_trial_line(experiment, phase, trial, [trial], 1, recovered=False, target=2)
    (block,) = [record.msg for record in caplog.records if record.name == REPORT_LOGGER]
    assert isinstance(block, ReportBlock)

    assert str(block) == f"depth  trial 1  FAIL  0.5s  1/2  model.n_layers=8  reason: {reason}"
    assert block.render(50, color=False) == [
        "depth          trial 1  FAIL  0.5s  1/2",
        "               model.n_layers=8",
        "               reason: non-zero exit code 1;",
        "                       stderr:",
        "                       torch.OutOfMemoryError:",
        "                       CUDA out of memory",
    ]


class ThreeLines(ReportBlock):
    """A block that always draws three lines, to expose any interleaving."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def render(self, width: int, *, color: bool) -> list[str]:
        return [f"{self.tag} first", f"{self.tag} second", f"{self.tag} third"]

    def __str__(self) -> str:
        return self.tag


def test_records_from_parallel_trials_stay_contiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    """Workers log from threads; each record's lines reach the stream as one write."""
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    handler = ConsoleHandler()

    def worker(tag: str) -> None:
        for _ in range(50):
            message = ThreeLines(tag)
            handler.handle(
                logging.LogRecord(REPORT_LOGGER, logging.INFO, __file__, 0, message, (), None)
            )

    threads = [threading.Thread(target=worker, args=(f"t{n}",)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    words = [line.split()[-2:] for line in stderr.getvalue().splitlines()]
    assert len(words) == 8 * 50 * 3
    for start in range(0, len(words), 3):
        tag = words[start][0]
        assert words[start : start + 3] == [[tag, "first"], [tag, "second"], [tag, "third"]]


@pytest.mark.parametrize("lr", [0.00062412345678912345, 1.0, 1e-5, 1e20, -0.0])
def test_printed_winner_is_same_input(lr: float) -> None:
    """A float copied from the winner line keeps its value and type when YAML reads it."""
    winner = Winner(trial_number=2, params={"lr": lr}, effective_overrides={}, metric=0.3)

    (printed,) = winner_facts(winner, "loss")[1]

    copied = yaml.safe_load(printed.removeprefix("lr="))
    assert repr(copied) == repr(lr)


def test_summary_of_a_resumed_run_with_failures_and_a_skipped_phase() -> None:
    """Zero counts are omitted, earlier and taken trials are told apart from trained ones, skipped phases say so, and a command is never broken."""
    winner = Winner(trial_number=0, params={"lr": 0.0003}, effective_overrides={}, metric=0.3)
    block = summary(
        grid_experiment(),
        elapsed=125.4,
        counts={
            "learning_rate": PhaseCounts(
                complete=3,
                infeasible=1,
                failed=2,
                interrupted=1,
                earlier=3,
                taken={"depth": 1},
            )
        },
        winners={"depth": winner, "learning_rate": winner},
        from_phase="learning_rate",
        written=["runs/phasesweep_starter/learning_rate/trials.csv"],
        next_command="phasesweep status 'my config.yaml' --set workdir=/data/x --trials",
        show_winners_command="phasesweep show-winners 'my config.yaml' --set workdir=/data/x",
        width=60,
        color=False,
    )
    assert block == [
        "",
        "Finished in 2m05s: 1 phase, 6 trials (1 taken from depth), 3",
        "from a previous run",
        "",
        "  depth          skipped",
        "                 winner  trial 0  eval_loss 0.3  lr=0.0003",
        "  learning_rate  3 complete, 2 failed,",
        "                 1 infeasible (1 interrupted),",
        "                 1 of the 6 taken from depth",
        "                 winner  trial 0  eval_loss 0.3  lr=0.0003",
        "",
        "Written",
        "  runs/phasesweep_starter/learning_rate/trials.csv",
        "",
        "Next: phasesweep status 'my config.yaml' --set workdir=/data/x --trials",
    ]


def test_the_phase_start_line_counts_takes_apart_from_trained_trials() -> None:
    """A phase's opening line counts the trials another phase trained as taken, never among those to run or already finished."""
    experiment = grid_experiment()
    block = phase_start(
        experiment, experiment.phases[1], reruns=1, finished=2, remaining=2, taken={"depth": 1}
    )

    assert " ".join(" ".join(block.render(80, color=False)).split()) == (
        "learning_rate 2 trials to run, 1 of them a rerun, 1 at a time, 1 taken from depth, "
        "2 already finished"
    )


def test_a_dry_run_prints_its_plan_on_stdout_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run prints its plan with no time prefix on stdout, and nothing on stderr."""
    config = write_experiment_config(
        tmp_path / "dry.yaml", make_experiment(persistent=tmp_path, n_trials=2, gpu_policy="none")
    )
    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert lines[0] == "phasesweep run --dry-run  t"
    assert lines[-1] == "  total  would launch 2 trials across 1 phase"


def test_a_dry_run_example_command_keeps_a_multiline_argument_on_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Printed commands preserve each argument, a multiline one on a single line."""
    assert command_line("run", "my dir/a.yaml", "--set", "note=it's here") == (
        "phasesweep run 'my dir/a.yaml' --set 'note=it'\"'\"'s here'"
    )
    monkeypatch.setenv("COLUMNS", "500")
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        trial_command="echo {overrides}",
        trainer_config={"note": "first's\n    two  \\words"},
        gpu_policy="none",
    )
    config = write_experiment_config(tmp_path / "multiline.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 0
    lines = capsys.readouterr().out.splitlines()
    command = lines[lines.index("  example commands") + 2]
    assert command.strip().startswith("echo $'--note=first\\'s\\n    two  \\\\words' --x=")


def test_the_banner_never_shows_the_environment() -> None:
    """Env values and the names of passed-through secrets stay out of the banner."""
    experiment = grid_experiment().model_copy(
        update={
            "env": {"API_TOKEN": "hunter2"},
            "execution": ExecutionContext(inherit_env="none", passthrough_env=["SECRET_NAME"]),
        }
    )
    shown = "".join(
        banner(
            experiment,
            config_path="starter.yaml",
            workdir="runs/phasesweep_starter",
            log_path="/runs/phasesweep_starter/run.log",
            from_phase=None,
            width=50,
            color=False,
        )
    )
    assert "/runs/phasesweep_starter/run.log" in shown
    for secret in ("hunter2", "API_TOKEN", "SECRET_NAME"):
        assert secret not in shown


def test_the_stop_hint_repeats_the_command_quoted_with_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command that continues a stopped run comes back pasteable, with its path, ``--set`` values and ``--from-phase``."""
    monkeypatch.setenv("COLUMNS", "500")
    config = make_experiment(persistent=tmp_path)
    shutdown = PhaseSweepShutdown(
        signal.SIGTERM,
        ShutdownCleanupReport(signum=signal.SIGTERM, cleanup_confirmed=True, child_pgids=()),
    )
    stub_run_command(monkeypatch, shutdown, config=config, writes_log=True)
    monkeypatch.setattr("phasesweep.cli._command_config", lambda _path, settings: config)
    config_path = tmp_path / "my sweeps" / "experiment.yaml"
    config_path.parent.mkdir()
    config_path.write_text("placeholder: true\n")
    args = [
        "run",
        str(config_path),
        "--set",
        "phases.p.n_trials=12",
        "--set",
        "provenance.note=two words",
        "--from-phase",
        "p",
    ]

    assert invoke_cli_boundary(args, monkeypatch) == 128 + signal.SIGTERM

    assert shlex.split(capsys.readouterr().err.splitlines()[-2]) == ["phasesweep", *args]


@pytest.mark.integration
def test_a_live_run_opens_with_the_banner_and_closes_with_summary_then_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sweep prints its banner, progress, written files, next command and log path on stderr; repeated, it says nothing ran, and with a raised target it counts the earlier trials apart."""
    monkeypatch.setenv("COLUMNS", "500")
    # A path under HOME prints as ~/..., and the temp directory may sit under the invoking HOME.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
    )
    config = write_experiment_config(tmp_path / "first.yaml", experiment)
    root = tmp_path / "runs" / "t"

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert lines[0] == "phasesweep run  t"
    assert re.search(r"p  2 trials to run, 1 at a time\n", captured.err)
    assert re.search(r"Finished in .*: 1 phase, 2 trials, 0 from a previous run\n", captured.err)
    written = lines[lines.index("Written") + 1 :]
    assert re.fullmatch(rf"  {re.escape(str(root))}/generations/\w+/summary\.yaml", written[0])
    assert written[1] == f"  {root / 'p' / 'trials.csv'}"
    assert lines[-2:] == [
        f"Next: phasesweep status {config} --trials",
        f"log: {root / 'run.log'}",
    ]
    assert "phasesweep.report p  trial 0  COMPLETE" in (root / "run.log").read_text()

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    replay = capsys.readouterr().err
    assert "nothing to run, 2 trials already finished" in replay
    assert "already publishes these winners" in replay

    grow = ["run", str(config), "--set", "phases[p].n_trials=4"]
    assert invoke_cli_boundary(grow, monkeypatch) == 0
    grown = capsys.readouterr().err
    assert "p  2 trials to run, 1 at a time, 2 already finished" in grown
    assert re.search(r"Finished in .*: 1 phase, 4 trials, 2 from a previous run\n", grown)
    assert f"Next: phasesweep status {config} --set 'phases[p].n_trials=4' --trials" in grown


@pytest.mark.integration
def test_a_replay_only_run_prints_its_winners_advisory_under_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A phase whose target is met warns about its winner again when nothing runs, and is noted in the summary when only a later phase grows."""
    monkeypatch.setenv("COLUMNS", "500")
    first = Phase(
        name="a",
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 3])},
    )
    second = Phase(
        name="b",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"y": IntParam(type="int", low=0, high=10)},
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_param_echo_trainer(tmp_path), phases=[first, second]
    )
    config = write_experiment_config(tmp_path / "advised.yaml", experiment)
    edge = "no trial ran below the winner's x=1"

    for _run in ("trains", "replays"):
        assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
        assert f"a  warning: {edge}" in capsys.readouterr().err
    assert (
        invoke_cli_boundary(["run", str(config), "--set", "phases[b].n_trials=4"], monkeypatch) == 0
    )
    closing = capsys.readouterr().err.split("Finished in", 1)[1]
    assert f"note: {edge}" in closing
