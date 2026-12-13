"""The live run's report: exact text of each block at 80 and 60 columns, and its one-line form."""

from __future__ import annotations

import io
import logging
import re
import shlex
import signal
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import optuna
import pytest
from optuna.distributions import CategoricalDistribution
from optuna.trial import TrialState

from phasesweep import load_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Repeats, Sampler
from phasesweep.engine.paths import _phase_dir
from phasesweep.engine.progress import _warn_deferred_extraction, log_trial_line
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.state import (
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    RERUN_OF_ATTR,
    InterruptedReruns,
    PhaseCounts,
    Winner,
)
from phasesweep.evidence.evaluation import run_extractor
from phasesweep.evidence.models import LogRegexExtractor, WandbSummaryRequiredGate
from phasesweep.plan_report import PlanReport
from phasesweep.run_report import banner, interrupted_clause, summary
from phasesweep.runtime.console import ConsoleHandler, held_warnings
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.runtime.terminal import REPORT_LOGGER, PhaseWarning, ReportBlock, command_line
from tests.conftest import (
    FAKE_TRAIN_METRIC,
    grid_experiment,
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    make_trial_context,
    stub_run_command,
    study_name,
    write_constant_trainer,
    write_experiment_config,
    write_param_echo_trainer,
)
from tests.recovery_helpers import stale_trial_rerun_config

STAMP = "12:00:00  "
OOM = "non-zero exit code 1; stderr: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"


def console(block: ReportBlock, width: int = 80, *, phase_width: int = 0) -> list[str]:
    """Draw ``block`` as the console prints it: the time before the first line, blanks after."""
    room = width - len(STAMP)
    lines = (
        block.render(room, color=False, phase_width=phase_width)
        if isinstance(block, PhaseWarning)
        else block.render(room, color=False)
    )
    return [(STAMP if index == 0 else " " * len(STAMP)) + line for index, line in enumerate(lines)]


def finished_trial(
    number: int,
    state: optuna.trial.TrialState,
    *,
    value: float | None = None,
    seconds: float = 0.5,
    params: dict[str, float] | None = None,
    user_attrs: dict[str, object] | None = None,
) -> optuna.trial.FrozenTrial:
    """Build a finished trial whose Optuna span is ``seconds`` long."""
    params = {"model.n_layers": 8} if params is None else params
    start = datetime(2026, 1, 1, 12)
    return optuna.trial.FrozenTrial(
        number=number,
        state=state,
        value=value,
        datetime_start=start,
        datetime_complete=start + timedelta(seconds=seconds),
        params=params,
        distributions={name: CategoricalDistribution([choice]) for name, choice in params.items()},
        user_attrs={} if user_attrs is None else user_attrs,
        system_attrs={},
        intermediate_values={},
        trial_id=number,
    )


def logged_line(caplog: pytest.LogCaptureFixture, log: Callable[[], None]) -> ReportBlock:
    """Return the one report line ``log`` logs."""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=REPORT_LOGGER):
        log()
    (block,) = [record.msg for record in caplog.records if record.name == REPORT_LOGGER]
    assert isinstance(block, ReportBlock)
    return block


def trial_block(
    caplog: pytest.LogCaptureFixture,
    experiment: Experiment,
    phase: Phase,
    trial: optuna.trial.FrozenTrial,
    finished: int,
    *,
    recovered: bool = False,
) -> ReportBlock:
    """Return the line the engine logs for a finished trial."""
    return logged_line(
        caplog,
        lambda: log_trial_line(
            experiment, phase, trial, [trial], finished, recovered=recovered, target=phase.n_trials
        ),
    )


@pytest.fixture
def experiment() -> Experiment:
    """Two phases whose names are 5 and 13 characters wide, objective ``eval_loss``."""
    space = {"x": IntParam(type="int", low=0, high=10)}
    return make_experiment(
        metric=FAKE_TRAIN_METRIC,
        phases=[
            Phase(name="depth", n_trials=4, search_space=space),
            Phase(name="learning_rate", n_trials=4, search_space=space),
        ],
    )


def test_trial_params_share_the_line_only_when_it_fits(
    experiment: Experiment, caplog: pytest.LogCaptureFixture
) -> None:
    """The configuration sits beside the trial when the whole line fits, else under its text."""
    depth, lr = experiment.phases
    trial = trial_block(
        caplog, experiment, depth, finished_trial(0, TrialState.COMPLETE, value=0.3), 1
    )
    assert console(trial, 120) == [
        "12:00:00  depth          trial 0  COMPLETE  eval_loss 0.3  0.5s  1/4  model.n_layers=8"
    ]
    assert console(trial) == [
        "12:00:00  depth          trial 0  COMPLETE  eval_loss 0.3  0.5s  1/4",
        "                         model.n_layers=8",
    ]
    assert str(trial) == "depth  trial 0  COMPLETE  eval_loss 0.3  0.5s  1/4  model.n_layers=8"
    # The trainer's recorded time is shown, not Optuna's span around the evidence read.
    timed = finished_trial(
        0, TrialState.COMPLETE, value=0.3, seconds=14.3, user_attrs={DURATION_ATTR: 2.9}
    )
    assert str(trial_block(caplog, experiment, depth, timed, 1)) == (
        "depth  trial 0  COMPLETE  eval_loss 0.3  2.9s  1/4  model.n_layers=8"
    )

    repeated = lr.model_copy(update={"repeats": Repeats(key="seed", values=[0, 1])})
    rerun = finished_trial(
        1,
        TrialState.COMPLETE,
        value=123456789.0,
        seconds=61.04,
        params={"optimizer.lr": 0.00031234, "model.n_layers": 8, "seed": 1},
        user_attrs={RERUN_OF_ATTR: 0},
    )
    wide = trial_block(caplog, experiment, repeated, rerun, 2)
    assert console(wide) == [
        "12:00:00  learning_rate  trial 1  COMPLETE  eval_loss 123456789  1m01s  2/4",
        "                         optimizer.lr=0.0003123  model.n_layers=8  repeat seed=1",
        "                         rerun of 0",
    ]
    assert str(wide) == (
        "learning_rate  trial 1  COMPLETE  eval_loss 123456789  1m01s  2/4  optimizer.lr=0.0003123"
        "  model.n_layers=8  repeat seed=1  rerun of 0"
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        pytest.param(
            80,
            [
                "12:00:00  depth          trial 3  FAIL  0.5s  3/4  model.n_layers=8",
                "                         reason: non-zero exit code 1; stderr:",
                "                                 torch.OutOfMemoryError: CUDA out of memory.",
                "                                 Tried to allocate 2.00 GiB",
            ],
            id="80",
        ),
        pytest.param(
            60,
            [
                "12:00:00  depth          trial 3  FAIL  0.5s  3/4",
                "                         model.n_layers=8",
                "                         reason: non-zero exit code 1;",
                "                                 stderr:",
                "                                 torch.OutOfMemoryError:",
                "                                 CUDA out of memory. Tried",
                "                                 to allocate 2.00 GiB",
            ],
            id="60",
        ),
    ],
)
def test_failed_trial_wraps_its_reason_to_the_terminal(
    experiment: Experiment, caplog: pytest.LogCaptureFixture, width: int, expected: list[str]
) -> None:
    """A failure has no objective, and its cause hangs under the text after ``reason:``."""
    trial = finished_trial(3, TrialState.FAIL, user_attrs={FAILURE_REASON_ATTR: OOM})
    failed = trial_block(caplog, experiment, experiment.phases[0], trial, 3)
    assert console(failed, width) == expected
    assert all(len(line) <= width for line in console(failed, width))
    assert str(failed) == f"depth  trial 3  FAIL  0.5s  3/4  model.n_layers=8  reason: {OOM}"


class FakeStderr(io.StringIO):
    """A stderr whose terminal-ness the test chooses."""

    def __init__(self, *, tty: bool = False) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


NOON = time.mktime((2026, 1, 1, 12, 0, 0, 0, 0, -1))


def record(
    name: str,
    level: int,
    message: object,
    *args: object,
    exc_info: logging._SysExcInfoType | None = None,
) -> logging.LogRecord:
    """Build a record created at noon, as a logger would hand the handler."""
    made = logging.LogRecord(name, level, __file__, 0, message, args, exc_info)
    made.created = NOON
    return made


@pytest.fixture
def redirect_stderr(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeStderr]:
    """Give a test a function that swaps ``sys.stderr`` for a stream 80 columns wide.

    The swap happens in the test body because pytest's capture reinstalls its own stream at the
    start of each test phase, after fixtures have run.
    """

    def redirect(*, tty: bool = False, no_color: str | None = None) -> FakeStderr:
        fake = FakeStderr(tty=tty)
        monkeypatch.setattr(sys, "stderr", fake)
        monkeypatch.setenv("COLUMNS", "80")
        monkeypatch.delenv("NO_COLOR", raising=False)
        if no_color is not None:
            monkeypatch.setenv("NO_COLOR", no_color)
        return fake

    return redirect


class ThreeLines(ReportBlock):
    """A block that always draws three lines, to expose any interleaving."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def render(self, width: int, *, color: bool) -> list[str]:
        return [f"{self.tag} first", f"{self.tag} second", f"{self.tag} third"]

    def __str__(self) -> str:
        return self.tag


def test_records_from_parallel_trials_stay_contiguous(
    redirect_stderr: Callable[..., FakeStderr],
) -> None:
    """Workers log from threads; each record's lines reach the stream as one write."""
    stderr = redirect_stderr()
    handler = ConsoleHandler()

    def worker(tag: str) -> None:
        for _ in range(50):
            handler.handle(record(REPORT_LOGGER, logging.INFO, ThreeLines(tag)))

    threads = [threading.Thread(target=worker, args=(f"t{n}",)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = stderr.getvalue().splitlines()
    assert len(lines) == 8 * 50 * 3
    for start in range(0, len(lines), 3):
        tag = lines[start].split()[1]
        assert lines[start] == f"12:00:00  {tag} first"
        assert lines[start + 1] == f"          {tag} second"
        assert lines[start + 2] == f"          {tag} third"


ADVICE = (
    "no trial beat the configuration it inherited: winner eval_loss 0.30251, depth winner "
    "trial 2 measured 0.3 at optimizer.lr=0.0003; raise n_trials to search further"
)


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        pytest.param(
            100,
            [
                "12:00:00  depth          warning: no trial beat the configuration it inherited: winner eval_loss",
                "                                  0.30251, depth winner trial 2 measured 0.3 at optimizer.lr=0.0003;",
                "                                  raise n_trials to search further",
            ],
            id="100",
        ),
        pytest.param(
            60,
            [
                "12:00:00  depth          warning: no trial beat the",
                "                                  configuration it",
                "                                  inherited: winner",
                "                                  eval_loss 0.30251, depth",
                "                                  winner trial 2 measured",
                "                                  0.3 at",
                "                                  optimizer.lr=0.0003; raise",
                "                                  n_trials to search further",
            ],
            id="60",
        ),
    ],
)
def test_a_phase_warning_sits_in_the_phase_column_of_its_phase(
    width: int, expected: list[str]
) -> None:
    """A warning about a phase reads like a trial line of it, its text hanging under ``warning:``'s."""
    warning = PhaseWarning("depth", ADVICE)
    assert console(warning, width, phase_width=13) == expected
    # run.log keeps the bracketed phase tag its readers match on.
    assert str(warning) == f"[depth] {ADVICE}"


def test_a_trial_warning_names_its_trial_and_keeps_a_long_path_whole() -> None:
    """The trial leads the text on the console, ``run.log`` keeps ``[phase/trial_N]``, and the path never breaks."""
    path = "/runs/lr/trial_00003__0123456789abcdef0123456789abcdef"
    warning = PhaseWarning(
        "learning_rate", f"Reruns in {path}, where a finished attempt is overwritten.", trial=3
    )
    assert console(warning, 60, phase_width=13) == [
        "12:00:00  learning_rate  warning: trial 3: Reruns in",
        f"                                  {path},",
        "                                  where a finished attempt",
        "                                  is overwritten.",
    ]
    assert str(warning).startswith("[learning_rate/trial_3] Reruns in /runs/lr/")


def _finished_training_warning(tmp_path: Path) -> None:
    """Log the warning of a trial whose finished training was not extracted."""
    _warn_deferred_extraction("attempt-column-test", "depth", 3, persistent=True)


def _nonnumeric_capture_warning(tmp_path: Path) -> None:
    """Log the warning of a log pattern that skipped captures which are not numbers."""
    (tmp_path / "stdout.log").write_text("loss=bad\nloss=0.5\n")
    ctx = make_trial_context(tmp_path, phase="depth", trial_id=5)
    pattern = LogRegexExtractor(type="log_regex", pattern=r"loss=(?P<value>\S+)", select="last")
    assert run_extractor(ctx, pattern) == 0.5


@pytest.mark.parametrize(
    ("emit", "trial", "text"),
    [
        (
            _finished_training_warning,
            3,
            "finished training; its result is retained. The next run extracts it without "
            "retraining.",
        ),
        (
            _nonnumeric_capture_warning,
            5,
            "Pattern 'loss=(?P<value>\\\\S+)' skipped nonnumeric 'value' captures in "
            "{tmp}/stdout.log. First unparseable capture 'bad' on line 1. Adjust the capture to "
            "exclude delimiters around the number.",
        ),
    ],
    ids=["finished-training", "nonnumeric-capture"],
)
def test_a_warning_about_one_trial_prints_in_its_phase_column_and_reads_bracketed_in_the_log(
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
    emit: Callable[[Path], None],
    trial: int,
    text: str,
) -> None:
    """A trial's warning is one block: the phase column and ``trial N:`` say where, ``run.log`` keeps ``[phase/trial_N]``."""
    with caplog.at_level(logging.WARNING):
        emit(tmp_path)
    (record,) = [item for item in caplog.records if isinstance(item.msg, PhaseWarning)]
    assert record.levelno == logging.WARNING
    body = text.format(tmp=tmp_path)
    assert str(record.msg) == f"[depth/trial_{trial}] {body}"
    rendered = console(record.msg, 100, phase_width=13)
    assert rendered[0].startswith(f"{STAMP}depth          warning: trial {trial}: ")
    # The column holds the words whole, so the console shows exactly the log's text.
    words = " ".join(" ".join(line.split()) for line in rendered)
    assert words == f"12:00:00 depth warning: trial {trial}: {' '.join(body.split())}"


def test_the_console_prints_a_phase_warning_beside_its_phase_and_styles_its_label(
    redirect_stderr: Callable[..., FakeStderr],
) -> None:
    """A warning-level record carrying the block reaches stderr as the block draws itself, in the column the command sized."""
    warning = record("phasesweep.engine.phase", logging.WARNING, PhaseWarning("depth", ADVICE))
    plain = redirect_stderr()
    console_handler = ConsoleHandler()
    console_handler.phase_width = 13
    console_handler.handle(warning)
    assert plain.getvalue().splitlines()[0] == (
        "12:00:00  depth          warning: no trial beat the configuration it inherited:"
    )
    styled = redirect_stderr(tty=True)
    console_handler.handle(warning)
    assert styled.getvalue().startswith("12:00:00  depth          \x1b[33mwarning:\x1b[0m no trial")
    # A command that sized no column pads the phase to its own name.
    unsized = redirect_stderr()
    ConsoleHandler().handle(warning)
    assert unsized.getvalue().startswith("12:00:00  depth  warning: no trial beat")


def _closing(
    experiment: Experiment,
    noted: tuple[str, ...],
    width: int,
    *,
    replayed_generation_id: str | None = None,
) -> list[str]:
    """Draw the summary of two finished phases, the second's winner carrying ``noted`` advisories."""
    first = Winner(trial_number=2, params={"model.n_layers": 8}, effective_overrides={}, metric=0.3)
    second = Winner(
        trial_number=3,
        params={"optimizer.lr": 0.0003},
        effective_overrides={},
        metric=0.28,
        advisory_facts=noted,
    )
    return summary(
        experiment,
        elapsed=3.0,
        counts={"depth": PhaseCounts(complete=4), "learning_rate": PhaseCounts(complete=4)},
        winners={"depth": first, "learning_rate": second},
        from_phase=None,
        written=[],
        next_command="phasesweep status c.yaml --trials",
        show_winners_command="phasesweep show-winners c.yaml",
        width=width,
        color=False,
        replayed_generation_id=replayed_generation_id,
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        pytest.param(
            80,
            [
                "  learning_rate  4 complete",
                "                 winner  trial 3  eval_loss 0.28  optimizer.lr=0.0003",
                "                         note: no trial beat the configuration it inherited:",
                "                               winner eval_loss 0.28, depth winner trial 2",
                "                               measured 0.3 at optimizer.lr=0.0003",
                "                         note: no trial ran below the winner's",
                "                               optimizer.lr=0.0003 (tried 0.0003..0.01,",
                "                               configured range extends to 0)",
                "",
                "Next: phasesweep status c.yaml --trials",
                "Ways out: phasesweep show-winners c.yaml",
            ],
            id="80",
        ),
        pytest.param(
            60,
            [
                "  learning_rate  4 complete",
                "                 winner  trial 3  eval_loss 0.28",
                "                         optimizer.lr=0.0003",
                "                         note: no trial beat the",
                "                               configuration it inherited:",
                "                               winner eval_loss 0.28, depth",
                "                               winner trial 2 measured 0.3",
                "                               at optimizer.lr=0.0003",
                "                         note: no trial ran below the",
                "                               winner's optimizer.lr=0.0003",
                "                               (tried 0.0003..0.01,",
                "                               configured range extends to",
                "                               0)",
                "",
                "Next: phasesweep status c.yaml --trials",
                "Ways out: phasesweep show-winners c.yaml",
            ],
            id="60",
        ),
    ],
)
def test_the_summary_repeats_a_winners_advisories_as_notes_under_it(
    experiment: Experiment, width: int, expected: list[str]
) -> None:
    """Each advisory fact the winner carried is a note under it, and the last lines point to its remedies."""
    noted = (
        "no trial beat the configuration it inherited: winner eval_loss 0.28, depth winner "
        "trial 2 measured 0.3 at optimizer.lr=0.0003",
        "no trial ran below the winner's optimizer.lr=0.0003 (tried 0.0003..0.01, configured "
        "range extends to 0)",
    )
    lines = _closing(experiment, noted, width)
    assert lines[lines.index("  learning_rate  4 complete") :] == expected
    assert all(len(line) <= width for line in lines)
    # The first phase's winner carried no advisory, so nothing sits under it.
    first = lines.index("  depth          4 complete")
    assert not any(
        "note:" in line for line in lines[first : lines.index("  learning_rate  4 complete")]
    )


def test_the_summary_without_advisories_has_no_notes_and_no_ways_out_line(
    experiment: Experiment,
) -> None:
    """A run whose winners carried no advisory closes with the Next line alone."""
    lines = _closing(experiment, (), 80)
    assert not any("note:" in line or "Ways out:" in line for line in lines)
    assert lines[-1] == "Next: phasesweep status c.yaml --trials"


def test_the_replay_only_summary_has_no_phase_block_but_the_ways_out_line(
    experiment: Experiment,
) -> None:
    """A run that only replays prints its advisories as it goes, so its short summary ends with the pointer to them."""
    noted = ("no trial ran below the winner's optimizer.lr=0.0003",)
    assert _closing(experiment, noted, 120, replayed_generation_id="g1") == [
        "",
        "Finished in 3.0s: nothing to run, 8 trials already finished, and generation g1 already "
        "publishes these winners.",
        "",
        "Next: phasesweep status c.yaml --trials",
        "Ways out: phasesweep show-winners c.yaml",
    ]
    assert _closing(experiment, (), 120, replayed_generation_id="g1")[-1] == (
        "Next: phasesweep status c.yaml --trials"
    )


def test_the_summary_prints_a_winner_directory_and_each_written_file_whole(
    experiment: Experiment,
) -> None:
    """A path wider than the terminal runs past it on a line of its own instead of breaking."""
    trial_dir = (
        "/srv/sweeps/phasesweep_starter/runs/phasesweep_starter/depth/trial_00004__" + "f" * 32
    )
    summary_file = (
        "/srv/sweeps/phasesweep_starter/runs/phasesweep_starter/generations/"
        + "a" * 32
        + "/summary.yaml"
    )
    winner = Winner(trial_number=4, params={}, effective_overrides={}, metric=0.3)
    lines = summary(
        experiment,
        elapsed=3.0,
        counts={"depth": PhaseCounts(complete=4, winner_dirs=(Path(trial_dir),))},
        winners={"depth": winner},
        from_phase=None,
        written=[summary_file],
        next_command="phasesweep status c.yaml --trials",
        show_winners_command="phasesweep show-winners c.yaml",
        width=60,
        color=False,
    )
    assert any(line.strip() == trial_dir for line in lines)
    assert lines[lines.index("Written") + 1] == f"  {summary_file}"


def _run_config(tmp_path: Path, name: str) -> Path:
    """Write a one-phase, two-trial config whose trials succeed, with its own workdir."""
    experiment = make_experiment(
        persistent=tmp_path / name,
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    return write_experiment_config(tmp_path / f"{name}.yaml", experiment)


def test_a_dry_run_prints_its_plan_on_stdout_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dry run prints its plan with no time prefix on stdout, and prints nothing on stderr."""
    monkeypatch.setenv("COLUMNS", "500")
    config = _run_config(tmp_path, "dry")
    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    study = study_name(load_experiment(config))
    assert lines[0] == "phasesweep run --dry-run  t"
    assert "    p  would launch 2 trials" in lines
    assert f"       study: {study}" in lines
    assert lines[-1] == "  total  would launch 2 trials across 1 phase"
    assert not any(re.match(r"\d\d:\d\d:\d\d", line) for line in lines)
    assert not any(line.startswith(("Finished in", "log:")) for line in lines)


def test_a_dry_run_example_command_keeps_a_multiline_argument_on_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Printed commands preserve each argument, including multiline arguments on one line."""
    assert command_line("run", "sweep.yaml", "--dry-run") == "phasesweep run sweep.yaml --dry-run"
    assert (
        command_line("run", "my dir/a.yaml", "--set", "note=it's here")
        == "phasesweep run 'my dir/a.yaml' --set 'note=it'\"'\"'s here'"
    )
    assert command_line("run", "a.yaml", "--set", "note=it's\n\\x") == (
        "phasesweep run a.yaml --set $'note=it\\'s\\n\\\\x'"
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


def _two_phase_config(tmp_path: Path) -> Path:
    """Write a config of two persistent phases, ``a`` then ``b``, whose trials succeed and record ``TZ``."""
    phases = [
        Phase(
            name=name,
            n_trials=2,
            gpu_policy="none",
            sampler=Sampler(type="random", seed=0),
            search_space={f"{name}_x": IntParam(type="int", low=0, high=10)},
        )
        for name in ("a", "b")
    ]
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        phases=phases,
        execution=ExecutionContext(inherit_env=["TZ"]),
    )
    return write_experiment_config(tmp_path / "two.yaml", experiment)


def test_a_dry_run_prints_an_engine_warning_in_its_plan_and_nowhere_above_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A warning the engine logs while previewing sits under its phase's plan entry, once."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    monkeypatch.setenv("TZ", "Europe/Berlin")
    config = _two_phase_config(tmp_path)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    capsys.readouterr()

    # The skipped phase's winner ran under another timezone, which the engine warns about.
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    dry = ["run", str(config), "--from-phase", "b", "--dry-run"]
    assert invoke_cli_boundary(dry, monkeypatch) == 0
    lines = capsys.readouterr().out.splitlines()
    warned = [i for i, line in enumerate(lines) if "different trainer environment" in line]
    assert len(warned) == 1
    assert warned[0] > lines.index("  plan")
    assert lines[warned[0] - 1].startswith("    a  ")
    assert lines[warned[0]].startswith("       warning: reused winner ran under")


def test_a_dry_run_prints_a_gpu_pool_warning_under_its_phase_in_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The GPU pool names the phase it resolved, so the plan shows its warning there and nowhere above."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    monkeypatch.setattr("phasesweep.runtime.gpu._detect_gpu_indices", lambda: ["0"])
    phase = Phase(
        name="a",
        n_trials=2,
        n_jobs=2,
        gpu_ids=[0],
        sampler=Sampler(type="random", seed=0),
        search_space={"a_x": IntParam(type="int", low=0, high=10)},
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), phases=[phase]
    )
    config = write_experiment_config(tmp_path / "gpu.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 0
    lines = capsys.readouterr().out.splitlines()
    warned = [i for i, line in enumerate(lines) if "Excess trials will queue" in line]
    assert len(warned) == 1
    assert warned[0] > lines.index("  plan")
    assert lines[warned[0]].startswith("       warning: n_jobs=2 but only 1 GPU device(s)")


def test_a_preview_that_ends_in_a_refusal_prints_the_warnings_it_held(
    redirect_stderr: Callable[..., FakeStderr],
) -> None:
    """A warning held for the plan reaches the console when no plan comes, before the refusal prints."""
    stderr = redirect_stderr()
    handler = ConsoleHandler(dry_run=True)
    logging.getLogger().addHandler(handler)
    try:
        with pytest.raises(RuntimeError), held_warnings() as hold:
            logging.getLogger("phasesweep.engine.preview").warning("held")
            assert stderr.getvalue() == ""
            raise RuntimeError
    finally:
        logging.getLogger().removeHandler(handler)
    assert [record.getMessage() for record in hold.held] == ["held"]
    assert stderr.getvalue() == "warning: held\n"


def test_a_warning_from_another_library_prints_while_a_preview_holds_the_package_warnings(
    redirect_stderr: Callable[..., FakeStderr],
) -> None:
    """The hold keeps only the records of the ``phasesweep`` logger tree; a library's warning prints live."""
    stderr = redirect_stderr()
    handler = ConsoleHandler(dry_run=True)
    logging.getLogger().addHandler(handler)
    try:
        with held_warnings() as hold:
            logging.getLogger("urllib3.connectionpool").warning("retrying")
            logging.getLogger("phasesweep.engine.preview").warning("held")
            assert stderr.getvalue() == "warning: retrying\n"
    finally:
        logging.getLogger().removeHandler(handler)
    assert [record.getMessage() for record in hold.held] == ["held"]
    assert stderr.getvalue() == "warning: retrying\n"


def test_banner_names_wandb_when_its_only_reader_is_a_phase_gate() -> None:
    """The tracker row comes from each phase's W&B query, which a summary gate alone creates."""
    gate = WandbSummaryRequiredGate(
        type="wandb_summary_required", entity="lab", project="gated", keys=["eval/loss"]
    )
    experiment = make_experiment(phases=[Phase(name="p", n_trials=1, gates=[gate])])
    lines = banner(
        experiment,
        config_path="a.yaml",
        workdir="runs",
        log_path="/r.log",
        from_phase=None,
        width=100,
        color=False,
    )
    assert "  tracker   wandb lab/gated" in lines


def _banner_experiment() -> Experiment:
    """Three phases whose trial counts, samplers and job counts differ in width, on a journal."""
    space = {"x": IntParam(type="int", low=0, high=10)}
    choices = {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])}
    experiment = make_experiment(
        metric=FAKE_TRAIN_METRIC,
        phases=[
            Phase(name="depth", n_trials=4, search_space=choices, sampler=Sampler(type="grid")),
            Phase(
                name="learning_rate",
                n_trials=120,
                search_space=space,
                sampler=Sampler(type="tpe"),
                n_jobs=2,
            ),
            Phase(
                name="wd",
                n_trials=1,
                search_space=space,
                sampler=Sampler(type="random"),
                n_jobs=10,
            ),
        ],
    )
    return experiment.model_copy(update={"storage": "journal:////srv/runs/phases.journal"})


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        pytest.param(
            100,
            [
                "  phases    depth            4 trials  grid     1 at a time  gpu single_per_trial",
                "            learning_rate  120 trials  tpe      2 at a time  gpu single_per_trial",
                "            wd               1 trial   random  10 at a time  gpu single_per_trial",
            ],
            id="100",
        ),
        pytest.param(
            60,
            [
                "  phases    depth            4 trials  grid     1 at a time",
                "                           gpu single_per_trial",
                "            learning_rate  120 trials  tpe      2 at a time",
                "                           gpu single_per_trial",
                "            wd               1 trial   random  10 at a time",
                "                           gpu single_per_trial",
            ],
            id="60",
        ),
        pytest.param(
            50,
            [
                "  phases    depth          4 trials",
                "                           grid  1 at a time",
                "                           gpu single_per_trial",
                "            learning_rate  120 trials",
                "                           tpe  2 at a time",
                "                           gpu single_per_trial",
                "            wd             1 trial",
                "                           random  10 at a time",
                "                           gpu single_per_trial",
            ],
            id="50",
        ),
    ],
)
def test_banner_sizes_the_phase_columns_from_the_displayed_data(
    width: int, expected: list[str]
) -> None:
    """Counts line up on their right edge and the columns after them start together while they fit."""
    lines = banner(
        _banner_experiment(),
        config_path="a.yaml",
        workdir="runs/t",
        log_path="/srv/runs/t/run.log",
        from_phase=None,
        width=width,
        color=False,
    )
    start = lines.index(expected[0])
    assert lines[start : start + len(expected)] == expected
    assert all(len(line) <= width for line in lines)


def test_banner_shows_the_journal_as_a_path_and_in_memory_storage_as_words() -> None:
    """The storage row, in the banner and in the plan ``validate`` prints, is the journal file, not its URL."""
    experiment = _banner_experiment()
    for storage, value in (
        (experiment.storage, "/srv/runs/phases.journal"),
        (None, "none (in memory)"),
    ):
        configured = experiment.model_copy(update={"storage": storage})
        shown = banner(
            configured,
            config_path="a.yaml",
            workdir="runs/t",
            log_path="/srv/runs/t/run.log",
            from_phase=None,
            width=100,
            color=False,
        )
        plan = PlanReport(configured, "validate").render(100, color=False)
        for lines in (shown, plan):
            assert [
                line.split(maxsplit=1)[1] for line in lines if line.startswith("  storage")
            ] == [value]
            assert not any("journal:" in line for line in lines)


def test_banner_keeps_a_long_path_whole_and_never_shows_the_environment() -> None:
    """A path wider than the terminal goes whole under its label; env values and passthrough stay out."""
    experiment = grid_experiment().model_copy(
        update={
            "env": {"API_TOKEN": "hunter2"},
            "execution": ExecutionContext(inherit_env="none", passthrough_env=["SECRET_NAME"]),
        }
    )
    block = banner(
        experiment,
        config_path="starter.yaml",
        workdir="runs/phasesweep_starter",
        log_path="/home/someone/projects/a-long-project-name/runs/phasesweep_starter/run.log",
        from_phase=None,
        width=50,
        color=False,
    )
    assert block[-4:] == [
        "  workdir   runs/phasesweep_starter",
        "  log",
        "  /home/someone/projects/a-long-project-name/runs/phasesweep_starter/run.log",
        "",
    ]
    shown = "".join(block)
    assert "hunter2" not in shown
    assert "API_TOKEN" not in shown
    assert "SECRET_NAME" not in shown


def test_the_stop_hint_repeats_the_command_quoted_with_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path with spaces, a quoted ``--set`` value and ``--from-phase`` all come back pasteable."""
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

    assert (
        invoke_cli_boundary(
            [
                "run",
                str(config_path),
                "--set",
                "phases.p.n_trials=12",
                "--set",
                "provenance.note=two words",
                "--from-phase",
                "p",
            ],
            monkeypatch,
        )
        == 128 + signal.SIGTERM
    )

    command = capsys.readouterr().err.splitlines()[-2]
    assert command == (
        f"phasesweep run '{config_path}' --set phases.p.n_trials=12 "
        "--set 'provenance.note=two words' --from-phase p"
    )
    assert shlex.split(command)[2:] == [
        str(config_path),
        "--set",
        "phases.p.n_trials=12",
        "--set",
        "provenance.note=two words",
        "--from-phase",
        "p",
    ]


@pytest.mark.integration
def test_a_repeats_run_summary_lists_each_winning_member_by_its_whole_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real repeats phase names every member of its winning group, in trial order, by its whole path."""
    monkeypatch.setenv("COLUMNS", "500")
    # A path under HOME prints as ~/..., and the temp directory may sit under the invoking HOME.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_param_echo_trainer(tmp_path),
        phases=[
            Phase(
                name="p",
                n_trials=4,
                sampler=Sampler(type="random", seed=0),
                search_space={"x": IntParam(type="int", low=3, high=9)},
                repeats=Repeats(key="seed", values=[0, 1]),
            )
        ],
    )
    config = write_experiment_config(tmp_path / "repeats.yaml", experiment)

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    lines = capsys.readouterr().err.splitlines()
    members = sorted(
        row["trial"]
        for row in read_trial_tables(experiment, latest=True).phases[0].rows
        if row["winner"] == "*"
    )
    assert len(members) == 2
    written = lines.index("Written")
    summary_lines = lines[lines.index("  p  4 complete") : written - 1]
    parent = re.escape(str(_phase_dir(experiment, "p")))
    shown = [
        re.fullmatch(rf"\s+{parent}/trial_(\d{{5}})__\w{{32}}", line) for line in summary_lines
    ]
    assert [int(match[1]) for match in shown if match] == members


def test_a_live_run_opens_with_the_banner_and_closes_with_summary_then_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real two-trial sweep prints the banner, its progress, the summary and the log path."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    # A path under HOME prints as ~/..., and the temp directory may sit under the invoking HOME.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = _run_config(tmp_path, "first")
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    shape = [re.sub(r"^\d\d:\d\d:\d\d", "##:##:##", line) for line in lines]
    assert shape[0] == "phasesweep run  t"
    assert "##:##:##  p  2 trials to run, 1 at a time" in shape
    headline = next(line for line in lines if line.startswith("Finished in "))
    assert re.fullmatch(r"Finished in \d+\.\ds: 1 phase, 2 trials, 0 from a previous run", headline)
    after = lines[lines.index("Written") + 1 :]
    written = after[: after.index("")]
    root = tmp_path / "first" / "runs" / "t"
    summary_file = Path(written[0].strip())
    assert summary_file.parent.parent == root / "generations"
    assert summary_file.name == "summary.yaml"
    assert [line.strip() for line in written[1:]] == [str(root / "p" / "trials.csv")]
    assert lines[-2] == f"Next: phasesweep status {config} --trials"
    assert lines[-1] == f"log: {tmp_path / 'first' / 'runs' / 't' / 'run.log'}"
    # The banner and the summary are written to stderr only; run.log holds the progress lines.
    run_log = (tmp_path / "first" / "runs" / "t" / "run.log").read_text(encoding="utf-8")
    assert "phasesweep.report p  trial 0  COMPLETE" in run_log
    assert "phasesweep run" not in run_log
    assert "Finished in" not in run_log
    assert "Written" not in run_log

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    replay = capsys.readouterr().err
    assert "nothing to run, 2 trials already finished" in replay
    assert "already publishes these winners" in replay
    assert "Written" not in replay


@pytest.mark.integration
def test_a_resumed_run_counts_the_trials_a_previous_run_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Raising ``n_trials`` runs the new trials and reports the old ones as from a previous run."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    experiment = make_experiment(
        persistent=tmp_path / "grown",
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        execution=ExecutionContext(cwd=str(tmp_path)),
    )
    config = write_experiment_config(tmp_path / "grown.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    capsys.readouterr()

    assert (
        invoke_cli_boundary(["run", str(config), "--set", "phases[p].n_trials=4"], monkeypatch) == 0
    )

    err = capsys.readouterr().err
    assert re.search(r"p  2 trials to run, 1 at a time, 2 already finished", err)
    assert re.search(r"Finished in \d+\.\ds: 1 phase, 4 trials, 2 from a previous run", err)
    assert f"Next: phasesweep status {config} --set 'phases[p].n_trials=4' --trials" in err
    # The constant trainer ties every trial, so the winner's flagged line gives the command
    # that prints the tie's numbers, with the overrides the run was typed with. The trainer's
    # directory is no git work tree, so neither generation records a revision to compare.
    assert "flagged: tie\n" in err
    assert f"details: phasesweep show-winners {config} --set 'phases[p].n_trials=4'\n" in err


def _advised_config(tmp_path: Path) -> Path:
    """Write two persistent phases whose first winner no trial ran below, a grid over ``x``."""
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
    return write_experiment_config(tmp_path / "advised.yaml", experiment)


_EDGE = "no trial ran below the winner's x=1 (tried 1..3, at the configured lower bound)"


@pytest.mark.integration
def test_a_replay_only_run_prints_its_winners_advisory_under_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A phase whose target is met warns about its winner before the winner line, as when it ran, and the short summary points to the same advisories."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    config = _advised_config(tmp_path)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    assert f"warning: {_EDGE}" in capsys.readouterr().err

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    lines = capsys.readouterr().err.splitlines()
    warning = next(i for i, line in enumerate(lines) if f"a  warning: {_EDGE}" in line)
    assert re.match(r"\d\d:\d\d:\d\d  a  warning: ", lines[warning])
    assert "a  winner: trial " in lines[warning + 1]
    assert not any("note:" in line for line in lines)
    assert lines[-3:-1] == [
        f"Next: phasesweep status {config} --trials",
        f"Ways out: phasesweep show-winners {config}",
    ]


@pytest.mark.integration
def test_a_resumed_run_notes_the_advisory_of_a_phase_it_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Growing the second phase replays the first, whose summary block keeps its advisory note."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    config = _advised_config(tmp_path)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    capsys.readouterr()

    grow = ["run", str(config), "--set", "phases[b].n_trials=4"]
    assert invoke_cli_boundary(grow, monkeypatch) == 0
    lines = capsys.readouterr().err.splitlines()
    summary_b = next(i for i, line in enumerate(lines) if line.startswith("  b  "))
    block = lines[lines.index("  a  3 complete") : summary_b]
    assert f"             note: {_EDGE}" in block
    assert lines[-2].startswith("Ways out: ")


def test_the_summary_says_how_many_results_reran_an_interrupted_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A phase whose winner reran an interrupted trial says so under the winner's flagged line, as a fact without a remedy; each zero or false clause is left out."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("COLUMNS", "500")
    _experiment, config = stale_trial_rerun_config(tmp_path)

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    lines = capsys.readouterr().err.splitlines()
    details = next(i for i, line in enumerate(lines) if line.lstrip().startswith("details: "))
    assert lines[details + 1] == (
        "             interrupted: 1 of 2 results came from a rerun, the winner among them"
    )
    assert sum("interrupted:" in line for line in lines) == 1
    winners = invoke_cli(["show-winners", str(config)])
    assert "\n# interrupted: 1 of 2 results came from a rerun, the winner among them\n" in (
        winners.output
    )
    assert interrupted_clause(InterruptedReruns(results=13, reruns=2, earlier_attempt=1)) == (
        "2 of 13 results came from a rerun; 1 scored from an earlier attempt's result"
    )
