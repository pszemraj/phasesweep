"""What the CLI prints: terminal layouts at fixed widths, what a pipe gets, closing lines, and the status a closed terminal leaves."""

from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from phasesweep import load_experiment
from phasesweep.config.models import Experiment
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine.errors import PhaseTrialsFailedError
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.runtime.process import fd_ready
from tests.conftest import (
    console_script,
    invoke_cli_boundary,
    make_experiment,
    study_name,
    terminal_stream,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)

_DIAGNOSIS = (
    "Phase 'phase' aborted: 2 consecutive failed/infeasible trials reached "
    "max_consecutive_failures=2. Inspect runs/exp/phase for stderr logs."
)
_STEP = (
    "Fix the cause, then raise phases[phase].n_trials from 2 to 4 and rerun to retry its 2 "
    "failed cells."
)

_AT_80 = [
    "phasesweep: Phase 'phase' aborted: 2 consecutive failed/infeasible trials",
    "            reached max_consecutive_failures=2. Inspect runs/exp/phase for",
    "            stderr logs.",
    "fix: Fix the cause, then raise phases[phase].n_trials from 2 to 4 and rerun to",
    "     retry its 2 failed cells.",
]
_AT_60 = [
    "phasesweep: Phase 'phase' aborted: 2 consecutive",
    "            failed/infeasible trials reached",
    "            max_consecutive_failures=2. Inspect",
    "            runs/exp/phase for stderr logs.",
    "fix: Fix the cause, then raise phases[phase].n_trials from 2",
    "     to 4 and rerun to retry its 2 failed cells.",
]


_PAD = " " * 17
_STARTER_DRY_RUN_AT_80 = [
    "phasesweep run --dry-run  phasesweep_starter",
    "",
    "Dry run: no trial launches and no summary is written.",
    "",
    "  objective      eval_loss, minimize",
    f"{_PAD}read by json_envelope: path result.json,",
    f"{_PAD}objective_name eval_loss, split validation, policy synthetic,",
    f"{_PAD}checkpoint toy_formula, expected_step 100, evaluation_axis step",
    f"{_PAD}evaluation_point check: supported (axis 'step' from the",
    f"{_PAD}envelope; any other axis from evaluation.progress)",
    "  environment    inherit_env: none (digested: none)",
    f"{_PAD}base: PATH, HOME, LANG, LC_ALL, USER, LOGNAME, TZ (inherited",
    f"{_PAD}when set, not digested)",
    f"{_PAD}env keys: none",
    f"{_PAD}passthrough_env: TMPDIR (built in, not digested)",
    "  trainer cwd TMP",
    f"{_PAD}execution.cwd; part of the study identity",
    "  artifact root TMP/runs/phasesweep_starter",
    "  code state     not recorded: the trainer cwd is not in a git work tree",
    "  storage TMP/runs/phasesweep_starter/study.journal",
    "  tracker        none",
    "  lock dir TMP/phasesweep-locks",
    f"{_PAD}PHASESWEEP_LOCK_DIR: sweeps and GPU leases under another lock",
    f"{_PAD}directory are not seen from here",
    "",
    "  phases",
    "    phase          trials  sampler  at a time  gpu   inherits",
    "    depth               2  grid     1          none",
    "      searches model.n_layers: 6, 8",
    "      grid order: configurations are shuffled by seed 0 (sampler.seed unset),",
    "      not listed choice order.",
    "      comment: Compare two model depths before tuning the learning rate.",
    "    learning_rate       2  grid     1          none  depth",
    "      searches optimizer.lr: 0.0001, 0.0003",
    "      grid order: the inherited configuration first, if the grid has it, then",
    "      the others shuffled by seed 0 (sampler.seed unset), not listed choice",
    "      order.",
    "      comment: Keep the winning depth fixed and compare two learning rates.",
    "",
    "    every phase is resumable, reproducible",
    "    GPU isolation disabled by gpu_policy='none'.",
    "",
    "  plan",
    "    depth          would launch 2 trials",
    "                   study: {depth}",
    "    learning_rate  would launch 1 trial and take 1 from depth's winner",
    "                   study: phasesweep_starter::learning_rate",
    "",
    "  example commands",
    "    depth",
    "      phasesweep-fake-train --config "
    "TMP/runs/phasesweep_starter/depth/trial_dryrun/trainer_config.yaml",
    "    learning_rate (placeholders until 'depth' publishes a winner:",
    "      model.n_layers)",
    "      phasesweep-fake-train --config "
    "TMP/runs/phasesweep_starter/learning_rate/trial_dryrun/trainer_config.yaml",
    "",
    "  total  would launch 3 trials across 2 phases and take 1 from a parent's winner",
]


def _paths_beside_labels(text: str, root: str) -> list[str]:
    """Show ``root`` as ``TMP``, and a path that wrapped under its label as if it fit beside it.

    Whether a path fits beside its label depends on how long the temporary directory's name is.
    The terminal's styling is removed, so the labels read as text.

    :param str text: What the command printed.
    :param str root: The temporary directory the config lives in.
    :return list[str]: The lines.
    """
    plain = re.sub(r"\x1b\[[0-9;]*m", "", text).replace(root, "TMP")
    return re.sub(r"(trainer cwd|artifact root|storage|lock dir)\s+(?=TMP)", r"\1 ", plain).split(
        "\n"
    )


def _refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    """Run ``phasesweep run`` against a config load that refuses with the long diagnosis and step."""

    def refuse(_path: Path, **_: object) -> Experiment:
        raise PhaseTrialsFailedError(_DIAGNOSIS, remediation=_STEP)

    monkeypatch.setattr("phasesweep.cli.load_experiment", refuse)
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("placeholder: true\n")
    return invoke_cli_boundary(["run", str(config_path)], monkeypatch)


@pytest.mark.parametrize(("columns", "expected"), [(80, _AT_80), (60, _AT_60)])
def test_an_operational_error_wraps_under_its_labels_on_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, columns: int, expected: list[str]
) -> None:
    """The diagnosis and the fix step each break at spaces, their text hanging under the label."""
    with terminal_stream("stderr", columns) as stderr:
        status = _refuse(tmp_path, monkeypatch)

    assert status == 1
    assert stderr.text.split("\n") == [*expected, ""]
    assert all(len(line) <= columns for line in expected)


def test_a_fix_steps_command_stays_whole_and_flush_left_on_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command a fix step sets off on its own line is pasted, so a terminal narrower than it prints it whole, with no indent."""
    command = (
        "phasesweep sync-tracking /srv/experiments/sweeps/learning-rate.yaml "
        "--set mlflow.timeout_seconds=30 --generation 0123abcd"
    )

    def refuse(_path: Path, **_: object) -> Experiment:
        raise PhaseTrialsFailedError(
            "MLflow delivery remains pending.",
            remediation=f"Once the server answers, run this command again:\n{command}",
        )

    monkeypatch.setattr("phasesweep.cli.load_experiment", refuse)
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("placeholder: true\n")
    with terminal_stream("stderr", 60) as stderr:
        status = invoke_cli_boundary(["run", str(config_path)], monkeypatch)

    assert status == 1
    assert len(command) > 60
    assert stderr.text.split("\n") == [
        "phasesweep: MLflow delivery remains pending.",
        "fix: Once the server answers, run this command again:",
        command,
        "",
    ]


def test_a_dry_run_wraps_its_lines_to_the_terminal_and_keeps_its_commands_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan wraps its text at spaces under its labels, with no time before any line.

    The example commands are meant to be copied, so they overrun the width on one line.
    """
    # A path under HOME prints as ~/..., and the temp directory may sit under the invoking HOME.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = tmp_path / "starter.yaml"
    assert invoke_cli_boundary(["init", "-o", str(config)], monkeypatch) == 0

    with terminal_stream("stdout", 80) as stdout:
        assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 0

    lines = _paths_beside_labels(stdout.text, str(tmp_path.resolve()))
    starter = load_experiment(config)
    expected = [
        line.replace("{depth}", study_name(starter, "depth")) for line in _STARTER_DRY_RUN_AT_80
    ]
    assert lines == [*expected, ""]


def test_validate_wraps_its_rows_under_their_labels_without_dict_syntax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``validate`` prints the extractor as ``key value`` words and wraps each row under its label, a path whole."""
    # A path under HOME prints as ~/..., and the temp directory may sit under the invoking HOME.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = tmp_path / "starter.yaml"
    assert invoke_cli_boundary(["init", "-o", str(config)], monkeypatch) == 0

    with terminal_stream("stdout", 60) as stdout:
        assert invoke_cli_boundary(["validate", str(config)], monkeypatch) == 0

    lines = _paths_beside_labels(stdout.text, str(tmp_path.resolve()))
    assert lines[:11] == [
        "phasesweep validate  phasesweep_starter",
        "",
        "OK: the config is valid and nothing was launched.",
        "",
        "  objective      eval_loss, minimize",
        "                 read by json_envelope: path result.json,",
        "                 objective_name eval_loss, split validation,",
        "                 policy synthetic, checkpoint toy_formula,",
        "                 expected_step 100, evaluation_axis step",
        "                 evaluation_point check: supported (axis",
        "                 'step' from the envelope; any other axis",
    ]
    assert "{" not in "\n".join(lines)
    # Everything fits once the temporary directory is shortened; only paths and the pasted
    # command stay whole when it is not.
    assert all(len(line) <= 60 for line in lines)


@pytest.mark.integration
def test_a_run_with_nothing_to_run_still_names_the_command_that_reads_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The replay's closing sentence is followed by the same ``Next:`` line a launching run prints."""
    # The closing sentence is matched on one line, so the invoking terminal's width must not wrap it.
    monkeypatch.setenv("COLUMNS", "500")
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0
    next_line = f"Next: phasesweep status {config} --trials"
    assert next_line in capsys.readouterr().err.splitlines()

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 0

    lines = capsys.readouterr().err.splitlines()
    closing = next(index for index, line in enumerate(lines) if line.startswith("Finished in"))
    assert "nothing to run" in lines[closing]
    after = lines[closing + 1 :]
    assert after[after.index("") + 1] == next_line
    assert after[after.index("") + 2].startswith("log:")


@pytest.mark.integration
def test_a_run_started_with_stderr_closed_publishes_without_writing_to_stdout(
    tmp_path: Path,
) -> None:
    """Closing stderr at launch preserves publication and keeps stdout empty."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1, gpu_policy="none"
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    # Close the descriptor before exec so the CLI starts with sys.stderr unset.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys; os.close(2); os.execv(sys.argv[1], sys.argv[1:])",
            str(console_script("phasesweep")),
            "run",
            str(config),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert _resolve_publication_pointer(experiment).state == "ok"


# Makes the pseudo-terminal its controlling terminal and standard streams, sets SIGHUP's
# disposition, then execs the command, as a shell on that terminal starts what is typed into it.
_ON_TERMINAL = (
    "import os, signal, sys\n"
    "os.login_tty(int(sys.argv[1]))\n"
    "signal.signal(signal.SIGHUP, signal.Handlers[sys.argv[2]])\n"
    "os.execv(sys.argv[3], sys.argv[3:])\n"
)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sighup", "status"),
    [("SIG_DFL", 128 + signal.SIGHUP), ("SIG_IGN", 0)],
    ids=["hangup-stops-the-run", "hangup-ignored"],
)
def test_a_terminal_closed_mid_trial_leaves_the_runs_own_exit_status(
    tmp_path: Path, sighup: str, status: int
) -> None:
    """Every write after a dropped SSH session fails, yet the run its hangup stops exits 129, and one that ignores the hangup completes and exits 0."""
    reached, release = tmp_path / "reached", tmp_path / "release"
    trainer = write_trainer(
        tmp_path / "gated_train.py",
        f"""
        import time
        from pathlib import Path
        Path({str(reached)!r}).touch()
        while not Path({str(release)!r}).exists():
            time.sleep(0.05)
        print("x=0.5")
        """,
    )
    experiment = make_experiment(
        workdir=tmp_path / "runs", trainer=trainer, n_trials=1, gpu_policy="none"
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    master, slave = os.openpty()
    try:
        run = subprocess.Popen(
            [sys.executable, "-c", _ON_TERMINAL, str(slave), sighup]
            + [str(console_script("phasesweep")), "run", str(config)],
            pass_fds=(slave,),
        )
    finally:
        os.close(slave)
    try:
        deadline = time.monotonic() + 60
        while not reached.exists():
            assert run.poll() is None, f"run exited ({run.returncode}) before its trial started"
            assert time.monotonic() < deadline, "the trial never started"
            # Drain startup output so a full PTY cannot prevent the trainer from starting.
            if fd_ready(master, timeout=0.05):
                os.read(master, 65536)
        os.close(master)
        master = -1
        if sighup == "SIG_IGN":
            # The run outlives the hangup, so its trial finishes once released.
            release.touch()
        assert run.wait(timeout=60) == status
    finally:
        if master != -1:
            os.close(master)
        release.touch()
        if run.poll() is None:
            run.kill()
            run.wait(timeout=10)


def test_a_printed_command_names_a_config_that_starts_with_a_dash_as_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``Path`` drops ``./``, so ``-sweep.yaml`` gets it back and the pasted command parses."""
    monkeypatch.chdir(tmp_path)
    assert invoke_cli_boundary(["init", "-o", "./-sweep.yaml"], monkeypatch) == 0
    assert "  phasesweep validate ./-sweep.yaml" in capsys.readouterr().out.splitlines()

    setting = ["--set", "phases[depth].gpu_policy=none"]
    assert invoke_cli_boundary(["validate", "./-sweep.yaml", *setting], monkeypatch) == 0
    printed = capsys.readouterr().out.splitlines()[-1].removeprefix("Next: ")
    assert printed.startswith("phasesweep run ./-sweep.yaml --set")
    assert invoke_cli_boundary(shlex.split(printed)[1:], monkeypatch) == 0


def _only_unbreakable_tokens_overflow(text: str, columns: int) -> bool:
    """Whether every line wider than ``columns`` is a single token, such as a URL, that cannot break."""
    return all(len(line.split()) <= 1 for line in text.split("\n") if len(line) > columns)


@pytest.mark.parametrize(
    ("args", "continuation"),
    [(["explain", "trial_command"], "    "), (["explain", "--notes"], "  ")],
)
def test_explain_wraps_its_prose_under_itself_on_a_terminal_and_keeps_urls_whole(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    continuation: str,
) -> None:
    """Comments, rules and notes wrap at 80 columns without losing a word, each continuation one step deeper."""
    assert invoke_cli_boundary(args, monkeypatch) == 0
    redirected = capsys.readouterr().out
    assert max(map(len, redirected.split("\n"))) > 80

    with terminal_stream("stdout", 80) as stdout:
        assert invoke_cli_boundary(args, monkeypatch) == 0

    assert _only_unbreakable_tokens_overflow(stdout.text, 80)
    assert stdout.text.split() == redirected.split()
    lines = stdout.text.split("\n")
    assert len(lines) > len(redirected.split("\n"))
    assert any(line.startswith(continuation) and line[len(continuation)] != " " for line in lines)


def test_explain_keeps_an_aligned_table_row_at_its_natural_width_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A comment that aligns columns with runs of spaces is a table row, so wrapping it would scramble it."""
    with terminal_stream("stdout", 60) as stdout:
        assert invoke_cli_boundary(["explain", "override_format"], monkeypatch) == 0

    assert any(
        re.match(r"  hydra +\{overrides\} +flattened leaves", line)
        for line in stdout.text.split("\n")
    )


def test_init_list_wraps_each_purpose_under_its_own_column_on_a_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A purpose wider than the terminal continues under the purpose column; redirected, each template is one row."""
    assert invoke_cli_boundary(["init", "--list"], monkeypatch) == 0
    redirected = capsys.readouterr().out.splitlines()
    assert max(map(len, redirected)) > 80

    with terminal_stream("stdout", 80) as stdout:
        assert invoke_cli_boundary(["init", "--list"], monkeypatch) == 0

    lines = stdout.text.split("\n")
    assert all(len(line) <= 80 for line in lines)
    column = len("architectures") + 2
    rows = [line for line in lines if line[:1] != " " and line]
    assert [row.split()[0] for row in rows] == [row.split()[0] for row in redirected]
    continuation = [line for line in lines if line.startswith(" ")]
    assert continuation
    assert all(line[:column].isspace() and not line[column].isspace() for line in continuation)
    assert " ".join(stdout.text.split()) == " ".join(" ".join(redirected).split())


def test_a_config_error_wraps_under_its_label_on_a_terminal_and_not_when_redirected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each line of the error wraps to stderr's width on a terminal; redirected, the message is as raised."""
    monkeypatch.chdir(tmp_path)
    Path("c.yaml").write_text("an_unknown_top_level_key_with_a_long_name: 1\n", encoding="utf-8")
    assert invoke_cli_boundary(["validate", "c.yaml"], monkeypatch) == 2
    redirected = capsys.readouterr().err
    assert redirected.startswith("phasesweep: c.yaml: ")
    assert max(map(len, redirected.split("\n"))) > 60

    with terminal_stream("stderr", 60) as stderr:
        assert invoke_cli_boundary(["validate", "c.yaml"], monkeypatch) == 2

    assert _only_unbreakable_tokens_overflow(stderr.text, 60)
    assert stderr.text.startswith("phasesweep: c.yaml: ")
    assert stderr.text.split() == redirected.split()
    assert any(line.startswith(" " * 12) for line in stderr.text.split("\n"))
