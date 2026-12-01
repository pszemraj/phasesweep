"""``run.log`` carries one progress line per finished trial, the process-free progress stream."""

from __future__ import annotations

import csv
import logging
import re
import subprocess
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Repeats, Sampler
from phasesweep.engine import phase as phase_ops
from phasesweep.engine import progress
from phasesweep.engine.errors import StudyFingerprintMismatchError
from phasesweep.engine.paths import _experiment_dir, _phase_dir
from phasesweep.engine.selection import NoFeasibleTrialError
from phasesweep.engine.state import (
    DURATION_ATTR,
    FAILURE_REASON_ATTR,
    RERUN_OF_ATTR,
    RETURN_CODE_ATTR,
    TRIAL_OUTCOME_ATTR,
)
from phasesweep.engine.trial import _environment_identity
from phasesweep.evidence.models import LogRegexExtractor
from phasesweep.runtime.gpu import GpuPool
from phasesweep.runtime.terminal import display_path
from tests.conftest import (
    bounded_metric,
    console_script,
    invoke_cli_boundary,
    make_experiment,
    patch_rejected_trial_user_attr,
    phase_study,
    phase_trials,
    run_log_text,
    trial_outcome,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)


def _trial_lines(experiment_log: Path, phase: str) -> list[str]:
    """Return every ``run.log`` line the phase logged for a finished trial, in order."""
    finished = re.compile(rf" {re.escape(phase)}  trial \d+  (?!RUNNING)[A-Z]+  ")
    return [line for line in experiment_log.read_text().splitlines() if finished.search(line)]


def test_run_log_records_each_trial_as_it_starts(tmp_path: Path) -> None:
    """Each trial's start line precedes its finished line and names its configuration."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        name="p",
        n_trials=2,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 4])},
    )

    run_experiment(experiment)

    lines = (_experiment_dir(experiment) / "run.log").read_text().splitlines()
    trials = [match[1] for line in lines if (match := re.search(r" p  (trial \d+  .*)$", line))]
    assert [line.split("  ")[:2] for line in trials] == [
        ["trial 0", "RUNNING"],
        ["trial 0", "COMPLETE"],
        ["trial 1", "RUNNING"],
        ["trial 1", "COMPLETE"],
    ]
    assert re.fullmatch(r"trial 0  RUNNING  x=[14]", trials[0])


def _field(line: str, pattern: str) -> str:
    """Return the first group of ``pattern`` in ``line``, failing when it is absent."""
    match = re.search(pattern, line)
    assert match is not None, f"{pattern!r} not in {line!r}"
    return match[1]


def _x_trainer(tmp_path: Path) -> Path:
    """Write a trainer that logs ``x=<10.5 * --x>`` and exits nonzero for ``--x 2``."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import sys

        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        if args.x == 2:
            print("trainer exploded\\nsecond line", file=sys.stderr)
            sys.exit(3)
        print(f"x={args.x * 10.5}")
        """,
    )


def test_in_memory_run_snapshots_every_finished_trial_before_optimize_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep each finished in-memory trial in the CSV before the next trial can start."""
    trainer = write_trainer(tmp_path / "trainer.py", 'print("x=0.5")')
    experiment = make_experiment(workdir=tmp_path, trainer=trainer, n_trials=2)
    after_trial = phase_ops._after_trial
    rows_per_callback: list[int] = []

    def inspect_snapshot(
        run: phase_ops._PhaseExecution, study: optuna.Study, trial: optuna.trial.FrozenTrial
    ) -> None:
        after_trial(run, study, trial)
        with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
            rows_per_callback.append(
                sum(row["state"] == "COMPLETE" for row in csv.DictReader(handle))
            )

    monkeypatch.setattr(phase_ops, "_after_trial", inspect_snapshot)
    run_experiment(experiment)

    assert rows_per_callback == [1, 2]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("key", "persistent"),
    [
        (TRIAL_OUTCOME_ATTR, True),
        (DURATION_ATTR, True),
        (RETURN_CODE_ATTR, True),
        pytest.param(FAILURE_REASON_ATTR, True, id="crashed-trainer-diagnostic"),
        pytest.param(RETURN_CODE_ATTR, False, id="in-memory"),
    ],
)
def test_trial_write_error_reports_cause_and_storage_specific_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    persistent: bool,
) -> None:
    """Report the write failure and preserve recoverable failures without retraining."""
    crashed = key == FAILURE_REASON_ATTR
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os
        if os.environ["PHASESWEEP_TRIAL_ID"] == "0":
            if {crashed!r}:
                raise SystemExit(3)
            print("missing")
        else:
            print("x=0.5")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path if persistent else None,
        workdir=tmp_path / "runs",
        trainer=trainer,
        sampler=Sampler(type="random", seed=7),
    )
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    command = ["run", str(config)]
    with monkeypatch.context() as writes:
        real_set_user_attr = patch_rejected_trial_user_attr(
            writes, key, "injected trial write fault"
        )
        if not persistent:
            # A write to in-memory storage cannot keep failing, so the fault happens once and
            # the reconciliation after the run settles the trial in the study the run holds,
            # which trials.csv then shows.
            rejecting = optuna.Trial.set_user_attr

            def reject_once(trial: optuna.Trial, name: str, value: object) -> None:
                if name == key:
                    writes.setattr(optuna.Trial, "set_user_attr", real_set_user_attr)
                rejecting(trial, name, value)

            writes.setattr(optuna.Trial, "set_user_attr", reject_once)
        assert invoke_cli_boundary(command, writes) == 1

    for diagnostic in (
        capsys.readouterr().err,
        run_log_text(experiment),
    ):
        assert "RuntimeError: injected trial write fault" in diagnostic
        if persistent:
            assert "the next run recovers it" in diagnostic
        else:
            assert "The trial result was lost" in diagnostic
            # The trial's start line names RUNNING, and the reconciliation that settles it names
            # the state it left; nothing else may claim it is still running.
            assert all(
                "RUNNING" not in line
                for line in diagnostic.splitlines()
                if "trial 0  RUNNING" not in line
                and "Confirmed process cleanup for RUNNING trial 0" not in line
            )
    if not persistent:
        with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
            assert [row["state"] for row in csv.DictReader(handle)] == ["FAIL"]

    if persistent:
        (original,) = phase_trials(experiment)
        if not crashed:
            assert original.state == optuna.trial.TrialState.RUNNING
        assert invoke_cli_boundary(command, monkeypatch) == 0
        failed, winner = phase_trials(experiment)
        assert failed.state == optuna.trial.TrialState.FAIL
        assert failed.user_attrs[TRIAL_OUTCOME_ATTR]["outcome"] == "failure"
        expected_cause = "non-zero exit code 3" if crashed else "No matches"
        assert expected_cause in failed.user_attrs[TRIAL_OUTCOME_ATTR]["cause"]
        assert winner.state == optuna.trial.TrialState.COMPLETE
        assert winner.value == pytest.approx(0.5)


@pytest.mark.integration
def test_run_log_records_one_line_per_finished_trial(tmp_path: Path) -> None:
    """A feasible, a failed and an infeasible trial each get one line with their numbers."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        metric=bounded_metric(max=50),
        name="p",
        n_trials=4,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 5, 4])},
    )

    run_experiment(experiment)

    lines = _trial_lines(_experiment_dir(experiment) / "run.log", "p")
    assert [_field(line, r"trial (\d+)") for line in lines] == ["0", "1", "2", "3"]
    assert [_field(line, r"  (\d+)/4(?:  |$)") for line in lines] == ["1", "2", "3", "4"]
    by_state = {_field(line, r"  (COMPLETE|FAIL|INFEASIBLE)  "): line for line in lines}
    assert sorted(by_state) == ["COMPLETE", "FAIL", "INFEASIBLE"]

    failed = by_state["FAIL"]
    assert re.search(r"  FAIL  \d+\.\ds  ", failed), "a failed trial reports no objective"
    assert failed.endswith("  reason: non-zero exit code 3; stderr: second line")
    infeasible = by_state["INFEASIBLE"]
    assert "  INFEASIBLE  objective 52.5  " in infeasible
    assert "reason: outside the metric bounds or constraints" in infeasible
    feasible = [line for line in lines if "  COMPLETE  " in line]
    assert len(feasible) == 2
    assert all(re.search(r"  COMPLETE  objective \d", line) for line in feasible)
    assert all("reason:" not in line for line in feasible)
    assert all("outcome=" not in line for line in lines)
    assert all(re.search(r"  \d+\.\ds  ", line) for line in lines)
    assert all("repeat " not in line for line in lines)


@pytest.mark.parametrize("source", ["metric", "constraint"])
@pytest.mark.parametrize(("bound", "limit", "value"), [("max", 50, 52.5), ("min", 50, 10.5)])
def test_infeasible_reason_names_measured_value_and_violated_bound(
    tmp_path: Path, source: str, bound: str, limit: int, value: float
) -> None:
    metric = bounded_metric(**({bound: limit} if source == "metric" else {}))
    constraint_name = "memory"
    constraints = (
        []
        if source == "metric"
        else [
            Constraint(
                name=constraint_name,
                extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.]+)"),
                **{bound: limit},
            )
        ]
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        metric=metric,
        constraints=constraints,
        n_trials=2,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 5])},
    )

    run_experiment(experiment)

    study = phase_study(experiment)
    rejected = next(trial for trial in study.trials if trial.value == value)
    assert rejected.state == optuna.trial.TrialState.COMPLETE
    # The outcome records the measurement; the reason is the bounds' verdict on it.
    assert "cause" not in rejected.user_attrs[TRIAL_OUTCOME_ATTR]
    lines = _trial_lines(_experiment_dir(experiment) / "run.log", "p")
    (cause,) = [line.split("  reason: ", 1)[1] for line in lines if "  reason: " in line]
    assert cause.startswith("outside the metric bounds or constraints: ")
    assert (metric.name if source == "metric" else constraint_name) in cause
    assert str(value) in cause
    assert bound in cause
    assert str(limit) in cause


@pytest.mark.integration
def test_run_log_names_the_configuration_and_repeat_value_of_each_trial(tmp_path: Path) -> None:
    """A repeats phase identifies the configuration and seed every trial ran."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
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

    run_experiment(experiment)

    lines = _trial_lines(_experiment_dir(experiment) / "run.log", "p")
    assert [_field(line, r"repeat seed=(\d+)") for line in lines] == ["0", "1", "0", "1"]
    assert all(re.search(r"  x=\d", line) for line in lines)
    assert all("  seed=" not in line for line in lines)
    csv_path = _phase_dir(experiment, "p") / "trials.csv"
    with csv_path.open(newline="") as handle:
        assert [row["repeat_group"] for row in csv.DictReader(handle)] == ["1", "1", "3", "3"]
    original = csv_path.read_bytes()
    csv_path.unlink()
    run_experiment(experiment)
    assert csv_path.read_bytes() == original
    phase = experiment.phase("p").model_copy(
        update={"repeats": Repeats(key="other_seed", values=[0, 1])}
    )
    changed = experiment.model_copy(update={"phases": [phase]})
    with pytest.raises(StudyFingerprintMismatchError, match="repeats.key"):
        run_experiment(changed)
    assert csv_path.read_bytes() == original


def _stderr_cause_trainer(tmp_path: Path) -> Path:
    """Write a trainer that succeeds for ``--x 4`` and otherwise fails with a stderr line per value."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        import sys

        parser = argparse.ArgumentParser()
        parser.add_argument("--x", type=int, default=0)
        args, _ = parser.parse_known_args()
        if args.x == 4:
            print("x=4.0")
            sys.exit(0)
        print("loading model", file=sys.stderr)
        if args.x == 1:
            print(
                "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
                file=sys.stderr,
            )
        else:
            print("ModuleNotFoundError: No module named 'm" + str(args.x) + "'", file=sys.stderr)
        sys.exit(1)
        """,
    )


@pytest.mark.integration
def test_failed_trials_carry_their_stderr_cause_and_the_hint_only_for_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One cause string reaches the outcome record, trials.csv and the trial's progress line; the hint is for imports."""
    monkeypatch.setattr("phasesweep.engine.progress._WARNED", set())
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_stderr_cause_trainer(tmp_path),
        metric=bounded_metric(),
        n_trials=4,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
    )

    run_experiment(experiment)

    study = phase_study(experiment)
    x_by_trial = {trial.number: trial.params["x"] for trial in study.trials}
    causes = {
        1: "non-zero exit code 1; stderr: torch.OutOfMemoryError: CUDA out of memory. "
        "Tried to allocate 2.00 GiB",
        2: "non-zero exit code 1; stderr: ModuleNotFoundError: No module named 'm2'",
        3: "non-zero exit code 1; stderr: ModuleNotFoundError: No module named 'm3'",
    }
    log_path = _experiment_dir(experiment) / "run.log"
    lines = {int(_field(line, r"trial (\d+)")): line for line in _trial_lines(log_path, "p")}
    with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
        rows = {int(row["number"]): row for row in csv.DictReader(handle)}
    for trial in study.trials:
        x = x_by_trial[trial.number]
        if x == 4:
            assert FAILURE_REASON_ATTR not in trial.user_attrs
            assert "reason:" not in lines[trial.number]
            continue
        assert trial.user_attrs[FAILURE_REASON_ATTR] == causes[x]
        assert trial.user_attrs[TRIAL_OUTCOME_ATTR]["cause"] == causes[x]
        assert rows[trial.number][f"user_attr:{FAILURE_REASON_ATTR}"] == causes[x]
        assert lines[trial.number].endswith(f"  reason: {causes[x]}")

    hints = [line for line in log_path.read_text().splitlines() if "execution.inherit_env" in line]
    first_import_failure = min(number for number, x in x_by_trial.items() if x in {2, 3})
    assert len(hints) == 1
    assert f"[p/trial_{first_import_failure}] the trainer exited with code 1 under" in hints[0]
    assert "No module named 'm" in hints[0]


def test_no_feasible_headline_covers_the_causes_of_infeasible_trials_too(tmp_path: Path) -> None:
    """The fix line sends the operator to trials.csv, where a failed row keeps its cause and an infeasible one its measured value."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        metric=bounded_metric(max=1.0),
        n_trials=2,
        max_consecutive_failures=5,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )

    with pytest.raises(NoFeasibleTrialError, match="No completed trials in phase") as refused:
        run_experiment(experiment)
    assert str(refused.value.remediation).startswith(
        f"Inspect {display_path(_phase_dir(experiment, 'p') / 'trials.csv')}. "
    )

    with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
        rows = {row["state"]: row for row in csv.DictReader(handle)}
    assert set(rows) == {"FAIL", "INFEASIBLE"}
    assert "non-zero exit code 3" in rows["FAIL"][f"user_attr:{FAILURE_REASON_ATTR}"]
    # An infeasible trial is a measurement: its state is judged under the bounds when the
    # table is written, and its outcome records the value with no failure cause.
    assert rows["INFEASIBLE"][f"user_attr:{FAILURE_REASON_ATTR}"] == ""
    assert float(rows["INFEASIBLE"]["value"]) > 1.0
    assert "'outcome': 'success'" in rows["INFEASIBLE"][f"user_attr:{TRIAL_OUTCOME_ATTR}"]


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.integration
def test_cli_verbose_deepens_run_log_and_leaves_the_console_alone(
    tmp_path: Path, verbose: bool
) -> None:
    """Debug messages and a failure's traceback reach run.log only under ``-v``, never the console."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_x_trainer(tmp_path),
        n_trials=1,
        max_consecutive_failures=1,
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[2])},
    )
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(experiment.model_dump_json())

    result = subprocess.run(
        [str(console_script("phasesweep")), "run", str(config_path), *(["-v"] if verbose else [])],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=20,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "p  trial 0  FAIL  " in result.stderr
    assert "reason: non-zero exit code 3; stderr: second line" in result.stderr
    for internals in ("A new study created", "Trial 0 failed", "Traceback", "JournalFileStorage"):
        assert internals not in result.stderr
    log = run_log_text(experiment)
    assert (" D phasesweep.engine.ledger Using JournalFileStorage" in log) is verbose
    assert ("Traceback (most recent call last):" in log) is verbose


def _execution(tmp_path: Path) -> phase_ops._PhaseExecution:
    """Build a phase execution over an empty in-memory study."""
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=6, gpu_policy="none")
    phase = experiment.phases[0]
    return phase_ops._PhaseExecution(
        experiment=experiment,
        phase=phase,
        study=optuna.create_study(),
        inherited_winners={},
        generation_id="generation",
        environment_identity=_environment_identity(experiment, phase.name),
        gpu_pool=GpuPool.for_phase(phase),
        optimize_deadline=None,
        timeout_source=None,
    )


def _finish(run: phase_ops._PhaseExecution, outcome: str) -> int:
    """Record ``outcome`` for a new trial of ``run``'s study, as the objective does; return its number."""
    trial = run.study.ask()
    trial.set_user_attr(
        TRIAL_OUTCOME_ATTR,
        trial_outcome(
            run.completion_sequence + 1,
            outcome,
            metric=0.5 if outcome == "success" else None,
            cause="boom",
        ),
    )
    run.advance(trial.number, outcome)
    return trial.number


def test_trial_lines_carry_their_own_completion_ordinal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Parallel trials that finish together each log the ordinal their outcome took, not a shared count."""
    run = _execution(tmp_path)
    numbers = [_finish(run, "success"), _finish(run, "failure"), _finish(run, "success")]
    # Under parallel jobs every trial is terminal before the first callback reads the study.
    run.study.tell(numbers[0], 0.5)
    run.study.tell(numbers[1], state=optuna.trial.TrialState.FAIL)
    run.study.tell(numbers[2], 0.5)
    caplog.set_level(logging.INFO)

    for number in numbers:
        phase_ops._settle_finished_trial(run, run.study, run.study.trials[number])

    ordinals = [
        _field(record.getMessage(), r"  (\d+/6)(?:  |$)")
        for record in caplog.records
        if re.search(r"^p  trial \d+  [A-Z]+  ", record.getMessage())
    ]
    assert ordinals == ["1/6", "2/6", "3/6"]


def test_an_interrupted_trial_takes_no_ordinal(tmp_path: Path) -> None:
    """An interrupted trial reruns, so it leaves the count where it was and the next trial follows."""
    run = _execution(tmp_path)
    numbers = [_finish(run, "success"), _finish(run, "interrupted"), _finish(run, "failure")]

    assert [run.finished_ordinals[number] for number in numbers] == [1, 1, 2]
    assert run.finished_trials == 2


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_run_log_reports_abort_after_its_triggering_trial(tmp_path: Path, n_jobs: int) -> None:
    """The abort stays in its triggering outcome and prints after that trial's progress line."""
    experiment = make_experiment(
        persistent=tmp_path,
        trial_command="false {overrides}",
        n_trials=2,
        n_jobs=n_jobs,
        max_consecutive_failures=1,
        search_space={"x": IntParam(type="int", low=0, high=2)},
    )

    with pytest.raises(NoFeasibleTrialError, match="aborted"):
        run_experiment(experiment)

    study = phase_study(experiment)
    triggering = next(
        trial for trial in study.trials if "abort" in trial.user_attrs[TRIAL_OUTCOME_ATTR]
    )
    abort = triggering.user_attrs[TRIAL_OUTCOME_ATTR]["abort"]
    lines = run_log_text(experiment).splitlines()
    abort_lines = [index for index, line in enumerate(lines) if "phase=p ABORTED:" in line]
    trial_index = next(
        index for index, line in enumerate(lines) if f" p  trial {triggering.number}  " in line
    )
    assert len(abort_lines) == 1
    assert trial_index < abort_lines[0]
    assert abort["cause"] in lines[abort_lines[0]]


@pytest.mark.integration
def test_each_run_marks_its_start_in_run_log_and_never_on_the_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Runs append to one ``run.log``; each opens with its experiment, process ID and start phase."""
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

    override = ["--set", "provenance.note=SECRET-TOKEN"]
    assert invoke_cli_boundary(["run", str(config), *override], monkeypatch) == 0
    first_console = capsys.readouterr().err
    resumed = ["run", str(config), "--from-phase", "p", *override]
    assert invoke_cli_boundary(resumed, monkeypatch) == 0
    second_console = capsys.readouterr().err

    lines = run_log_text(experiment).splitlines()
    starts = [index for index, line in enumerate(lines) if "Run started" in line]
    assert len(starts) == 2
    first, second = (lines[index] for index in starts)
    assert re.search(r" I phasesweep\.engine\.run Run started: experiment t, pid \d+$", first)
    assert re.search(
        r" I phasesweep\.engine\.run Run started: experiment t, pid \d+, from phase p$", second
    )
    assert any(" p  trial 0  COMPLETE  " in line for line in lines[starts[0] : starts[1]])
    assert "SECRET-TOKEN" not in run_log_text(experiment)
    assert "Run started" not in first_console + second_console

    ends = [index for index, line in enumerate(lines) if "Run finished" in line]
    assert len(ends) == 2
    first_end, second_end = (lines[index] for index in ends)
    assert starts[0] < ends[0] < starts[1] < ends[1]
    assert re.search(
        r" I phasesweep\.engine\.run Run finished: experiment t, pid \d+, "
        r"1 phase, 2 trials, 0 from a previous run, \d+\.\ds$",
        first_end,
    )
    assert re.search(
        r" I phasesweep\.engine\.run Run finished: experiment t, pid \d+, "
        r"1 phase, 2 trials, 2 from a previous run, \d+\.\ds$",
        second_end,
    )
    assert _field(first, r"pid (\d+)") == _field(first_end, r"pid (\d+)")
    assert "Run finished" not in first_console + second_console


def test_a_run_that_fails_leaves_its_start_line_without_a_finish_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a run that finishes normally logs ``Run finished``, so an unmatched start marks a failure."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_trainer(tmp_path, "import sys\nsys.exit(1)\n"),
        n_trials=1,
        gpu_policy="none",
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) == 1

    text = run_log_text(experiment)
    assert "Run started" in text
    assert "Run finished" not in text


def test_a_dry_run_opens_no_run_log_and_prints_no_start_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run writes nothing, so it has no ``run.log`` to mark and its console lines are unchanged."""
    experiment = make_experiment(persistent=tmp_path, trainer=write_constant_trainer(tmp_path))
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)

    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 0

    assert not (_experiment_dir(experiment) / "run.log").exists()
    assert "Run started" not in capsys.readouterr().err


def test_rerun_line_names_the_failure_reason_the_trial_table_shows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stale recovery's generic cause never hides the specific failure the trial recorded."""
    experiment = make_experiment()
    study = optuna.create_study(study_name="rerun-reason")
    specific = "non-zero exit code 3: CUDA out of memory"
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.FAIL,
            params={"x": 1},
            distributions={"x": optuna.distributions.IntDistribution(0, 10)},
            user_attrs={
                FAILURE_REASON_ATTR: specific,
                TRIAL_OUTCOME_ATTR: trial_outcome(
                    1,
                    "interrupted",
                    cause="stale RUNNING trial recovered after its orchestrator stopped",
                ),
            },
        )
    )
    study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.WAITING, user_attrs={RERUN_OF_ATTR: 0}
        )
    )
    caplog.set_level(logging.INFO)

    progress._log_reruns(experiment, experiment.phases[0], study, [(0, 1)])

    (line,) = (r.getMessage() for r in caplog.records if "RERUN of trial 0" in r.getMessage())
    assert specific in line
    assert "stale RUNNING" not in line
