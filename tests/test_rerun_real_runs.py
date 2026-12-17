"""Interrupted trials rerun in real runs: a stopped ``phasesweep run`` resumes to what an uninterrupted run evaluates.

Each test compares an interrupted experiment with an uninterrupted control of the
same name in a separate workdir. The interrupted copy runs ``phasesweep run`` in a
subprocess whose trainer holds a chosen trial in flight until the test sends
SIGINT to the run's process group or SIGKILL to the orchestrator alone, which
leaves the trainer for the next run's recovery to kill. Every process group a
test spawns, and every trainer group its trials recorded, is killed on exit when
still alive. A control is only read, so each distinct control phase runs once per
module and is checked unchanged before every reuse and at module teardown.
"""

from __future__ import annotations

import logging
import shlex
import signal
from collections.abc import Iterator
from pathlib import Path

import optuna
import pytest
from click.testing import CliRunner

from phasesweep import run_experiment
from phasesweep.cli import cli
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Repeats, Sampler
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.optuna import _draw_positions, _trial_run_state
from phasesweep.engine.read import read_result
from phasesweep.engine.state import (
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _finished_trials,
    _parsed_trial_outcome,
    _trial_interrupted,
)
from phasesweep.engine.study_policy import _load_phase_policy_state
from tests.conftest import (
    addressed_phase_study,
    cut_trial_at_phase_deadline,
    killed_while_training,
    phase_trials,
)
from tests.ledger_fixtures import TreeEntry, tree_changes, tree_snapshot
from tests.plan_helpers import plan_lines, plan_total
from tests.recovery_helpers import RerunHarness

pytestmark = pytest.mark.integration

_LR = FloatParam(type="float", low=1e-5, high=1e-2, log=True)
_WEIGHT_DECAY = FloatParam(type="float", low=0.0, high=0.3)
_DROPOUT = FloatParam(type="float", low=0.0, high=0.3)


class _Controls:
    """Uninterrupted controls, each distinct phase run once and only read afterwards."""

    def __init__(self, root: Path) -> None:
        """Hold the controls under ``root``.

        :param Path root: Module-scoped directory each control gets its own tree in.
        """
        self.root = root
        self.built: dict[str, tuple[Path, Experiment, dict[str, TreeEntry]]] = {}

    def __call__(self, phase: Phase) -> Experiment:
        """Return the finished control of ``phase``, running it on first use.

        :param Phase phase: The control's one phase.
        :return Experiment: The control, published and unchanged since its run.
        """
        key = phase.model_dump_json()
        if key not in self.built:
            root = self.root / f"control-{len(self.built)}"
            root.mkdir()
            experiment = RerunHarness(root).experiment("control", phase)
            run_experiment(experiment)
            self.built[key] = (root, experiment, tree_snapshot(root))
        self.assert_unchanged()
        return self.built[key][1]

    def assert_unchanged(self) -> None:
        """Require every control tree to be exactly as its run left it."""
        for root, _, before in self.built.values():
            assert tree_changes(before, tree_snapshot(root)) == {}, root


@pytest.fixture(scope="module")
def controls(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Controls]:
    """Share each control phase's run across this module's tests, which only read it.

    A control runs lazily inside the first test that asks for it, under that test's
    isolation, so a worker that runs one test of the module runs only that test's control.

    :param pytest.TempPathFactory tmp_path_factory: Source of the module's directory.
    :return Iterator[_Controls]: The controls, checked unchanged at module teardown.
    """
    shared = _Controls(tmp_path_factory.mktemp("controls"))
    yield shared
    shared.assert_unchanged()


def _finished_draws(trials: list[optuna.trial.FrozenTrial]) -> dict[int, dict[str, object]]:
    """Map each draw position to the params its COMPLETE trial evaluated.

    :param list[optuna.trial.FrozenTrial] trials: Every trial of one study.
    :return dict[int, dict[str, object]]: Params by draw position.
    """
    positions = _draw_positions(trials)
    return {
        positions[t.number]: t.params for t in trials if t.state == optuna.trial.TrialState.COMPLETE
    }


def _assert_matches_control(experiment: Experiment, control: Experiment) -> list[int]:
    """Require the resumed experiment to have evaluated and published what the control did.

    Every interrupted trial reads ``INTERRUPTED`` with outcome ``interrupted``
    and exactly one trial names it as its rerun's source; the finished trials
    meet the target, nothing waits, and the failure streak is zero.

    :param Experiment experiment: The interrupted, then resumed, experiment.
    :param Experiment control: The uninterrupted control.
    :return list[int]: The interrupted trial numbers.
    """
    trials, controls = phase_trials(experiment), phase_trials(control)
    assert _finished_draws(trials) == _finished_draws(controls)
    interrupted = [t.number for t in trials if _trial_interrupted(t)]
    sources = [t.user_attrs[RERUN_OF_ATTR] for t in trials if RERUN_OF_ATTR in t.user_attrs]
    assert sorted(sources) == interrupted
    for trial in trials:
        if trial.number in interrupted:
            parsed = _parsed_trial_outcome(trial.user_attrs.get(TRIAL_OUTCOME_ATTR))
            assert parsed is not None and parsed.outcome == "interrupted"
            assert _trial_run_state(trial) == "INTERRUPTED"
    assert "WAITING" not in {t.state.name for t in trials}
    phase = experiment.phases[0]
    assert len(_finished_trials(trials)) == phase.n_trials
    study = addressed_phase_study(experiment)
    assert _load_phase_policy_state(study, experiment).consecutive_failures == 0
    _, (winner,) = read_result(experiment)
    _, (expected,) = read_result(control)
    assert winner is not None and expected is not None
    repeat_key = None if phase.repeats is None else phase.repeats.key
    assert {k: v for k, v in winner.params.items() if k != repeat_key} == {
        k: v for k, v in expected.params.items() if k != repeat_key
    }
    assert winner.metric == expected.metric
    assert winner.incomplete is False
    return interrupted


def _sources(experiment: Experiment) -> dict[int, int]:
    """Map each rerun to the trial it reran.

    :param Experiment experiment: Experiment whose phase ``p`` is read.
    :return dict[int, int]: Source trial number by rerun trial number.
    """
    return {
        t.number: t.user_attrs[RERUN_OF_ATTR]
        for t in phase_trials(experiment)
        if RERUN_OF_ATTR in t.user_attrs
    }


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_grid_reruns_points_interrupted_by_sigint_and_sigkill(
    harness: RerunHarness, controls: _Controls, n_jobs: int
) -> None:
    """A grid stopped by SIGINT, then by SIGKILL, covers every point once, as one uninterrupted run does."""
    phase = Phase(
        name="p",
        n_trials=6,
        n_jobs=n_jobs,
        gpu_policy="none",
        allow_no_gpu_isolation=n_jobs > 1,
        sampler=Sampler(type="grid", seed=0),
        search_space={
            "model.n_layers": CategoricalParam(type="categorical", choices=[4, 8]),
            "optimizer.lr": CategoricalParam(type="categorical", choices=[1e-4, 3e-4, 1e-3]),
        },
    )
    control = controls(phase)
    experiment = harness.experiment("interrupted", phase)
    config = harness.config(experiment)

    harness.interrupt(config, 1, signal.SIGINT)
    # The second run's first trial is the rerun of trial 1, so this interrupts a rerun.
    harness.interrupt(config, len(phase_trials(experiment)), signal.SIGKILL)
    harness.complete(config)

    assert len(_assert_matches_control(experiment, control)) >= 2
    grid_ids = [
        t.system_attrs["grid_id"] for t in phase_trials(experiment) if t.state.name == "COMPLETE"
    ]
    assert sorted(grid_ids) == list(range(6))


def test_seeded_random_repeats_rerun_a_chain_of_interruptions(
    harness: RerunHarness, controls: _Controls
) -> None:
    """A rerun interrupted again gets its own rerun, and every repeat group completes as in the control."""
    phase = Phase(
        name="p",
        n_trials=6,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=4),
        search_space={"optimizer.lr": _LR},
        repeats=Repeats(key="seed", values=[0, 1]),
    )
    control = controls(phase)
    experiment = harness.experiment("interrupted", phase)
    config = harness.config(experiment)

    harness.interrupt(config, 2, signal.SIGINT)
    harness.interrupt(config, 3, signal.SIGKILL)
    harness.complete(config)

    assert _assert_matches_control(experiment, control) == [2, 3]
    assert _sources(experiment) == {3: 2, 4: 3}


@pytest.mark.parametrize(
    ("sampler", "space", "n_trials", "first", "second"),
    [
        # Trial 1 is inside the three startup draws; trial 5 is position 4, after them.
        pytest.param(
            Sampler(type="tpe", seed=3, n_startup_trials=3),
            {"optimizer.lr": _LR, "optimizer.weight_decay": _WEIGHT_DECAY},
            8,
            1,
            5,
            id="tpe",
        ),
        # Two floats give popsize 6: trial 3 is mid-generation 0, and trial 8 is
        # position 7, the trial that tells generation 0.
        pytest.param(
            Sampler(type="cmaes", seed=3),
            {"optimizer.weight_decay": _WEIGHT_DECAY, "model.dropout": _DROPOUT},
            10,
            3,
            8,
            id="cmaes",
        ),
    ],
)
def test_model_samplers_resume_real_runs_exactly(
    harness: RerunHarness,
    controls: _Controls,
    sampler: Sampler,
    space: dict[str, FloatParam],
    n_trials: int,
    first: int,
    second: int,
) -> None:
    """TPE and CMA-ES stopped by SIGINT, then by SIGKILL, draw and publish what one uninterrupted run does."""
    phase = Phase(
        name="p", n_trials=n_trials, gpu_policy="none", sampler=sampler, search_space=space
    )
    control = controls(phase)
    experiment = harness.experiment("interrupted", phase)
    config = harness.config(experiment)

    harness.interrupt(config, first, signal.SIGINT)
    harness.interrupt(config, second, signal.SIGKILL)
    harness.complete(config)

    assert _assert_matches_control(experiment, control) == [first, second]


def test_fixed_configuration_killed_mid_trial_reruns_its_one_attempt(
    harness: RerunHarness, controls: _Controls
) -> None:
    """A fixed configuration whose orchestrator was killed reruns at the same target and publishes."""
    phase = Phase(name="p", n_trials=1, gpu_policy="none", fixed_overrides={"model.n_layers": 8})
    control = controls(phase)
    experiment = harness.experiment("interrupted", phase)
    config = harness.config(experiment)

    harness.interrupt(config, 0, signal.SIGKILL)
    harness.complete(config)

    assert _assert_matches_control(experiment, control) == [0]
    _, (winner,) = read_result(experiment)
    assert winner is not None and winner.trial_number == 1


def test_phase_deadline_interrupts_a_trial_that_reruns_once_the_phase_continues(
    harness: RerunHarness, controls: _Controls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deadline's interrupted trial leaves the phase short, then reruns first when it continues.

    The deadline cuts held trial 1 once its trainer reaches the gate, whatever trial 0 costs.
    """
    phase = Phase(
        name="p",
        n_trials=3,
        gpu_policy="none",
        timeout_seconds_per_phase=600.0,
        sampler=Sampler(type="random", seed=5),
        search_space={"optimizer.lr": _LR},
    )
    control = controls(phase)
    reached = harness.gate / "reached-1"

    refused = harness.experiment("refused", phase)
    (harness.gate / "hold-1").touch()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=reached)
    with pytest.raises(TimeoutError, match=r"after 1/3 finished trials \(1 completed\)"):
        run_experiment(refused)
    assert killed_while_training(cut)
    harness.release()
    # The continuing run's budget is whole, so its trials end by themselves.
    run_experiment(refused)
    assert _assert_matches_control(refused, control) == [1]

    partial = phase.model_copy(update={"allow_incomplete_on_timeout": True})
    accepted = harness.experiment("accepted", partial)
    (harness.gate / "hold-1").touch()
    reached.unlink()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=reached)
    assert run_experiment(accepted)["p"].completion["incomplete"] is True
    assert killed_while_training(cut)
    harness.release()
    # The same target replays the accepted partial and schedules nothing.
    run_experiment(accepted)
    assert [_trial_run_state(t) for t in phase_trials(accepted)] == [
        "COMPLETE",
        "INTERRUPTED",
    ]
    raised = harness.experiment("accepted", partial.model_copy(update={"n_trials": 4}))
    run_experiment(raised)
    assert _sources(raised) == {2: 1}
    assert len(_finished_trials(phase_trials(raised))) == 4


@pytest.mark.parametrize(
    ("sampler", "space", "first", "target"),
    [
        pytest.param(
            Sampler(type="tpe", seed=3, n_startup_trials=3),
            {"optimizer.lr": _LR, "optimizer.weight_decay": _WEIGHT_DECAY},
            6,
            8,
            id="tpe",
        ),
        pytest.param(
            Sampler(type="cmaes", seed=3),
            {"optimizer.weight_decay": _WEIGHT_DECAY, "model.dropout": _DROPOUT},
            6,
            10,
            id="cmaes",
        ),
    ],
)
def test_model_samplers_top_up_real_runs_exactly(
    harness: RerunHarness,
    controls: _Controls,
    sampler: Sampler,
    space: dict[str, FloatParam],
    first: int,
    target: int,
) -> None:
    """Raising a finished TPE or CMA-ES phase's target draws what one run of the larger target draws."""
    phase = Phase(name="p", n_trials=target, gpu_policy="none", sampler=sampler, search_space=space)
    control = controls(phase)

    run_experiment(harness.experiment("topped", phase.model_copy(update={"n_trials": first})))
    topped = harness.experiment("topped", phase)
    run_experiment(topped)

    assert _assert_matches_control(topped, control) == []


def test_a_lowered_target_counts_only_the_reruns_it_launches(
    harness: RerunHarness, caplog: pytest.LogCaptureFixture
) -> None:
    """Two parallel trials stopped by SIGINT under a target then lowered to one: the preview and the launch report count and announce the one rerun the run launches, and the other trial keeps its queued rerun and its directory for a raised target."""
    phase = Phase(
        name="p",
        n_trials=4,
        n_jobs=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        sampler=Sampler(type="random", seed=0),
        search_space={"optimizer.lr": _LR},
    )
    experiment = harness.experiment("lowered", phase)
    config = harness.config(experiment)
    reached = [harness.gate / f"reached-{trial}" for trial in (0, 1)]
    for trial in (0, 1):
        (harness.gate / f"hold-{trial}").touch()
    harness.interrupt_when(
        config,
        lambda: all(path.exists() for path in reached),
        signal.SIGINT,
        waiting_for="trials 0 and 1 started",
    )
    harness.release()
    lowered = harness.experiment("lowered", phase.model_copy(update={"n_trials": 1}))
    caplog.set_level(logging.INFO)

    run_experiment(lowered, dry_run=True)
    assert plan_lines(caplog)[0] == "p  would launch 1 trial, 1 of them a rerun"
    assert plan_total(caplog) == "would launch 1 trial (1 rerun) across 1 phase"
    caplog.clear()
    run_experiment(lowered)

    assert "p  1 trial to run, 1 of them a rerun, 2 at a time" in caplog.messages
    reruns = [m.partition("RERUN of trial ")[2] for m in caplog.messages if "RERUN of" in m]
    assert [rerun.split()[0] for rerun in reruns] == ["0"]
    trials = phase_trials(lowered)
    assert [(t.state.name, t.user_attrs.get(RERUN_OF_ATTR)) for t in trials] == [
        ("FAIL", None),
        ("FAIL", None),
        ("COMPLETE", 0),
        ("WAITING", 1),
    ]
    assert Path(trials[1].user_attrs[TRIAL_DIR_ATTR]).is_dir()


_NO_RUN_ACTIVE = (
    "No run is active; 1 trial is recorded RUNNING. Rerun the same config to settle it. "
    "A trainer still running is stopped, so let it exit first to keep its result."
)
_RUN_ACTIVE = "A run is active on this experiment; counts and winners are as of this read."


def _leading_comment(output: str, expected: str) -> tuple[str, str]:
    """Join the leading ``# `` lines of status output up to the end of ``expected``.

    A comment wraps to the terminal width in the table form, each line still a comment.

    :return tuple[str, str]: The joined sentence and the line that follows it.
    """
    joined = ""
    lines = output.splitlines()
    for index, line in enumerate(lines):
        if not line.startswith("# ") or joined == expected:
            return joined, lines[index]
        joined = f"{joined} {line[2:]}".strip()
    return joined, ""


def test_status_tells_a_killed_run_from_a_live_one(harness: RerunHarness) -> None:
    """Both status views warn about a killed run across reading settings until recovery."""
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=0),
        search_space={"model.n_layers": CategoricalParam(type="categorical", choices=[4, 8])},
    )
    experiment = harness.experiment("killed", phase)
    config = harness.config(experiment)

    harness.interrupt(config, 0, signal.SIGKILL)

    assert [t.state.name for t in phase_trials(experiment)] == ["RUNNING"]
    commands = [
        ["status", str(config), *options, *settings]
        for options in ([], ["--trials"])
        for settings in ([], ["--set", 'metric.extractor.split="test"'])
    ]
    for command in commands:
        shown = CliRunner().invoke(cli, command)
        assert shown.exit_code == 0, shown.output
        settings = command[command.index("--set") :] if "--set" in command else []
        rerun = f"# {shlex.join(['phasesweep', 'run', str(config), *settings])}"
        assert _leading_comment(shown.output, _NO_RUN_ACTIVE) == (_NO_RUN_ACTIVE, rerun)
        assert shown.output.count("No run is active") == 1
        with _experiment_lock(experiment):
            live = CliRunner().invoke(cli, command)
        assert live.exit_code == 0, live.output
        assert _leading_comment(live.output, _RUN_ACTIVE)[0] == _RUN_ACTIVE
        assert "No run is active" not in live.output
        # A pending re-read's command would start a second run beside the active one.
        assert "phasesweep run" not in live.output
        assert "fix:" not in live.output

    harness.release()
    harness.complete(config)

    for command in commands:
        recovered = CliRunner().invoke(cli, command)
        assert recovered.exit_code == 0, recovered.output
        assert "No run is active" not in recovered.output
