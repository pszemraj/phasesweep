"""A dry run previews each phase from the trials its ledger already records, and says what the run then does."""

from __future__ import annotations

import logging
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    phase_study_name,
)
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import _attempt_dir, _trial_dir_for
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    TRIAL_DIR_ATTR,
)
from phasesweep.errors import NEW_PHASE, OperatorAction, PhaseSweepError
from phasesweep.evidence.baseline import write_evidence_baseline
from phasesweep.mcp import failures as mcp_failures
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import (
    add_synthetic_trial,
    bounded_metric,
    count_launches,
    json_key_metric,
    make_experiment,
    parent_child_experiment,
    phase_study,
    phase_trials,
    write_flaky_trainer,
    write_trainer,
    write_xy_trainer,
)
from tests.ledger_fixtures import tree_changes, tree_snapshot
from tests.plan_helpers import example_commands, most_launches, plan_lines


def _phase(
    name: str,
    n_trials: int,
    *,
    inherits: tuple[str, ...] = (),
    max_consecutive_failures: int = 5,
) -> Phase:
    """Build a phase that searches one integer of its own by seeded random sampling."""
    return Phase(
        name=name,
        n_trials=n_trials,
        gpu_policy="none",
        inherits=list(inherits),
        max_consecutive_failures=max_consecutive_failures,
        sampler=Sampler(type="random", seed=0),
        search_space={f"{name}_x": IntParam(type="int", low=0, high=10)},
    )


def _persistent(
    tmp_path: Path, *phases: Phase, trainer: Path | None = None, maximize: bool = False
) -> Experiment:
    """Build an experiment whose ledger lives beside its workdir under ``tmp_path``."""
    metric = bounded_metric().model_copy(update={"goal": "maximize" if maximize else "minimize"})
    return make_experiment(persistent=tmp_path, trainer=trainer, phases=list(phases), metric=metric)


def _preview(experiment: Experiment, root: Path, caplog: pytest.LogCaptureFixture) -> list[str]:
    """Dry-run an experiment, assert it wrote nothing under ``root``, and return its lines."""
    before = tree_snapshot(root)
    caplog.clear()
    caplog.set_level(logging.INFO)
    run_experiment(experiment, dry_run=True)
    assert tree_changes(before, tree_snapshot(root)) == {}
    return plan_lines(caplog)


def _refusals_match(
    experiment: Experiment, root: Path, error: type[Exception], match: str
) -> Exception:
    """Return the error a run gives, once the dry run gave the same one and wrote nothing under ``root``."""
    before = tree_snapshot(root)
    with pytest.raises(error, match=match) as dry:
        run_experiment(experiment, dry_run=True)
    assert tree_changes(before, tree_snapshot(root)) == {}
    with pytest.raises(error) as real:
        run_experiment(experiment)
    assert str(dry.value) == str(real.value)
    return real.value


@pytest.mark.integration
def test_finished_phase_previews_a_replay_and_hands_its_child_the_real_winner(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A phase that finished launches nothing, and its child previews with the winner it replays, here the largest draw and not the low bound that a stand-in winner would carry."""
    first = _phase("a", 3)
    finished = run_experiment(_persistent(tmp_path, first, maximize=True))
    appended = _persistent(tmp_path, first, _phase("b", 2, inherits=("a",)), maximize=True)
    assert finished["a"].params["a_x"] != 0
    child = appended.phases[1]
    addressed = phase_study_name(
        appended, child, _inherited_override_payload(child, {"a": finished["a"]})
    )

    assert f"b  study: {addressed}" in _preview(appended, tmp_path, caplog)
    assert (most_launches(caplog, "a"), most_launches(caplog, "b")) == (0, 2)
    ((_name, placeholders, command),) = example_commands(caplog)
    assert f"--a_x={finished['a'].params['a_x']}" in command
    assert placeholders is None

    run_experiment(appended)
    assert [len(phase_trials(appended, name)) for name in ("a", "b")] == [3, 2]


@pytest.mark.integration
def test_aborted_phase_is_refused_at_its_target_and_previews_a_raised_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failure abort at 2 of 4 refuses a rerun; a target raised to 6 previews the 4 it launches."""
    trainer, calls = write_flaky_trainer(tmp_path, failures=2, value=1)

    def attempt(n_trials: int) -> Experiment:
        phase = _phase("a", n_trials, max_consecutive_failures=2)
        return _persistent(tmp_path, phase, trainer=trainer)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(attempt(4))
    _refusals_match(attempt(4), tmp_path, PhaseAbortRefusedError, "stopped in an earlier run")
    assert len(calls.read_text().splitlines()) == 2

    raised = attempt(6)
    _preview(raised, tmp_path, caplog)
    assert most_launches(caplog, "a") == 4

    run_experiment(raised)
    assert len(calls.read_text().splitlines()) == 6


@pytest.mark.integration
def test_a_changed_shared_value_is_answered_by_renaming_the_one_phase_that_reads_it(
    tmp_path: Path,
) -> None:
    """A phase that sets the changed `trainer_config` key itself is not refused. Either step then trains one phase: the value in a later phase's `fixed_overrides`, or the refused phase under a new `name`."""
    setter = _phase("a", 2).model_copy(update={"fixed_overrides": {"k": 1}})
    reader = _phase("b", 1)
    run_experiment(
        _persistent(tmp_path, setter, reader).model_copy(update={"trainer_config": {"k": 0}})
    )
    changed = {"trainer_config": {"k": 5}}

    refusal = _refusals_match(
        _persistent(tmp_path, setter, reader).model_copy(update=changed),
        tmp_path,
        StudyFingerprintMismatchError,
        r"^Study 't::b(::[0-9a-f]{16})?' was created .* Changed: trainer_config\.k: 0 -> 5\.$",
    )
    assert isinstance(refusal, StudyFingerprintMismatchError)
    assert "`fixed_overrides`" in str(refusal.remediation)
    assert NEW_PHASE in str(refusal.remediation)
    later = _phase("c", 1).model_copy(update={"fixed_overrides": {"k": 5}})
    restored = _persistent(tmp_path, setter, reader, later).model_copy(
        update={"trainer_config": {"k": 0}}
    )
    run_experiment(restored)
    assert [len(phase_trials(restored, name)) for name in ("a", "b", "c")] == [2, 1, 1]
    renamed = reader.model_copy(update={"name": "b2"})
    followed = _persistent(tmp_path, setter, renamed).model_copy(update=changed)
    run_experiment(followed)

    assert len(phase_trials(followed, "a")) == 2
    assert len(phase_trials(followed, "b2")) == 1


@pytest.mark.integration
@pytest.mark.parametrize(
    ("highest", "launched"),
    [(9.0, 0), (3.5, 2), (0.5, 0)],
    ids=["all-pass", "two-fail", "all-fail"],
)
def test_the_dry_run_bounds_the_launches_of_every_outcome_of_the_re_reads(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, highest: float, launched: int
) -> None:
    """A child gains its parent's gate, so it takes the parent's winner and re-reads its own five trials. The dry run reads none of them, so its bound holds whether they all pass, two fail and spend the two spare trials on retries, or all fail and reach the failure limit."""
    trainer, launches = write_xy_trainer(tmp_path)
    gate: JsonObject = {
        "type": "json_scalar_bound",
        "path": "r.json",
        "key": "loss",
        "max": highest,
    }
    cells: JsonObject = {"y": {"type": "categorical", "choices": [0, 1, 2, 3, 4, 5]}}
    child: JsonObject = {"n_trials": 8, "search_space": cells}
    gated: JsonObject = {"gates": [gate]}
    run_experiment(parent_child_experiment(tmp_path, trainer, parent=gated, child=child))
    before = count_launches(launches)
    edited = parent_child_experiment(tmp_path, trainer, parent=gated, child={**child, **gated})

    with caplog.at_level(logging.INFO):
        run_experiment(edited, dry_run=True)
    most = most_launches(caplog, "c")
    assert count_launches(launches) == before == 3 + 5
    run_experiment(edited)

    assert count_launches(launches) - before == launched
    assert most is not None
    assert launched <= most <= 2


@pytest.mark.integration
def test_the_dry_run_bound_covers_retries_that_fail_between_passes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A new gate fails two of three kept trials, and their retries fail and pass in turn, so no two failures in a row stop the phase and it spends its whole target. The dry run's bound allows for that."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import json, sys
        from pathlib import Path
        out, log = Path(sys.argv[1]), Path(__file__).with_name("launches")
        launch = len(log.read_text().splitlines()) if log.exists() else 0
        with log.open("a") as handle:
            handle.write("launch\\n")
        out.write_text(json.dumps({"loss": launch, "ok": int(launch in (2, 4, 6))}))
        """,
    )

    def experiment(*gates: JsonObject) -> Experiment:
        cells = CategoricalParam(type="categorical", choices=[1, 2, 3])
        return make_experiment(
            persistent=tmp_path,
            trial_command=f"python {trainer} {{trial_dir}}/r.json {{overrides}}",
            metric=json_key_metric("loss"),
            n_trials=7,
            max_consecutive_failures=2,
            sampler=Sampler(type="grid"),
            search_space={"x": cells},
            gates=list(gates),
        )

    run_experiment(experiment())
    launches = tmp_path / "launches"
    assert count_launches(launches) == 3
    gated = experiment({"type": "json_scalar_bound", "path": "r.json", "key": "ok", "min": 1})

    with caplog.at_level(logging.INFO):
        run_experiment(gated, dry_run=True)
    run_experiment(gated)

    assert count_launches(launches) - 3 == most_launches(caplog, "p") == 4


def _add_pending_evidence(experiment: Experiment, phase: str) -> None:
    """Add a RUNNING trial whose trainer exited cleanly, so its evidence awaits extraction."""
    study = phase_study(experiment, phase)
    directory = _trial_dir_for(experiment, phase, len(study.trials), attempt_id="pending")
    directory.mkdir(parents=True)
    attempt_dir = _attempt_dir(directory.parent, "pending")
    attempt_dir.mkdir(parents=True)
    write_attempt_lifecycle(
        attempt_dir,
        attempt_id="pending",
        state="exited",
        ended_by="trainer",
        return_code=0,
        duration_seconds=1.0,
    )
    write_evidence_baseline(experiment, experiment.phase(phase), directory, attempt_dir)
    add_synthetic_trial(
        study,
        state=optuna.trial.TrialState.RUNNING,
        user_attrs={
            ATTEMPT_ID_ATTR: "pending",
            GENERATION_ID_ATTR: "pending-generation",
            TRIAL_DIR_ATTR: str(directory),
        },
    )


def test_a_dry_run_does_not_count_over_a_result_no_run_has_read(tmp_path: Path) -> None:
    """A finished trainer awaits its reading, so the dry run cannot count the grid. While another run holds the lock it asks to retry, and otherwise MCP names the recovery that settles it."""

    def grid(n_trials: int) -> Experiment:
        phase = _phase("g", n_trials).model_copy(
            update={
                "sampler": Sampler(type="grid", seed=0),
                "search_space": {"g_x": IntParam(type="int", low=0, high=1)},
            }
        )
        return _persistent(tmp_path, phase)

    run_experiment(grid(2))
    _add_pending_evidence(grid(2), "g")

    with _experiment_lock(grid(3)), pytest.raises(PhaseSweepError) as live:
        run_experiment(grid(3), dry_run=True)
    assert live.value.action is OperatorAction.RETRY
    with pytest.raises(PhaseSweepError, match="whose result no run has read yet") as idle:
        run_experiment(grid(3), dry_run=True)
    failure = mcp_failures.terminal_failure_payload(
        idle.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert "mcp recover-run" in failure["remediation"]
