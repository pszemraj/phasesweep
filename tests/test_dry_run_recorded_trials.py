"""A dry run previews each phase from the trials its ledger already records, and says what the run then does."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    study_address,
)
from phasesweep.engine.locking import _experiment_lock
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.mcp import failures as mcp_failures
from phasesweep.runtime.json import JsonObject
from tests.conftest import (
    ClockFactory,
    bounded_metric,
    count_launches,
    cut_first_evidence_read,
    invoke_cli,
    invoke_cli_boundary,
    json_key_metric,
    make_experiment,
    parent_child_experiment,
    phase_trials,
    write_experiment_config,
    write_flaky_trainer,
    write_launching_trainer,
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


@pytest.mark.parametrize(
    ("param", "launches"),
    [
        (IntParam(type="int", low=1, high=4, log=True), 4),
        (FloatParam(type="float", low=0.5, high=0.5), 1),
    ],
)
def test_a_covered_range_that_no_grid_takes_previews_its_launches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, param: IntParam | FloatParam, launches: int
) -> None:
    """A seeded search that covers a log-scaled integer range or a single float has a launch count, though ``grid`` accepts neither."""
    phase = _phase("a", launches).model_copy(update={"search_space": {"a_x": param}})
    _preview(_persistent(tmp_path, phase), tmp_path, caplog)
    assert most_launches(caplog, "a") == launches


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
    addressed = study_address(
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
def test_a_changed_shared_value_is_answered_by_fixing_it_in_the_one_phase_that_reads_it(
    tmp_path: Path,
) -> None:
    """A phase that sets the changed `trainer_config` key itself is not refused, so only the refused phase, once it fixes the new value, trains again."""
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
    assert "in `fixed_overrides` for the phases that need them" in str(refusal.remediation)
    fixed = reader.model_copy(update={"fixed_overrides": {"k": 5}})
    followed = _persistent(tmp_path, setter, fixed).model_copy(update=changed)

    assert run_experiment(followed)["b"].effective_overrides["k"] == 5
    assert len(phase_trials(followed, "a")) == 2


@pytest.mark.integration
@pytest.mark.parametrize(
    ("highest", "launched"),
    [(9.0, 0), (3.5, 2), (0.5, 0)],
    ids=["all-pass", "two-fail", "all-fail"],
)
def test_the_dry_run_bounds_the_launches_of_every_outcome_of_the_re_reads(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, highest: float, launched: int
) -> None:
    """A child gains its parent's gate and a higher target, so it takes the parent's winner and re-reads its own five trials. The dry run reads none of them, so its bound holds whether they all pass, two fail and are retried once, or all fail and reach the failure limit."""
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
    raised: JsonObject = {**child, **gated, "n_trials": 9}
    edited = parent_child_experiment(tmp_path, trainer, parent=gated, child=raised)

    with caplog.at_level(logging.INFO):
        run_experiment(edited, dry_run=True)
    most = most_launches(caplog, "c")
    assert count_launches(launches) == before == 3 + 5
    run_experiment(edited)

    assert count_launches(launches) - before == launched
    assert most is not None
    assert launched <= most <= 3


@pytest.mark.integration
def test_mixed_gate_results_can_reject_a_replacement_and_still_launch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A rejected loan leaves a retry if another draw passes the gate and clears the failure streak."""
    trainer, calls = write_launching_trainer(
        tmp_path,
        """
        if args.x == 1 and launch <= 2:
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": args.x}))
        if args.x != 1 or saves:
            (out.parent / "best.ckpt").touch()
        """,
        arguments=('"--out", required=True', '"--x", type=int'),
    )
    first: JsonObject = {
        "sampler": {"type": "grid", "seed": 1},
        "search_space": {"x": {"type": "categorical", "choices": [1, 2]}},
        "n_trials": 2,
    }
    second: JsonObject = {
        **first,
        "inherits": [],
        "search_space": {"x": {"type": "categorical", "choices": [1, 3]}},
    }
    original = parent_child_experiment(tmp_path, trainer, parent=first, child=second)
    assert run_experiment(original)["p"].metric == 2
    assert count_launches(calls) == 4

    (tmp_path / "saves").touch()
    first.update(n_trials=3, max_consecutive_failures=1)
    first["gates"] = [{"type": "required_file", "path": "best.ckpt"}]
    edited = parent_child_experiment(tmp_path, trainer, parent=first, child=second)
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(edited, dry_run=True)
    assert most_launches(caplog, "p") == 1
    assert run_experiment(edited)["p"].metric == 1
    assert count_launches(calls) == 5


@pytest.mark.integration
def test_tpe_can_return_to_a_trainer_default_overridden_by_the_parent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A measured default can fill a later adaptive draw when the child starts elsewhere."""
    trainer, launches = write_xy_trainer(tmp_path)
    parent = Phase(name="parent", gpu_policy="none", n_trials=1, fixed_overrides={"x": 0.5})
    child = Phase(
        name="child",
        gpu_policy="none",
        inherits=["parent"],
        n_trials=3,
        sampler=Sampler(type="tpe", seed=7, n_startup_trials=2),
        search_space={"x": FloatParam(type="float", low=0, high=1)},
    )
    pilot = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=json_key_metric("loss"), phases=[parent, child]
    )
    point = run_experiment(pilot)["child"].params["x"]
    assert phase_trials(pilot, "child")[2].params["x"] == point
    before = count_launches(launches)
    base = Phase(name="base", gpu_policy="none", n_trials=1)
    staged = make_experiment(
        workdir=tmp_path / "second",
        storage="auto",
        trainer=trainer,
        metric=json_key_metric("loss"),
        trainer_config={"x": point},
        phases=[base, parent],
    )
    saved = run_experiment(staged)["base"]
    joint = staged.model_copy(update={"phases": [base, parent, child]})
    lines = _preview(joint, tmp_path, caplog)
    winner = run_experiment(joint)["child"]
    assert count_launches(launches) - before == 3
    assert winner.attempt_id == saved.attempt_id
    assert any("child  would launch 1 to 2 trials" in line for line in lines)


@pytest.mark.integration
def test_tpe_can_draw_a_result_combined_from_separate_searches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The joint search can draw both earlier winners together after its startup trials."""
    trainer, launches = write_xy_trainer(tmp_path)
    axis = FloatParam(type="float", low=3.1, high=4.1)

    def search(*keys: str) -> Phase:
        return Phase(
            name="p",
            gpu_policy="none",
            n_trials=3,
            sampler=Sampler(type="tpe", seed=7, n_startup_trials=2),
            search_space={key: axis for key in keys},
        )

    def experiment(*phases: Phase) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            trainer_config={"x": 0, "y": 0},
            metric=json_key_metric("loss"),
            phases=list(phases),
        )

    point = {key: run_experiment(experiment(search(key)))["p"].params[key] for key in ("x", "y")}
    fixed = Phase(name="q", gpu_policy="none", n_trials=1, fixed_overrides=point)
    donor = run_experiment(experiment(fixed))["q"]
    joint = experiment(fixed, search("x", "y"))
    lines = _preview(joint, tmp_path, caplog)
    winner = run_experiment(joint)["p"]
    after = launches.read_text().splitlines()
    assert len(after) == len(set(after)) == 9
    assert winner.attempt_id == donor.attempt_id
    assert "p  would launch 2 to 3 trials, depending on the values its sampler draws" in lines
    assert run_experiment(joint)["p"].attempt_id == winner.attempt_id
    assert launches.read_text().splitlines() == after


@pytest.mark.integration
@pytest.mark.parametrize("rank_changes", [False, True], ids=["same-ranking", "changed-ranking"])
@pytest.mark.parametrize("retest_by", ["sibling", "parent", "sibling-after-dropping-axis"])
def test_a_continuous_tpe_retest_can_fill_a_draw_after_startup(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, rank_changes: bool, retest_by: str
) -> None:
    """A parent supplies the first draw. A sibling's retest fills a later adaptive draw only if the ranking holds."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--x", type=float, default=0.5)
        parser.add_argument("--y", type=int, required=True)
        parser.add_argument("--z", type=int, required=True)
        args = parser.parse_args()
        assert args.z == 0
        with Path({str(launches)!r}).open("a", encoding="utf-8") as log:
            log.write(f"{{args.y}} {{args.x!r}}\\n")
        loss = -args.x if {rank_changes!r} and args.y == 0 else args.x
        args.out.write_text(json.dumps({{"loss": loss}}), encoding="utf-8")
        """,
    )
    parent = Phase(
        name="p",
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        n_trials=1,
        search_space={"y": CategoricalParam(type="categorical", choices=[0])},
    )
    search = Phase(
        name="c",
        gpu_policy="none",
        inherits=["p"],
        sampler=Sampler(type="tpe", seed=7, n_startup_trials=2),
        n_trials=3,
        search_space={"x": FloatParam(type="float", low=0, high=1)},
    )
    initial = search
    if retest_by == "sibling-after-dropping-axis":
        space = {**search.search_space, "z": CategoricalParam(type="categorical", choices=[0])}
        initial = search.model_copy(update={"search_space": space})
    original = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        trainer_config={"z": 0},
        metric=json_key_metric("loss"),
        phases=[parent, initial],
    )
    point = run_experiment(original)["c"].params["x"]
    new_parent = parent.model_copy(
        update={"search_space": {"y": CategoricalParam(type="categorical", choices=[1])}}
    )
    retest = Phase(
        name="q",
        gpu_policy="none",
        inherits=["p"],
        sampler=Sampler(type="grid"),
        n_trials=1,
        search_space={"x": CategoricalParam(type="categorical", choices=[point])},
    )
    if retest_by == "parent":
        phases = [new_parent.model_copy(update={"fixed_overrides": {"x": point}})]
    else:
        phases = [new_parent, retest]
    retested = original.model_copy(update={"phases": phases})
    donor = run_experiment(retested)[phases[-1].name]
    edited = retested.model_copy(update={"phases": [*phases, search]})
    before = launches.read_text().splitlines()

    lines = _preview(edited, tmp_path, caplog)
    winner = run_experiment(edited)["c"]

    after = launches.read_text().splitlines()
    if retest_by == "parent":
        assert "c  would launch 2 trials and take 1 from p" in lines
        assert len(after) - len(before) == 2
        assert winner.metric <= donor.metric
    else:
        assert "c  would launch 2 to 3 trials, depending on the values its sampler draws" in lines
        assert len(after) - len(before) == (3 if rank_changes else 2)
    assert len(after) == len(set(after))
    if not rank_changes and retest_by != "parent":
        assert winner.attempt_id == donor.attempt_id
    assert run_experiment(edited)["c"].attempt_id == winner.attempt_id
    assert launches.read_text().splitlines() == after


@pytest.mark.integration
def test_mixed_re_reads_can_change_which_adaptive_draws_need_launches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed gate in a re-read changes TPE's next draws and sends it outside the inputs previously trained."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--x", type=int, required=True)
        args = parser.parse_args()
        with open({str(launches)!r}, "a", encoding="utf-8") as log:
            log.write(f"{{args.x}}\\n")
        args.out.write_text(json.dumps({{"loss": -args.x}}), encoding="utf-8")
        if args.x != 20:
            (args.out.parent / "ok").touch()
        """,
    )
    recorded = [1, 8, 9, 11, 20, 24, 29]
    source = Phase(
        name="p",
        gpu_policy="none",
        n_trials=len(recorded),
        search_space={"x": CategoricalParam(type="categorical", choices=[*recorded])},
        sampler=Sampler(type="grid"),
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=json_key_metric("loss"), phases=[source]
    )
    run_experiment(experiment)

    adaptive = Phase.model_validate(
        {
            "name": "q",
            "gpu_policy": "none",
            "n_trials": 5,
            "sampler": {"type": "tpe", "seed": 0, "n_startup_trials": 1},
            "max_consecutive_failures": 2,
            "search_space": {"x": {"type": "int", "low": 0, "high": 30}},
            "gates": [{"type": "required_file", "path": "ok"}],
        }
    )
    expanded = experiment.model_copy(update={"phases": [source, adaptive]})
    lines = _preview(expanded, tmp_path, caplog)
    verdict = next(line for line in lines if line.startswith("q  would launch "))
    assert "the values its sampler draws" in verdict
    most = most_launches(caplog, "q")
    before = count_launches(launches)
    assert before == len(recorded)

    run_experiment(expanded)

    assert count_launches(launches) - before == 2
    assert most is not None and 2 <= most <= adaptive.n_trials


@pytest.mark.integration
def test_the_dry_run_plans_the_launches_ahead_of_a_phase_that_ended_without_a_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every trial of ``y`` failed. With a value added to ``x``, the dry run plans the launch that adds it, then ends in the error and status of the run. With none added, it gives the error alone. A phase that inherits ``x`` may get another study, so its recorded failure ends no plan."""
    trainer, launches = write_xy_trainer(tmp_path, fail_y=5)

    def command(*xs: int, inherits: tuple[str, ...] = ()) -> list[str]:
        """Write the config with a grid over ``xs`` before the failing phase."""
        x, y = (
            Phase(
                name=name,
                n_trials=len(values),
                gpu_policy="none",
                inherits=list(parents),
                sampler=Sampler(type="grid"),
                search_space={name: CategoricalParam(type="categorical", choices=values)},
            )
            for name, values, parents in (("x", list(xs), ()), ("y", [5], inherits))
        )
        experiment = make_experiment(
            persistent=tmp_path / "-".join(inherits or ("root",)),
            trial_command=f"python {trainer} --out {{trial_dir}}/r.json {{overrides}}",
            metric=json_key_metric("loss"),
            phases=[x, y],
        )
        return ["run", str(write_experiment_config(tmp_path / "e.yaml", experiment))]

    def error(argv: list[str]) -> tuple[str, str]:
        """Run a command that exits 1 and return its stdout and the error that ends its stderr."""
        assert invoke_cli_boundary(argv, monkeypatch) == 1
        out, err = capsys.readouterr()
        return out, err[err.index("phasesweep: ") :].split("\nlog:")[0].strip()

    _, refusal = error(command(1, 2))
    assert error([*command(1, 2), "--dry-run"]) == ("", refusal)

    planned, dry = error([*command(1, 2, 3), "--dry-run"])
    assert "    x  would launch 1 trial (2 already finished)" in planned
    assert "  total  would launch 1 trial across 1 phase\n" in planned
    before = count_launches(launches)
    _, live = error(command(1, 2, 3))
    assert dry == live == refusal
    assert count_launches(launches) == before + 1

    error(command(1, 2, inherits=("x",)))
    planned = invoke_cli([*command(1, 2, 3, inherits=("x",)), "--dry-run"]).output
    assert "    y  launch count unresolved until 'x' selects x" in planned


@pytest.mark.integration
def test_a_dry_run_does_not_count_over_a_result_no_run_has_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manual_clock: ClockFactory
) -> None:
    """A finished trainer awaits its reading, so the dry run cannot count the grid. While another run holds the lock it asks to retry, and otherwise MCP names the recovery that settles it."""

    trainer, calls = write_flaky_trainer(tmp_path, failures=1)

    def grid(n_trials: int) -> Experiment:
        phase = _phase("g", n_trials).model_copy(
            update={
                "timeout_seconds_per_phase": 60.0,
                "sampler": Sampler(type="grid", seed=0),
                "search_space": {"g_x": IntParam(type="int", low=0, high=1)},
            }
        )
        return _persistent(tmp_path, phase, trainer=trainer)

    run_experiment(grid(2))
    cut_first_evidence_read(monkeypatch, manual_clock)
    with pytest.raises(TimeoutError, match="while reading the result of trial 2"):
        run_experiment(grid(3))

    with _experiment_lock(grid(3)), pytest.raises(PhaseSweepError) as live:
        run_experiment(grid(3), dry_run=True)
    assert live.value.action is OperatorAction.RETRY
    with pytest.raises(PhaseSweepError, match="whose result no run has read yet") as idle:
        run_experiment(grid(3), dry_run=True)
    failure = mcp_failures.terminal_failure_payload(
        idle.value, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert "mcp recover-run" in failure["remediation"]
    run_experiment(grid(3))
    assert count_launches(calls) == 3
