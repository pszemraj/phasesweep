"""What a phase owes follows from its attempts and the present config, whichever edits led there."""

from __future__ import annotations

import contextlib
import logging
import signal
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.evidence.models import LogRegexExtractor
from phasesweep.runtime.json import JsonObject, JsonValue
from tests.conftest import (
    parent_child_experiment,
    write_counting_trainer,
    write_experiment_config,
    write_launching_trainer,
    write_xy_trainer,
)
from tests.plan_helpers import most_launches, plan_lines, plan_total
from tests.recovery_helpers import PhasesweepRuns

pytestmark = pytest.mark.integration


def _search(
    *choices: JsonValue, n_trials: int, limit: float = 1.0, key: str = "loss"
) -> tuple[JsonObject, str]:
    """Search ``x`` over the choices. Of these only 2 and 3 score within the default ``limit``, and none within 0.1."""
    gate: JsonObject = {"type": "json_scalar_bound", "path": "r.json", "key": "loss", "max": limit}
    parent: JsonObject = {
        "n_trials": n_trials,
        "search_space": {"x": {"type": "categorical", "choices": [*choices]}},
        "gates": [gate],
        "max_consecutive_failures": 9,
    }
    return parent, key


@pytest.mark.parametrize("spelling", [(1, 2), (2, 1)], ids=["undone", "in-another-order"])
@pytest.mark.parametrize(
    ("detours", "crash", "owed"),
    [
        pytest.param([_search(1, 2, n_trials=3, limit=0.1)], None, 0, id="gate-tightened"),
        pytest.param([_search(2, 3, 4, n_trials=3)], None, 1, id="refused-value-left-out"),
        pytest.param([_search(1, 2, 5, n_trials=3)], None, 0, id="value-added"),
        pytest.param([_search(1, 2, n_trials=3, key="loss2")], 1, 0, id="other-key"),
        pytest.param(
            [_search(2, 3, n_trials=2), _search(1, 2, 3, n_trials=4)], 1, 0, id="left-out-and-added"
        ),
    ],
)
def test_detour_costs_only_its_own_trials(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    detours: list[tuple[JsonObject, str]],
    crash: float | None,
    owed: int,
    spelling: tuple[int, int],
) -> None:
    """A parent tries x=1, which fails, and selects x=2. After a detour it searches both again with one more trial, spelled as before or in another order. Either way it retries x=1 only if no detour did, and its child's input, both winners and their checkpoints are those of the first run."""
    trainer, launches = write_xy_trainer(tmp_path, fail_x=crash)

    def config(search: tuple[JsonObject, str]) -> Experiment:
        parent, key = search
        return parent_child_experiment(tmp_path, trainer, parent=parent, key=key)

    first = run_experiment(config(_search(1, 2, n_trials=2)))
    for detour in detours:
        with contextlib.suppress(NoFeasibleTrialError):
            run_experiment(config(detour))
    back = config(_search(*spelling, n_trials=3))
    before = launches.read_text().splitlines()
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(back, dry_run=True)
    assert most_launches(caplog, "p") == owed

    for _ in range(2):
        winners = run_experiment(back)
        assert launches.read_text().splitlines() == [*before, *["1.0 0.0 0.0"] * owed]
        assert winners["c"].effective_overrides["x"] == 2
        for name, winner in winners.items():
            assert (winner.params, winner.attempt_id) == (
                first[name].params,
                first[name].attempt_id,
            )


@pytest.mark.parametrize("respelled", [False, True], ids=["unchanged", "in-another-order"])
def test_lapsed_slot_leaves_later_raise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, respelled: bool
) -> None:
    """Two values had three trials, one more than they needed, though x=1 failed. Three values that join them under five trials use it. The next raise by one retries x=1, whether or not the edit opens a new study."""
    trainer, launches = write_xy_trainer(tmp_path)

    def config(search: tuple[JsonObject, str]) -> Experiment:
        return parent_child_experiment(tmp_path, trainer, parent=search[0], parent_only=True)

    run_experiment(config(_search(1, 2, n_trials=3)))
    choices = [1, 2, 2.25, 2.75, 3]
    run_experiment(config(_search(*choices, n_trials=5)))
    before = launches.read_text().splitlines()
    assert len(before) == 5
    raised = config(_search(*(reversed(choices) if respelled else choices), n_trials=6))
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(raised, dry_run=True)
    assert most_launches(caplog, "p") == 1

    run_experiment(raised)

    assert launches.read_text().splitlines() == [*before, "1.0 0.0 0.0"]


@pytest.mark.parametrize("reverse", [False, True])
def test_lowering_does_not_restore_spent_raise(tmp_path: Path, reverse: bool) -> None:
    """A raise spent on new draws stays spent after lowering the target and narrowing the grid."""
    trainer, log = write_xy_trainer(tmp_path)

    def run(values: list[int], target: int) -> None:
        parent, _ = _search(*values, n_trials=target)
        parent["allow_partial_grid"] = True
        run_experiment(parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True))

    run([1, 2], 2)
    run([1, 2, 3, 4], 4)
    run([4, 3, 2, 1] if reverse else [1, 2, 3, 4], 2)
    run([1, 2], 3)
    assert len(log.read_text().splitlines()) == 4
    run([1, 2], 5)
    assert len(log.read_text().splitlines()) == 5


def test_stopped_raise_keeps_unspent_retries_on_a_gate_edit(tmp_path: Path) -> None:
    """The target suggested at a streak stop still pays for each missing result after a re-read."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        "if launch in (1, 3, 4): raise SystemExit(1)\n"
        'out.write_text(json.dumps({"loss": 7 - launch}))',
    )

    def grid(size: int, target: int, limit: int, *, gated: bool = False) -> Experiment:
        parent, _ = _search(*range(1, size + 1), n_trials=target, limit=10)
        parent["max_consecutive_failures"] = limit
        if not gated:
            parent["gates"] = []
        return parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)

    run_experiment(grid(2, 3, 9))
    with pytest.raises(NoFeasibleTrialError, match="n_trials=8 runs the 3 missing results"):
        run_experiment(grid(4, 7, 1))
    winner = run_experiment(grid(4, 8, 1, gated=True))["p"]
    assert (winner.params, winner.metric) == ({"x": 2}, 0)
    assert len(launches.read_text().splitlines()) == 7


def test_borrower_uses_the_newest_attempt_its_gate_accepts(tmp_path: Path) -> None:
    """A borrower rejecting the third result tries the second before the first."""
    trainer, log = write_launching_trainer(
        tmp_path,
        """
        results = [(0.5, 95, 12), (0.1, 80, 10), (0.7, 82, 15), (0.9, 95, 25), (0.9, 95, 12)]
        loss, quality, latency = results[launch - 1]
        out.write_text(json.dumps(dict(loss=loss, quality=quality, latency=latency)))
        """,
    )
    bound: JsonObject = {"type": "json_scalar_bound", "path": "r.json"}
    for target in (2, 3, 4):
        parent, _ = _search(1, 2, n_trials=target)
        parent["gates"] = [{**bound, "key": "quality", "min": 90}]
        run_experiment(parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True))
    child, _ = _search(1, 2, 3, n_trials=3)
    child.update({"inherits": [], "gates": [{**bound, "key": "latency", "max": 20}]})
    edited = parent_child_experiment(tmp_path, trainer, parent=parent, child=child)
    assert run_experiment(edited)["c"].params == {"x": 2}
    assert len(log.read_text().splitlines()) == 5


@pytest.mark.parametrize("donor_scores", [False, True])
def test_a_failed_reread_leaves_the_retry_for_training(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, donor_scores: bool
) -> None:
    """A borrowed result missing the borrower's checkpoint leaves its raised target free to train the winner."""
    trainer, log = write_launching_trainer(
        tmp_path,
        f"""
        out.write_text(json.dumps({{"loss": args.x}}))
        if args.x != 1 or saves:
            (out.parent / "best.ckpt").touch()
        if args.x != 1 or (launch == 4 and {donor_scores!r}):
            (out.parent / "other.ckpt").touch()
        """,
        arguments=('"--out", required=True', '"--x", type=int'),
    )
    first, _ = _search(1, 2, n_trials=2)
    first["gates"] = [{"type": "required_file", "path": "best.ckpt"}]
    second, _ = _search(1, 3, n_trials=2)
    second["inherits"] = []
    second["gates"] = [{"type": "required_file", "path": "other.ckpt"}]
    for target in (2, 3):
        second["n_trials"] = target
        winners = run_experiment(
            parent_child_experiment(tmp_path, trainer, parent=first, child=second)
        )
    assert winners["c"].params["x"] == (1 if donor_scores else 3)
    assert len(log.read_text().splitlines()) == 4

    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(
            parent_child_experiment(tmp_path, trainer, parent=first, child=second), dry_run=True
        )
    assert plan_total(caplog) == "would launch 0 trials"
    assert "p  would take 1 trial from c if every re-read scores" in plan_lines(caplog)

    (tmp_path / "saves").touch()
    first["n_trials"] = 3
    raised = parent_child_experiment(tmp_path, trainer, parent=first, child=second)
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(raised, dry_run=True)
    assert most_launches(caplog, "p") == 1
    assert "p  would launch 0 to 1 trial, depending on the re-read results" in plan_lines(caplog)
    for _ in range(2):
        assert run_experiment(raised)["p"].params == {"x": 1}
        assert len(log.read_text().splitlines()) == 5


@pytest.mark.parametrize("finished", [True, False], ids=["published", "crashed"])
def test_a_retry_keeps_another_phases_work_in_its_directory(tmp_path: Path, finished: bool) -> None:
    """A retry leaves a finished result alone or continues from the other phase's checkpoint and logs."""
    trainer, log = write_launching_trainer(
        tmp_path,
        f"""
        checkpoint = out.parent / "checkpoint"
        step = int(checkpoint.read_text()) + 1 if checkpoint.exists() else 1
        checkpoint.write_text(str(step))
        loss = args.x if args.x != 2 else 0.1 if step == 2 else 3
        print("loss=", loss)
        if args.x == 2 and not saves and (step == 1 or not {finished!r}):
            raise SystemExit(1)
        out.write_text(json.dumps({{"loss": 0 if saves else loss}}))
        if args.x != 2 or saves:
            (out.parent / "best.ckpt").touch()
        """,
        arguments=('"--out", required=True', '"--x", type=int'),
    )

    def config(target: int) -> Experiment:
        first, _ = _search(1, 2, n_trials=target)
        first["gates"] = [{"type": "required_file", "path": "best.ckpt"}] if finished else []
        second, _ = _search(2, 3, n_trials=2)
        second.update({"inherits": [], "gates": []})
        exp = parent_child_experiment(tmp_path, trainer, parent=first, child=second)
        if finished:
            return exp
        metric = Metric(
            extractor=LogRegexExtractor(
                type="log_regex", pattern=r"loss= (?P<value>\S+)", select="min"
            )
        )
        return exp.model_copy(update={"metric": metric})

    other = run_experiment(config(2))["c"]
    assert other.metric == (0.1 if finished else 3)
    (tmp_path / "saves").touch()
    for _ in range(2):
        winners = run_experiment(config(3))
        assert winners["p"].metric == (0 if finished else 0.1)
        assert winners["p"].params == {"x": 2}
        assert len(log.read_text().splitlines()) == 5
        if finished:
            assert winners["c"].trial_dir == other.trial_dir != winners["p"].trial_dir
            assert winners["c"].metric == other.metric


@pytest.mark.parametrize("borrow_first", [False, True])
def test_a_refused_score_keeps_the_siblings_checkpoint_for_a_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, borrow_first: bool
) -> None:
    """Reading a gated result leaves another attempt's checkpoint available for a later raise."""
    target = 3 if borrow_first else 2
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        checkpoint = out.parent / "last.ckpt"
        if launch == {target}:
            checkpoint.write_text("90")
            raise SystemExit(1)
        if launch > {target}:
            (out.parent / "best.ckpt").touch()
        start = int(checkpoint.read_text()) if checkpoint.exists() else 0
        out.write_text(json.dumps({{"loss": 100 - start}}))
        """,
    )

    def config(target: int, borrow: int = 0) -> Experiment:
        first, _ = _search(1, n_trials=target)
        first["gates"] = [{"type": "required_file", "path": "best.ckpt"}]
        if not borrow:
            return parent_child_experiment(tmp_path, trainer, parent=first, parent_only=True)
        return parent_child_experiment(
            tmp_path,
            trainer,
            parent={**first, "name": "c", "n_trials": borrow},
            child={**first, "name": "p", "inherits": []},
        )

    # The borrower can see both attempts together, or see a new refusal and
    # checkpoint only after raising its own target.
    history = [config(1)]
    if borrow_first:
        history.extend([config(1, 1), config(2), config(3)])
    else:
        history.extend([config(2), config(2, 1)])
    for experiment in history:
        with pytest.raises(NoFeasibleTrialError, match="no winner"):
            run_experiment(experiment)
    assert len(launches.read_text().splitlines()) == target
    raised = config(target, 2)
    with caplog.at_level(logging.INFO):
        run_experiment(raised, dry_run=True)
    assert most_launches(caplog, "c") == 1
    winners = run_experiment(raised)
    assert winners["c"].metric == 10
    assert winners["p"].attempt_id == winners["c"].attempt_id
    assert run_experiment(raised)["c"].attempt_id == winners["c"].attempt_id
    assert len(launches.read_text().splitlines()) == target + 1


def test_a_retry_with_an_empty_directory_takes_a_siblings_checkpoint(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A raise pays for one retry, starting from work a sibling saved after the first failure."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        checkpoint = out.parent / "last.ckpt"
        if args.x == 1 and not saves:
            if out.parent.parent.name == "c":
                checkpoint.write_text("90")
            raise SystemExit(1)
        steps = 100 - int(checkpoint.read_text()) if checkpoint.exists() else 100
        out.write_text(json.dumps({"loss": steps if args.x == 1 else 50}))
        """,
        arguments=('"--out", required=True', '"--x", type=int'),
    )

    def config(target: int) -> Experiment:
        first, _ = _search(1, 2, n_trials=target)
        second, _ = _search(1, 3, n_trials=2)
        first["gates"] = second["gates"] = []
        second["inherits"] = []
        return parent_child_experiment(tmp_path, trainer, parent=first, child=second)

    run_experiment(config(2))
    assert len(launches.read_text().splitlines()) == 4
    (tmp_path / "saves").touch()
    raised = config(3)
    with caplog.at_level(logging.INFO):
        run_experiment(raised, dry_run=True)
    assert most_launches(caplog, "p") == 1
    for _ in range(2):
        winner = run_experiment(raised)["p"]
        assert winner.metric == 10
        assert len(launches.read_text().splitlines()) == 5


def test_tied_borrower_keeps_its_first_draw(tmp_path: Path) -> None:
    """The borrower drew 2 before 3, though the producer trained 3 before 2."""
    trainer, log = write_xy_trainer(tmp_path)
    parent, _ = _search(2, 3, n_trials=2)

    def config(*values: int) -> Experiment:
        child, _ = _search(*values, n_trials=min(2, len(values)))
        child.update({"inherits": [], "allow_partial_grid": True})
        return parent_child_experiment(tmp_path, trainer, parent=parent, child=child)

    original = config(4, 3, 2)
    first = run_experiment(original)
    assert first["p"].params == {"x": 3}
    assert first["c"].params == {"x": 2}
    run_experiment(config(3))
    assert run_experiment(original)["c"].attempt_id == first["c"].attempt_id
    assert len(log.read_text().splitlines()) == 2


def test_interrupted_first_draw_keeps_a_tie(tmp_path: Path) -> None:
    """The first of two workers to finish need not have had the first draw."""
    trainer, _ = write_xy_trainer(tmp_path, hold_x=3)
    parent, _ = _search(2, 3, n_trials=2)
    parent.update({"n_jobs": 2, "allow_no_gpu_isolation": True})
    original = parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)
    with PhasesweepRuns(tmp_path).managed() as runs:
        runs.interrupt_when(
            write_experiment_config(tmp_path / "experiment.yaml", original),
            lambda: (tmp_path / "started").exists() and "COMPLETE" in runs.log.read_text(),
            signal.SIGINT,
            waiting_for="the second draw to finish",
        )
    edited = parent_child_experiment(
        tmp_path, trainer, parent=parent, parent_only=True, key="loss2"
    )
    assert run_experiment(edited)["p"].params == {"x": 3}
    assert run_experiment(original)["p"].params == {"x": 3}


def test_rereading_expanded_groups_keeps_their_tie_order(tmp_path: Path) -> None:
    """Only the better pair fits the first triple. The second triple ties it on a later raise."""
    trainer, log = write_launching_trainer(
        tmp_path,
        """
        loss = [2, 2, 1, 1, 4, 2][launch - 1]
        out.write_text(json.dumps({"loss": loss, "same": loss}))
        """,
    )

    def run(target: int, seeds: int, key: str = "loss") -> str | None:
        parent: JsonObject = {
            "sampler": {"type": "random", "seed": 0},
            "search_space": {"x": {"type": "int", "low": 1, "high": 10}},
            "repeats": {"key": "seed", "values": list(range(seeds))},
            "n_trials": target,
        }
        exp = parent_child_experiment(tmp_path, trainer, parent_only=True, parent=parent, key=key)
        return run_experiment(exp)["p"].attempt_id

    run(4, 2)
    first = run(4, 3)
    assert first is not None
    assert run(6, 3) == first
    assert run(6, 3, "same") == first
    assert run(6, 3) == first
    assert len(log.read_text().splitlines()) == 6


def test_renamed_borrower_keeps_first_target(tmp_path: Path) -> None:
    """A raise pays for a rejected borrowed result even when the borrower changes name."""
    trainer, log = write_counting_trainer(tmp_path)

    def config(name: str, target: int) -> Experiment:
        child: JsonObject = {
            "name": name,
            "search_space": {},
            "n_trials": target,
            "gates": [{"type": "required_file", "path": "model.bin"}],
        }
        return parent_child_experiment(tmp_path, trainer, child=child)

    with pytest.raises(NoFeasibleTrialError, match="only trial failed"):
        run_experiment(config("c", 1))
    (tmp_path / "saves").touch()
    for _ in range(2):
        assert run_experiment(config("final", 2))["final"].metric == 0.25
        assert len(log.read_text().splitlines()) == 4


@pytest.mark.parametrize("interrupted", [False, True])
def test_expanded_groups_take_measured_members_before_ranking(
    tmp_path: Path, interrupted: bool
) -> None:
    """Both triples are already measured. The added repeat reverses the ranking."""
    trainer, log = write_launching_trainer(
        tmp_path,
        """
        import sys
        flags = dict(arg.split("=", 1) for arg in sys.argv[3:])
        x = int(flags["--x"])
        if launch == 4 and saves:
            Path(__file__).with_name("waiting").touch()
            time.sleep(60)
        loss = 0.6 - x * 0.01 if flags.get("--seed") == "2" else 0.5 + x * 0.001
        out.write_text(json.dumps({"loss": loss}))
        """,
    )
    search: JsonObject = {
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"x": {"type": "int", "low": 1, "high": 10}},
        "n_trials": 4,
    }
    extra: JsonObject = {
        "inherits": [],
        "search_space": {"x": {"type": "categorical", "choices": [5, 10]}},
        "fixed_overrides": {"seed": 2},
    }

    def config(*seeds: int) -> Experiment:
        search["repeats"] = {"key": "seed", "values": [*seeds]}
        return parent_child_experiment(tmp_path, trainer, parent=search, child=extra)

    pairs, triples = config(0, 1), config(0, 1, 2)
    if interrupted:
        (tmp_path / "saves").touch()
        with PhasesweepRuns(tmp_path).managed() as runs:
            runs.interrupt_when(
                write_experiment_config(tmp_path / "experiment.yaml", pairs),
                (tmp_path / "waiting").exists,
                signal.SIGINT,
                waiting_for="the fourth member",
            )
        p, sibling = triples.phases
        repair = sibling.model_copy(
            update={
                "name": "repair",
                "n_trials": 1,
                "search_space": {},
                "fixed_overrides": {"x": 10, "seed": 1},
            }
        )
        triples = triples.model_copy(update={"phases": [sibling, repair, p]})
    else:
        assert run_experiment(pairs)["p"].params == {"x": 5}
    after = run_experiment(triples)["p"]
    assert after.params == {"x": 10}
    assert after.metric == pytest.approx((0.51 + 0.51 + 0.5) / 3)
    assert len(log.read_text().splitlines()) == 6 + interrupted


def test_borrowed_score_replaces_a_crash_before_choosing_a_group_to_extend(tmp_path: Path) -> None:
    """The better pair needs another phase's score for its crashed member to qualify for the third repeat."""
    trainer, log = write_launching_trainer(
        tmp_path,
        """
        if launch == 3:
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": 10 - args.x}))
        """,
        arguments=('"--out", required=True', '"--x", type=int'),
    )
    search: JsonObject = {
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"x": {"type": "int", "low": 1, "high": 10}},
        "repeats": {"key": "seed", "values": [0, 1]},
        "n_trials": 4,
    }
    pairs = parent_child_experiment(tmp_path, trainer, parent=search, parent_only=True)
    assert run_experiment(pairs)["p"].params == {"x": 5}
    search["repeats"] = {"key": "seed", "values": [0, 1, 2]}
    repair: JsonObject = {
        "inherits": [],
        "search_space": {},
        "fixed_overrides": {"x": 10, "seed": 0},
        "n_trials": 1,
    }
    triples = parent_child_experiment(tmp_path, trainer, parent=search, child=repair)
    p, sibling = triples.phases
    edited = triples.model_copy(update={"phases": [sibling, p]})

    winner = run_experiment(edited)["p"]

    assert (winner.params, winner.metric) == ({"x": 10}, 0)
    assert len(log.read_text().splitlines()) == 6


def test_one_borrowed_member_is_not_a_second_group(tmp_path: Path) -> None:
    """The phase takes three results, then crashes at the only member it trains."""
    trainer, log = write_launching_trainer(
        tmp_path,
        """
        if launch > 3:
            raise SystemExit(1)
        out.write_text(json.dumps({"loss": 0.5}))
        """,
    )
    grid, _ = _search(1, 2, n_trials=4)
    grid["repeats"] = {"key": "seed", "values": [0, 1]}
    config = parent_child_experiment(tmp_path, trainer, parent=grid, child={**grid, "inherits": []})
    with pytest.raises(NoFeasibleTrialError, match="every trial it trained failed"):
        run_experiment(config)
    assert len(log.read_text().splitlines()) == 5


def test_dry_run_counts_restored_gate(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A gate that refuses x=1 is added, dropped, and put back with one more trial. The gate already refused that result once, so the dry run names the one retry instead of leaving it open."""
    trainer, launches = write_xy_trainer(tmp_path)

    def config(n_trials: int, limit: float) -> Experiment:
        parent, _ = _search(1, 2, n_trials=n_trials, limit=limit)
        return parent_child_experiment(tmp_path, trainer, parent=parent, parent_only=True)

    for limit in (9.0, 1.0, 9.0):
        run_experiment(config(2, limit))
    back = config(3, 1.0)
    with caplog.at_level(logging.INFO):
        caplog.clear()
        run_experiment(back, dry_run=True)
    assert plan_total(caplog).startswith("would launch 1 trial ")

    run_experiment(back)

    assert len(launches.read_text().splitlines()) == 3
