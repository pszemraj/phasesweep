"""Reuse sibling training at the target's own draws, budgets and failure boundaries."""

from __future__ import annotations

import contextlib
import logging
import shlex
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Literal
from unittest.mock import Mock, patch

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import (
    CategoricalParam,
    FloatParam,
    IntParam,
    Repeats,
    Sampler,
    SearchParam,
)
from phasesweep.engine import reread as reread_ops
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseTimeoutError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.ledger import phase_studies_for
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import read_trial_tables
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
)
from phasesweep.engine.study_policy import _allocated_generations
from phasesweep.engine.trial import TrialResult
from phasesweep.engine.trial_dirs import producing_attempts
from phasesweep.evidence.models import JsonExtractor
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    cut_trial_at_phase_deadline,
    killed_while_training,
    make_experiment,
    read_status,
    write_launching_trainer,
    write_trainer,
)
from tests.conftest import count_launches as _launches
from tests.conftest import json_key_metric as _metric
from tests.ledger_fixtures import tree_changes, tree_snapshot
from tests.plan_helpers import plan_lines, plan_total

_LOSS_AND_ACCURACY = {
    "body": """
        import json, sys
        if args.x == 2 and Path(__file__).with_name("fail").exists():
            sys.exit(7)
        loss = (args.x - 3) ** 2 + args.y
        Path(args.out).write_text(json.dumps({"loss": loss, "acc": 100 + loss}))
    """,
    "arguments": (
        '"--out", required=True',
        '"--x", type=float, default=1',
        '"--y", type=float, default=0',
    ),
    "parse_known": False,
    "log": ("launches", "{args.x}"),
}


def _phase(sampler: Literal["grid", "random", "tpe"], n_trials: int) -> Phase:
    """Build a partial grid or seeded stochastic search with the same training contract."""
    space = (
        {"x": CategoricalParam(type="categorical", choices=[1, 2, 3])}
        if sampler == "grid"
        else {"x": FloatParam(type="float", low=0.1, high=3)}
    )
    settings = Sampler(type="grid") if sampler == "grid" else Sampler(type=sampler, seed=11)
    if sampler == "tpe":
        settings = settings.model_copy(update={"n_startup_trials": 1})
    return Phase(
        name="p",
        n_trials=n_trials,
        gpu_policy="none",
        allow_partial_grid=sampler == "grid",
        sampler=settings,
        search_space=space,
    )


def _config(
    tmp_path: Path,
    trainer: Path,
    phase: Phase,
    key: str = "loss",
    goal: str = "minimize",
) -> Experiment:
    """Read a trainer's selected JSON key without changing its launch command."""
    return make_experiment(
        persistent=tmp_path,
        trial_command=f"{shlex.quote(str(trainer))} --out {{trial_dir}}/r.json {{overrides}}",
        metric=Metric(
            name="score", goal=goal, extractor=JsonExtractor(type="json", path="r.json", key=key)
        ),
        phases=[phase],
    )


@pytest.mark.integration
def test_returning_grid_reuses_finished_draws_without_launch_resources(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Preview and replay preserve sibling physical attempts even when the trainer is gone."""
    trainer, launches = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    raised = phase.model_copy(update={"n_trials": 3})
    wider = phase.model_copy(
        update={
            "n_trials": 4,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
        }
    )
    sibling = _config(tmp_path, trainer, wider, "acc")
    run_experiment(sibling)
    donors = addressed_phase_study(sibling).trials
    target = _config(tmp_path, trainer, raised)
    trainer.unlink()
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "would re-read 2 finished trials" in caplog.text
    assert "nothing to run, 3 trials already finished" in caplog.text
    run_experiment(target)
    rows = addressed_phase_study(target).trials

    assert _launches(launches) == 4
    assert sorted(row.params["x"] for row in rows) == [1, 2, 3]
    by_value = {row.params["x"]: row for row in donors}
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == [
        by_value[row.params["x"]].user_attrs[ATTEMPT_ID_ATTR] for row in rows
    ]
    assert all(RERUN_OF_ATTR not in row.user_attrs for row in rows)
    assert [row.value for row in rows] == [(row.params["x"] - 3) ** 2 for row in rows]
    assert read_status(target)["publication_integrity"] == "ok"
    run_experiment(target)
    assert _launches(launches) == 4


@pytest.mark.integration
@pytest.mark.parametrize(
    (
        "earlier_values",
        "later_values",
        "prior_later_phase",
        "retry_slots",
        "launches",
        "later_line",
    ),
    [
        pytest.param(
            [1, 2, 3],
            [2, 4, 5],
            False,
            3,
            5,
            "q  would launch 2 trials and take 1 from p",
            id="added-phase",
        ),
        pytest.param(
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            True,
            3,
            3,
            "q  would take 3 trials from p and launch none (4 already finished)",
            id="both-retry",
        ),
        pytest.param(
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            False,
            1,
            3,
            "q  would launch 2 trials and take 2 from p",
            id="one-retry-slot",
        ),
    ],
)
def test_a_grid_preview_lends_only_the_retries_the_earlier_phase_will_launch(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    earlier_values: list[int],
    later_values: list[int],
    prior_later_phase: bool,
    retry_slots: int,
    launches: int,
    later_line: str,
) -> None:
    """A raised target supplies later phases only with the failed draws it pays to retry."""
    trainer, calls = write_launching_trainer(
        tmp_path,
        """
if args.x < 4 and Path(__file__).with_name("broken").exists():
    raise SystemExit(1)
Path(args.out).write_text('{"loss": 1}')
""",
        arguments=('"--out", required=True', '"--x", type=int'),
    )
    broken = tmp_path / "broken"
    broken.touch()

    def grid(name: str, choices: list[int]) -> Phase:
        return Phase(
            name=name,
            n_trials=len(choices),
            gpu_policy="none",
            max_consecutive_failures=10,
            sampler=Sampler(type="grid", seed=0),
            search_space={"x": CategoricalParam(type="categorical", choices=list(choices))},
        )

    p, q = grid("p", earlier_values), grid("q", later_values)
    original = _config(tmp_path, trainer, p)
    if prior_later_phase or 4 not in earlier_values:
        phases = [p, q] if prior_later_phase else [p]
        with pytest.raises(NoFeasibleTrialError):
            run_experiment(original.model_copy(update={"phases": phases}))
    else:
        run_experiment(original)
    before = _launches(calls)
    broken.unlink()
    raised = p.model_copy(update={"n_trials": p.n_trials + retry_slots})
    if prior_later_phase:
        q = q.model_copy(update={"n_trials": q.n_trials + retry_slots})
    repaired = original.model_copy(update={"phases": [raised, q]})

    caplog.set_level(logging.INFO)
    run_experiment(repaired, dry_run=True)
    assert later_line in plan_lines(caplog)
    assert plan_total(caplog).startswith(f"would launch {launches} trials")
    assert _launches(calls) == before

    run_experiment(repaired)
    assert _launches(calls) - before == launches


@pytest.mark.integration
@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_a_finite_search_trains_each_value_once_across_readings(
    tmp_path: Path, sampler: Literal["random", "tpe"]
) -> None:
    """A search over three values holds one trial of each under every reading, whichever reading trained it, and a target past them launches nothing."""
    trainer, launches = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)
    phase = _phase(sampler, 1).model_copy(
        update={"search_space": {"x": IntParam(type="int", low=1, high=3)}}
    )
    for target, key, trained in ((1, "loss", 1), (2, "acc", 2), (3, "loss", 3), (5, "acc", 3)):
        config = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": target}), key)
        run_experiment(config)
        rows = addressed_phase_study(config).trials
        assert len(rows) == len({row.params["x"] for row in rows}) == trained
        assert _launches(launches) == trained


@pytest.mark.integration
def test_grown_grid_reuses_a_later_donor_between_parallel_launches(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unmatched next cell neither hides a later donor nor inflates the preview's count."""
    trainer, launches = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase))
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(sibling)
    donor = addressed_phase_study(sibling).trials[-1]
    grown = phase.model_copy(
        update={
            "n_trials": 4,
            "n_jobs": 2,
            "allow_no_gpu_isolation": True,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
        }
    )
    target = _config(tmp_path, trainer, grown)
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "p  would launch 2 trials" in caplog.text
    assert _launches(launches) == 2
    run_experiment(target)

    rows = addressed_phase_study(target).trials
    assert _launches(launches) == 4
    assert sorted(row.params["x"] for row in rows) == [1, 2, 3, 4]
    assert donor.user_attrs[ATTEMPT_ID_ATTR] in [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows]
    assert read_status(target)["publication_integrity"] == "ok"


@pytest.mark.integration
def test_a_top_up_after_passing_through_a_tracked_variable_keeps_one_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A TZ recorded by only some of two readings' trials refuses the grid, and listing TZ as passed through continues it."""
    monkeypatch.setenv("TZ", "UTC")
    trainer, launches = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)
    pinned = ExecutionContext(inherit_env=["TZ"])
    passed = ExecutionContext(passthrough_env=["TZ"])
    run_experiment(
        _config(tmp_path, trainer, _phase("grid", 1)).model_copy(update={"execution": pinned})
    )
    other = _config(tmp_path, trainer, _phase("grid", 2), "acc")
    run_experiment(other.model_copy(update={"execution": passed}))
    grown = _phase("grid", 4).model_copy(
        update={"search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])}}
    )
    target = _config(tmp_path, trainer, grown)
    for dry in (True, False):
        with pytest.raises(StudyFingerprintMismatchError, match="they differ in `TZ`") as refusal:
            run_experiment(target.model_copy(update={"execution": pinned}), dry_run=dry)
        assert "execution.passthrough_env" in str(refusal.value.remediation)
        assert _launches(launches) == 2

    fixed = target.model_copy(update={"execution": passed})
    assert run_experiment(fixed)["p"].params == {"x": 3}
    assert sorted(row.params["x"] for row in addressed_phase_study(fixed).trials) == [1, 2, 3, 4]
    assert _launches(launches) == 4


@pytest.mark.integration
def test_a_read_stopped_at_the_deadline_leaves_every_trial_to_the_rerun(tmp_path: Path) -> None:
    """A timed-out evidence read cannot freeze the target at a partial winner, and the rerun keeps every trial."""
    trainer, launches = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)
    phase = _phase("grid", 1)
    run_experiment(_config(tmp_path, trainer, phase, goal="maximize"))
    sibling = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(sibling)
    donor = addressed_phase_study(sibling).trials[-1]
    grown = phase.model_copy(
        update={
            "n_trials": 4,
            "allow_incomplete_on_timeout": True,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
            "timeout_seconds_per_phase": 60,
        }
    )
    target = _config(tmp_path, trainer, grown, goal="maximize")
    with (
        patch.object(
            reread_ops,
            "read_finished_attempt",
            return_value=TrialResult(
                metric=None,
                constraints={},
                return_code=0,
                duration_seconds=1.0,
                failure_reason="deadline",
                deadline_exhausted=True,
            ),
        ) as read,
        pytest.raises(PhaseTimeoutError, match="reached timeout_seconds_per_phase=60"),
    ):
        run_experiment(target)

    assert read.call_count == 1
    assert len(addressed_phase_study(target).trials) == 1
    assert _launches(launches) == 2
    winner = run_experiment(target)["p"]
    rows = addressed_phase_study(target).trials
    assert sorted(row.params["x"] for row in rows) == [1, 2, 3, 4]
    assert _launches(launches) == 4
    assert donor.user_attrs[ATTEMPT_ID_ATTR] in [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows]
    assert winner.params["x"] == 1 and winner.metric == 4


@contextlib.contextmanager
def _reread_deadline(expires_on: Callable[[int], bool]) -> Iterator[Mock]:
    """Report the phase deadline exhausted on the specified evidence reads.

    :param Callable[[int], bool] expires_on: Predicate on the one-based read number.
    :return Iterator[Mock]: The counter forwarding calls to the actual reader.
    """
    original = Mock(side_effect=reread_ops.read_finished_attempt)

    def read(*args: object, **kwargs: object) -> TrialResult:
        result = original(*args, **kwargs)
        assert isinstance(result, TrialResult)
        if expires_on(original.call_count):
            return replace(result, metric=None, failure_reason="deadline", deadline_exhausted=True)
        return result

    with patch.object(reread_ops, "read_finished_attempt", read):
        yield original


@pytest.mark.integration
def test_a_budget_too_short_to_rank_the_kept_trials_is_raised_rather_than_retried(
    tmp_path: Path,
) -> None:
    """An added repeat value leaves room to finish one of two groups, so all four results are read to find the better one before any is saved. A deadline within those reads leaves a rerun at the same point, so the refusal names the budget. With enough of it the better group trains its missing repeat."""
    trainer, launches = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)

    def repeated(n_trials: int, *values: int) -> Phase:
        update = {"repeats": Repeats(key="y", values=list(values))}
        return _phase("random", n_trials).model_copy(update=update)

    first_run = run_experiment(_config(tmp_path, trainer, repeated(4, 0, 1)))
    extended = repeated(3, 0, 1, 2).model_copy(update={"timeout_seconds_per_phase": 60})
    target = _config(tmp_path, trainer, extended, "acc")
    with (
        _reread_deadline(lambda call_number: call_number > 1) as first,
        pytest.raises(PhaseTimeoutError, match="before it finished a trial in this run") as stopped,
    ):
        run_experiment(target)

    assert stopped.value.remediation == "Raise `timeout_seconds_per_phase`."
    assert first.call_count == 2
    assert not addressed_phase_study(target).trials
    assert _launches(launches) == 4
    assert run_experiment(target)["p"].params == first_run["p"].params
    assert _launches(launches) == 5


@pytest.mark.integration
def test_a_deadline_within_the_re_reads_keeps_what_it_read(tmp_path: Path) -> None:
    """Four finished trials stay beside a target lowered to two. A deadline within their re-reads keeps the one that was read, and the rerun reads the other three and trains nothing."""
    trainer, launches = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)
    first_run = run_experiment(_config(tmp_path, trainer, _phase("tpe", 4)))
    fewer = _phase("tpe", 2).model_copy(update={"timeout_seconds_per_phase": 60})
    target = _config(tmp_path, trainer, fewer, "acc")
    with _reread_deadline(lambda call_number: call_number == 2) as read_attempt:
        with pytest.raises(PhaseTimeoutError, match="A rerun continues it with a fresh budget"):
            run_experiment(target)
        assert len(addressed_phase_study(target).trials) == 1
        winner = run_experiment(target)["p"]

    assert winner.params == first_run["p"].params
    assert read_attempt.call_count == 2 + 3
    assert _launches(launches) == 4


@pytest.mark.integration
def test_returning_study_continues_a_siblings_interrupted_attempt_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A grown grid keeps a sibling's finished draws, continues its interrupted one from the checkpoint and then trains the new value."""
    launches = tmp_path / "launches"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1)
        args = ap.parse_args()
        step = Path(args.out).with_name("step")
        start = int(step.read_text()) if step.exists() else 0
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, start, file=handle)
        for done in range(start, 4):
            step.write_text(str(done + 1))
            if args.x == 2 and not Path({str(started)!r}).exists():
                {announce_start(started)}
                time.sleep(30)
        Path(args.out).write_text(json.dumps({{"loss": args.x, "acc": 100 + args.x}}))
        """,
    )
    # This seed draws 3, 1, 2.
    phase = _phase("grid", 1).model_copy(update={"sampler": Sampler(type="grid", seed=32)})
    run_experiment(_config(tmp_path, trainer, phase))
    timed = phase.model_copy(update={"n_trials": 3, "timeout_seconds_per_phase": 600})
    sibling = _config(tmp_path, trainer, timed, "acc")
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2, started=started)
    with pytest.raises(PhaseTimeoutError):
        run_experiment(sibling)
    assert killed_while_training(cut)
    _, donor, interrupted = addressed_phase_study(sibling).trials
    grown = phase.model_copy(
        update={
            "n_trials": 4,
            "search_space": {"x": CategoricalParam(type="categorical", choices=[1, 2, 3, 4])},
        }
    )
    target = _config(tmp_path, trainer, grown)
    caplog.set_level(logging.INFO)

    run_experiment(target, dry_run=True)
    assert "p  would launch 2 trials" in caplog.text
    winner = run_experiment(target)["p"]

    rows = addressed_phase_study(target).trials
    assert launches.read_text().splitlines() == ["3.0 0", "1.0 0", "2.0 0", "2.0 1", "4.0 0"]
    assert winner.attempt_id == donor.user_attrs[ATTEMPT_ID_ATTR]
    assert rows[2].user_attrs[ATTEMPT_ID_ATTR] == interrupted.user_attrs[ATTEMPT_ID_ATTR]
    assert rows[3].user_attrs[RERUN_OF_ATTR] == 2
    assert rows[3].user_attrs[TRIAL_DIR_ATTR] == interrupted.user_attrs[TRIAL_DIR_ATTR]


@pytest.mark.integration
@pytest.mark.parametrize("edits", [["raise"], ["raise-and-key"], ["key", "raise-and-key"]])
@pytest.mark.parametrize("groups", [2, 3])
@pytest.mark.parametrize("crashed", [1, 2])
def test_an_edit_keeps_the_trials_of_interrupted_repeat_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crashed: int, edits: list[str], groups: int
) -> None:
    """One member of the first of two repeat groups of two crashes, or two of one of three, and the phase deadline cuts the first retry after a checkpoint. A target one trial short of another group starts none, whether or not the edit also changes the metric key: the run continues the retry from its checkpoint, trains the one that was still queued, and draws the groups that the other trials pay for."""
    members = crashed + 1
    launches, started = tmp_path / "launches", tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, signal, sys
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=float)
        parser.add_argument("--seed", type=int)
        args = parser.parse_args()
        launches, step = Path({str(launches)!r}), args.out.with_name("step")
        calls = launches.read_text().splitlines() if launches.exists() else []
        with launches.open("a") as handle:
            print(args.x, args.seed, step.exists(), file=handle)
        if len(calls) < {crashed}:
            sys.exit(1)
        step.touch()
        if len(calls) == {2 * members}:
            {announce_start(started)}
            signal.pause()
        args.out.write_text(json.dumps({{"loss": args.x, "alt": args.x}}))
        """,
    )

    def shaped(target: int, key: str = "loss", budget: float | None = None) -> Experiment:
        phase = Phase(
            name="p",
            n_trials=target,
            gpu_policy="none",
            timeout_seconds_per_phase=budget,
            sampler=Sampler(type="random", seed=12),
            search_space={"x": FloatParam(type="float", low=0.0, high=1.0)},
            repeats=Repeats(key="seed", values=list(range(members))),
        )
        return _config(tmp_path, trainer, phase, key)

    run_experiment(shaped(2 * members))
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=2 * members, started=started)
    with pytest.raises(PhaseTimeoutError):
        run_experiment(shaped(2 * members + crashed, budget=30))
    assert killed_while_training(cut)
    interrupted = launches.read_text().splitlines()[-1].rsplit(" ", 1)[0]

    for edit in edits:
        drawn = 2 if edit == "key" else groups
        target = drawn * members + crashed + (0 if edit == "key" else members - 1)
        winner = run_experiment(shaped(target, "loss" if edit == "raise" else "alt"))["p"]

    resumed = launches.read_text().splitlines()[2 * members + 1 :]
    assert f"{interrupted} True" in resumed
    assert len(resumed) == crashed + members * (groups - 2)
    assert winner.params["x"] == min(
        float(line.split()[0]) for line in launches.read_text().splitlines()
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "edit",
    [
        "repeats-reversed",
        "singleton-added",
        "untried-value-removed",
        "values-added",
        "key-changed-and-phase-added",
    ],
)
@pytest.mark.parametrize("crashed", [1, 2])
@pytest.mark.parametrize("cut", [False, True], ids=["finished", "interrupted"])
def test_an_edit_beside_a_raise_gives_no_repeat_retry_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: bool, crashed: int, edit: str
) -> None:
    """A member of one or of both groups drawn from twenty values crashes and is retried, or the phase deadline cuts the first retry after a checkpoint. The next raise pays for no other group, so it finishes those retries alone, although the edit beside it starts another search or adds a phase that trains the last member first."""
    members = crashed + 1
    crashes = (1, members + 1)[:crashed]
    launches, started = tmp_path / "launches", tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, signal, sys
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=int)
        parser.add_argument("--seed", type=int)
        args, _ = parser.parse_known_args()
        launches, step = Path({str(launches)!r}), args.out.with_name("step")
        calls = launches.read_text().splitlines() if launches.exists() else []
        with launches.open("a") as handle:
            print(args.x, args.seed, step.exists(), file=handle)
        if len(calls) in {crashes}:
            sys.exit(1)
        step.touch()
        if {cut} and len(calls) == {2 * members}:
            {announce_start(started)}
            signal.pause()
        args.out.write_text(json.dumps({{"loss": args.x, "alt": args.x}}))
        """,
    )
    values = list(range(20))

    def shaped(target: int, *, edited: bool = False, budget: float | None = None) -> Experiment:
        tried = [line.split() for line in launches.read_text().splitlines()] if edited else []
        choices, seeds, phases = values, list(range(members)), []
        space: dict[str, SearchParam] = {}
        if edited and edit == "repeats-reversed":
            seeds = seeds[::-1]
        elif edited and edit == "singleton-added":
            space["w"] = CategoricalParam(type="categorical", choices=[1])
        elif edited and edit == "untried-value-removed":
            untried = max({*values} - {int(x) for x, *_ in tried})
            choices = [value for value in values if value != untried]
        elif edited and edit == "values-added":
            choices = [*values, 20, 21]
        elif edited:
            x, seed, _ = tried[crashes[-1]]
            member = CategoricalParam(type="categorical", choices=[int(x)])
            phases = [
                Phase(
                    name="a",
                    n_trials=1,
                    gpu_policy="none",
                    sampler=Sampler(type="grid"),
                    search_space={"x": member},
                    fixed_overrides={"seed": int(seed)},
                )
            ]
        phase = Phase(
            name="p",
            n_trials=target,
            gpu_policy="none",
            timeout_seconds_per_phase=budget,
            sampler=Sampler(type="random", seed=12),
            search_space={"x": CategoricalParam(type="categorical", choices=choices), **space},
            repeats=Repeats(key="seed", values=[*seeds]),
        )
        config = _config(tmp_path, trainer, phase, "alt" if phases else "loss")
        return config.model_copy(update={"trainer_config": {"w": 1}, "phases": [*phases, phase]})

    with contextlib.suppress(NoFeasibleTrialError):
        run_experiment(shaped(2 * members))
    if cut:
        trial = cut_trial_at_phase_deadline(monkeypatch, trial_id=2 * members, started=started)
        with pytest.raises(PhaseTimeoutError):
            run_experiment(shaped(2 * members + crashed, budget=30))
        assert killed_while_training(trial)
    else:
        run_experiment(shaped(2 * members + crashed))
    before = launches.read_text().splitlines()

    winner = run_experiment(shaped(2 * members + crashed + 1, edited=True))["p"]

    launched = launches.read_text().splitlines()
    assert len(launched) - len(before) == (crashed if cut else 0)
    resumed = f"{before[-1].rsplit(' ', 1)[0]} True" in launched[len(before) :]
    assert resumed == cut
    assert winner.params["x"] == min(int(line.split()[0]) for line in before)


@pytest.mark.integration
@pytest.mark.parametrize("edits", [["phase"], ["phase-and-key"], ["phase", "phase-and-key"]])
def test_a_result_taken_for_an_interrupted_retry_spends_its_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edits: list[str]
) -> None:
    """Two of three values crash, and the phase deadline cuts the retry of one. An added phase then trains that value, and its result takes the trial of that retry, so nothing is left for the other value, whatever else changes."""
    started, passing = tmp_path / "started", tmp_path / "passing"
    trainer, launches = write_launching_trainer(
        tmp_path,
        f"""
        import signal, sys

        if not Path({str(passing)!r}).exists():
            if args.y != 3:
                sys.exit(1)
        elif launch == 4:
            {announce_start(started)}
            signal.pause()
        out.write_text(json.dumps({{"loss": args.y, "alt": args.y}}))
        """,
    )

    def grid(name: str, *values: float, target: int, budget: float | None = None) -> Phase:
        return Phase(
            name=name,
            n_trials=target,
            gpu_policy="none",
            timeout_seconds_per_phase=budget,
            sampler=Sampler(type="grid", seed=0),
            search_space={"y": CategoricalParam(type="categorical", choices=list(values))},
        )

    run_experiment(_config(tmp_path, trainer, grid("p", 1, 2, 3, target=3)))
    passing.touch()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=3, started=started)
    short = _config(tmp_path, trainer, grid("p", 1, 2, 3, target=4, budget=30))
    with pytest.raises(PhaseTimeoutError):
        run_experiment(short)
    assert killed_while_training(cut)
    value = addressed_phase_study(short).trials[3].params["y"]

    phases = [grid("a", value, target=1), grid("p", 1, 2, 3, target=4)]
    for edit in edits:
        config = _config(tmp_path, trainer, phases[0], "loss" if edit == "phase" else "alt")
        winners = run_experiment(config.model_copy(update={"phases": phases}))

    assert winners["p"].attempt_id == winners["a"].attempt_id
    assert _launches(launches) == 4 + 1


@pytest.mark.integration
def test_a_corrected_metric_opens_no_repeat_group_the_target_has_no_room_for(
    tmp_path: Path,
) -> None:
    """Two repeat groups each spent a trial on a retry. An added phase trains a third configuration that scores best, for which the target has no room. A corrected metric key keeps both groups and their winner and trains nothing."""
    trainer, launches = write_launching_trainer(
        tmp_path,
        """
        import sys

        if launch in (1, 3):
            sys.exit(1)
        out.write_text(json.dumps({"loss": -launch, "alt": -launch}))
        """,
    )

    def group(name: str, *values: int, target: int) -> Phase:
        return Phase(
            name=name,
            n_trials=target,
            gpu_policy="none",
            sampler=Sampler(type="random", seed=0),
            search_space={"y": CategoricalParam(type="categorical", choices=list(values))},
            repeats=Repeats(key="seed", values=[0, 1]),
        )

    for target in (4, 5, 6):
        config = _config(tmp_path, trainer, group("p", 1, 2, 3, 4, target=target))
        with contextlib.suppress(NoFeasibleTrialError):
            run_experiment(config)
    drawn = {row.params["y"] for row in addressed_phase_study(config).trials}
    third, _ = sorted({1, 2, 3, 4} - drawn)
    phases = [group("a", third, target=2), group("p", 1, 2, 3, 4, target=6)]
    first, second = (
        run_experiment(
            _config(tmp_path, trainer, phases[0], key).model_copy(update={"phases": phases})
        )
        for key in ("loss", "alt")
    )

    assert second["p"].params == first["p"].params != first["a"].params
    assert _launches(launches) == 6 + 2


@pytest.mark.integration
def test_rereading_an_interrupted_stepped_float_completes_its_repeat_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay completes the repeat group with exactly the same stepped value."""
    launches, started = tmp_path / "launches", tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, signal
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=float)
        parser.add_argument("--seed", type=int)
        args = parser.parse_args()
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, args.seed, file=handle)
        if args.seed == 1 and not Path({str(started)!r}).exists():
            {announce_start(started)}
            signal.pause()
        loss = abs(args.x - 0.3)
        args.out.write_text(json.dumps({{"loss": loss, "alt": 1 + loss}}))
        """,
    )
    phase = Phase(
        name="p",
        n_trials=4,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=12),
        search_space={"x": FloatParam(type="float", low=0.0, high=0.6, step=0.1)},
        repeats=Repeats(key="seed", values=[0, 1]),
    )
    timed = phase.model_copy(update={"timeout_seconds_per_phase": 30})
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    with pytest.raises(PhaseTimeoutError):
        run_experiment(_config(tmp_path, trainer, timed))
    assert killed_while_training(cut)

    run_experiment(_config(tmp_path, trainer, phase, "alt"))
    original = _config(tmp_path, trainer, phase)
    before = _launches(launches)
    winner = run_experiment(original)["p"]

    assert _launches(launches) == before == 5
    assert winner.params["x"] == 0.3
    assert winner.metric == 0.0
    assert winner.repeats is not None
    rows = addressed_phase_study(original).trials
    members = winner.repeats["members"]
    assert [member["repeat"] for member in members] == [0, 1]
    trained = [rows[member["trial_number"]].params["x"] for member in members]
    assert trained == [0.3, 0.3]
    (table,) = read_trial_tables(original).phases
    assert [(group.n, group.eligible) for group in table.groups] == [(2, True), (2, True)]


@pytest.mark.integration
def test_a_child_never_adopts_a_draw_trained_under_another_parent_value(tmp_path: Path) -> None:
    """Only studies whose inherited values match the child's own give it kept attempts."""
    launches = tmp_path / "launches"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=float, default=1)
        ap.add_argument("--y", type=float, default=0)
        args = ap.parse_args()
        with Path({str(launches)!r}).open("a") as handle:
            print(args.x, args.y, file=handle)
        Path(args.out).write_text(json.dumps({{"loss": args.x + args.y, "alt": args.y - args.x}}))
        """,
    )
    parent = Phase(
        name="parent",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
    )
    child = Phase(
        name="child",
        inherits=["parent"],
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=3),
        search_space={"y": FloatParam(type="float", low=0, high=1)},
    )

    def config(key: str, goal: str) -> Experiment:
        experiment = _config(tmp_path, trainer, parent, key, goal)
        return experiment.model_copy(update={"phases": [parent, child]})

    run_experiment(config("loss", "minimize"))
    winners = run_experiment(config("alt", "minimize"))

    assert winners["parent"].params == {"x": 2}
    assert winners["child"].metric == pytest.approx(
        min(y - 2 for x, y in _child_launches(launches) if x == 2)
    )
    assert sorted({x for x, _ in _child_launches(launches)}) == [1, 2]
    assert len(_child_launches(launches)) == 4


def _child_launches(launches: Path) -> list[tuple[float, float]]:
    """Read the (x, y) of every child launch, which is any launch with a nonzero y."""
    rows = [tuple(map(float, line.split())) for line in launches.read_text().splitlines()]
    return [(x, y) for x, y in rows if y != 0]


def test_an_adopted_attempt_belongs_to_the_study_that_launched_it(tmp_path: Path) -> None:
    """Adoption copies no allocation context, so each attempt resolves to its launching study, also beside a third one that launched nothing."""
    trainer, _ = write_launching_trainer(tmp_path, **_LOSS_AND_ACCURACY)
    phase = _phase("grid", 1)
    first = _config(tmp_path, trainer, phase)
    run_experiment(first)
    second = _config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2}), "acc")
    run_experiment(second)
    run_experiment(_config(tmp_path, trainer, phase.model_copy(update={"n_trials": 2})))
    studies = phase_studies_for(addressed_phase_study(first))
    launched_by = {
        study.study_name: {
            row.user_attrs[ATTEMPT_ID_ATTR]
            for row in study.trials
            if row.user_attrs[GENERATION_ID_ATTR] in _allocated_generations(study)
        }
        for study in studies
    }

    owners = producing_attempts(studies, root=_experiment_dir(first))

    assert [len(attempts) for attempts in launched_by.values()] == [1, 1, 0]
    assert {attempt_id: owner.study.study_name for attempt_id, owner in owners.items()} == {
        attempt_id: name for name, ids in launched_by.items() for attempt_id in ids
    }


@pytest.mark.integration
def test_a_raised_target_replaces_an_older_partial_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Replay the target that a later study accepted after the original one accepted a smaller one. The interrupted trial whose rerun finished takes no row."""
    original_started, donor_started = tmp_path / "original-started", tmp_path / "donor-started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=float)
        args = parser.parse_args()
        count = Path(__file__).with_name("count")
        launch = int(count.read_text()) + 1 if count.exists() else 1
        count.write_text(str(launch))
        if launch == 2:
            {announce_start(original_started)}
        if launch == 4:
            {announce_start(donor_started)}
        if launch in (2, 4):
            time.sleep(60)
        args.out.write_text(json.dumps({{"loss": args.x, "acc": 100 + args.x}}))
        """,
    )
    original = _phase("random", 3).model_copy(
        update={"allow_incomplete_on_timeout": True, "timeout_seconds_per_phase": 600}
    )
    target = original.model_copy(update={"n_trials": 4})
    donor = _config(tmp_path, trainer, target, "acc")
    returning = _config(
        tmp_path, trainer, target.model_copy(update={"timeout_seconds_per_phase": None})
    )
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=original_started)
    assert (
        run_experiment(_config(tmp_path, trainer, original))["p"].completion["finished_trials"] == 1
    )
    assert killed_while_training(cut)
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=3, started=donor_started)
    assert run_experiment(donor)["p"].completion["finished_trials"] == 2
    assert killed_while_training(cut)
    caplog.set_level(logging.INFO)

    run_experiment(returning, dry_run=True)
    assert "accepted a partial result at 2 of 4 trials" in caplog.text
    assert "would launch 0 trials" in caplog.text
    for _ in range(2):
        winner = run_experiment(returning)["p"]
        assert winner.completion["incomplete"]
        assert winner.completion["finished_trials"] == 2
    assert trainer.with_name("count").read_text() == "4"
    rows = addressed_phase_study(returning).trials
    donor_rows = addressed_phase_study(donor).trials
    assert [row.user_attrs[ATTEMPT_ID_ATTR] for row in rows] == [
        donor_rows[number].user_attrs[ATTEMPT_ID_ATTR] for number in (0, 2, 3)
    ]


@pytest.mark.integration
def test_later_results_replace_an_accepted_partial_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The phase deadline cuts trial 1, and the phase accepts trial 0 alone. A narrower range then trains more, so the first range ranks all of them again instead of going back to the partial result."""
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, time
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        parser.add_argument("--x", type=float)
        args = parser.parse_args()
        with Path(__file__).with_name("launches").open("a") as log:
            log.write(f"{{args.x}}\\n")
        if not Path({str(started)!r}).exists() and args.out.parent.name.startswith("trial_00001"):
            {announce_start(started)}
            time.sleep(60)
        args.out.write_text(json.dumps({{"loss": args.x}}))
        """,
    )
    phase = _phase("random", 4).model_copy(
        update={"allow_incomplete_on_timeout": True, "timeout_seconds_per_phase": 600}
    )
    wide = _config(tmp_path, trainer, phase, goal="maximize")
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    first = run_experiment(wide)["p"]
    assert first.completion["finished_trials"] == 1
    assert killed_while_training(cut)
    assert isinstance(first.metric, float)
    space = {"x": FloatParam(type="float", low=first.metric - 0.01, high=3)}
    narrow = phase.model_copy(update={"search_space": space})
    best = run_experiment(_config(tmp_path, trainer, narrow, goal="maximize"))["p"]
    assert best.metric > first.metric
    launches = (tmp_path / "launches").read_text()

    assert run_experiment(wide)["p"].metric == best.metric

    assert (tmp_path / "launches").read_text() == launches


@pytest.mark.integration
def test_a_finished_sibling_retry_replays_without_the_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A settled sibling retry fills the pending target even when no trainer can start."""
    launches = tmp_path / "launches.txt"
    pause, started = tmp_path / "pause", tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "trainer.py",
        f"""
        import json, os, sys, time
        from pathlib import Path
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        started = out.with_name("checkpoint")
        continued = started.exists()
        started.touch()
        with Path({str(launches)!r}).open("a") as log:
            log.write(os.environ["PHASESWEEP_ATTEMPT_ID"] + "\\n")
        pause = Path({str(pause)!r})
        if pause.exists():
            pause.unlink()
            {announce_start(started)}
            time.sleep(60)
        out.write_text(json.dumps({{"loss": 0.1 if continued else 0.9, "acc": 2 if continued else 3}}))
        """,
    )
    phase = Phase(
        name="p",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=5),
        search_space={"x": IntParam(type="int", low=1, high=100)},
    )
    command = f"{shlex.quote(str(trainer))} --out {{trial_dir}}/r.json {{overrides}}"

    def config(key: str, phase: Phase) -> Experiment:
        return make_experiment(
            persistent=tmp_path, trial_command=command, phases=[phase], metric=_metric(key)
        )

    original = config("loss", phase)
    assert run_experiment(original)["p"].metric == 0.9
    raised = phase.model_copy(update={"n_trials": 2})
    interrupted = config("loss", raised.model_copy(update={"timeout_seconds_per_phase": 600.0}))
    pause.touch()
    cut = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    with pytest.raises(PhaseTimeoutError, match="reached timeout_seconds_per_phase=600"):
        run_experiment(interrupted)
    assert killed_while_training(cut)
    sibling = config("acc", raised)
    result = run_experiment(sibling)["p"]
    assert result.metric == 2
    parent_attempt, sibling_retry = addressed_phase_study(sibling).trials[-2:]
    assert sibling_retry.user_attrs[RERUN_OF_ATTR] == parent_attempt.number
    assert sibling_retry.user_attrs[TRIAL_DIR_ATTR] == parent_attempt.user_attrs[TRIAL_DIR_ATTR]
    assert _launches(launches) == 3
    trainer.unlink()

    restored = config("loss", raised)
    before = tree_snapshot(tmp_path)
    caplog.set_level(logging.INFO)
    run_experiment(restored, dry_run=True)
    assert "would re-read 1 finished trial" in caplog.text
    assert "nothing to run, 2 trials already finished" in caplog.text
    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    returned = run_experiment(restored)["p"]
    assert returned.metric == 0.1
    assert returned.attempt_id == result.attempt_id
    assert _launches(launches) == 3
