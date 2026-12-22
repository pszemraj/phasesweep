"""``phasesweep prune`` deletes only directories no later run, rerun, retry or selection needs."""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import re
import shutil
import stat
import time
import uuid
from pathlib import Path
from unittest.mock import patch

import optuna
import pytest

import phasesweep.engine.prune as prune_ops
from phasesweep import run_experiment
from phasesweep.config.models import Constraint, Experiment, Metric, Observation, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine import phase as phase_ops
from phasesweep.engine.errors import (
    ArtifactRootConflictError,
    PhaseTrialsFailedError,
    TrialEvidenceMissingError,
    TrialTargetRefusedError,
)
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.locking import EXPERIMENT_LOCK_FILENAME, _experiment_lock
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_winner_path,
    _phase_dir,
)
from phasesweep.engine.read import inspect_status
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    FAILURE_REASON_ATTR,
    RERUN_OF_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    _trial_attempt_dir,
)
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.evidence.models import (
    ArtifactSizeGate,
    JsonEnvelopeExtractor,
    JsonEqualsGate,
    JsonExtractor,
    LogRegexExtractor,
    RequiredFileGate,
)
from phasesweep.prune_report import _render_prune_plan
from phasesweep.runtime.process import read_attempt_lifecycle
from tests.conftest import (
    add_synthetic_trial,
    addressed_phase_study,
    announce_start,
    cut_trial_at_phase_deadline,
    invoke_cli_boundary,
    killed_while_training,
    make_experiment,
    requires_nonroot,
    trial_outcome,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import tree_changes, tree_snapshot
from tests.plan_helpers import plan_lines
from tests.recovery_helpers import runner_once

pytestmark = pytest.mark.integration


def _experiment(tmp_path: Path, *, key: str = "loss", **phase: object) -> Experiment:
    """Build a phase, four random trials unless overridden, whose trainer writes ``r.json`` and a
    checkpoint.

    Each trial's loss is its ``x``, so the lowest draw wins; ``aux.double`` holds twice it. The
    trainer fails for ``x=1`` with ``seed=2``, which only a repeats phase passes.
    """
    trainer = tmp_path / "trainer.py"
    if not trainer.exists():
        write_trainer(
            trainer,
            """
            import argparse, json
            from pathlib import Path
            ap = argparse.ArgumentParser()
            ap.add_argument("--out", required=True)
            ap.add_argument("--x", type=int, default=0)
            ap.add_argument("--seed", type=int, default=0)
            args, _ = ap.parse_known_args()
            if (args.x, args.seed) == (1, 2):
                raise SystemExit(1)
            out = Path(args.out)
            out.write_text(json.dumps({"loss": float(args.x), "aux": {"double": 2.0 * args.x}}))
            (out.parent / "ckpt.bin").write_bytes(b"w" * 8192)
            print(f"x={args.x}")
            """,
        )
    return make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key=key)),
        **{"n_trials": 4, **phase},
    )


def _rows(experiment: Experiment) -> list[optuna.trial.FrozenTrial]:
    """Read the rows of phase ``p``'s study under the experiment's reading settings.

    :param Experiment experiment: The experiment.
    :return list[optuna.trial.FrozenTrial]: Its rows, by trial number.
    """
    return addressed_phase_study(experiment).get_trials(deepcopy=False)


def _losers(experiment: Experiment) -> list[optuna.trial.FrozenTrial]:
    """Return the finished trials that do not win, by trial number.

    :param Experiment experiment: The experiment whose phase ``p`` ran.
    :return list[optuna.trial.FrozenTrial]: Every COMPLETE trial but the winner.
    """
    winner = run_experiment(experiment)["p"].trial_number
    return [trial for trial in _rows(experiment) if trial.number != winner]


def _directory(trial: optuna.trial.FrozenTrial) -> Path:
    """Return the directory a trial recorded.

    :param optuna.trial.FrozenTrial trial: A launched trial.
    :return Path: Its directory.
    """
    return Path(str(trial.user_attrs[TRIAL_DIR_ATTR]))


def _prune(experiment: Experiment) -> prune_ops.PrunePlan:
    """Carry out a confirmed prune and return its plan.

    :param Experiment experiment: The experiment to prune.
    :return prune_ops.PrunePlan: The plan carried out.
    """
    return prune_ops.prune_trial_directories(
        experiment, planned=lambda plan: None, deleted=lambda path, size: None
    )


def test_report_only_changes_nothing_and_prints_the_confirm_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without --confirm prune deletes nothing and ends with the command that deletes, its prose
    one statement per line when redirected; with ``storage: null`` there is no ledger to judge
    by, so it refuses."""
    experiment = _experiment(tmp_path)
    losers = _losers(experiment)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    before = tree_snapshot(tmp_path / "runs")
    capsys.readouterr()
    monkeypatch.setenv("COLUMNS", "40")

    assert invoke_cli_boundary(["prune", str(config)], monkeypatch) == 0

    out = capsys.readouterr().out
    assert tree_changes(before, tree_snapshot(tmp_path / "runs")) == {}
    warning = next(line for line in out.splitlines() if line.startswith("Deleted trainer files"))
    assert "Retained copies and hard links" in warning
    assert f"p: delete {len(losers)} of 4 trial directories" in out
    assert re.search(r"keep +trial_\d{5} .* current winner", out)
    assert out.rstrip().endswith(f"phasesweep prune {config} --confirm")
    assert invoke_cli_boundary(["prune", str(config), "--set", "storage=null"], monkeypatch) == 1
    refusal = capsys.readouterr().err
    assert "storage: null keeps no ledger" in refusal
    assert "reads each published winner's" in refusal


@pytest.mark.parametrize(
    ("ledger", "refusal"),
    [({}, "lies outside the copy"), ({"storage": "auto"}, "trainer it started, is running")],
    ids=["sharing-the-originals-journal", "of-a-running-sweep"],
)
def test_report_refuses_a_copy_of_a_standing_tree_as_confirm_does(
    tmp_path: Path, ledger: dict[str, str], refusal: str
) -> None:
    """A copied tree's report refuses as ``--confirm`` does when it records the copy's move.

    With the journal outside both trees the copy shares the original's; with one in
    each tree the original's sweep runs. Neither refusal changes the copy.
    """
    original = _experiment(tmp_path, **ledger)
    run_experiment(original)
    shutil.copytree(tmp_path / "runs", tmp_path / "copy")
    copy = _experiment(tmp_path, workdir=tmp_path / "copy", **ledger)
    before = tree_snapshot(tmp_path / "copy")
    with _experiment_lock(original) if ledger else contextlib.nullcontext():
        refused = []
        for attempt in (prune_ops.plan_prune, _prune):
            with pytest.raises(ArtifactRootConflictError, match=refusal) as caught:
                attempt(copy)
            refused.append((str(caught.value), caught.value.remediation))
    assert refused[0] == refused[1]
    assert tree_changes(before, tree_snapshot(tmp_path / "copy")) == {}


def test_report_identifies_the_directories_that_share_a_trial_number(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both actions name the actual directory when sibling studies share a trial number."""
    monkeypatch.chdir(tmp_path)
    experiment = make_experiment(persistent=tmp_path)
    phase_dir = _phase_dir(experiment, "p")
    keep = phase_dir / f"trial_00000__{'a' * 32}"
    delete = keep.with_name(f"trial_00000__{'b' * 32}")
    unique = keep.with_name(f"trial_00001__{'c' * 32}")
    phase = prune_ops.PhasePrune(
        experiment.phases[0],
        (
            prune_ops.PruneEntry(keep, 0, 1024, "current winner"),
            prune_ops.PruneEntry(delete, 0, 1024, None, "COMPLETE"),
            prune_ops.PruneEntry(unique, 1, 1024, "historical winner"),
        ),
        (),
    )
    plan = prune_ops.PrunePlan((phase,))
    for width in (60, 80, None):
        lines = _render_prune_plan(
            plan,
            "exp.yaml",
            command="phasesweep prune exp.yaml --confirm",
            confirm=False,
            busy=False,
            width=width,
            color=False,
        ).splitlines()
        heading = lines.index("p: delete 1 of 3 trial directories")
        assert lines[heading + 1 : heading + 7] == [
            "  keep    trial_00000  1.0 KiB  current winner",
            f"          {keep.relative_to(tmp_path)}",
            "  delete  trial_00000  1.0 KiB  COMPLETE",
            f"          {delete.relative_to(tmp_path)}",
            "  keep    trial_00001  1.0 KiB  historical winner",
            "",
        ]


def test_a_delete_row_names_the_rerun_that_scored_in_another_trials_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delete row's state is the scoring trial's, so a rerun's number stands beside the directory it reused."""
    monkeypatch.chdir(tmp_path)
    experiment = make_experiment(persistent=tmp_path)
    phase_dir = _phase_dir(experiment, "p")
    phase = prune_ops.PhasePrune(
        experiment.phases[0],
        (
            prune_ops.PruneEntry(
                phase_dir / f"trial_00001__{'a' * 32}", 1, 1024, None, "COMPLETE", scored=1
            ),
            prune_ops.PruneEntry(
                phase_dir / f"trial_00002__{'b' * 32}", 2, 1024, None, "COMPLETE", scored=4
            ),
        ),
        (),
    )
    lines = _render_prune_plan(
        prune_ops.PrunePlan((phase,)),
        "exp.yaml",
        command="phasesweep prune exp.yaml --confirm",
        confirm=False,
        busy=False,
        width=None,
        color=False,
    ).splitlines()
    assert [line for line in lines if line.startswith("  delete")] == [
        "  delete  trial_00001  1.0 KiB  COMPLETE",
        "  delete  trial_00002  1.0 KiB  trial 4 COMPLETE",
    ]


def _added(
    study: optuna.Study,
    template: optuna.trial.FrozenTrial,
    state: optuna.trial.TrialState,
    *,
    outcome: str | None = None,
    rerun_of: int | None = None,
    directory: Path | None = None,
    value: float | None = None,
    adopted: bool = False,
) -> optuna.trial.FrozenTrial:
    """Add a row shaped like a launched attempt, opening its directory unless it continues one.

    :param optuna.Study study: Study to add to.
    :param optuna.trial.FrozenTrial template: A real row whose attributes the new one copies.
    :param optuna.trial.TrialState state: The new row's state.
    :param str | None outcome: The recorded outcome label, if any.
    :param int | None rerun_of: The trial it reruns, if any.
    :param Path | None directory: The directory it continues; ``None`` opens its own, and a
        ``WAITING`` row records none.
    :param float | None value: Its value, for a ``COMPLETE`` row.
    :param bool adopted: Keep the template's attempt, as another reading study's copy does.
    :return optuna.trial.FrozenTrial: The added row.
    """
    number = len(study.get_trials(deepcopy=False))
    attempt = str(template.user_attrs[ATTEMPT_ID_ATTR]) if adopted else uuid.uuid4().hex
    attrs = copy.deepcopy(dict(template.user_attrs))
    attrs[ATTEMPT_ID_ATTR] = attempt
    attrs.pop(RERUN_OF_ATTR, None)
    attrs.pop(TRIAL_OUTCOME_ATTR, None)
    if rerun_of is not None:
        attrs[RERUN_OF_ATTR] = rerun_of
    if outcome is not None:
        attrs[TRIAL_OUTCOME_ATTR] = trial_outcome(number + 100, outcome)
    if state == optuna.trial.TrialState.WAITING:
        attrs.pop(TRIAL_DIR_ATTR)
    else:
        own = _directory(template).parent / f"trial_{number:05d}__{attempt}"
        path = own if directory is None else directory
        path.mkdir(exist_ok=True)
        (path / "ckpt.bin").write_bytes(b"w" * 8192)
        attrs[TRIAL_DIR_ATTR] = str(path)
    add_synthetic_trial(
        study,
        state=state,
        value=value,
        params=template.params,
        distributions=template.distributions,
        user_attrs=attrs,
    )
    return study.get_trials(deepcopy=False)[-1]


def test_two_measured_studies_of_one_reading_name_their_winners_by_study(tmp_path: Path) -> None:
    """A phase whose inherited value changed holds two studies of the current reading.

    Only one of them is the current one, so the report names each winner's study, which the
    dry run's ``study:`` line tells apart, instead of calling both the current winner.
    """
    experiment = _experiment(tmp_path)
    winner = run_experiment(experiment)["p"].trial_number
    real = {trial.number: trial for trial in _rows(experiment)}
    loser = next(trial for number, trial in sorted(real.items()) if number != winner)
    current = optuna.create_study(study_name="t::p::current", direction="minimize")
    for trial in real.values():
        current.add_trial(trial)
    earlier = optuna.create_study(study_name="t::p::earlier", direction="minimize")
    earlier.add_trial(loser)

    plan = prune_ops._phase_plan(
        experiment,
        experiment.phases[0],
        prune_ops._shared_measurements(both := [current, earlier]),
        {"p": prune_ops._read_rows(experiment, experiment.phases[0], both, both, [])},
        prune_ops._recorded_winner_directories(experiment, []),
        set(),
        [],
    )

    kept = {entry.path.name: entry.kept for entry in plan.entries}
    assert kept[_directory(real[winner]).name] == "winner of study t::p::current"
    assert kept[_directory(loser).name] == "winner of study t::p::earlier"


def test_only_measured_losers_are_deleted(tmp_path: Path) -> None:
    """Each protected case keeps its directory with its reason; only finished losers go.

    Kept: the current winner, a directory a winner record of another generation names, a
    RUNNING row, an interrupted row owed a rerun, an interrupted row a queued rerun continues,
    an unreplaced failure, a loser a sibling reading study holds as a failure, a symlink and a
    directory no row names. Deleted: a finished loser, and a failure whose rerun finished. In a
    repeats phase, both members of the leading group and of a group a failed member leaves
    incomplete are kept, and both of a complete losing group are deleted.
    """
    experiment = _experiment(tmp_path)
    winner = run_experiment(experiment)["p"].trial_number
    real = {trial.number: trial for trial in _rows(experiment)}
    loser, sibling_failed, recorded_winner = (
        trial for number, trial in sorted(real.items()) if number != winner
    )
    study = optuna.create_study(direction="minimize")
    for trial in real.values():
        study.add_trial(trial)
    running = _added(study, loser, optuna.trial.TrialState.RUNNING)
    owed = _added(study, loser, optuna.trial.TrialState.FAIL, outcome="interrupted")
    queued_source = _added(study, loser, optuna.trial.TrialState.FAIL, outcome="interrupted")
    _added(study, loser, optuna.trial.TrialState.WAITING, rerun_of=queued_source.number)
    failed = _added(study, loser, optuna.trial.TrialState.FAIL, outcome="failure")
    retried = _added(study, loser, optuna.trial.TrialState.FAIL, outcome="failure")
    _added(
        study,
        loser,
        optuna.trial.TrialState.COMPLETE,
        outcome="success",
        rerun_of=retried.number,
        directory=_directory(retried),
        value=float(loser.value or 0) + 100,
    )
    sibling = optuna.create_study(study_name="t::p::sibling-reading", direction="minimize")
    _added(
        sibling,
        sibling_failed,
        optuna.trial.TrialState.FAIL,
        outcome="failure",
        directory=_directory(sibling_failed),
        adopted=True,
    )
    phase_dir = _phase_dir(experiment, "p")
    (phase_dir / "trial_00098__orphan").mkdir()
    (phase_dir / "trial_00099__link").symlink_to(tmp_path, target_is_directory=True)
    record = _experiment_dir(experiment) / "generations" / "older" / "phases" / "p" / "winner.yaml"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"trial_dir": f"p/{_directory(recorded_winner).name}"}))

    plan = prune_ops._phase_plan(
        experiment,
        experiment.phases[0],
        prune_ops._shared_measurements(both := [study, sibling]),
        {"p": prune_ops._read_rows(experiment, experiment.phases[0], both, both, [])},
        prune_ops._recorded_winner_directories(experiment, []),
        set(),
        [],
    )

    kept = {entry.path.name: entry.kept for entry in plan.entries}
    assert {name for name, reason in kept.items() if reason is None} == {
        _directory(loser).name,
        _directory(retried).name,
    }
    # The row for the failed trial's directory reports the rerun that finished there.
    scored = {entry.path.name: entry.scored for entry in plan.entries}
    assert scored[_directory(retried).name] == retried.number + 1
    assert kept[_directory(real[winner]).name] == "current winner"
    assert kept[_directory(recorded_winner).name] == "winner in generation older"
    assert kept[_directory(running).name] is not None
    assert kept[_directory(running).name].startswith("RUNNING")
    assert kept[_directory(owed).name] == (
        "INTERRUPTED: its draw is unmeasured, and its rerun uses this directory"
    )
    assert kept[_directory(queued_source).name] == "WAITING: a queued rerun continues it"
    assert kept[_directory(failed).name] == "FAIL: a retry or a corrected reading continues there"
    assert kept[_directory(sibling_failed).name] == (
        "FAIL: a retry or a corrected reading continues there"
    )
    assert kept["trial_00098__orphan"] == "no trial in the ledger names it"
    assert kept["trial_00099__link"] == "a symlink, which prune never deletes"

    (tmp_path / "repeats").mkdir()
    repeated = _experiment(
        tmp_path / "repeats",
        n_trials=6,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=2)},
        repeats=Repeats(key="seed", values=[1, 2]),
    )
    run_experiment(repeated)
    (phase,) = prune_ops.plan_prune(repeated).phases
    rows = {trial.number: trial for trial in _rows(repeated)}
    by_group = {
        x: {entry.kept for entry in phase.entries if rows[entry.trial].params["x"] == x}
        for x in (0, 1, 2)
    }
    assert by_group[0] == {"member of the winning repeat group"}
    assert by_group[1] == {
        "member of an incomplete repeat group",
        "FAIL: a retry or a corrected reading continues there",
    }
    assert by_group[2] == {None}
    assert len(phase.entries) == 6


def test_an_accepted_partial_result_keeps_its_cut_trial_for_a_run_without_the_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase timeout under the opt-in leaves its cut trial unscheduled but its draw unmeasured,
    so prune keeps its directory and the run that drops the opt-in resumes there."""
    calls = tmp_path / "calls.log"
    release = tmp_path / "release"
    started = tmp_path / "started"
    trainer = write_trainer(
        tmp_path / "slow.py",
        f"""
        import argparse, json, os, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        args, _ = ap.parse_known_args()
        opener = os.environ["PHASESWEEP_TRIAL_ID"]
        with open({str(calls)!r}, "a") as log:
            log.write(opener + " " + os.environ["PHASESWEEP_TRIAL_DIR"] + "\\n")
        if opener != "0" and not Path({str(release)!r}).exists():
            {announce_start(started)}
            time.sleep(30.0)
        Path(args.out).write_text(json.dumps({{"x": 1.0}}))
        print("x=1.0")
        """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=1)},
        timeout_seconds_per_phase=4.0,
        allow_incomplete_on_timeout=True,
    )
    killed = cut_trial_at_phase_deadline(monkeypatch, trial_id=1, started=started)
    assert run_experiment(experiment)["p"].completion["incomplete"] is True
    assert killed_while_training(killed)
    (cut,) = [
        trial for trial in _rows(experiment) if trial.state != optuna.trial.TrialState.COMPLETE
    ]

    plan = _prune(experiment)

    (entry,) = [entry for entry in plan.phases[0].entries if entry.path == _directory(cut)]
    assert entry.kept == "INTERRUPTED: its draw is unmeasured, and its rerun uses this directory"
    release.touch()
    strict = experiment.model_copy(
        update={
            "phases": [
                experiment.phases[0].model_copy(update={"allow_incomplete_on_timeout": False})
            ]
        }
    )
    assert run_experiment(strict)["p"].completion["finished_trials"] == 2
    *_, interrupted, resumed = calls.read_text().splitlines()
    assert resumed == interrupted == f"1 {_directory(cut)}"


def test_prune_keeps_a_historical_child_studys_winning_repeat_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child whose parent changes can later replay an older study's unpublished repeat group."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json, os
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path)
        ap.add_argument("--x", type=int)
        ap.add_argument("--seed", type=int, default=0)
        args = ap.parse_args()
        loss = args.x
        if os.environ["PHASESWEEP_PHASE"] == "child":
            loss += 2 + args.seed / 10
        args.out.write_text(json.dumps({"loss": loss}))
        """,
    )
    parent = Phase(
        name="parent",
        n_trials=1,
        allow_partial_grid=True,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )
    child = Phase(
        name="child",
        inherits=["parent"],
        n_trials=2,
        repeats=Repeats(key="seed", values=[1, 2]),
        sampler=Sampler(type="grid"),
        gpu_policy="none",
    )
    metric = Metric(extractor=JsonExtractor(type="json", path="r.json", key="loss"))
    original = make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[parent, child], metric=metric
    )
    select = phase_ops._select_phase_winner

    def stop_before_child_winner(experiment, phase, *args, **kwargs):
        """Stop after the child measured both trials and before it writes a winner."""
        if phase.name == "child":
            raise RuntimeError("stopped before child winner")
        return select(experiment, phase, *args, **kwargs)

    with monkeypatch.context() as stopped:
        stopped.setattr(phase_ops, "_select_phase_winner", stop_before_child_winner)
        with pytest.raises(RuntimeError, match="stopped before child winner"):
            run_experiment(original)

    grown_parent = parent.model_copy(update={"n_trials": 2})
    single_child = child.model_copy(update={"n_trials": 1, "repeats": None})
    current = original.model_copy(update={"phases": [grown_parent, single_child]})
    assert run_experiment(current)["child"].effective_overrides == {"x": 0}
    restored = original.model_copy(
        update={"phases": [grown_parent, child], "metric": metric.model_copy(update={"min": 0.5})}
    )

    _prune(current)

    winner = run_experiment(restored)["child"]
    assert winner.effective_overrides == {"x": 1}
    assert winner.metric == pytest.approx(3.15)
    assert winner.repeats is not None and len(winner.repeats["members"]) == 2


@requires_nonroot
def test_confirm_refuses_when_historical_winners_cannot_be_listed(tmp_path: Path) -> None:
    """Prune keeps a historical winner when it loses access to its phase records."""
    experiment = _experiment(tmp_path)
    directory = _directory(_losers(experiment)[0])
    winner_path = _generation_winner_path(experiment, "historical", "retired")
    winner_path.parent.mkdir(parents=True)
    winner_path.write_text(f"trial_dir: p/{directory.name}\n")
    assert directory not in {entry.path for entry in prune_ops.plan_prune(experiment).deletions}

    phases_dir = winner_path.parent.parent
    original_mode = stat.S_IMODE(phases_dir.stat().st_mode)
    phases_dir.chmod(0o000)
    try:
        with pytest.raises(
            prune_ops.PruneRefusedError, match="Cannot list historical winner records"
        ):
            _prune(experiment)
        assert (directory / "ckpt.bin").is_file()
    finally:
        phases_dir.chmod(original_mode)


def test_prune_reads_a_historical_winners_trial_dir_by_the_publication_rule(
    tmp_path: Path,
) -> None:
    """A historical winner record whose ``trial_dir`` is not a ``<phase>/<name>`` reference,
    which publication validation rejects, refuses the prune instead of protecting nothing."""
    experiment = _experiment(tmp_path)
    directory = _directory(_losers(experiment)[0])
    record = _generation_winner_path(experiment, "older", "p")
    record.parent.mkdir(parents=True)
    record.write_text(f"trial_dir: ./{directory.name}\n")

    with pytest.raises(prune_ops.PruneRefusedError, match=r"invalid winner trial_dir '\./trial_"):
        prune_ops.plan_prune(experiment)


def test_an_altered_earlier_publication_names_the_way_out_that_works(tmp_path: Path) -> None:
    """An earlier generation whose winner record was altered refuses with a way out that works
    when it cannot be restored: moving its publication records away, keeping its config
    snapshot, lets a confirmed prune delete the losers that generation ran."""
    run_experiment(_experiment(tmp_path))
    pointer = prune_ops._read_pointer_target(_experiment(tmp_path))
    assert pointer is not None
    earlier = _experiment_dir(_experiment(tmp_path)) / "generations" / pointer.generation_id
    experiment = _experiment(tmp_path, n_trials=5)
    winner = run_experiment(experiment)["p"].trial_number
    (earlier / "phases" / "p" / "winner.yaml").write_text("altered\n")

    with pytest.raises(prune_ops.PruneRefusedError, match="manifest validation failed") as refused:
        _prune(experiment)

    assert refused.value.remediation is not None
    assert (
        f"move summary.yaml, generation.yaml and phases/ out of {earlier}"
        in refused.value.remediation
    )
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("summary.yaml", "generation.yaml", "phases"):
        (earlier / name).rename(moved / name)
    assert {entry.path for entry in _prune(experiment).deletions} == {
        _directory(trial) for trial in _rows(experiment) if trial.number != winner
    }


def test_a_snapshot_the_current_config_model_rejects_refuses_by_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A published config snapshot that no longer validates, such as one holding a key the
    current model dropped, refuses the prune naming the generation and the key."""
    experiment = _experiment(tmp_path)
    generation = run_experiment(experiment)["p"].generation_id
    load = prune_ops.load_experiment_bytes
    monkeypatch.setattr(
        prune_ops,
        "load_experiment_bytes",
        lambda data, **kwargs: load(data, edit=lambda raw: raw.update(retired_key=1), **kwargs),
    )

    with pytest.raises(prune_ops.PruneRefusedError, match="retired_key") as refused:
        prune_ops.plan_prune(experiment)

    assert f"Generation {generation!r} config snapshot" in str(refused.value)


def test_a_pruned_trial_keeps_its_rank_and_rereads_from_its_copies(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After a prune the replay launches nothing and later readings use the copied files.

    A changed JSON key scores the pruned trials from their copies with no launch, and the
    ``required_file`` gate they were measured with keeps its verdict, so a raised ``n_trials``
    retrains no measured cell. A changed artifact gate has no artifact left to test: the dry run
    says how many trials it fails, and the run fails them with the reader's reason. A bound that
    selects a pruned trial refuses with its path.
    """
    ckpt = RequiredFileGate(type="required_file", path="ckpt.bin")
    grid = {
        "gates": [ckpt],
        "search_space": {"x": IntParam(type="int", low=0, high=3)},
        "sampler": Sampler(type="grid", seed=0),
    }
    experiment = _experiment(tmp_path, **grid)
    losers = _losers(experiment)
    winner = run_experiment(experiment)["p"].trial_number

    with patch.object(prune_ops, "directory_launches", wraps=prune_ops.directory_launches) as index:
        plan = _prune(experiment)

    index.assert_called_once()
    assert {entry.path for entry in plan.deletions} == {_directory(trial) for trial in losers}
    assert not any(_directory(trial).exists() for trial in losers)
    assert not (_phase_dir(experiment, "p") / prune_ops.PRUNING_DIR).exists()
    assert run_experiment(experiment)["p"].trial_number == winner
    assert len(_rows(experiment)) == 4

    rekeyed = _experiment(tmp_path, key="aux.double", **grid)
    assert run_experiment(rekeyed)["p"].trial_number == winner
    assert {trial.number: trial.value for trial in _rows(rekeyed)} == {
        trial.number: 2 * float(trial.value or 0) for trial in _rows(experiment)
    }
    with pytest.raises(TrialTargetRefusedError, match="exceeds what the grid allows"):
        run_experiment(_experiment(tmp_path, key="aux.double", **{**grid, "n_trials": 5}))

    sized = ArtifactSizeGate(type="artifact_size", source="file", path="ckpt.bin", min_bytes=1)
    gated = _experiment(tmp_path, **{**grid, "gates": [sized]})
    caplog.set_level(logging.INFO)
    run_experiment(gated, dry_run=True)
    notice = (
        "would re-read 4 kept trials from other reading studies (3 cannot pass artifact_size "
        "ckpt.bin: their trial directories are gone); no kept trial would retrain"
    )
    assert any(line.endswith(notice) for line in plan_lines(caplog))
    run_experiment(gated)
    failed = {
        trial.number: trial.user_attrs[FAILURE_REASON_ATTR]
        for trial in _rows(gated)
        if trial.state == optuna.trial.TrialState.FAIL
    }
    assert set(failed) == {trial.number for trial in losers}
    assert all("is missing: the trial directory is gone" in text for text in failed.values())

    loser = min(losers, key=lambda trial: float(trial.value or 0))
    bounded = experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"min": float(loser.value or 0)})}
    )
    expected = (
        f"would select trial {loser.number}, whose directory {str(_directory(loser))!r} is gone"
    )
    with pytest.raises(TrialEvidenceMissingError, match=re.escape(expected)):
        run_experiment(bounded)


def test_pruned_trial_keeps_a_gate_pass_from_a_later_reading(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A gate verified between training and prune still counts when the metric changes."""
    grid = {
        "search_space": {"x": IntParam(type="int", low=1, high=3)},
        "sampler": Sampler(type="grid", seed=1),
        "allow_partial_grid": True,
        "n_trials": 3,
    }
    original = _experiment(tmp_path, **grid)
    losers = _losers(original)
    checkpoint = ArtifactSizeGate(type="artifact_size", source="file", path="ckpt.bin", min_bytes=1)
    checked = _experiment(tmp_path, gates=[checkpoint], **{**grid, "n_trials": 2})
    run_experiment(checked)
    expected = {row.user_attrs[ATTEMPT_ID_ATTR]: 2 * row.params["x"] for row in _rows(checked)}
    _prune(original)
    assert all(not _directory(trial).exists() for trial in losers)
    (unchecked,) = [row for row in losers if row.user_attrs[ATTEMPT_ID_ATTR] not in expected]
    expected[unchecked.user_attrs[ATTEMPT_ID_ATTR]] = None
    rekeyed = _experiment(tmp_path, key="aux.double", gates=[checkpoint], **grid)
    caplog.set_level(logging.INFO)
    run_experiment(rekeyed, dry_run=True)
    assert any("1 cannot pass artifact_size ckpt.bin" in line for line in plan_lines(caplog))
    run_experiment(rekeyed)
    assert {row.user_attrs[ATTEMPT_ID_ATTR]: row.value for row in _rows(rekeyed)} == expected
    maximize = rekeyed.model_copy(
        update={"metric": rekeyed.metric.model_copy(update={"goal": "maximize"})}
    )
    best = max(losers, key=lambda row: row.params["x"])
    with pytest.raises(TrialEvidenceMissingError, match=re.escape(str(_directory(best)))):
        run_experiment(maximize)
    stricter = checkpoint.model_copy(update={"min_bytes": 2})
    changed = _experiment(tmp_path, key="aux.double", gates=[stricter], **grid)
    run_experiment(changed)
    assert [row.number for row in _rows(changed) if row.value is None] == [
        row.number for row in losers
    ]


def test_pruned_trial_file_gates_use_the_retained_bytes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A changed result retained at prune is checked by both existing and new file gates."""
    from phasesweep.evidence.models import Sha256Gate
    from phasesweep.runtime.files import file_sha256

    limit = ArtifactSizeGate(type="artifact_size", source="file", path="r.json", max_bytes=50)
    experiment = _experiment(tmp_path, n_trials=2, gates=[limit])
    (loser,) = _losers(experiment)
    (winner,) = [row for row in _rows(experiment) if row.number != loser.number]
    expected_digest = file_sha256(_directory(winner) / "r.json")
    result = _directory(loser) / "r.json"
    data = json.loads(result.read_text())
    data["notes"] = "x" * 128
    result.write_text(json.dumps(data))
    size, digest = result.stat().st_size, file_sha256(result)

    _prune(experiment)
    assert not _directory(loser).exists()
    rekeyed = _experiment(
        tmp_path,
        key="aux.double",
        n_trials=2,
        gates=[
            limit,
            RequiredFileGate(type="required_file", path="r.json"),
            Sha256Gate(type="sha256", path="r.json", sha256=expected_digest),
        ],
    )
    caplog.set_level(logging.INFO)
    run_experiment(rekeyed, dry_run=True)
    notice = "would re-read 2 kept trials from other reading studies; no kept trial would retrain"
    assert any(line.endswith(notice) for line in plan_lines(caplog))

    assert run_experiment(rekeyed)["p"].trial_number == winner.number
    (failed,) = [row for row in _rows(rekeyed) if row.state == optuna.trial.TrialState.FAIL]
    assert failed.user_attrs[ATTEMPT_ID_ATTR] == loser.user_attrs[ATTEMPT_ID_ATTR]
    assert failed.user_attrs[FAILURE_REASON_ATTR] == (
        f"evidence gates failed: r.json file size {size} > max 50; "
        f"r.json sha256 {digest} != {expected_digest}"
    )


def test_pruned_trials_reread_gates_on_captured_streams(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A gate added after prune can still measure each attempt's captured stdout and stderr."""
    experiment = _experiment(tmp_path, n_trials=2)
    (loser,) = _losers(experiment)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    assert invoke_cli_boundary(["prune", str(config)], monkeypatch) == 0
    report = " ".join(capsys.readouterr().out.split())
    _prune(experiment)
    assert not _directory(loser).exists()

    gated = _experiment(
        tmp_path,
        n_trials=2,
        gates=[
            ArtifactSizeGate(type="artifact_size", source="file", path="stdout.log", min_bytes=1),
            RequiredFileGate(type="required_file", path="stderr.log"),
        ],
    )
    caplog.set_level(logging.INFO)
    run_experiment(gated, dry_run=True)
    reread = "re-read 2 kept trials from other reading studies"
    assert any(
        line.endswith(f"would {reread}; no kept trial would retrain") for line in plan_lines(caplog)
    )
    run_experiment(gated)
    assert any(
        line.endswith(f"{reread} (0 changed outcome); no kept trial was retrained.")
        for line in caplog.messages
    )
    assert [trial.value for trial in _rows(gated)] == [trial.value for trial in _rows(experiment)]
    assert not _directory(loser).exists()
    assert "stdout.log and stderr.log" in report


def test_prune_preserves_value_paths_from_the_producing_config(tmp_path: Path) -> None:
    """A later reading can still read the producing config's JSON gate and observation."""
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path

        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--x", type=int, required=True)
        args = ap.parse_args()
        args.out.write_text(json.dumps({"loss": args.x, "double": 2 * args.x}))
        (args.out.parent / "earlier.json").write_text(json.dumps({"ok": True, "x": args.x}))
        (args.out.parent / "current.json").write_text(json.dumps({"ok": True}))
        """,
    )
    earlier_gate = JsonEqualsGate(type="json_equals", path="earlier.json", key="ok", value=True)
    observation = Observation(
        name="reported", extractor=JsonExtractor(type="json", path="earlier.json", key="x")
    )
    experiment = _experiment(tmp_path, n_trials=2, gates=[earlier_gate], observe=[observation])
    (loser,) = _losers(experiment)
    attempt = loser.user_attrs[ATTEMPT_ID_ATTR]
    current_gate = JsonEqualsGate(type="json_equals", path="current.json", key="ok", value=True)
    current = _experiment(tmp_path, n_trials=2, gates=[current_gate])
    run_experiment(current)

    plan = _prune(current)

    assert [entry.path for entry in plan.deletions] == [_directory(loser)]
    assert not _directory(loser).exists()
    corrected = _experiment(
        tmp_path, key="double", n_trials=2, gates=[earlier_gate], observe=[observation]
    )
    run_experiment(corrected)

    (reread,) = [
        trial for trial in _rows(corrected) if trial.user_attrs[ATTEMPT_ID_ATTR] == attempt
    ]
    assert reread.state == optuna.trial.TrialState.COMPLETE
    assert reread.value == 2 * loser.params["x"]
    assert reread.user_attrs["observed:reported"] == loser.params["x"]


def test_prune_keeps_a_file_only_another_readings_observation_read(tmp_path: Path) -> None:
    """A file read only by another saved reading's observation is retained, so a later metric reads it."""
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path

        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--x", type=int, required=True)
        args = ap.parse_args()
        args.out.write_text(json.dumps({"loss": args.x, "aux": {"double": 2 * args.x}}))
        (args.out.parent / "eval.json").write_text(json.dumps({"score": -args.x}))
        """,
    )
    grid = {
        "search_space": {"x": IntParam(type="int", low=1, high=2)},
        "sampler": Sampler(type="grid", seed=1),
        "n_trials": 2,
    }
    original = _experiment(tmp_path, **grid)
    (loser,) = _losers(original)
    score = JsonExtractor(type="json", path="eval.json", key="score")
    observed = _experiment(tmp_path, key="aux.double", **grid).model_copy(
        update={"observe": [Observation(name="score", extractor=score)]}
    )
    run_experiment(observed)

    _prune(original)

    assert not _directory(loser).exists()
    scored = original.model_copy(update={"metric": Metric(goal="maximize", extractor=score)})
    run_experiment(scored)
    assert {row.params["x"]: row.value for row in _rows(scored)} == {1: -1.0, 2: -2.0}


def test_prune_keeps_changed_files_measured_only_by_a_sibling(tmp_path: Path) -> None:
    """A corrected sibling metric must still see the loser that would win the new reading."""
    experiment = _experiment(
        tmp_path,
        n_trials=2,
        search_space={"x": IntParam(type="int", low=1, high=2)},
        sampler=Sampler(type="grid", seed=1),
    )
    (loser,) = _losers(experiment)
    for row in _rows(experiment):
        loss = row.params["x"]
        (_directory(row) / "eval.json").write_text(json.dumps({"loss": loss, "corrected": -loss}))
    sibling = experiment.model_copy(
        update={
            "metric": Metric(extractor=JsonExtractor(type="json", path="eval.json", key="loss"))
        }
    )
    assert run_experiment(sibling)["p"].metric == 1
    result = _directory(loser) / "eval.json"
    result.write_text(json.dumps({**json.loads(result.read_text()), "notes": "checked"}))
    _prune(experiment)
    assert not _directory(loser).exists()
    corrected = experiment.model_copy(
        update={
            "metric": Metric(
                extractor=JsonExtractor(type="json", path="eval.json", key="corrected")
            )
        }
    )
    with pytest.raises(
        TrialEvidenceMissingError, match="would select trial .*whose directory .* is gone"
    ):
        run_experiment(corrected)


def test_prune_keeps_an_interrupted_extension_beyond_the_saved_target(tmp_path: Path) -> None:
    """A shorter reading's bounds cannot establish the winner of an interrupted extension."""
    grid = {
        "search_space": {"x": IntParam(type="int", low=1, high=3)},
        "sampler": Sampler(type="grid", seed=1),
        "allow_partial_grid": True,
    }
    short = _experiment(tmp_path, key="aux.double", n_trials=1, **grid)
    assert run_experiment(short)["p"].metric == 2
    original = _experiment(tmp_path, n_trials=3, **grid)
    assert run_experiment(original)["p"].metric == 1
    extended = _experiment(tmp_path, key="aux.double", n_trials=3, **grid)
    extended = extended.model_copy(update={"metric": extended.metric.model_copy(update={"min": 4})})
    with (
        patch.object(InvocationGeneration, "save_winner", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        run_experiment(extended)
    assert len(_rows(extended)) == 3
    assert not _prune(original).deletions
    assert run_experiment(extended)["p"].metric == 4
    assert len(_prune(original).deletions) == 1


def test_prune_keeps_an_interrupted_readings_saved_repeat_winner(tmp_path: Path) -> None:
    """A different goal and reducer leave the interrupted reading's winning group intact."""
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--x", type=int, required=True)
        ap.add_argument("--seed", type=int, required=True)
        args = ap.parse_args()
        losses = [[0, 0, 9], [2, 2, 2], [4, 4, 4]]
        args.out.write_text(json.dumps({"loss": losses[args.x][args.seed]}))
        """,
    )
    grid = {
        "search_space": {"x": IntParam(type="int", low=0, high=2)},
        "sampler": Sampler(type="grid", seed=0),
        "n_trials": 9,
        "storage": "auto",
        "gpu_policy": "none",
    }
    original = _experiment(
        tmp_path, repeats=Repeats(key="seed", values=[0, 1, 2], reduce="median"), **grid
    )
    current = _experiment(
        tmp_path, repeats=Repeats(key="seed", values=[0, 1, 2], reduce="mean"), **grid
    )
    current = current.model_copy(
        update={"metric": current.metric.model_copy(update={"goal": "maximize"})}
    )

    with (
        patch.object(InvocationGeneration, "save_winner", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        run_experiment(original)
    rows = _rows(original)
    assert len(rows) == 9
    assert all(row.state == optuna.trial.TrialState.COMPLETE for row in rows)

    # The original median chooses x=0, its mean would choose x=1, and the current mean chooses x=2.
    _prune(current)
    assert all(_directory(row).is_dir() == (row.params["x"] != 1) for row in rows)
    assert run_experiment(original)["p"].metric == 0


@pytest.mark.parametrize("change", ["goal", "add-constraint", "remove-constraint"])
def test_prune_preserves_the_winner_of_an_interrupted_reading(tmp_path: Path, change: str) -> None:
    """Pruning with the original config cannot delete a different reading's selected trial."""
    original = _experiment(
        tmp_path,
        n_trials=3,
        search_space={"x": IntParam(type="int", low=1, high=3)},
        sampler=Sampler(type="grid", seed=1),
    )
    limit = Constraint(
        name="size", min=3, extractor=JsonExtractor(type="json", path="r.json", key="aux.double")
    )
    changed = original.model_copy(update={"constraints": [limit]})
    if change == "goal":
        changed = original.model_copy(
            update={"metric": original.metric.model_copy(update={"goal": "maximize"})}
        )
        original = original.model_copy(
            update={"metric": original.metric.model_copy(update={"max": 2})}
        )
    elif change == "remove-constraint":
        original, changed = changed, original
    first = run_experiment(original)["p"]
    with (
        patch.object(InvocationGeneration, "save_winner", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        run_experiment(changed)

    expected = {"goal": 3, "add-constraint": 2, "remove-constraint": 1}[change]
    selected = next(row for row in _rows(changed) if row.value == expected)
    assert first.metric != expected
    plan = _prune(original)
    assert not plan.deletions
    assert any(
        entry.path == _directory(selected)
        and entry.kept == "an interrupted reading has no saved bounds"
        for entry in plan.phases[0].entries
    )
    assert _directory(selected).is_dir()
    assert run_experiment(changed)["p"].metric == expected
    assert len(_prune(original).deletions) == 1


@pytest.mark.parametrize(
    "extractor",
    [
        JsonExtractor(type="json", path="other.json", key="loss"),
        LogRegexExtractor(type="log_regex", file="other.log", pattern=r"loss=(?P<value>\S+)"),
    ],
    ids=["json", "log"],
)
def test_a_pruned_trial_names_the_prune_when_a_new_value_file_was_not_kept(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, extractor: JsonExtractor | LogRegexExtractor
) -> None:
    """A metric moved to a file no earlier reading read fails a pruned trial for that reason.

    The dry run counts those trials before anything is read. The trainer did write the file,
    so the reason names the missing directory and what prune keeps, and the winner, whose
    directory stays, is still scored.
    """
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=int, default=0)
        args, _ = ap.parse_known_args()
        out = Path(args.out)
        out.write_text(json.dumps({"loss": float(args.x)}))
        (out.parent / "other.json").write_text(json.dumps({"loss": float(args.x)}))
        (out.parent / "other.log").write_text(f"loss={float(args.x)}\\n")
        """,
    )
    grid = {
        "search_space": {"x": IntParam(type="int", low=0, high=2)},
        "sampler": Sampler(type="grid", seed=0),
        "n_trials": 3,
    }
    experiment = _experiment(tmp_path, **grid)
    winner = run_experiment(experiment)["p"].trial_number
    losers = {trial.number for trial in _losers(experiment)}
    assert len(_prune(experiment).deletions) == 2
    moved = experiment.model_copy(update={"metric": Metric(extractor=extractor)})
    name = extractor.path if isinstance(extractor, JsonExtractor) else extractor.file
    caplog.set_level(logging.INFO)
    run_experiment(moved, dry_run=True)
    notice = (
        f"would re-read 3 kept trials from other reading studies (2 cannot read {name}: "
        "their trial directories are gone and prune kept no copy); no kept trial would retrain"
    )
    assert any(line.endswith(notice) for line in plan_lines(caplog))

    assert run_experiment(moved)["p"].trial_number == winner

    failed = {
        trial.number: str(trial.user_attrs[FAILURE_REASON_ATTR])
        for trial in _rows(moved)
        if trial.state == optuna.trial.TrialState.FAIL
    }
    assert set(failed) == losers
    for reason in failed.values():
        assert "the trial directory is gone" in reason
        assert "the trainer must write" not in reason


def test_a_dry_run_counts_pruned_trials_whose_envelope_constraint_file_was_not_kept(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A constraint envelope at its own path is read from the trial directory, unlike the objective's.

    Prune kept no copy of a file no earlier reading read, so the dry run counts the pruned
    trials that cannot read it, as it does for a JSON file.
    """
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from phasesweep import report_objective
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", required=True)
        ap.add_argument("--x", type=int, default=0)
        args, _ = ap.parse_known_args()
        path = report_objective(
            float(args.x), name="loss", split="test", policy="final", checkpoint="last", step=1
        )
        envelope = json.loads(path.read_text())
        envelope["objective"]["value"] = 10.0 * args.x
        path.with_name("constraint.json").write_text(json.dumps(envelope))
        """,
    )
    envelope = JsonEnvelopeExtractor(
        type="json_envelope",
        path="result.json",
        objective_name="loss",
        split="test",
        policy="final",
    )
    grid = {
        "search_space": {"x": IntParam(type="int", low=0, high=2)},
        "sampler": Sampler(type="grid", seed=0),
        "n_trials": 3,
    }
    experiment = _experiment(tmp_path, **grid).model_copy(
        update={"metric": Metric(extractor=envelope)}
    )
    run_experiment(experiment)
    assert len(_prune(experiment).deletions) == 2
    limit = Constraint(
        name="size", max=100, extractor=envelope.model_copy(update={"path": "constraint.json"})
    )
    constrained = experiment.model_copy(update={"constraints": [limit]})
    caplog.set_level(logging.INFO)
    run_experiment(constrained, dry_run=True)
    notice = (
        "would re-read 3 kept trials from other reading studies (2 cannot read constraint.json: "
        "their trial directories are gone and prune kept no copy); no kept trial would retrain"
    )
    assert any(line.endswith(notice) for line in plan_lines(caplog))


def test_prune_refuses_a_changed_reading_until_a_run_rereads_its_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recorded scores of another reading cannot say which trial a changed reading selects.

    The edited metric reverses the ranking, so prune and its preview refuse, deleting nothing,
    until a run re-reads the trials; then prune keeps the trial that run selected. With
    ``execution.cwd`` unset, prune started outside the trainer's directory judges the studies
    in the directory they record and refuses alike.
    """
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path

        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--x", type=int, required=True)
        args = ap.parse_args()
        args.out.write_text(json.dumps({"loss": args.x, "corrected": -args.x}))
        """,
    )
    grid = {
        "search_space": {"x": IntParam(type="int", low=1, high=3)},
        "sampler": Sampler(type="grid", seed=1),
        "n_trials": 3,
    }
    original = _experiment(tmp_path, **grid)
    assert run_experiment(original)["p"].metric == 1
    directories = {row.params["x"]: _directory(row) for row in _rows(original)}
    edited = _experiment(tmp_path, key="corrected", **grid)

    refusal = (
        "The reading settings of phase 'p' changed since 3 finished trials were scored "
        '(metric.extractor.key: "loss" -> "corrected"), so prune cannot tell which trial the '
        "next run selects."
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with monkeypatch.context() as started:
        started.chdir(elsewhere)
        for attempt in (prune_ops.plan_prune, _prune):
            with pytest.raises(prune_ops.PruneReadingChangedError) as refused:
                attempt(edited)
            assert str(refused.value) == refusal
    # The run in progress may be the one that re-reads them, so the preview waits for it.
    with _experiment_lock(edited), pytest.raises(prune_ops.PruneRefusedError) as waiting:
        prune_ops.plan_prune(edited, active=True)
    assert str(waiting.value) == refusal
    assert waiting.value.action is OperatorAction.RETRY
    assert waiting.value.remediation == "Run prune again once the active run ends."
    assert all(directory.is_dir() for directory in directories.values())

    assert run_experiment(edited)["p"].metric == -3
    plan = _prune(edited)
    assert [entry.path for entry in plan.deletions] == [directories[2]]
    assert directories[3].is_dir()
    assert run_experiment(edited)["p"].metric == -3


def test_prune_refuses_a_changed_reading_beside_a_changed_tmpdir(tmp_path: Path) -> None:
    """``TMPDIR`` is a pass-through name even when ``env`` sets it, so a new value beside a changed reading still leaves the trials to the run that re-reads them."""
    grid = {
        "search_space": {"x": IntParam(type="int", low=1, high=3)},
        "sampler": Sampler(type="grid", seed=1),
        "n_trials": 3,
    }
    run_experiment(_experiment(tmp_path, env={"TMPDIR": str(tmp_path)}, **grid))
    edited = _experiment(tmp_path, key="aux.double", env={"TMPDIR": str(tmp_path / "runs")}, **grid)

    with pytest.raises(prune_ops.PruneReadingChangedError, match="3 finished trials were scored"):
        prune_ops.plan_prune(edited)


def test_prune_keeps_the_winner_of_a_shorter_carried_reading(tmp_path: Path) -> None:
    """Prune protects the next winner when a new goal carries only the first two grid cells."""
    original = _experiment(
        tmp_path,
        storage="auto",
        n_trials=3,
        sampler=Sampler(type="grid", seed=5),
        search_space={"x": IntParam(type="int", low=1, high=3)},
        allow_partial_grid=True,
    )
    assert run_experiment(original)["p"].metric == 1
    rows = _rows(original)
    assert [row.value for row in rows] == [1, 2, 3]
    edited = original.model_copy(
        update={
            "phases": [original.phases[0].model_copy(update={"n_trials": 2})],
            "metric": original.metric.model_copy(update={"goal": "maximize"}),
        }
    )
    next_winner_dir = _directory(rows[1])

    _prune(edited)

    assert next_winner_dir.is_dir()
    assert run_experiment(edited)["p"].metric == 2


def test_prune_names_the_extractor_of_the_trials_that_need_rereading(tmp_path: Path) -> None:
    """A newer study supplying one carried score cannot explain the other two re-reads."""
    grid = {
        "storage": "auto",
        "search_space": {"x": IntParam(type="int", low=1, high=3)},
        "sampler": Sampler(type="grid", seed=5),
        "allow_partial_grid": True,
    }
    run_experiment(_experiment(tmp_path, n_trials=3, **grid))
    run_experiment(_experiment(tmp_path, key="aux.double", n_trials=1, **grid))
    edited = _experiment(tmp_path, key="aux.double", n_trials=3, **grid)
    edited = edited.model_copy(
        update={"metric": edited.metric.model_copy(update={"goal": "maximize"})}
    )

    with pytest.raises(prune_ops.PruneReadingChangedError) as refused:
        prune_ops.plan_prune(edited)
    assert '2 finished trials were scored (metric.extractor.key: "loss" -> "aux.double")' in str(
        refused.value
    )


@pytest.mark.parametrize("top_up", [True, False], ids=["parent-only top-up", "complete sweep"])
def test_prune_refuses_while_the_next_parent_winner_chooses_the_child_study(
    tmp_path: Path, top_up: bool
) -> None:
    """A child study that depends on the parent winner the next run selects is not judged by prune.

    The corrected goal makes the next run select the parent's other trial. After a parent-only
    top-up that is the earlier winner, whose child study a new gate re-reads; after a complete
    sweep the child trains anew. Prune and its preview refuse either way, naming the parent and
    deleting nothing, and after the run they name, prune keeps that run's winner.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path)
        ap.add_argument("--x", type=int)
        ap.add_argument("--y", type=int, default=0)
        args = ap.parse_args()
        args.out.write_text(json.dumps({"loss": args.x + args.y}))
        (args.out.parent / "ckpt.bin").write_bytes(b"w")
        """,
    )
    parent = Phase(
        name="parent",
        n_trials=2,
        allow_partial_grid=True,
        gpu_policy="none",
        sampler=Sampler(type="grid", seed=1),
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )
    child = Phase(
        name="child",
        inherits=["parent"],
        n_trials=3,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"y": IntParam(type="int", low=0, high=2)},
    )
    metric = Metric(
        goal="maximize", extractor=JsonExtractor(type="json", path="r.json", key="loss")
    )
    first = parent.model_copy(update={"n_trials": 1}) if top_up else parent
    original = make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[first, child], metric=metric
    )
    assert run_experiment(original)["parent"].effective_overrides == {"x": 0 if top_up else 1}
    if top_up:
        parent_only = original.model_copy(update={"phases": [parent]})
        assert run_experiment(parent_only)["parent"].effective_overrides == {"x": 1}
    gated = child.model_copy(
        update={"gates": [RequiredFileGate(type="required_file", path="ckpt.bin")]}
    )
    corrected = original.model_copy(
        update={"phases": [parent, gated], "metric": metric.model_copy(update={"goal": "minimize"})}
    )
    directories = sorted(_experiment_dir(corrected).glob("*/trial_*"))
    assert len(directories) == 5

    for attempt in (prune_ops.plan_prune, _prune):
        with pytest.raises(prune_ops.PruneReadingChangedError) as refused:
            attempt(corrected)
        assert str(refused.value) == (
            "The next run selects a winner for 'parent' first, and that decides which study of "
            "phase 'child' it reads, so prune cannot tell which trial directories that phase needs."
        )
        assert refused.value.remediation == "Run this config first, then prune."
    assert sorted(_experiment_dir(corrected).glob("*/trial_*")) == directories

    assert run_experiment(corrected)["child"].metric == 0
    _prune(corrected)
    assert run_experiment(corrected)["child"].metric == 0


@pytest.mark.parametrize("busy", [False, True], ids=["idle", "during a run"])
def test_prune_refuses_until_a_run_reads_a_killed_runners_finished_trials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    busy: bool,
) -> None:
    """A trainer that finished after its runner was killed holds a score only the next run reads.

    The runner is killed while trial 0 trains and after trials 1 and 2 complete; trial 0 and
    trial 3 finish afterwards. A corrected goal and a new checkpoint gate make the next run
    re-read every trial and select trial 1. Prune and its preview refuse, as the dry run does,
    naming the phase and deleting nothing, and after the run they name prune keeps its winner.
    While another operation holds the lock, the preview says that operation has yet to read the
    result and exits 75 to be run again, instead of naming a run that would be refused.
    """
    release, later = tmp_path / "release", tmp_path / "later"
    write_trainer(
        tmp_path / "trainer.py",
        f"""
        import argparse, json, os, time
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--x", type=int, required=True)
        args = ap.parse_args()
        trial = int(os.environ["PHASESWEEP_TRIAL_ID"])
        if trial == 3:
            Path({str(later)!r}).touch()
        while trial in (0, 3) and not Path({str(release)!r}).exists():
            time.sleep(0.02)
        args.out.write_text(json.dumps({{"loss": [4.0, 1.0, 2.0, 3.0][trial]}}))
        (args.out.parent / "ckpt.bin").write_bytes(b"w")
        """,
    )
    grid = _experiment(
        tmp_path,
        n_trials=4,
        n_jobs=2,
        gpu_policy="none",
        allow_no_gpu_isolation=True,
        search_space={"x": IntParam(type="int", low=0, high=3)},
        sampler=Sampler(type="grid", seed=0),
    )
    original = grid.model_copy(
        update={"metric": grid.metric.model_copy(update={"goal": "maximize"})}
    )
    with runner_once(write_experiment_config(tmp_path / "experiment.yaml", original), later):
        pass  # killed: each guardian, in a session of its own, still records its trainer's exit
    release.touch()
    rows = _rows(original)
    assert [row.state.name for row in rows] == ["RUNNING", "COMPLETE", "COMPLETE", "RUNNING"]
    for row in (rows[0], rows[3]):
        attempt_dir = _trial_attempt_dir(row, _experiment_dir(original))
        assert attempt_dir is not None
        deadline = time.monotonic() + 15
        while (
            lifecycle := read_attempt_lifecycle(
                attempt_dir, expected_attempt_id=str(row.user_attrs[ATTEMPT_ID_ATTR])
            )
        ) is None or lifecycle.state != "exited":
            assert time.monotonic() < deadline, "the guardian never recorded the exit"
            time.sleep(0.05)
    gated = original.phases[0].model_copy(
        update={"gates": [RequiredFileGate(type="required_file", path="ckpt.bin")]}
    )
    corrected = original.model_copy(update={"phases": [gated], "metric": grid.metric})
    directories = sorted(_experiment_dir(corrected).glob("p/trial_*"))
    assert len(directories) == 4

    with pytest.raises(PhaseSweepError, match="completed trainer evidence awaiting recovery"):
        run_experiment(corrected, dry_run=True)
    for attempt in (prune_ops.plan_prune, _prune):
        with pytest.raises(prune_ops.PruneReadingChangedError) as refused:
            attempt(corrected)
        assert str(refused.value) == (
            "Phase 'p' has a trial whose training finished and whose result no run has read "
            "yet, so prune cannot tell which trial the next run selects."
        )
        assert refused.value.remediation == "Run this config first, then prune."
    config = write_experiment_config(tmp_path / "corrected.yaml", corrected)
    with _experiment_lock(corrected) if busy else contextlib.nullcontext():
        assert invoke_cli_boundary(["prune", str(config)], monkeypatch) == (75 if busy else 1)
    reported = capsys.readouterr().err.splitlines()
    if busy:
        assert reported[-2:] == [
            "phasesweep: Phase 'p' has a trial whose training finished and whose result the "
            "active operation has not read yet, so prune cannot tell which trial the next run "
            "selects.",
            "fix: Run prune again once the active run has recorded that trial's result, which "
            "`phasesweep status --trials` with the same config shows.",
        ]
    else:
        assert reported[-2:] == [
            "fix: Run this config first, then prune.",
            f"phasesweep run {config}",
        ]
    assert sorted(_experiment_dir(corrected).glob("p/trial_*")) == directories

    assert run_experiment(corrected)["p"].trial_number == 1
    assert _directory(rows[1]) not in {entry.path for entry in _prune(corrected).deletions}
    assert run_experiment(corrected)["p"].metric == 1


def test_prune_refuses_while_the_next_run_rereads_a_trial_after_a_launch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A trial the next run re-reads between launches holds a score only that run reads.

    The first run maximizes by mistake. A corrected goal with a new checkpoint gate re-reads
    only the first grid cell, ``x=2``. A value appended to the grid then takes the next draw
    position, so the next run launches ``x=3`` first and re-reads ``x=1``, the winner under the
    corrected goal, after it. Prune and its preview refuse, deleting nothing, as they do for a
    re-read before any launch, and the dry run names that re-read. After the run, prune keeps
    the winner a run without the prune selects.
    """
    two = {"x": IntParam(type="int", low=1, high=2)}
    grid = {
        "sampler": Sampler(type="grid", seed=6),
        "gates": [RequiredFileGate(type="required_file", path="ckpt.bin")],
    }
    measured = _experiment(tmp_path, n_trials=2, search_space=two, sampler=grid["sampler"])
    original = measured.model_copy(
        update={"metric": measured.metric.model_copy(update={"goal": "maximize"})}
    )
    assert run_experiment(original)["p"].metric == 2
    directories = {row.params["x"]: _directory(row) for row in _rows(original)}
    corrected = _experiment(tmp_path, n_trials=1, allow_partial_grid=True, search_space=two, **grid)
    assert run_experiment(corrected)["p"].metric == 2
    grown = _experiment(
        tmp_path, n_trials=3, search_space={"x": IntParam(type="int", low=1, high=3)}, **grid
    )

    refusal = (
        "The reading settings of phase 'p' changed since 1 finished trial was scored (gates: "
        '[] -> [{"path":"ckpt.bin","type":"required_file"}]), so prune cannot tell which trial '
        "the next run selects."
    )
    for attempt in (prune_ops.plan_prune, _prune):
        with pytest.raises(prune_ops.PruneReadingChangedError) as refused:
            attempt(grown)
        assert str(refused.value) == refusal
        assert refused.value.remediation == (
            "Run this config first, which re-reads them without retraining, then prune."
        )
    with _experiment_lock(grown), pytest.raises(prune_ops.PruneRefusedError) as waiting:
        prune_ops.plan_prune(grown, active=True)
    assert str(waiting.value) == refusal
    assert waiting.value.remediation == "Run prune again once the active run ends."
    assert all(directory.is_dir() for directory in directories.values())
    caplog.set_level(logging.INFO)
    run_experiment(grown, dry_run=True)
    notice = "would re-read 1 kept trial from other reading studies; no kept trial would retrain"
    assert any(line.endswith(notice) for line in plan_lines(caplog))

    assert run_experiment(grown)["p"].metric == 1
    assert directories[1] not in {entry.path for entry in _prune(grown).deletions}
    assert run_experiment(grown)["p"].metric == 1


def test_prune_keeps_a_trial_the_next_run_carries_after_a_launch(tmp_path: Path) -> None:
    """A recorded score the next run carries between launches can win, so prune keeps its directory.

    The first run maximizes by mistake. A goal-only correction carries the first grid cell,
    ``x=3``, as recorded. A value appended to a partial grid then takes the next draw position,
    so the next run launches ``x=4`` first and carries ``x=2`` after it, while ``x=1``, the
    winner of the first study under the corrected goal, falls past the target. ``x=2`` wins
    that run, so prune keeps its directory and the run publishes it.
    """
    three = {"x": IntParam(type="int", low=1, high=3)}
    grid = {"sampler": Sampler(type="grid", seed=8), "allow_partial_grid": True}
    measured = _experiment(tmp_path, n_trials=3, search_space=three, **grid)
    original = measured.model_copy(
        update={"metric": measured.metric.model_copy(update={"goal": "maximize"})}
    )
    assert run_experiment(original)["p"].metric == 3
    directories = {row.params["x"]: _directory(row) for row in _rows(original)}
    assert (
        run_experiment(_experiment(tmp_path, n_trials=1, search_space=three, **grid))["p"].metric
        == 3
    )
    grown = _experiment(
        tmp_path, n_trials=3, search_space={"x": IntParam(type="int", low=1, high=4)}, **grid
    )

    assert directories[2] not in {entry.path for entry in _prune(grown).deletions}
    assert directories[2].is_dir()
    assert run_experiment(grown)["p"].metric == 2
    assert [row.params["x"] for row in _rows(grown)] == [3, 4, 2]


@pytest.mark.parametrize(
    ("seed", "order"),
    [(2, [3, 2, 4, 1]), (32, [3, 4, 2, 5, 1])],
    ids=["carried-before-the-first-launch", "carried-between-launches"],
)
def test_prune_keeps_a_carried_trial_the_next_run_selects_before_a_later_carry(
    tmp_path: Path, seed: int, order: list[int]
) -> None:
    """A carried trial that leads one of the next run's selection checks keeps its directory.

    After a mistaken maximize and a goal-only fix carrying ``x=3``, the next run over a grown
    grid carries ``x=2`` before its first launch, or between launches, and checks its directory
    there before ``x=1``, carried later, wins. Prune keeps ``x=2``; the run publishes ``x=1``.
    """
    three = {"x": IntParam(type="int", low=1, high=3)}
    grid = {"sampler": Sampler(type="grid", seed=seed), "allow_partial_grid": True}
    measured = _experiment(tmp_path, n_trials=3, search_space=three, **grid)
    original = measured.model_copy(
        update={"metric": measured.metric.model_copy(update={"goal": "maximize"})}
    )
    assert run_experiment(original)["p"].metric == 3
    directories = {row.params["x"]: _directory(row) for row in _rows(original)}
    corrected = _experiment(tmp_path, n_trials=1, search_space=three, **grid)
    assert run_experiment(corrected)["p"].metric == 3
    space = {"x": IntParam(type="int", low=1, high=len(order))}
    grown = _experiment(tmp_path, n_trials=len(order), search_space=space, **grid)

    kept = {entry.path: entry.kept for entry in _prune(grown).phases[0].entries}
    assert kept[directories[2]] == "leads part-way through carrying recorded trials"
    assert run_experiment(grown)["p"].metric == 1
    assert [row.params["x"] for row in _rows(grown)] == order


def test_prune_refuses_while_failed_launches_decide_which_trials_the_next_run_carries(
    tmp_path: Path,
) -> None:
    """A kept failure that ends a streak of failed launches stops the run before later carries.

    The first run maximizes by mistake, and ``x=0`` fails. A goal-only correction carries the
    first grid cell, ``x=3``. With the grid grown, the next run launches four new values, takes
    the kept failure, launches ``x=8`` and carries ``x=2``, its winner. Had those four launches
    failed, the kept failure would have tripped the default ``max_consecutive_failures`` of 5
    before ``x=2``, so prune and its preview refuse, deleting nothing, and after the run prune
    keeps its winner.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--x", type=int, required=True)
        args = ap.parse_args()
        if args.x == 0:
            raise SystemExit(1)
        args.out.write_text(json.dumps({"loss": float(args.x)}))
        """,
    )

    def config(goal: str, n_trials: int, high: int) -> Experiment:
        """Build the phase over ``x`` in ``0..high``, with ``loss`` read under ``goal``."""
        return make_experiment(
            persistent=tmp_path,
            trainer=trainer,
            metric=Metric(
                goal=goal, extractor=JsonExtractor(type="json", path="r.json", key="loss")
            ),
            n_trials=n_trials,
            allow_partial_grid=True,
            sampler=Sampler(type="grid", seed=85),
            search_space={"x": IntParam(type="int", low=0, high=high)},
        )

    original = config("maximize", 4, 3)
    assert run_experiment(original)["p"].metric == 3
    directories = {row.params["x"]: _directory(row) for row in _rows(original)}
    assert run_experiment(config("minimize", 1, 3))["p"].metric == 3
    grown = config("minimize", 8, 8)

    for attempt in (prune_ops.plan_prune, _prune):
        with pytest.raises(prune_ops.PruneReadingChangedError) as refused:
            attempt(grown)
        assert str(refused.value) == (
            "Phase 'p' carries some finished trials only if its new trials do not first trip "
            "max_consecutive_failures, so prune cannot tell which trial the next run selects."
        )
        assert refused.value.remediation == "Run this config first, then prune."
    assert all(directory.is_dir() for directory in directories.values())

    assert run_experiment(grown)["p"].metric == 2
    assert directories[2] not in {entry.path for entry in _prune(grown).deletions}
    assert run_experiment(grown)["p"].metric == 2


def test_prune_preserves_json_gate_inputs_from_an_unpublished_reading(tmp_path: Path) -> None:
    """A later metric correction can select a pruned trial that passed a sibling's JSON gate."""
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--x", type=int, required=True)
        args = parser.parse_args()
        args.out.write_text(json.dumps({"loss": args.x, "corrected": -args.x}))
        (args.out.parent / "eligible.json").write_text(json.dumps({"ok": args.x != 2}))
        """,
    )
    grid = {
        "search_space": {"x": IntParam(type="int", low=1, high=3)},
        "sampler": Sampler(type="grid", seed=1),
        "allow_partial_grid": True,
    }
    original = _experiment(tmp_path, n_trials=3, **grid)
    run_experiment(original)
    loser = next(row for row in _rows(original) if row.params["x"] == 3)
    gate = JsonEqualsGate(type="json_equals", path="eligible.json", key="ok", value=True)
    checked = _experiment(tmp_path, n_trials=2, gates=[gate], **grid)
    with (
        patch("phasesweep.engine.generation._publish_generation", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        run_experiment(checked)
    assert {row.params["x"]: row.value for row in _rows(checked)} == {1: 1.0, 3: 3.0}

    plan = _prune(original)
    assert _directory(loser) in {entry.path for entry in plan.deletions}
    assert not _directory(loser).exists()

    corrected = _experiment(tmp_path, key="corrected", n_trials=3, gates=[gate], **grid)
    with pytest.raises(TrialEvidenceMissingError, match=re.escape(str(_directory(loser)))):
        run_experiment(corrected)
    assert {row.params["x"]: row.value for row in _rows(corrected)} == {1: -1.0, 2: None, 3: -3.0}


@pytest.mark.parametrize("relocated", [False, True])
def test_prune_keeps_the_directories_a_winners_checkpoint_link_reaches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    relocated: bool,
) -> None:
    """A loser a kept link points into is kept, and so is the loser a link of the kept loser
    points into; the report names each link, and the remaining loser is deleted."""
    experiment = _experiment(tmp_path)
    linked, chained, deleted = _losers(experiment)
    (winner,) = [
        row
        for row in _rows(experiment)
        if row.number not in {linked.number, chained.number, deleted.number}
    ]
    checkpoint = _directory(winner) / "ckpt.bin"
    checkpoint.unlink()
    if relocated:
        checkpoint.symlink_to(_directory(linked) / "ckpt.bin")
        target = _directory(winner).rename(tmp_path / "ssd")
        _directory(winner).symlink_to(target, target_is_directory=True)
    else:
        checkpoint.symlink_to(Path("..") / _directory(linked).name / "ckpt.bin")
    (_directory(linked) / "base.bin").symlink_to(Path("..") / _directory(chained).name / "ckpt.bin")
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    capsys.readouterr()

    assert invoke_cli_boundary(["prune", str(config)], monkeypatch) == 0
    report = " ".join(capsys.readouterr().out.split())
    assert "p: delete 1 of 4 trial directories" in report
    assert f"p/{_directory(winner).name}/ckpt.bin links into it" in report

    plan = _prune(experiment)

    kept = {entry.path: entry.kept for entry in plan.phases[0].entries}
    assert kept[_directory(linked)] == f"p/{_directory(winner).name}/ckpt.bin links into it"
    assert kept[_directory(chained)] == f"p/{_directory(linked).name}/base.bin links into it"
    assert [entry.path for entry in plan.deletions] == [_directory(deleted)]
    assert not _directory(deleted).exists()
    assert (_directory(winner) / "ckpt.bin").read_bytes() == b"w" * 8192


@pytest.mark.parametrize("partial", [False, True], ids=["published", "downstream-failed"])
def test_prune_keeps_files_measured_through_a_symlinked_gate_directory(
    tmp_path: Path, partial: bool
) -> None:
    """A winner's gate protects linked files even when a downstream failure stops publication."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        from pathlib import Path
        trial = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        if trial.parent.name == "q":
            raise SystemExit(1)
        number = int(os.environ["PHASESWEEP_TRIAL_ID"])
        checkpoint = trial / "checkpoint"
        if number == 0:
            checkpoint.mkdir()
            (checkpoint / "weights").write_bytes(b"model")
        else:
            shared = Path(__file__).parent / "shared"
            shared.mkdir()
            weights = next(trial.parent.glob("trial_00000__*/checkpoint/weights"))
            (shared / "weights").symlink_to(weights)
            checkpoint.symlink_to(shared, target_is_directory=True)
        print(f"x={1 - number}")
        """,
    )
    gate = ArtifactSizeGate(
        type="artifact_size", path="checkpoint", source="directory", min_bytes=5
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, gates=[] if partial else [gate]
    )
    assert run_experiment(experiment)["p"].trial_number == 1
    loser, winner = [_directory(row) for row in _rows(experiment)]
    if partial:
        p = experiment.phases[0].model_copy(update={"gates": [gate]})
        q = experiment.phases[0].model_copy(update={"name": "q", "max_consecutive_failures": 1})
        checked = experiment.model_copy(update={"phases": [p, q]})
        with pytest.raises(PhaseTrialsFailedError):
            run_experiment(checked)
        assert [row.value for row in _rows(checked)] == [1.0, 0.0]

    plan = _prune(experiment)

    kept = {entry.path: entry.kept for entry in plan.phases[0].entries}
    assert kept[loser] == f"{tmp_path / 'shared' / 'weights'} links into it"
    assert (winner / "checkpoint" / "weights").read_bytes() == b"model"


@pytest.mark.parametrize(
    ("relocate", "shared"), [("none", False), ("phase", False), ("phase", True), ("trial", False)]
)
def test_prune_keeps_the_target_of_a_link_from_a_removed_phase_that_never_published(
    tmp_path: Path, relocate: str, shared: bool
) -> None:
    """A removed phase's checkpoint links still protect their targets after relocation."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os, signal
        from pathlib import Path
        trial_dir = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
        number = int(os.environ["PHASESWEEP_TRIAL_ID"])
        if trial_dir.parent.name == "p":
            (trial_dir / "weights").write_bytes(b"model")
        elif number == 0:
            source = next((trial_dir.parent.parent / "p").glob("trial_00000__*/weights"))
            shared = Path(__file__).parent / "shared"
            if shared.is_dir():
                (shared / "weights").symlink_to(source)
                (trial_dir / "checkpoint").symlink_to(shared, target_is_directory=True)
            else:
                (trial_dir / "checkpoint").symlink_to(source)
        else:
            os.kill(os.getpid(), signal.SIGKILL)
        print("x=" + str(1 - number))
        """,
    )
    p = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )
    q = p.model_copy(update={"name": "q", "max_consecutive_failures": 1})
    if shared:
        (tmp_path / "shared").mkdir()
        gate = ArtifactSizeGate(
            type="artifact_size", path="checkpoint", source="directory", min_bytes=5
        )
        q = q.model_copy(update={"gates": [gate]})
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[p, q])
    with pytest.raises(PhaseSweepError):
        run_experiment(experiment)
    phase_dir = _phase_dir(experiment, q.name)
    checkpoint = next(phase_dir.glob("trial_00000__*/checkpoint"))
    if relocate != "none":
        original = phase_dir if relocate == "phase" else checkpoint.parent
        relocated = original.rename(tmp_path / "relocated")
        original.symlink_to(relocated, target_is_directory=True)
    weights = checkpoint / "weights" if shared else checkpoint
    assert weights.read_bytes() == b"model"

    plan = _prune(experiment.model_copy(update={"phases": [p]}))

    kept = {entry.path: entry.kept for entry in plan.phases[0].entries}
    link = (
        tmp_path / "shared" / "weights"
        if shared
        else Path("q") / checkpoint.parent.name / "checkpoint"
    )
    assert kept[weights.resolve().parent] == f"{link} links into it"
    assert plan.deletions == []
    assert weights.read_bytes() == b"model"


def test_confirm_refuses_while_another_holder_has_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--confirm exits 75 and deletes nothing while a run holds the lock; the report says so."""
    experiment = _experiment(tmp_path)
    _losers(experiment)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    before = tree_snapshot(tmp_path / "runs")
    capsys.readouterr()

    with _experiment_lock(experiment):
        assert invoke_cli_boundary(["prune", str(config), "--confirm"], monkeypatch) == 75
        refusal = capsys.readouterr().err
        assert invoke_cli_boundary(["prune", str(config)], monkeypatch) == 0
        report = capsys.readouterr().out

    assert "Another phasesweep process holds the lock" in refusal
    assert "--confirm is refused until it stops" in " ".join(report.split())
    assert tree_changes(before, tree_snapshot(tmp_path / "runs")) == {}


def test_prune_never_lists_or_deletes_the_experiment_lock(tmp_path: Path) -> None:
    """The lock file in the artifact root is neither a deletion nor counted, and survives a confirmed prune."""
    experiment = _experiment(tmp_path)
    losers = _losers(experiment)
    lock = _experiment_dir(experiment) / EXPERIMENT_LOCK_FILENAME
    assert lock.is_file()

    plan = _prune(experiment)

    assert {entry.path for entry in plan.deletions} == {_directory(trial) for trial in losers}
    assert all(lock not in (entry.path, *entry.path.parents) for entry in plan.phases[0].entries)
    assert lock.is_file()


def test_the_size_counts_a_hard_linked_file_once(tmp_path: Path) -> None:
    """A checkpoint hard-linked under a second name in the same directory frees its blocks once."""
    directory = tmp_path / "trial"
    directory.mkdir()
    (directory / "step_100.ckpt").write_bytes(b"w" * 65536)
    (directory / "last.ckpt").hardlink_to(directory / "step_100.ckpt")

    assert prune_ops._tree_size(directory) == 512 * (
        directory.lstat().st_blocks + (directory / "step_100.ckpt").lstat().st_blocks
    )


def test_a_prune_stopped_after_its_rename_reads_as_pruned_and_the_next_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rename is the commit point: every reader sees the trial pruned, and the next prune
    removes what the stopped one left in ``.pruning/``."""
    experiment = _experiment(tmp_path)
    loser = _losers(experiment)[0]

    def stopped(path: Path) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(prune_ops, "_remove_tree", stopped)
        with pytest.raises(KeyboardInterrupt):
            _prune(experiment)

    leftover = _phase_dir(experiment, "p") / prune_ops.PRUNING_DIR / _directory(loser).name
    assert leftover.is_dir() and not _directory(loser).exists()
    assert inspect_status(experiment, validate_ledger(experiment)).pruned == {"p": (loser.number,)}
    (phase,) = prune_ops.plan_prune(experiment).phases
    assert [path for path, _ in phase.leftovers] == [leftover]
    assert len(_rows(experiment)) == 4

    plan = _prune(experiment)

    assert not leftover.parent.exists()
    assert _directory(loser) not in {entry.path for entry in plan.deletions}
    assert inspect_status(experiment, validate_ledger(experiment)).pruned == {
        "p": tuple(sorted(trial.number for trial in _losers(experiment)))
    }
