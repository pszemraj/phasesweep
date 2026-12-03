"""``phasesweep prune`` deletes only directories no later run, rerun, retry or selection needs."""

from __future__ import annotations

import copy
import json
import re
import stat
import uuid
from pathlib import Path
from unittest.mock import patch

import optuna
import pytest

import phasesweep.engine.prune as prune_ops
from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric, Observation, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine import phase as phase_ops
from phasesweep.engine.errors import PublicationIntegrityError, TrialEvidenceMissingError
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import (
    _attempt_dir,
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
)
from phasesweep.errors import PhaseSweepError
from phasesweep.evidence.evaluation import TrialPathError, evaluate_gates, retained_evidence_dir
from phasesweep.evidence.models import (
    ArtifactSizeGate,
    JsonEqualsGate,
    JsonExtractor,
    RequiredFileGate,
)
from phasesweep.prune_report import _size_text
from phasesweep.runtime.files import file_sha256
from tests.conftest import (
    addressed_phase_study,
    announce_start,
    cut_trial_at_phase_deadline,
    invoke_cli_boundary,
    killed_while_training,
    make_experiment,
    make_trial_context,
    requires_nonroot,
    trial_outcome,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import materialize, tree_changes, tree_snapshot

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
    """Without --confirm prune deletes nothing and ends with the command that deletes; with
    ``storage: null`` there is no ledger to judge by, so it refuses."""
    experiment = _experiment(tmp_path)
    losers = _losers(experiment)
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    before = tree_snapshot(tmp_path / "runs")
    capsys.readouterr()

    assert invoke_cli_boundary(["prune", str(config)], monkeypatch) == 0

    out = capsys.readouterr().out
    assert tree_changes(before, tree_snapshot(tmp_path / "runs")) == {}
    assert f"p: delete {len(losers)} of 4 trial directories" in out
    assert "current winner" in out
    assert out.rstrip().endswith(f"phasesweep prune {config} --confirm")
    assert invoke_cli_boundary(["prune", str(config), "--set", "storage=null"], monkeypatch) == 1
    refusal = capsys.readouterr().err
    assert "storage: null keeps no ledger" in refusal
    assert "reads each published winner's" in refusal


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
    study.add_trial(
        optuna.trial.create_trial(
            state=state,
            value=value,
            params=template.params,
            distributions=template.distributions,
            user_attrs=attrs,
        )
    )
    return study.get_trials(deepcopy=False)[-1]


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
    record.write_text(json.dumps({"trial_dir": _directory(recorded_winner).name}))

    plan = prune_ops._phase_plan(
        experiment,
        experiment.phases[0],
        [study, sibling],
        prune_ops._recorded_winner_directories(experiment, {}),
        set(),
    )

    kept = {entry.path.name: entry.kept for entry in plan.entries}
    assert {name for name, reason in kept.items() if reason is None} == {
        _directory(loser).name,
        _directory(retried).name,
    }
    assert kept[_directory(real[winner]).name] == "current winner"
    assert kept[_directory(recorded_winner).name] == "winner in generation older"
    assert kept[_directory(running).name] is not None
    assert kept[_directory(running).name].startswith("RUNNING")
    assert kept[_directory(owed).name] == (
        "INTERRUPTED: its draw is unmeasured, and a rerun resumes there"
    )
    assert kept[_directory(queued_source).name] == "WAITING: a queued rerun continues it"
    assert kept[_directory(failed).name] == "FAIL: a retry or a corrected reading continues there"
    assert kept[_directory(sibling_failed).name] == (
        "FAIL: a retry or a corrected reading continues there"
    )
    assert kept["trial_00098__orphan"] == "no trial in the ledger names it"
    assert kept["trial_00099__link"] == "a symlink, which prune never follows"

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
    assert entry.kept == "INTERRUPTED: its draw is unmeasured, and a rerun resumes there"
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
    winner_path.write_text(f"trial_dir: {directory.name}\n")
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


def test_prune_refuses_a_missing_historical_winner_record(tmp_path: Path) -> None:
    """Prune refuses to delete a former winner when its summary names a missing winner record."""
    experiment = _experiment(
        tmp_path,
        n_trials=1,
        allow_partial_grid=True,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )
    earlier = run_experiment(experiment, generation_id="earlier")["p"]
    grown = experiment.model_copy(
        update={"phases": [experiment.phases[0].model_copy(update={"n_trials": 2})]}
    )
    current = run_experiment(grown, generation_id="current")["p"]
    assert earlier.metric == 1 and current.metric == 0
    assert earlier.trial_dir is not None
    checkpoint = _phase_dir(experiment, "p") / earlier.trial_dir / "ckpt.bin"
    _generation_winner_path(experiment, "earlier", "p").unlink()

    with pytest.raises(
        PublicationIntegrityError,
        match=r"Generation 'earlier' manifest validation failed: "
        r"winner artifact for phase 'p' is missing or unreadable",
    ):
        _prune(grown)

    assert checkpoint.is_file()


def test_a_pruned_trial_keeps_its_rank_and_rereads_from_its_copies(tmp_path: Path) -> None:
    """After a prune the replay launches nothing and later readings use the copied files.

    A changed JSON key scores the pruned trials from their copies with no launch, a
    ``required_file`` gate fails them with the reader's reason, and a bound that selects one
    refuses with its path.
    """
    experiment = _experiment(tmp_path)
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

    rekeyed = _experiment(tmp_path, key="aux.double")
    assert run_experiment(rekeyed)["p"].trial_number == winner
    assert {trial.number: trial.value for trial in _rows(rekeyed)} == {
        trial.number: 2 * float(trial.value or 0) for trial in _rows(experiment)
    }

    gated = _experiment(tmp_path, gates=[RequiredFileGate(type="required_file", path="ckpt.bin")])
    run_experiment(gated)
    failed = {
        trial.number: trial.user_attrs[FAILURE_REASON_ATTR]
        for trial in _rows(gated)
        if trial.state == optuna.trial.TrialState.FAIL
    }
    assert set(failed) == {trial.number for trial in losers}
    assert all("ckpt.bin is missing" in reason for reason in failed.values())

    loser = min(losers, key=lambda trial: float(trial.value or 0))
    bounded = experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"min": float(loser.value or 0)})}
    )
    expected = (
        f"would select trial {loser.number}, whose directory {str(_directory(loser))!r} is gone"
    )
    with pytest.raises(TrialEvidenceMissingError, match=re.escape(expected)):
        run_experiment(bounded)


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


def test_prune_rebuilds_a_damaged_retained_copy_from_the_original(tmp_path: Path) -> None:
    """A retained copy whose bytes are wrong is rebuilt from the trial's file before the directory goes, so the measured bytes survive the prune."""
    experiment = _experiment(tmp_path)
    loser = _losers(experiment)[0]
    directory = _directory(loser)
    digest = file_sha256(directory / "r.json")
    attempt_dir = _attempt_dir(directory.parent, str(loser.user_attrs[ATTEMPT_ID_ATTR]))
    retained = retained_evidence_dir(attempt_dir, "r.json")
    retained.mkdir(parents=True)
    (retained / digest).write_bytes(b"truncated")

    _prune(experiment)

    assert not directory.exists()
    assert file_sha256(retained / digest) == digest


def test_prune_keeps_the_current_bytes_of_a_result_file_changed_after_it_was_measured(
    tmp_path: Path,
) -> None:
    """A result file rewritten after its trial was measured, as a later evaluation does, does not stop the prune: the directory goes and the file's current bytes are kept for a later reading."""
    experiment = _experiment(tmp_path, n_trials=2)
    (loser,) = _losers(experiment)
    directory = _directory(loser)
    source = directory / "r.json"
    source.write_text(source.read_text() + "\n")
    digest = file_sha256(source)
    attempt_dir = _attempt_dir(directory.parent, str(loser.user_attrs[ATTEMPT_ID_ATTR]))

    _prune(experiment)

    assert not directory.exists()
    assert file_sha256(retained_evidence_dir(attempt_dir, "r.json") / digest) == digest


def test_a_retained_copy_that_is_a_broken_link_refuses_and_keeps_the_directory(
    tmp_path: Path,
) -> None:
    """A trial whose retained copy is a dangling link keeps its directory, the only readable copy."""
    experiment = _experiment(tmp_path)
    loser = _losers(experiment)[0]
    directory = _directory(loser)
    attempt_dir = _attempt_dir(directory.parent, str(loser.user_attrs[ATTEMPT_ID_ATTR]))
    retained = retained_evidence_dir(attempt_dir, "r.json")
    retained.mkdir(parents=True)
    (retained / file_sha256(directory / "r.json")).symlink_to(tmp_path / "gone")

    with pytest.raises(TrialPathError, match="has a missing target"):
        _prune(experiment)

    assert (directory / "r.json").is_file()


@requires_nonroot
def test_prune_refuses_a_kept_directory_it_cannot_list(tmp_path: Path) -> None:
    """A subdirectory of a kept trial that cannot be listed may hold a link into a directory prune would delete, so the prune refuses and names it."""
    experiment = _experiment(
        tmp_path, n_trials=2, gates=[RequiredFileGate(type="required_file", path="ckpt.bin")]
    )
    (loser,) = _losers(experiment)
    (winner,) = [row for row in _rows(experiment) if row.number != loser.number]
    source = _directory(loser) / "ckpt.bin"
    private = _directory(winner) / "private"
    private.mkdir()
    (private / "ckpt.bin").symlink_to(source)
    private.chmod(0)
    try:
        with pytest.raises(prune_ops.PruneRefusedError, match=f"Cannot list {private}"):
            _prune(experiment)
    finally:
        private.chmod(0o700)

    assert (private / "ckpt.bin").read_bytes() == source.read_bytes()


def test_prune_keeps_the_target_of_a_winners_checkpoint_link(tmp_path: Path) -> None:
    """A checkpoint shared through a winner's relative symlink survives a confirmed prune."""
    experiment = _experiment(
        tmp_path, n_trials=2, gates=[RequiredFileGate(type="required_file", path="ckpt.bin")]
    )
    (loser,) = _losers(experiment)
    (winner,) = [row for row in _rows(experiment) if row.number != loser.number]
    checkpoint = _directory(winner) / "ckpt.bin"
    source = _directory(loser) / "ckpt.bin"
    checkpoint.unlink()
    checkpoint.symlink_to(Path("..") / source.parent.name / source.name)

    with pytest.raises(prune_ops.PruneRefusedError, match="kept symlink"):
        _prune(experiment)

    assert checkpoint.read_bytes() == b"w" * 8192


def test_prune_keeps_a_removed_phases_published_checkpoint(tmp_path: Path) -> None:
    """A published gate path still protects its checkpoint when its phase leaves the config."""
    write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse, json
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--x", type=int, default=0)
        args = parser.parse_args()
        args.out.write_text(json.dumps({"loss": args.x}))
        checkpoints = args.out.parent / "checkpoints"
        checkpoints.mkdir()
        (checkpoints / "ckpt.bin").write_bytes(b"checkpoint")
        """,
    )
    current = _experiment(
        tmp_path,
        n_trials=2,
        sampler=Sampler(type="grid", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=1)},
    )
    q = Phase(
        name="q",
        n_trials=1,
        gpu_policy="none",
        gates=[RequiredFileGate(type="required_file", path="checkpoints/ckpt.bin")],
    )
    original = current.model_copy(update={"phases": [*current.phases, q]})
    winners = run_experiment(original, generation_id="with-q")
    assert winners["q"].trial_dir is not None
    checkpoint = _phase_dir(original, "q") / winners["q"].trial_dir / "checkpoints" / "ckpt.bin"
    (loser,) = [row for row in _rows(current) if row.number != winners["p"].trial_number]
    source = _directory(loser) / "checkpoints" / "ckpt.bin"

    shared = tmp_path / "shared-checkpoints"
    shared.mkdir()
    (shared / checkpoint.name).symlink_to(source)
    checkpoint.unlink()
    checkpoint.parent.rmdir()
    checkpoint.parent.symlink_to(shared, target_is_directory=True)
    assert checkpoint.read_bytes() == b"checkpoint"

    with pytest.raises(prune_ops.PruneRefusedError, match="kept symlink"):
        _prune(current)

    assert checkpoint.read_bytes() == b"checkpoint"


def test_prune_refuses_to_break_a_link_from_a_removed_phase_that_never_published(
    tmp_path: Path,
) -> None:
    """A phase removed from the config before it published keeps its trial directories on disk, so a checkpoint link from one of them into a directory prune would delete refuses the prune."""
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
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[p, q])
    with pytest.raises(PhaseSweepError):
        run_experiment(experiment)
    checkpoint = next(tmp_path.glob("runs/t/q/trial_00000__*/checkpoint"))
    assert checkpoint.read_bytes() == b"model"

    with pytest.raises(prune_ops.PruneRefusedError, match="kept symlink"):
        _prune(experiment.model_copy(update={"phases": [p]}))

    assert checkpoint.read_bytes() == b"model"


def test_prune_keeps_file_links_in_an_external_directory_gate(tmp_path: Path) -> None:
    """A directory gate keeps the checkpoints supplying bytes through file links."""
    experiment = materialize("current-journal", tmp_path, mode="tree").experiment
    initial = prune_ops.plan_prune(experiment)
    (loser,) = initial.deletions
    (winner,) = [entry.path for entry in initial.phases[0].entries if entry.kept is not None]
    checkpoint = loser.path / "weights.bin"
    weights = b"x" * 8192
    checkpoint.write_bytes(weights)
    bundle = tmp_path / "shared" / "checkpoints"
    bundle.mkdir(parents=True)
    (bundle / checkpoint.name).symlink_to(checkpoint)
    (winner / "external").symlink_to(bundle.parent, target_is_directory=True)
    gate = ArtifactSizeGate(
        type="artifact_size", source="directory", path="external/checkpoints", min_bytes=1
    )
    phase = experiment.phases[0].model_copy(update={"gates": [gate]})
    experiment = experiment.model_copy(update={"phases": [phase]})
    ctx = make_trial_context(winner)

    (before,) = evaluate_gates(ctx, [gate])
    assert before.passed
    assert "directory size 8192 within bounds" in before.detail
    with pytest.raises(prune_ops.PruneRefusedError, match="kept symlink"):
        _prune(experiment)

    assert checkpoint.read_bytes() == weights
    (after,) = evaluate_gates(ctx, [gate])
    assert after == before


def test_prune_reports_directory_size_when_files_stay_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The preview and confirmation report pre-deletion size even when bytes stay on disk."""
    experiment = _experiment(tmp_path)
    loser = _losers(experiment)[0]
    directory = _directory(loser)
    shared = tmp_path / "shared.bin"
    shared.hardlink_to(directory / "ckpt.bin")
    attempt = _attempt_dir(directory.parent, str(loser.user_attrs[ATTEMPT_ID_ATTR]))
    retained = retained_evidence_dir(attempt, "r.json") / file_sha256(directory / "r.json")
    config = write_experiment_config(tmp_path / "exp.yaml", experiment)
    plan = prune_ops.plan_prune(experiment)
    assert directory in {entry.path for entry in plan.deletions}
    size = _size_text(sum(entry.size for entry in plan.deletions))
    capsys.readouterr()

    assert invoke_cli_boundary(["prune", str(config)], monkeypatch) == 0
    preview = " ".join(capsys.readouterr().out.split())
    assert f"The directories to delete total {size}." in preview
    assert "Retained copies and hard links affect how much space is reclaimed." in preview

    assert invoke_cli_boundary(["prune", str(config), "--confirm"], monkeypatch) == 0
    confirmed = " ".join(capsys.readouterr().out.split())
    assert f"Their total size before deletion was {size}." in confirmed
    assert not directory.exists()
    assert shared.read_bytes() == b"w" * 8192
    assert retained.is_file()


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


def test_a_pruning_entry_that_is_a_link_refuses_and_a_vanished_listing_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``.pruning`` that is a link refuses the report and the confirmed prune, leaving the link's target alone; a trial directory another prune removed after the listing is left out of the plan."""
    experiment = _experiment(tmp_path)
    loser = _losers(experiment)[0]
    phase_dir = _phase_dir(experiment, "p")
    listed = prune_ops._trial_directories
    gone = phase_dir / f"trial_99999__{_directory(loser).name.partition('__')[2]}"
    monkeypatch.setattr(
        prune_ops, "_trial_directories", lambda root: [*listed(root), (gone, 99999)]
    )
    (phase,) = prune_ops.plan_prune(experiment).phases
    assert gone not in {entry.path for entry in phase.entries}

    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "kept").mkdir(parents=True)
    (phase_dir / prune_ops.PRUNING_DIR).symlink_to(elsewhere, target_is_directory=True)
    before = tree_snapshot(tmp_path / "runs")
    for refused in (prune_ops.plan_prune, _prune):
        with pytest.raises(prune_ops.PruneRefusedError, match=r"\.pruning is not a directory"):
            refused(experiment)
    assert tree_changes(before, tree_snapshot(tmp_path / "runs")) == {}
    assert (elsewhere / "kept").is_dir()


def test_prune_refuses_unowned_staging_directory_with_the_journal(tmp_path: Path) -> None:
    """A trial-shaped staging entry without a ledger row cannot authorize deletion."""
    experiment = _experiment(tmp_path, n_trials=1)
    staging = _phase_dir(experiment, "p") / prune_ops.PRUNING_DIR
    journal = staging / "trial_99999__unowned" / "study.journal"
    experiment = experiment.model_copy(update={"storage": f"journal:///{journal}"})
    run_experiment(experiment)
    original = journal.read_bytes()

    with pytest.raises(prune_ops.PruneRefusedError, match="unrecognized staging entry"):
        _prune(experiment)

    assert journal.read_bytes() == original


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
