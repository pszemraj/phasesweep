"""A dry run previews each phase from the trials its ledger already records.

A real run judges a phase by the trials its study holds: it refuses what its rules refuse, replays
a phase whose target is met, and launches what the target still lacks. The preview has to say the
same, so it reads the ledger through the write-nothing door and applies the run's own rules to
what it read, in the run's order.
"""

from __future__ import annotations

import logging
import shlex
from pathlib import Path

import optuna
import pytest

from phasesweep import run_experiment
from phasesweep.config.models import ExecutionContext, Experiment, Metric, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Repeats, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    PhaseTimeoutError,
    StudyFingerprintMismatchError,
    TrialEvidenceMissingError,
)
from phasesweep.engine.fingerprints import (
    _inherited_override_payload,
    _stamp_identity,
    phase_study_name,
)
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import _attempt_dir, _trial_dir_for
from phasesweep.engine.preview import _placeholder_winner
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GENERATION_ID_ATTR,
    RERUN_OF_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRIAL_DIR_ATTR,
    TRIAL_OUTCOME_ATTR,
    TRIAL_TARGET_ATTR,
    Winner,
)
from phasesweep.engine.study_policy import _record_reruns
from phasesweep.engine.trial import _environment_identity
from phasesweep.errors import (
    NEW_PHASE,
    PHASE_COPY,
    OperatorAction,
    PhaseSweepError,
    continue_or_new_phase,
)
from phasesweep.evidence.baseline import write_evidence_baseline
from phasesweep.evidence.models import JsonExtractor
from phasesweep.mcp import failures as mcp_failures
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.process import write_attempt_lifecycle
from tests.conftest import (
    add_synthetic_trial,
    addressed_phase_study,
    announce_start,
    bounded_metric,
    cli_refusal_text,
    count_launches,
    cut_trial_at_phase_deadline,
    fresh_identity,
    invoke_cli_boundary,
    json_key_metric,
    killed_while_training,
    make_experiment,
    new_phase_study,
    parent_child_experiment,
    phase_study,
    phase_trials,
    record_accepted_partial_timeout,
    requires_nonroot,
    study_name,
    trial_outcome,
    write_experiment_config,
    write_flaky_trainer,
    write_trainer,
    write_xy_trainer,
)
from tests.experiments import phase_payload, write_experiment
from tests.ledger_fixtures import tree_changes, tree_snapshot
from tests.plan_helpers import example_commands, most_launches, plan_lines
from tests.recovery_helpers import stamp_artifact_root

_STATE = optuna.trial.TrialState

_OUTCOME = {_STATE.COMPLETE: "success", _STATE.FAIL: "failure"}

_RUNNING_WARNING = (
    "{name}  warning: 1 trial is recorded RUNNING; the next run stops its trainer if still "
    "running. Waiting for the trainer to finish can keep its result."
)

_UNREAD = (
    "Phase 'g' has a finished trial whose result no run has read yet, so the dry run cannot "
    "count its trials."
)


def _phase(
    name: str,
    n_trials: int,
    *,
    inherits: tuple[str, ...] = (),
    max_consecutive_failures: int = 5,
    sampler: Sampler | None = None,
    allow_incomplete_on_timeout: bool = False,
    fixed: bool = False,
) -> Phase:
    """Build a phase that searches one integer of its own, by seeded random sampling by default.

    With ``fixed`` the search space is empty, which makes it a fixed configuration.
    """
    return Phase(
        name=name,
        n_trials=n_trials,
        gpu_policy="none",
        inherits=list(inherits),
        max_consecutive_failures=max_consecutive_failures,
        allow_incomplete_on_timeout=allow_incomplete_on_timeout,
        sampler=Sampler(type="random", seed=0) if sampler is None else sampler,
        search_space={} if fixed else {f"{name}_x": IntParam(type="int", low=0, high=10)},
    )


def _persistent(
    tmp_path: Path, *phases: Phase, trainer: Path | None = None, maximize: bool = False
) -> Experiment:
    """Build an experiment whose ledger lives beside its workdir under ``tmp_path``."""
    metric = bounded_metric().model_copy(update={"goal": "maximize" if maximize else "minimize"})
    return make_experiment(persistent=tmp_path, trainer=trainer, phases=list(phases), metric=metric)


def _stand_ins(experiment: Experiment, phase: Phase) -> dict[str, Winner]:
    """Build stand-in winners for every phase ``phase`` inherits, so it can be fingerprinted."""
    winners: dict[str, Winner] = {}
    for parent_name in phase.inherits:
        parent = next(item for item in experiment.phases if item.name == parent_name)
        winners[parent_name] = _placeholder_winner(parent, _stand_ins(experiment, parent))
    return winners


def _record(
    experiment: Experiment,
    phase: str,
    *states: optuna.trial.TrialState,
    target: int,
    outcomes: bool = True,
    running_outcome: str | None = None,
    fail_outcome: str = "failure",
) -> None:
    """Write a phase study as a prior run left it, one trial per state, with no trainer.

    It carries what a launch reads back: the format stamp, the artifact-root claim, the
    accepted target, the environment cohort, and a terminal outcome for every finished trial
    (none with ``outcomes`` off, which is malformed failure-policy state). A FAIL trial
    records ``fail_outcome``, and a RUNNING trial carries ``running_outcome`` when given,
    as an objective that recorded its outcome just before its orchestrator died. Its
    COMPLETE trials hold no objective evidence, so selecting a winner from them fails.
    """
    study = new_phase_study(experiment, phase)
    stamp_artifact_root(study, experiment)
    study.set_user_attr(TRIAL_TARGET_ATTR, target)
    recorded_phase = next(item for item in experiment.phases if item.name == phase)
    stand_ins = _stand_ins(experiment, recorded_phase)
    inherited = {name: winner.effective_overrides for name, winner in stand_ins.items()}
    _stamp_identity(study, fresh_identity(experiment, recorded_phase, inherited))
    identity = _environment_identity(experiment, phase)
    for sequence, state in enumerate(states, 1):
        attrs: dict[str, object] = {
            TRAINER_ENV_DIGEST_ATTR: identity.digest,
            TRAINER_ENV_ATTR: dict(identity.tracked),
        }
        outcome = {_STATE.RUNNING: running_outcome, _STATE.FAIL: fail_outcome}.get(
            state, _OUTCOME.get(state)
        )
        if outcomes and outcome is not None:
            attrs[TRIAL_OUTCOME_ATTR] = trial_outcome(
                sequence, outcome, metric=1.0 if outcome == "success" else None
            )
        value = 1.0 if state == _STATE.COMPLETE else None
        add_synthetic_trial(study, state=state, value=value, user_attrs=attrs)


def _terminal_trials(experiment: Experiment, phase: str) -> int:
    """Count the terminal trials the ledger holds for one phase."""
    return sum(trial.state.is_finished() for trial in phase_trials(experiment, phase))


def _preview(experiment: Experiment, root: Path, caplog: pytest.LogCaptureFixture) -> list[str]:
    """Dry-run an experiment, assert it wrote nothing under ``root``, and return its lines."""
    before = tree_snapshot(root)
    caplog.clear()
    caplog.set_level(logging.INFO)
    run_experiment(experiment, dry_run=True)
    assert tree_changes(before, tree_snapshot(root)) == {}
    return plan_lines(caplog)


def _refusals_match(
    experiment: Experiment,
    root: Path,
    error: type[Exception],
    match: str,
    *,
    from_phase: str | None = None,
) -> Exception:
    """Assert the dry run refuses an experiment with the error a real run then gives.

    The dry run must write nothing under ``root`` and must give the real run's message verbatim.

    :return Exception: The error the real run raised.
    """
    before = tree_snapshot(root)
    with pytest.raises(error, match=match) as dry:
        run_experiment(experiment, from_phase=from_phase, dry_run=True)
    assert tree_changes(before, tree_snapshot(root)) == {}
    with pytest.raises(error) as real:
        run_experiment(experiment, from_phase=from_phase)
    assert str(dry.value) == str(real.value)
    return real.value


@pytest.mark.integration
def test_finished_phase_previews_a_replay_and_hands_its_child_the_real_winner(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A phase that finished launches nothing, and its child previews with the winner it replays.

    The metric is maximized so the winner is the largest draw, never the search space's low
    bound that a stand-in winner would carry.
    """
    first = _phase("a", 3)
    finished = run_experiment(_persistent(tmp_path, first, maximize=True))
    appended = _persistent(tmp_path, first, _phase("b", 2, inherits=("a",)), maximize=True)
    assert finished["a"].params["a_x"] != 0
    child = appended.phases[1]
    addressed = phase_study_name(
        appended, child, _inherited_override_payload(child, {"a": finished["a"]})
    )

    assert _preview(appended, tmp_path, caplog) == [
        "a  nothing to run, 3 trials already finished",
        f"a  study: {study_name(appended, 'a')}",
        "b  would launch 2 trials",
        f"b  study: {addressed}",
    ]
    ((_name, placeholders, command),) = example_commands(caplog)
    assert f"--a_x={finished['a'].params['a_x']}" in command
    assert placeholders is None

    run_experiment(appended)
    assert _terminal_trials(appended, "a") == 3
    assert _terminal_trials(appended, "b") == 2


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
    assert _preview(raised, tmp_path, caplog) == [
        "a  would launch 4 trials (2 already finished)",
        f"a  study: {study_name(raised, 'a')}",
    ]
    assert len(calls.read_text().splitlines()) == 2

    run_experiment(raised)
    assert len(calls.read_text().splitlines()) == 6
    assert _terminal_trials(raised, "a") == 6


def _accept_partial_timeout(tmp_path: Path) -> tuple[Experiment, Winner]:
    """Run a phase to 2 trials, then record that a timeout accepted that partial result at 4.

    :return tuple[Experiment, Winner]: The experiment that accepts the partial result, and the
        winner the first run selected from its two trials.
    """
    winner = run_experiment(_persistent(tmp_path, _phase("a", 2)))["a"]
    study = phase_study(_persistent(tmp_path, _phase("a", 2)), "a")
    record_accepted_partial_timeout(study, 4)
    return _persistent(tmp_path, _phase("a", 4, allow_incomplete_on_timeout=True)), winner


@pytest.mark.integration
def test_accepted_partial_replay_proves_the_winners_evidence_but_the_preview_leaves_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A live replay of an accepted partial result re-proves its winner's bytes; the preview does not.

    A same-size edit of the winning trial's objective source passes every check but the
    selection digest, so only a replay that verifies evidence refuses it. The preview reads no
    trial directory, so it still previews the replay.
    """
    accepting, winner = _accept_partial_timeout(tmp_path)
    assert winner.source is not None
    trial_dir = _trial_dir_for(
        accepting, "a", winner.source.trial_number, attempt_id=winner.source.attempt_id
    )
    source = _attempt_dir(trial_dir.parent, winner.source.attempt_id) / "stdout.log"
    original = source.read_bytes()
    source.write_bytes(b"y" + original[1:])
    assert source.stat().st_size == len(original)

    assert _preview(accepting, tmp_path, caplog)[-1] == (
        "a  nothing to run, accepted a partial result at 2 of 4 trials"
    )
    with pytest.raises(TrialEvidenceMissingError, match="has sha256 .*, but the trial recorded"):
        run_experiment(accepting)


@pytest.mark.integration
def test_a_stale_queued_rerun_uses_its_siblings_finished_trial_without_a_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A queued slot interrupted during adoption still costs zero launches to fill."""
    trainer = write_trainer(
        tmp_path / "trainer",
        f"""
        import argparse
        import time
        from pathlib import Path

        parser = argparse.ArgumentParser()
        parser.add_argument("--out", type=Path)
        args = parser.parse_args()
        checkpoint = args.out.with_name("checkpoint")
        if not checkpoint.exists():
            checkpoint.touch()
            {announce_start(tmp_path / "started")}
            time.sleep(60)
        args.out.write_text('{{"loss": 1, "acc": 2}}')
        """,
    )
    phase = _phase("a", 1, fixed=True)
    objective = JsonExtractor(type="json", path="r.json", key="loss")
    metric = Metric(name="score", goal="minimize", extractor=objective)
    original = make_experiment(
        persistent=tmp_path,
        trial_command=f"{shlex.quote(str(trainer))} --out {{trial_dir}}/r.json {{overrides}}",
        metric=metric,
        phases=[phase.model_copy(update={"timeout_seconds_per_phase": 60.0})],
    )
    cut = cut_trial_at_phase_deadline(monkeypatch, started=tmp_path / "started")
    with pytest.raises(PhaseTimeoutError):
        run_experiment(original)
    assert killed_while_training(cut)
    study = phase_study(original, "a")
    _record_reruns(study, phase)
    queued = study.get_trials(deepcopy=False)[-1]
    assert queued.state == _STATE.WAITING
    other = objective.model_copy(update={"key": "acc"})
    sibling = original.model_copy(update={"metric": metric.model_copy(update={"extractor": other})})
    run_experiment(sibling)
    donor = addressed_phase_study(sibling, "a").get_trials(deepcopy=False)[-1]
    # The transient state between the queue's WAITING claim and its interrupted verdict.
    study._storage.set_trial_state_values(queued._trial_id, _STATE.RUNNING)
    trainer.chmod(0o600)
    before = tree_snapshot(tmp_path)

    caplog.set_level(logging.INFO)
    run_experiment(original, dry_run=True)
    assert "would launch 0 trials" in caplog.text
    assert tree_changes(before, tree_snapshot(tmp_path)) == {}
    assert run_experiment(original)["a"].metric == 1.0

    adopted = study.get_trials(deepcopy=False)[-1]
    assert adopted.user_attrs[ATTEMPT_ID_ATTR] == donor.user_attrs[ATTEMPT_ID_ATTR]
    assert adopted.user_attrs[RERUN_OF_ATTR] == queued.number
    assert adopted.user_attrs[TRIAL_DIR_ATTR] == donor.user_attrs[TRIAL_DIR_ATTR]


@pytest.mark.parametrize(
    ("recorded_state", "target", "expected_lines"),
    [
        pytest.param(
            _STATE.RUNNING,
            2,
            [
                "a  would launch 1 trial (1 already finished)",
                _RUNNING_WARNING.format(name="a"),
            ],
            id="running-without-outcome",
        ),
        pytest.param(
            _STATE.FAIL,
            3,
            ["a  would launch 2 trials (1 already finished)"],
            id="interrupted",
        ),
    ],
)
def test_unlaunched_attempts_preview_as_budget_left_not_reruns(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    recorded_state: optuna.trial.TrialState,
    target: int,
    expected_lines: list[str],
) -> None:
    """Unfinished or interrupted attempts that recorded no trial directory are budget still to run, and the trials taking their slots are no reruns."""
    experiment = _persistent(tmp_path, _phase("a", target))
    _record(
        experiment, "a", _STATE.COMPLETE, recorded_state, target=target, fail_outcome="interrupted"
    )

    verdict, *rest = expected_lines
    expected = [verdict, f"a  study: {study_name(experiment, 'a')}", *rest]
    assert _preview(experiment, tmp_path, caplog) == expected


@requires_nonroot
def test_an_unreadable_ledger_ends_the_dry_run_as_it_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dry run over a ledger it cannot read prints no plan. It writes nothing and gives the run's own error and exit status."""
    experiment = _persistent(tmp_path, _phase("a", 2), _phase("b", 2, inherits=("a",)))
    _record(experiment, "a", _STATE.COMPLETE, _STATE.COMPLETE, target=2)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    ledger = tmp_path / "studies.journal"
    mode = ledger.stat().st_mode
    before = tree_snapshot(tmp_path)

    def refusal(*flags: str) -> tuple[int, str]:
        status = invoke_cli_boundary(["run", str(config), *flags], monkeypatch)
        printed = capsys.readouterr()
        assert "would launch" not in printed.out + printed.err
        return status, printed.err[printed.err.index("phasesweep: ") :]

    refused = []
    for flags in (("--dry-run",), ()):
        ledger.chmod(0)
        try:
            refused.append(refusal(*flags))
        finally:
            ledger.chmod(mode)
        if flags:
            assert tree_changes(before, tree_snapshot(tmp_path)) == {}

    previewed, ran = refused
    assert previewed == ran
    assert previewed[0] == 1
    assert str(ledger) in previewed[1]


def test_a_late_preview_refusal_keeps_config_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print the known config warnings before reporting a later GPU refusal."""
    workdir = tmp_path / "runs"
    config = write_experiment(
        tmp_path / "experiment.yaml",
        storage=f"journal:///{tmp_path / 'studies.journal'}",
        workdir=str(workdir),
        phases=[
            phase_payload(
                name="first", gpu_policy="none", fixed_overrides={"disable_tracking": False}
            ),
            phase_payload(name="second", gpu_policy="whole_node", gpu_ids=[7]),
        ],
    )
    monkeypatch.setenv("COLUMNS", "160")

    assert invoke_cli_boundary(["run", str(config), "--dry-run"], monkeypatch) == 1

    err = capsys.readouterr().err
    refusal = err.index("phasesweep: nvidia-smi lists no GPU, so ['7'] cannot be checked.")
    assert err.index("argparse passes booleans") < refusal
    assert err.count("argparse passes booleans") == 1
    assert "total  would launch" not in err
    assert not workdir.exists()


@pytest.mark.integration
@pytest.mark.parametrize("changed", ["a", "b"])
def test_a_top_up_of_a_changed_phase_is_refused_as_a_changed_study_first(
    tmp_path: Path, changed: str
) -> None:
    """A raised target on a phase whose search space also lost values is refused as a changed study.

    The run and its dry run check each phase's own identity before starting any top-up.
    """
    chain = {"a": (), "b": ("a",), "c": ("b",)}
    run_experiment(
        _persistent(tmp_path, *(_phase(name, 2, inherits=up) for name, up in chain.items()))
    )

    phases = []
    for name, up in chain.items():
        phase = _phase(name, 3 if name == changed else 2, inherits=up)
        if name == changed:
            space = {f"{name}_x": IntParam(type="int", low=0, high=5)}
            phase = phase.model_copy(update={"search_space": space})
        phases.append(phase)

    refusal = _refusals_match(
        _persistent(tmp_path, *phases),
        tmp_path,
        StudyFingerprintMismatchError,
        rf"Study 't::{changed}(::[0-9a-f]{{16}})?' was created with a different config\. Changed: "
        rf"phase\.search_space\.{changed}_x\.high: 10 -> 5\.$",
    )
    assert isinstance(refusal, StudyFingerprintMismatchError)
    assert refusal.remediation is not None
    assert refusal.remediation == continue_or_new_phase(
        "Keep the recorded values and only add new ones"
    )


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
    assert refusal.remediation is not None and refusal.remediation.endswith(f"or {NEW_PHASE}.")
    assert "in a later phase's `fixed_overrides`" in refusal.remediation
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
def test_repeats_over_a_shared_key_are_refused_as_a_change_of_that_phase_alone(
    tmp_path: Path,
) -> None:
    """``repeats`` over a ``trainer_config`` key replaces its value in one phase. The refusal names the ``repeats`` and a new phase name, not a removed shared value and a new experiment, which would train every phase again."""
    shared = {"trainer_config": {"seed": 0}}
    first, second = _phase("a", 2), _phase("b", 2, inherits=("a",))
    run_experiment(_persistent(tmp_path, first, second).model_copy(update=shared))
    repeated = second.model_copy(update={"repeats": Repeats(key="seed", values=[0, 1])})

    refusal = _refusals_match(
        _persistent(tmp_path, first, repeated).model_copy(update=shared),
        tmp_path,
        StudyFingerprintMismatchError,
        r"was created with a different config\. Changed: phase\.repeats: null -> \{[^;]*\}\.$",
    )

    assert "Study 't::b" in str(refusal)
    assert PHASE_COPY in str(refusal.remediation)


@pytest.mark.integration
def test_a_top_up_under_another_environment_is_refused_for_the_environment_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run and its dry run refuse a changed trainer environment before starting a top-up."""

    def experiment(n_trials: int) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            phases=[_phase("a", n_trials), _phase("b", 1, inherits=("a",))],
            metric=bounded_metric(),
            execution=ExecutionContext(inherit_env=["PHASESWEEP_DATASET_REV"]),
        )

    monkeypatch.setenv("PHASESWEEP_DATASET_REV", "revision-a")
    run_experiment(experiment(2))
    monkeypatch.setenv("PHASESWEEP_DATASET_REV", "revision-b")

    _refusals_match(
        experiment(3),
        tmp_path,
        StudyFingerprintMismatchError,
        r"The recorded trials of phase 'a' ran under another trainer environment\. ",
    )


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
def test_the_dry_run_bound_counts_the_first_retry_of_a_draw_beside_a_kept_failed_retry(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One kept configuration crashed twice, and its retry holds the grid's spare trial. If the only launch crashes, its own first retry comes before that second one, so the bound allows for it."""
    trainer, launches = write_xy_trainer(tmp_path, fail_y=2)
    cells: JsonObject = {"y": {"type": "categorical", "choices": [0, 1, 2, 3]}}
    child: JsonObject = {"n_trials": 5, "search_space": cells}
    run_experiment(parent_child_experiment(tmp_path, trainer, child=child))
    before = count_launches(launches)
    write_xy_trainer(tmp_path, fail_y=0)
    gate: JsonObject = {"gates": [{"type": "required_file", "path": "r.json"}]}
    edited = parent_child_experiment(tmp_path, trainer, child={**child, **gate})

    with caplog.at_level(logging.INFO):
        run_experiment(edited, dry_run=True)
    run_experiment(edited)

    assert count_launches(launches) - before == most_launches(caplog, "c") == 2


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


def _two_cell_grid(tmp_path: Path, n_trials: int) -> Experiment:
    """Build a persistent two-cell grid phase ``g`` with the given trial target."""
    phase = _phase("g", n_trials, sampler=Sampler(type="grid", seed=0)).model_copy(
        update={"search_space": {"g_x": IntParam(type="int", low=0, high=1)}}
    )
    return _persistent(tmp_path, phase)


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
        state=_STATE.RUNNING,
        user_attrs={
            ATTEMPT_ID_ATTR: "pending",
            GENERATION_ID_ATTR: "pending-generation",
            TRIAL_DIR_ATTR: str(directory),
        },
    )


def test_dry_run_refuses_to_count_over_a_result_no_run_has_read(tmp_path: Path) -> None:
    """A dry run cannot count a grid whose finished trainer awaits its reading, and MCP names the recovery that settles it."""
    experiment = _two_cell_grid(tmp_path, 2)
    _record(experiment, "g", _STATE.FAIL, target=2)
    _add_pending_evidence(experiment, "g")

    with pytest.raises(PhaseSweepError) as caught:
        run_experiment(_two_cell_grid(tmp_path, 3), dry_run=True)

    error = caught.value
    assert error.action is OperatorAction.RUN_RECOVER_RUN
    assert cli_refusal_text(error) == _UNREAD
    failure = mcp_failures.terminal_failure_payload(
        error, run_id="r0", stage="preflight", cleanup_confirmed=True
    )
    assert "mcp recover-run" in failure["remediation"]


def test_dry_run_during_a_live_read_asks_to_retry_instead_of_starting_a_run(
    tmp_path: Path,
) -> None:
    """While the lock holder has yet to read a finished trainer's result, the dry run retries later."""
    experiment = _two_cell_grid(tmp_path, 2)
    _record(experiment, "g", _STATE.FAIL, target=2)
    _add_pending_evidence(experiment, "g")

    with _experiment_lock(experiment), pytest.raises(PhaseSweepError) as pending:
        run_experiment(experiment, dry_run=True)
    assert cli_refusal_text(pending.value) == _UNREAD
    assert pending.value.action is OperatorAction.RETRY
