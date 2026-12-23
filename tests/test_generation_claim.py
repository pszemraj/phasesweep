"""A generation exists only for an invocation that launches a trial or publishes.

A run publishes unless the publication holds its winners under the current config.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

import phasesweep.engine.generation as generation_ops
from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import (
    ExecutionContext,
    Experiment,
    Phase,
    _metric_semantics_payload,
)
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import (
    StudyFingerprintMismatchError,
    TrialTargetRefusedError,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
    _generation_path,
    _generation_record_path,
    _generation_summary_path,
    _generation_winner_path,
    _generations_dir,
    _last_successful_generation_path,
)
from phasesweep.engine.read import experiment_status
from phasesweep.engine.run import TerminalReport
from tests.conftest import invoke_cli_boundary, make_experiment, read_status
from tests.experiments import write_experiment
from tests.ledger_fixtures import published_generation_id

pytestmark = pytest.mark.integration

_ECHO = "echo x=0.5 {overrides}"


def _tree(experiment: Experiment) -> tuple[list[str], bytes | None, bytes | None]:
    """Return the generation directories and the bytes of both generation pointers.

    :param Experiment experiment: Experiment whose artifact tree is read.
    :return tuple[list[str], bytes | None, bytes | None]: Sorted generation ids, then the
        current pointer and the last-success pointer, each ``None`` when absent.
    """
    root = _generations_dir(_experiment_dir(experiment))
    names = sorted(path.name for path in root.iterdir()) if root.is_dir() else []
    current, published = (
        path.read_bytes() if path.exists() else None
        for path in (_generation_path(experiment), _last_successful_generation_path(experiment))
    )
    return names, current, published


def _two_phases(tmp_path: Path) -> Experiment:
    """Build a persistent two-phase experiment whose echo trainer always measures 0.5.

    :param Path tmp_path: Directory holding the ledger and the workdir.
    :return Experiment: The experiment.
    """
    sampler = Sampler(type="random", seed=0)
    return make_experiment(
        persistent=tmp_path,
        trial_command=_ECHO,
        phases=[
            Phase(
                name="a",
                n_trials=2,
                sampler=sampler,
                search_space={"x": IntParam(type="int", low=0, high=10)},
            ),
            Phase(
                name="b",
                inherits=["a"],
                n_trials=2,
                sampler=sampler,
                search_space={"y": IntParam(type="int", low=0, high=10)},
            ),
        ],
    )


def test_a_replay_of_the_published_winners_writes_no_generation(tmp_path: Path) -> None:
    """A run, or a resume, that launches nothing and matches the publication is a no-op."""
    experiment = _two_phases(tmp_path)
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, terminal_callback=reports.append)
    published = reports[0].generation_id
    assert reports[0].replayed_generation_id is None
    before = _tree(experiment)
    assert before[0] == [published]

    for from_phase in (None, "b"):
        assert (
            run_experiment(experiment, from_phase=from_phase, terminal_callback=reports.append)
            == winners
        )
        assert reports[-1].primary_error is None
        assert reports[-1].winners == winners
        assert reports[-1].replayed_generation_id == published
        assert not _generation_dir(_experiment_dir(experiment), reports[-1].generation_id).exists()
        assert _tree(experiment) == before

    assert generation_ops._publication_holds(experiment, winners) == published
    changed = {**winners, "b": replace(winners["b"], metric=0.25)}
    assert generation_ops._publication_holds(experiment, changed) is None
    assert generation_ops._publication_holds(experiment, {"a": winners["a"]}) is None


def test_changed_passthrough_values_keep_the_publication_current(tmp_path: Path) -> None:
    """``TMPDIR`` and listed pass-through names stay out of the published config's identity even when ``env`` sets them, so new values keep the publication current and replay it."""
    experiment = _two_phases(tmp_path).model_copy(
        update={
            "env": {"TMPDIR": str(tmp_path), "PS_PROXY": "first"},
            "execution": ExecutionContext(passthrough_env=["PS_PROXY"]),
        }
    )
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, terminal_callback=reports.append)
    changed = experiment.model_copy(
        update={"env": {"TMPDIR": str(tmp_path / "runs"), "PS_PROXY": "second"}}
    )

    assert read_status(changed)["published_config_matches_current"] is True
    assert run_experiment(changed, terminal_callback=reports.append) == winners
    assert reports[-1].replayed_generation_id == reports[0].generation_id


def _bounded(experiment: Experiment) -> Experiment:
    """Return ``experiment`` with a metric bound every recorded trial satisfies.

    :param Experiment experiment: Experiment from :func:`_two_phases`.
    :return Experiment: The same experiment under ``metric.max: 100``.
    """
    return experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"max": 100.0})}
    )


def _launched_nothing(report: TerminalReport) -> bool:
    """Report whether every trial a successful run counted was finished by an earlier run.

    :param TerminalReport report: The run's terminal report.
    :return bool: Whether the run's phases counted only earlier trials.
    """
    counts = report.phase_counts.values()
    return bool(counts) and all(item.earlier == item.counted for item in counts)


def test_an_edit_that_keeps_the_winners_publishes_them_under_the_current_config(
    tmp_path: Path,
) -> None:
    """A bound that selects the same winners, and the original config after it, publish them.

    Each run launches nothing and writes a generation recording its config, so status calls
    the published winners current and the next run with the same config replays them.
    """
    experiment = _two_phases(tmp_path)
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, terminal_callback=reports.append)

    for config in (_bounded(experiment), experiment):
        assert generation_ops._publication_holds(config, winners) is None
        assert run_experiment(config, terminal_callback=reports.append) == winners
        republished = reports[-1]
        assert republished.replayed_generation_id is None
        assert _launched_nothing(republished)
        assert published_generation_id(config) == republished.generation_id
        assert read_status(config)["published_config_matches_current"] is True
        phases = experiment_status(config)["phases"]
        assert isinstance(phases, list)
        assert [
            isinstance(phase, dict) and phase["winner_config_matches_current"] for phase in phases
        ] == [True, True]

        run_experiment(config, terminal_callback=reports.append)
        assert reports[-1].replayed_generation_id == republished.generation_id


def _renamed_metric(experiment: Experiment) -> Experiment:
    """Return ``experiment`` with its metric labelled ``eval_loss``, read by the same regex.

    :param Experiment experiment: Experiment from :func:`_two_phases`.
    :return Experiment: The same experiment under ``metric.name: eval_loss``.
    """
    return experiment.model_copy(
        update={"metric": experiment.metric.model_copy(update={"name": "eval_loss"})}
    )


def _recommented(experiment: Experiment) -> Experiment:
    """Return ``experiment`` with a new comment on its first phase.

    :param Experiment experiment: Experiment from :func:`_two_phases`.
    :return Experiment: The same experiment with phase ``a`` commented.
    """
    first, *rest = experiment.phases
    return experiment.model_copy(
        update={"phases": [first.model_copy(update={"comment": "coarse x"}), *rest]}
    )


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(_renamed_metric, id="metric-name"),
        pytest.param(_recommented, id="phase-comment"),
    ],
)
def test_a_relabelled_config_republishes_the_winners_under_its_labels(
    tmp_path: Path, edit: Callable[[Experiment], Experiment]
) -> None:
    """A label the fingerprint leaves out still reaches the published record on disk.

    The edit keeps every study and winner, so the run launches nothing, yet the summary and
    each ``winner.yaml`` it publishes carry the edited metric name and phase comments.
    """
    experiment = _two_phases(tmp_path)
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, terminal_callback=reports.append)
    first = reports[0].generation_id
    config = edit(experiment)

    assert run_experiment(config, terminal_callback=reports.append) == winners
    republished = reports[-1]
    assert republished.replayed_generation_id is None
    assert _launched_nothing(republished)
    assert republished.generation_id != first
    assert published_generation_id(config) == republished.generation_id
    summary = yaml.safe_load(
        _generation_summary_path(config, republished.generation_id).read_text()
    )
    assert summary["metric"] == _metric_semantics_payload(config.metric)
    assert summary["phase_plan"] == [
        {"name": phase.name, "comment": phase.comment} for phase in config.phases
    ]
    for name, winner in winners.items():
        record = yaml.safe_load(
            _generation_winner_path(config, republished.generation_id, name).read_text()
        )
        assert record["metric"] == {config.metric.name: winner.metric, "goal": config.metric.goal}
    assert read_status(config)["metric"] == _metric_semantics_payload(config.metric)

    run_experiment(config, terminal_callback=reports.append)
    assert reports[-1].replayed_generation_id == republished.generation_id


def test_an_interrupted_launch_free_publication_is_finished_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C between a launch-free run's claim and its publication keeps the old publication.

    The next run under the same config launches nothing and publishes the winners.
    """
    experiment = _two_phases(tmp_path)
    winners = run_experiment(experiment)
    first = published_generation_id(experiment)
    bounded = _bounded(experiment)
    reports: list[TerminalReport] = []

    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(generation_ops, "_publish_generation", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_experiment(bounded, terminal_callback=reports.append)
    assert _generation_dir(_experiment_dir(experiment), reports[0].generation_id).is_dir()
    assert published_generation_id(bounded) == first

    assert run_experiment(bounded, terminal_callback=reports.append) == winners
    assert _launched_nothing(reports[1])
    assert published_generation_id(bounded) == reports[1].generation_id
    assert read_status(bounded)["published_config_matches_current"] is True


@pytest.mark.parametrize(
    ("change", "error"),
    [
        pytest.param(
            {"provenance": {"revision": "rev-2"}},
            StudyFingerprintMismatchError,
            id="fingerprint",
        ),
        pytest.param({"n_trials": 1}, TrialTargetRefusedError, id="lowered-target"),
    ],
)
def test_a_refused_run_leaves_no_generation_and_both_pointers_as_they_were(
    tmp_path: Path, change: dict[str, object], error: type[Exception]
) -> None:
    """A refusal before any trial launches leaves the tree exactly as the last real run left it."""
    experiment = _two_phases(tmp_path)
    run_experiment(experiment)
    before = _tree(experiment)
    if "n_trials" in change:
        phases = [phase.model_copy(update=change) for phase in experiment.phases]
        refused = experiment.model_copy(update={"phases": phases})
    else:
        refused = experiment.model_copy(update=change)
    reports: list[TerminalReport] = []

    with pytest.raises(error):
        run_experiment(refused, terminal_callback=reports.append)

    assert reports[0].primary_error is not None
    assert not _generation_dir(_experiment_dir(experiment), reports[0].generation_id).exists()
    assert _tree(experiment) == before


def test_an_aborted_run_keeps_its_generation_and_the_refused_reruns_add_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Trials launched before an abort keep their generation; later refusals still print."""
    config = write_experiment(
        tmp_path / "exp.yaml",
        trial_command=_ECHO,
        metric={
            "extractor": {"type": "log_regex", "pattern": r"x=(?P<value>[0-9.eE+-]+)"},
            "max": 0.0,
        },
        storage="auto",
        workdir=str(tmp_path / "runs"),
        provenance={"revision": "rev-1"},
        phases=[
            {
                "name": "p",
                "n_trials": 4,
                "max_consecutive_failures": 2,
                "sampler": {"type": "grid"},
                "search_space": {"x": {"type": "categorical", "choices": [2, 4, 6, 8]}},
            }
        ],
    )
    experiment = load_experiment(config)
    assert isinstance(experiment, Experiment)

    assert invoke_cli_boundary(["run", str(config)], monkeypatch) != 0
    assert "stopped after" in capsys.readouterr().err
    before = _tree(experiment)
    [aborted] = before[0]
    record = yaml.safe_load(_generation_record_path(experiment, aborted).read_text())
    assert record["state"] == "failed"
    assert read_status(experiment)["current_generation_id"] == aborted

    for refused_by, argv in (
        ("stopped in an earlier run", []),
        ("different config", ["--set", "provenance.revision=rev-2"]),
    ):
        assert invoke_cli_boundary(["run", str(config), *argv], monkeypatch) != 0
        assert refused_by in capsys.readouterr().err
        assert _tree(experiment) == before
        assert read_status(experiment)["current_generation_id"] == aborted
