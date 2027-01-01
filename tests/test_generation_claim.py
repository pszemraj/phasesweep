"""A generation exists only for an invocation that launches a trial or publishes.

A run publishes unless the publication holds its winners under the current config.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import (
    ExecutionContext,
    Experiment,
    Phase,
    _metric_semantics_payload,
)
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    PhaseAbortRefusedError,
    StudyFingerprintMismatchError,
)
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_path,
    _generation_summary_path,
    _generation_winner_path,
    _generations_dir,
    _last_successful_generation_path,
)
from tests.conftest import make_experiment, phase_trials, read_status
from tests.experiments import repeats_phase
from tests.ledger_fixtures import published_generation_id

pytestmark = pytest.mark.integration

_ECHO = "echo x=0.5 {overrides}"


def _tree(experiment: Experiment) -> tuple[list[str], bytes | None, bytes | None]:
    """Return the sorted generation ids and the bytes of the current and last-success pointers."""
    root = _generations_dir(_experiment_dir(experiment))
    names = sorted(path.name for path in root.iterdir()) if root.is_dir() else []
    current, published = (
        path.read_bytes() if path.exists() else None
        for path in (_generation_path(experiment), _last_successful_generation_path(experiment))
    )
    return names, current, published


def _two_phases(tmp_path: Path) -> Experiment:
    """Build a persistent two-phase experiment whose echo trainer always measures 0.5."""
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


def test_changed_passthrough_values_keep_the_publication_current(tmp_path: Path) -> None:
    """A run or a resume that launches nothing replays the publication and writes nothing, also under new values of ``TMPDIR`` and a listed pass-through name."""

    def experiment(tmpdir: str, proxy: str) -> Experiment:
        return _two_phases(tmp_path).model_copy(
            update={
                "env": {"TMPDIR": tmpdir, "PS_PROXY": proxy},
                "execution": ExecutionContext(passthrough_env=["PS_PROXY"]),
            }
        )

    first = experiment(str(tmp_path), "first")
    changed = experiment(str(tmp_path / "runs"), "second")
    winners = run_experiment(first)
    before = _tree(first)

    for config, from_phase in ((first, None), (first, "b"), (changed, None)):
        assert run_experiment(config, from_phase=from_phase) == winners
        assert _tree(first) == before
    assert read_status(changed)["published_config_matches_current"] is True


def test_a_moved_repeat_winner_replays_with_tuple_overrides(tmp_path: Path) -> None:
    """Replay preserves each member's evidence after a move and publishes again if the requested target changes."""
    phase = repeats_phase(n_trials=4, fixed_overrides={"layers": (8, 16)})
    experiment = make_experiment(persistent=tmp_path, trial_command=_ECHO, phases=[phase])
    winner = run_experiment(experiment)["p"]
    assert winner.repeats is not None and len(winner.repeats["members"]) == 3
    assert all(member["objective_provenance"] for member in winner.repeats["members"])
    generation = published_generation_id(experiment)
    assert generation is not None
    record = yaml.safe_load(_generation_winner_path(experiment, generation, "p").read_text())
    assert winner.effective_overrides["layers"] == (8, 16)
    assert record["effective_overrides"]["layers"] == [8, 16]
    assert record["repeats"] == winner.repeats

    before = _tree(experiment)
    workdir = Path(experiment.workdir).rename(tmp_path / "renamed")
    moved = experiment.model_copy(update={"workdir": str(workdir)})
    assert run_experiment(moved)["p"] == winner
    assert _tree(moved) == before

    reduced = moved.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 3})]})
    assert run_experiment(reduced)["p"].completion["requested_trials"] == 3
    assert published_generation_id(reduced) != generation
    assert len(phase_trials(reduced, "p")) == 3


def test_a_relabelled_config_republishes_the_winners_under_its_labels(tmp_path: Path) -> None:
    """A new metric bound, metric name or phase comment that keeps the winners launches nothing, publishes them once under the edited config, and replays from then on."""
    experiment = _two_phases(tmp_path)
    winners = run_experiment(experiment)
    first, second = experiment.phases
    bounded = experiment.metric.model_copy(update={"max": 100.0})
    renamed = experiment.metric.model_copy(update={"name": "eval_loss"})
    commented = [first.model_copy(update={"comment": "coarse x"}), second]

    for config in (
        experiment.model_copy(update={"metric": bounded}),
        experiment.model_copy(update={"metric": renamed, "phases": commented}),
        experiment,
    ):
        earlier = published_generation_id(config)
        assert run_experiment(config) == winners
        republished = published_generation_id(config)
        assert republished is not None and republished != earlier
        summary = yaml.safe_load(_generation_summary_path(config, republished).read_text())
        assert summary["metric"] == _metric_semantics_payload(config.metric)
        assert [plan["comment"] for plan in summary["phase_plan"]] == [
            phase.comment for phase in config.phases
        ]
        record = yaml.safe_load(_generation_winner_path(config, republished, "a").read_text())
        assert config.metric.name in record["metric"]
        assert read_status(config)["published_config_matches_current"] is True

        run_experiment(config)
        assert published_generation_id(config) == republished
    assert [len(phase_trials(experiment, name)) for name in ("a", "b")] == [2, 2]


def test_a_refused_run_leaves_no_generation_and_both_pointers_as_they_were(tmp_path: Path) -> None:
    """A run stopped by its failure limit keeps the generation it launched trials in, and the refused reruns after it add none and keep both pointers."""
    published = _two_phases(tmp_path)
    run_experiment(published)
    failing = published.model_copy(
        update={
            "phases": [
                published.phases[0].model_copy(
                    update={"n_trials": 6, "max_consecutive_failures": 2}
                )
            ],
            "trial_command": "false {overrides}",
            "workdir": str(tmp_path / "failing"),
            "storage": f"journal:///{tmp_path}/failing.journal",
        }
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(failing)
    assert len(_tree(failing)[0]) == 1

    for experiment, error in (
        (published, StudyFingerprintMismatchError),
        (failing, PhaseAbortRefusedError),
    ):
        before = _tree(experiment)
        refused = (
            experiment
            if error is PhaseAbortRefusedError
            else experiment.model_copy(update={"provenance": {"revision": "rev-2"}})
        )
        with pytest.raises(error):
            run_experiment(refused)
        assert _tree(experiment) == before
