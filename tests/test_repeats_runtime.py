"""Repeats end to end: grouped draws, group winners, publication, evidence, and read views."""

from __future__ import annotations

import csv
import logging
import shutil
import statistics
from pathlib import Path

import optuna
import pytest

import phasesweep.engine.artifacts as artifact_io
from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.search import (
    CategoricalParam,
    IntParam,
    Repeats,
    Sampler,
    sampler_search_space,
)
from phasesweep.engine.attempts import _PreflightCleanupReport, _tell_recovered_trial
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.optuna import _build_sampler, _suggest
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
    _phase_dir,
)
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.engine.read import (
    experiment_status,
    read_result,
    read_status,
    read_trial_tables,
)
from phasesweep.mcp.redaction import status_payload
from phasesweep.mcp.snapshots import RunResultSnapshot, capture_result_snapshot
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.terminal import REPORT_LOGGER
from tests.conftest import (
    make_experiment,
    write_trainer,
)
from tests.ledger_fixtures import (
    published_generation_id,
    reseal_winner,
    winner_payload,
)


def _seed_trainer(tmp_path: Path) -> Path:
    """Drop a trainer whose objective is ``x + 0.1 * seed + 0.01 * y``."""
    return write_trainer(
        tmp_path / "trainer.py",
        """
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--out")
        parser.add_argument("--x", type=int, default=0)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--y", type=int, default=0)
        args, _ = parser.parse_known_args()
        print(f"x={args.x + 0.1 * args.seed + 0.01 * args.y}")
        """,
    )


def _repeats_phase(**overrides: object) -> Phase:
    """Return a seeded random phase that runs two configurations three times each."""
    base: dict[str, object] = {
        "name": "p",
        "n_trials": 6,
        "sampler": Sampler(type="random", seed=0),
        "search_space": {"x": IntParam(type="int", low=0, high=10)},
        "repeats": Repeats(key="seed", values=[0, 1, 2]),
    }
    base.update(overrides)
    return Phase.model_validate(base)


@pytest.mark.integration
def test_seeded_random_repeats_share_draws_per_slot_across_batches_and_workers(
    tmp_path: Path,
) -> None:
    """Every trial of a slot draws one configuration, however the trials were scheduled."""
    phase = _repeats_phase(
        search_space={"x": CategoricalParam(type="categorical", choices=list(range(1000)))}
    )
    assert phase.repeats is not None
    space = sampler_search_space(phase.search_space, phase.repeats)

    def sampled(storage: Path, batches: list[int], n_jobs: int = 1) -> list[tuple[int, int]]:
        resolved = _resolve_storage(f"journal:///{storage}")
        for n_trials in batches:
            study = optuna.create_study(
                study_name="slots::p",
                storage=resolved,
                sampler=_build_sampler(phase.sampler, phase.search_space, repeats=phase.repeats),
                load_if_exists=True,
            )
            study.optimize(
                lambda trial: float(sum(_suggest(trial, k, p) for k, p in space.items())),
                n_trials=n_trials,
                n_jobs=n_jobs,
            )
        loaded = optuna.load_study(study_name="slots::p", storage=resolved)
        return [(int(t.params["x"]), int(t.params["seed"])) for t in loaded.trials]

    expected = sampled(tmp_path / "single.journal", [6])
    assert [seed for _, seed in expected] == [0, 1, 2, 0, 1, 2]
    assert expected[0][0] == expected[1][0] == expected[2][0]
    assert expected[3][0] == expected[4][0] == expected[5][0]
    assert expected[0][0] != expected[3][0]
    assert expected == sampled(tmp_path / "pairs.journal", [2, 2, 2])
    assert expected == sampled(tmp_path / "parallel.journal", [6], n_jobs=3)


@pytest.mark.integration
def test_repeats_phase_runs_children_without_the_repeat_key(tmp_path: Path) -> None:
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_seed_trainer(tmp_path),
        phases=[
            _repeats_phase(),
            Phase(
                name="c",
                n_trials=1,
                inherits=["p"],
                sampler=Sampler(type="random", seed=0),
                search_space={"y": IntParam(type="int", low=0, high=3)},
            ),
        ],
    )

    winners = run_experiment(experiment)

    parent = winners["p"]
    assert parent.repeats is not None
    members = parent.repeats["members"]
    numbers = [member["trial_number"] for member in members]
    assert len(numbers) == 3 and numbers == sorted(numbers)
    # Seeded random runs one configuration per slot of three consecutive trials.
    assert numbers[-1] - numbers[0] == 2 and numbers[0] % 3 == 0
    assert [member["repeat"] for member in members] == [0, 1, 2]
    assert parent.trial_number == numbers[-1]
    assert parent.metric == statistics.fmean(member["metric"] for member in members)
    assert set(parent.params) == {"x"}
    assert "seed" not in parent.effective_overrides
    assert "seed" not in winners["c"].effective_overrides
    assert winners["c"].effective_overrides["x"] == parent.params["x"]
    assert _resolve_publication_pointer(experiment).state == "ok"

    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    published = winner_payload(experiment, generation_id)
    assert published["trial_number"] == numbers[-1]
    assert published["confound"]["ranked_groups"] == [[0, 1, 2], [3, 4, 5]]
    with (_phase_dir(experiment, "p") / "trials.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {"repeat_group", "param:seed", "param:x"} <= set(rows[0])
    assert [row["repeat_group"] for row in rows] == ["2", "2", "2", "5", "5", "5"]
    with (_phase_dir(experiment, "c") / "trials.csv").open() as handle:
        assert "repeat_group" not in next(csv.reader(handle))

    resumed = run_experiment(experiment, from_phase="c")
    assert resumed["p"].repeats == parent.repeats
    assert read_status(experiment)["publication_integrity"] == "ok"


@pytest.mark.integration
def test_child_repeats_a_key_its_parent_searched(tmp_path: Path) -> None:
    """A repeat value replaces the inherited value of a key an ancestor sampled, and is not exported."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_seed_trainer(tmp_path),
        phases=[
            Phase(
                name="p",
                n_trials=3,
                sampler=Sampler(type="random", seed=0),
                search_space={"y": IntParam(type="int", low=0, high=3)},
            ),
            Phase(
                name="c",
                n_trials=2,
                inherits=["p"],
                sampler=Sampler(type="grid"),
                repeats=Repeats(key="y", values=[10, 20]),
            ),
        ],
    )

    winners = run_experiment(experiment)

    assert set(winners["p"].params) == {"y"}
    child = winners["c"]
    assert child.repeats is not None
    # The trainer scores 0.01 * y, so a member that ran the parent's y would score at most 0.03.
    assert {member["repeat"]: member["metric"] for member in child.repeats["members"]} == (
        pytest.approx({10: 0.1, 20: 0.2})
    )
    assert child.params == {}
    assert "y" not in child.effective_overrides


def _repeats_publication(tmp_path: Path, **phase_overrides: object) -> tuple[Experiment, str]:
    """Publish one seeded random repeats phase and return it with its generation id."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_seed_trainer(tmp_path),
        phases=[_repeats_phase(**phase_overrides)],
    )
    run_experiment(experiment)
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    return experiment, generation_id


def _members(winner: JsonObject) -> list[JsonObject]:
    """Return the ``repeats.members`` records of a winner payload."""
    repeats = winner["repeats"]
    assert isinstance(repeats, dict)
    members = repeats["members"]
    assert isinstance(members, list) and all(isinstance(m, dict) for m in members)
    return [m for m in members if isinstance(m, dict)]


@pytest.mark.integration
def test_group_winner_repeats_block_is_manifest_validated(tmp_path: Path) -> None:
    """A repeat member's integer outside the float range invalidates the publication."""
    experiment, generation_id = _repeats_publication(tmp_path)
    winner = winner_payload(experiment, generation_id)
    _members(winner)[0]["metric"] = 10**400
    reseal_winner(experiment, generation_id, winner)

    pointer = _resolve_publication_pointer(experiment)
    assert pointer.state == "failed"
    assert pointer.error is not None
    assert "member metric is not a finite number" in pointer.error


@pytest.mark.integration
def test_manifest_binds_the_repeats_block_to_the_snapshot_axis(tmp_path: Path) -> None:
    """A repeat winner with plausible members from a different axis cannot be published."""
    experiment, generation_id = _repeats_publication(tmp_path)
    winner = winner_payload(experiment, generation_id)
    for member, value in zip(_members(winner), ("a", "b", "c"), strict=True):
        member["repeat"] = value
    reseal_winner(experiment, generation_id, winner)

    pointer = _resolve_publication_pointer(experiment)
    assert pointer.state == "failed"
    assert pointer.error is not None
    assert "repeats member values are not the configured repeats.values" in pointer.error


@pytest.mark.integration
def test_trial_tables_label_repeat_groups_and_star_every_winning_member(tmp_path: Path) -> None:
    """A repeats phase's table groups trials as trials.csv does and stars the whole winning group."""
    experiment, _ = _repeats_publication(tmp_path)
    _, (view,) = read_result(experiment)
    assert view is not None and view.repeats is not None

    (table,) = read_trial_tables(experiment).phases

    assert table.columns == (
        "trial",
        "state",
        "value",
        "params",
        "duration_s",
        "trial_dir",
        "repeat_group",
        "winner",
    )
    assert [row["repeat_group"] for row in table.rows] == [2, 2, 2, 5, 5, 5]
    params = [row["params"] for row in table.rows]
    assert all(isinstance(p, dict) for p in params)
    assert [p.get("seed") for p in params if isinstance(p, dict)] == [0, 1, 2, 0, 1, 2]
    starred = [row["trial"] for row in table.rows if row["winner"] == "*"]
    assert len(starred) == 3
    assert starred == view.repeats["member_trials"]
    with (_phase_dir(experiment, "p") / "trials.csv").open() as handle:
        assert [row["repeat_group"] for row in csv.DictReader(handle)] == [
            str(row["repeat_group"]) for row in table.rows
        ]


@pytest.mark.integration
def test_trial_tables_group_rows_by_the_repeat_key_the_study_recorded(tmp_path: Path) -> None:
    """An edit to repeats.key leaves status --trials grouping the study's rows as selection does."""
    published, _ = _repeats_publication(tmp_path)
    edited = published.model_copy(
        update={"phases": [_repeats_phase(repeats=Repeats(key="y", values=[0, 1, 2]))]}
    )

    (table,) = read_trial_tables(edited).phases

    assert [row["repeat_group"] for row in table.rows] == [2, 2, 2, 5, 5, 5]


@pytest.mark.integration
def test_status_reports_the_target_the_engine_completes_at(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Retry headroom past whole repeat groups lapses in status once no failed member owes one."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=_seed_trainer(tmp_path), phases=[_repeats_phase(n_trials=4)]
    )
    with caplog.at_level(logging.INFO, logger=REPORT_LOGGER):
        run_experiment(experiment)
    lines = [str(r.msg) for r in caplog.records if r.name == REPORT_LOGGER]
    counts = [line.split()[7] for line in lines if "COMPLETE" in line.split()]
    assert counts == ["1/3", "2/3", "3/3"]

    (cli_phase,) = experiment_status(experiment)["phases"]
    assert (cli_phase["trials"], cli_phase["n_trials"]) == ({"COMPLETE": 3}, 3)
    (table,) = read_trial_tables(experiment).phases
    assert (table.finished, table.target) == (3, 3)
    frozen = RunResultSnapshot.model_validate(capture_result_snapshot(experiment)).status
    (mcp_phase,) = status_payload(
        "exp",
        frozen,
        {"run_id": "run"},
        tracking_delivery=None,
        result_source="frozen_run_snapshot",
        elapsed_seconds=None,
    )["phases"]
    assert (mcp_phase["target_finished_trials"], mcp_phase["remaining_trials"]) == (3, 0)


@pytest.mark.integration
def test_a_phase_without_a_study_reports_the_target_the_engine_completes_at(
    tmp_path: Path,
) -> None:
    """Status and the trial table report a seeded random repeats target the way the run will print it before the phase starts."""
    trainer = _seed_trainer(tmp_path)
    first = Phase(name="a", n_trials=1)
    run_experiment(make_experiment(persistent=tmp_path, trainer=trainer, phases=[first]))
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[first, _repeats_phase(n_trials=4)]
    )

    (_, fresh) = experiment_status(experiment)["phases"]
    (_, empty) = read_trial_tables(experiment).phases

    assert (fresh["n_trials"], empty.target) == (3, 3)


def test_a_recovered_trial_line_counts_against_the_effective_target(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Recovery's trial line reads 3/3 for a repeats phase whose n_trials sits one above a group."""
    experiment = make_experiment(persistent=tmp_path, phases=[_repeats_phase(n_trials=4)])
    phase = experiment.phases[0]
    study = optuna.create_study()
    for number in range(2):
        study.add_trial(
            optuna.trial.create_trial(
                value=float(number),
                params={"x": number},
                distributions={"x": optuna.distributions.IntDistribution(0, 10)},
            )
        )
    stale = study.ask().number
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=REPORT_LOGGER):
        _tell_recovered_trial(
            study,
            study.get_trials(deepcopy=False)[stale],
            1.0,
            (phase, experiment),
            report=_PreflightCleanupReport(),
        )
    (line,) = [str(r.msg) for r in caplog.records if r.name == REPORT_LOGGER]
    assert "  3/3  " in line


@pytest.mark.integration
def test_carried_repeat_winner_reads_without_older_publication(tmp_path: Path) -> None:
    """A carried repeat group's current result embeds every member's identity."""
    published, source_generation = _repeats_publication(tmp_path)
    # A new phase gives the next run trials to launch, so its generation carries p's winner.
    added = Phase.model_validate(
        {
            "name": "q",
            "n_trials": 1,
            "sampler": Sampler(type="random", seed=0),
            "fixed_overrides": {"y": 1},
        }
    )
    experiment = published.model_copy(update={"phases": [*published.phases, added]})
    carried = run_experiment(experiment)["p"]
    assert carried.generation_id == source_generation
    assert published_generation_id(experiment) != source_generation
    assert carried.repeats is not None
    expected = read_result(experiment)
    shutil.rmtree(_generation_dir(_experiment_dir(experiment), source_generation))

    assert read_result(experiment) == expected
    assert run_experiment(experiment)["p"].repeats == carried.repeats


@pytest.mark.integration
def test_recovery_rebuilds_trials_csv_by_the_repeat_grouping_its_study_recorded(
    tmp_path: Path,
) -> None:
    """A changed or renamed repeats phase still gets its recovered trials.csv, grouped as recorded.

    The recorded slots of three label the six trials 2, 2, 2, 5, 5, 5. A config that changed
    repeats.values to four seeds would slot them as 2, 2, 2, 3, 5, 5; a config that renamed the
    phase supplies no grouping at all, and only the study the attempt registry settled names it.
    """
    trainer = _seed_trainer(tmp_path)
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, phases=[_repeats_phase()])
    run_experiment(experiment)
    csv_path = _phase_dir(experiment, "p") / "trials.csv"
    study = optuna.load_study(
        study_name=next(
            name
            for name in optuna.get_all_study_names(_resolve_storage(experiment.resolved_storage))
            if name.startswith("t::p::")
        ),
        storage=_resolve_storage(experiment.resolved_storage),
    )
    changed = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        phases=[_repeats_phase(n_trials=8, repeats=Repeats(key="seed", values=[0, 1, 2, 3]))],
    )
    renamed = make_experiment(
        persistent=tmp_path, trainer=trainer, phases=[_repeats_phase(name="q")]
    )

    for config, studies, settled in ((changed, {"p": (study,)}, ()), (renamed, {}, (study,))):
        csv_path.unlink()
        artifact_io._refresh_recovered_trials_csv(studies, config, settled=settled)
        with csv_path.open() as handle:
            assert [row["repeat_group"] for row in csv.DictReader(handle)] == [
                "2",
                "2",
                "2",
                "5",
                "5",
                "5",
            ]
    assert not (_phase_dir(renamed, "q") / "trials.csv").exists()
