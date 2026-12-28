"""Read status, tables and winners under the semantics their run recorded, over whole, torn and damaged journals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phasesweep import run_experiment
from phasesweep.config.models import Metric, Phase
from phasesweep.config.search import IntParam, Sampler
from phasesweep.engine.errors import PublishedStudyMissingError
from phasesweep.engine.read import read_result, read_trial_tables
from phasesweep.errors import ProcessCleanupUncertainError
from phasesweep.evidence.models import LogRegexExtractor
from tests.conftest import (
    count_launches,
    make_experiment,
    read_status,
    write_flaky_trainer,
    write_param_echo_trainer,
    write_trainer,
)
from tests.ledger_fixtures import materialize, tree_snapshot


@pytest.mark.integration
def test_journal_partial_final_record_reads_as_optuna_does_and_is_repaired_before_writes(
    tmp_path: Path,
) -> None:
    """A final record cut off by a kill hides no earlier trial from status, which leaves it, and the next run repairs it without training again."""
    trainer, launches = write_flaky_trainer(tmp_path, failures=0)
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=2)
    winner = run_experiment(experiment)["p"]
    journal = tmp_path / "studies.journal"
    whole = journal.read_bytes()
    journal.write_bytes(whole + b'{"op_code": 9, "tri')

    (phase,) = read_status(experiment)["phases"]
    assert (phase["trials"], phase["published_study_unavailable"]) == ({"COMPLETE": 2}, False)
    assert journal.read_bytes() == whole + b'{"op_code": 9, "tri'

    assert run_experiment(experiment)["p"].attempt_id == winner.attempt_id
    assert count_launches(launches) == 2
    assert journal.read_bytes().startswith(whole)
    assert all(json.loads(line) for line in journal.read_text().splitlines())


@pytest.mark.parametrize("damage", ["corrupt", "rolled-back"])
@pytest.mark.integration
def test_a_journal_that_lost_published_trials_is_readable_and_never_trained_on(
    tmp_path: Path, damage: str
) -> None:
    """A journal damaged before its end, or restored from an older backup, leaves the published winner readable, says its study is unavailable, and refuses a run that would train the lost trials again."""
    trainer, launches = write_flaky_trainer(tmp_path, failures=0)
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=1)
    winner = run_experiment(experiment)["p"]
    journal = tmp_path / "studies.journal"
    backup = journal.read_bytes()
    raised = experiment.phases[0].model_copy(update={"n_trials": 3})
    experiment = experiment.model_copy(update={"phases": [raised]})
    run_experiment(experiment)
    if damage == "rolled-back":
        journal.write_bytes(backup)
    else:
        first, rest = journal.read_bytes().split(b"\n", 1)
        journal.write_bytes(first + b"\nnot a record\n" + rest)
    before = tree_snapshot(tmp_path)

    status = read_status(experiment)
    (phase,) = status["phases"]
    assert status["publication_integrity"] == "ok"
    assert phase["published_study_unavailable"] is True
    assert phase["trial_data_available"] is (damage == "rolled-back")
    _, (published,) = read_result(experiment)
    assert published.trial_number == winner.trial_number
    assert tree_snapshot(tmp_path) == before

    error = PublishedStudyMissingError if damage == "rolled-back" else ProcessCleanupUncertainError
    with pytest.raises(error):
        run_experiment(experiment)
    assert count_launches(launches) == 3


@pytest.mark.integration
def test_trial_table_marks_only_rows_in_the_winners_selecting_study(tmp_path: Path) -> None:
    """After a changed goal, the table of the new reading stars its own winner. The old reading has no table until a run goes back to it, which stars the winner it had."""
    metric = Metric(extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9]+)"))
    phase = Phase(
        name="p",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="grid"),
        search_space={"x": IntParam(type="int", low=1, high=2)},
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_param_echo_trainer(tmp_path),
        metric=metric,
        phases=[phase],
    )
    changed = experiment.model_copy(
        update={"metric": metric.model_copy(update={"goal": "maximize"})}
    )
    first, latest = run_experiment(experiment)["p"], run_experiment(changed)["p"]
    assert first.trial_number != latest.trial_number

    starred = [row["trial"] for row in read_trial_tables(changed).phases[0].rows if row["winner"]]
    assert starred == [latest.trial_number]
    assert not read_trial_tables(experiment).phases[0].rows
    run_experiment(experiment)
    starred = [
        row["trial"] for row in read_trial_tables(experiment).phases[0].rows if row["winner"]
    ]
    assert starred == [first.trial_number]


def test_published_result_is_not_reinterpreted_by_config_drift(tmp_path: Path) -> None:
    """A result published under one metric and goal keeps them, and its winner, when the config that reads it names others; only an appended phase still matches it."""
    published = materialize("current-journal", tmp_path, mode="tree").experiment
    drifted = published.model_copy(
        update={
            "metric": Metric(
                name="y",
                goal="maximize",
                extractor=LogRegexExtractor(type="log_regex", pattern=r"y=(?P<value>[0-9.]+)"),
            ),
            "phases": [
                published.phases[0].model_copy(
                    update={"search_space": {"a": IntParam(type="int", low=100, high=110)}}
                )
            ],
        }
    )

    status, (winner,) = read_result(drifted)

    assert (status.metric["name"], status.metric["goal"]) == ("objective", "minimize")
    assert winner.effective_overrides == {"a": 1}
    assert winner.config_matches_current is status.published_config_matches_current is False

    appended = Phase(name="next", n_trials=1, gpu_policy="none")
    extended = published.model_copy(update={"phases": [*published.phases, appended]})
    status, (winner,) = read_result(published, comparison_experiment=extended)
    assert winner.config_matches_current is status.published_config_matches_current is True


@pytest.mark.integration
def test_read_trial_tables_marks_winner_and_infeasible(tmp_path: Path) -> None:
    """The columns ``trials.csv`` carries hold each trial's own state, value and reason, and only the published winner is starred."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os, sys
        trial = os.environ["PHASESWEEP_TRIAL_ID"]
        if trial == "2":
            sys.exit(1)
        print("x=" + {"0": "0.5", "1": "2.0"}[trial])
        """,
    )
    metric = Metric(
        extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.]+)"), max=1.5
    )
    experiment = make_experiment(
        persistent=tmp_path, trainer=trainer, metric=metric, n_trials=3, gpu_policy="none"
    )
    run_experiment(experiment)

    (table,) = read_trial_tables(experiment).phases

    assert table.columns == (
        "trial",
        "state",
        "value",
        "params",
        "duration_s",
        "trial_dir",
        "reason",
        "winner",
    )
    assert [(row["trial"], row["state"], row["value"], row["winner"]) for row in table.rows] == [
        (0, "COMPLETE", 0.5, "*"),
        (1, "INFEASIBLE", 2.0, ""),
        (2, "FAIL", None, ""),
    ]
    assert [Path(str(row["trial_dir"])).name.split("__")[0] for row in table.rows] == [
        "trial_00000",
        "trial_00001",
        "trial_00002",
    ]
    assert table.rows[0]["reason"] is None
    assert "max=1.5" in str(table.rows[1]["reason"])
    assert "exit code 1" in str(table.rows[2]["reason"])
