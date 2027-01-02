"""Report-only observations: recorded per trial, published with the winner, never ranked."""

from __future__ import annotations

import csv
import logging
from dataclasses import replace
from functools import partial
from pathlib import Path

import optuna
import pytest
import yaml

from phasesweep import run_experiment
from phasesweep.config.models import Observation
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.paths import _generation_winner_path, _phase_dir
from phasesweep.engine.read import _trial_table, read_result
from phasesweep.engine.selection import select_winner
from phasesweep.engine.state import (
    ATTEMPT_ID_ATTR,
    GATES_ATTR,
    GENERATION_ID_ATTR,
    OBJECTIVE_PROVENANCE_ATTR,
    OVERRIDES_ATTR,
    TRAINER_ENV_ATTR,
    TRAINER_ENV_DIGEST_ATTR,
    TRAINER_INPUT_ATTR,
    TRIAL_DIR_ATTR,
    constraint_attr,
    observed_attr,
)
from phasesweep.engine.trial import TrialResult, record_trial_result
from phasesweep.evidence.evaluation import GateResult
from phasesweep.evidence.models import JsonEnvelopeExtractor, JsonExtractor, LogRegexExtractor
from phasesweep.runtime.terminal import PhaseWarning
from phasesweep.tracking.publication import _accepted_projection
from tests.conftest import (
    invoke_cli,
    log_regex_provenance,
    make_experiment,
    study_name,
    write_experiment_config,
    write_trainer,
)
from tests.ledger_fixtures import published_generation_id


def _log_observation(name: str, pattern: str) -> Observation:
    """Return a ``log_regex`` observation reading ``pattern`` from stdout."""
    return Observation(name=name, extractor=LogRegexExtractor(type="log_regex", pattern=pattern))


def test_retry_replaces_optional_trial_results(tmp_path: Path) -> None:
    """A retained extraction retry replaces optional evidence across all result readers."""
    storage = f"journal:///{tmp_path / 'retry.journal'}"
    study = optuna.create_study(study_name="retry", storage=_resolve_storage(storage))
    trial = study.ask()
    for key, value in {
        ATTEMPT_ID_ATTR: "attempt",
        GENERATION_ID_ATTR: "generation",
        OVERRIDES_ATTR: "{}",
        TRAINER_ENV_ATTR: {},
        TRAINER_ENV_DIGEST_ATTR: "a" * 64,
        TRAINER_INPUT_ATTR: {"schema_version": 1},
        TRIAL_DIR_ATTR: str(tmp_path / "runs" / "retry" / "p" / "trial_00000__attempt"),
    }.items():
        trial.set_user_attr(key, value)
    record = partial(record_trial_result, trial_dir=tmp_path, attempt_id="attempt")
    original = TrialResult(
        metric=1.0,
        constraints={"old": 2.0},
        return_code=0,
        duration_seconds=1.0,
        gate_results=[GateResult("required_file", True, "present")],
        objective_provenance=log_regex_provenance(),
        observed={"old": 3.0, "kept": 4.0},
    )
    for key, value in record(trial.user_attrs, original).items():
        trial.set_user_attr(key, value)

    study = optuna.load_study(study_name="retry", storage=_resolve_storage(storage))
    retained = study.get_trials()[0]
    retried = optuna.Trial(study, retained._trial_id)
    for key, value in record(
        retried.user_attrs,
        replace(original, metric=0.5, constraints={}, gate_results=None, observed={"kept": 5.0}),
    ).items():
        retried.set_user_attr(key, value)
    study.tell(retried, 0.5)
    completed = study.get_trials()[0]
    assert completed.user_attrs[constraint_attr("old")] is None
    assert completed.user_attrs[observed_attr("old")] is None
    assert completed.user_attrs[GATES_ATTR] is None

    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1)
    assert select_winner(study, experiment, emit_advisories=False).observed == {"kept": 5.0}
    table = _trial_table(experiment, experiment.phases[0], study, None)
    assert table.rows[0][observed_attr("old")] is None
    assert table.rows[0][observed_attr("kept")] == 5.0
    projection = _accepted_projection(completed, {}, experiment)
    assert projection["summary"]["observed"] == {"kept": 5.0}
    assert projection["summary"]["constraints"] == {}
    assert "phasesweep.observed.old" not in projection["metrics"]
    assert "phasesweep.constraint.old" not in projection["metrics"]

    failed = study.ask()
    rejected = TrialResult(
        metric=None,
        constraints={},
        return_code=0,
        duration_seconds=1.0,
        failure_reason="missing evidence",
    )
    for key, value in record(failed.user_attrs, original).items():
        failed.set_user_attr(key, value)
    for key, value in record(failed.user_attrs, rejected).items():
        failed.set_user_attr(key, value)
    assert failed.user_attrs[OBJECTIVE_PROVENANCE_ATTR] is None
    assert failed.user_attrs[constraint_attr("old")] is None
    assert failed.user_attrs[observed_attr("old")] is None

    fresh = study.ask()
    for key, value in record(fresh.user_attrs, rejected).items():
        fresh.set_user_attr(key, value)
    assert OBJECTIVE_PROVENANCE_ATTR not in fresh.user_attrs
    assert GATES_ATTR not in fresh.user_attrs
    assert constraint_attr("old") not in fresh.user_attrs
    assert observed_attr("old") not in fresh.user_attrs


def test_observe_failure_records_nothing_and_keeps_trial_complete(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed or non-finite read warns and records nothing; the trial and winner are unaffected."""
    caplog.set_level(logging.WARNING, logger="phasesweep")
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os
        trial = os.environ["PHASESWEEP_TRIAL_ID"]
        print("x=" + {"0": "0.5", "1": "1.0", "2": "2.0"}[trial])
        if trial != "1":
            print("mem=" + {"0": "3.0", "2": "5.0"}[trial])
        print("bad=inf")
        """,
    )
    storage = f"journal:///{tmp_path / 'observe.journal'}"
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        storage=storage,
        trainer=trainer,
        n_trials=3,
        observe=[
            _log_observation("mem", r"mem=(?P<value>[0-9.]+)"),
            Observation(
                name="absent",
                extractor=JsonExtractor(type="json", path="never.json", key="v"),
            ),
            _log_observation("unbounded", r"bad=(?P<value>\S+)"),
        ],
    )

    winners = run_experiment(experiment)

    study = optuna.load_study(study_name=study_name(experiment), storage=_resolve_storage(storage))
    trials = study.get_trials(deepcopy=False)
    assert [t.state for t in trials] == [optuna.trial.TrialState.COMPLETE] * 3
    assert [t.user_attrs.get(observed_attr("mem")) for t in trials] == [3.0, None, 5.0]
    assert not any(
        observed_attr(name) in t.user_attrs for t in trials for name in ("absent", "unbounded")
    )
    messages = [record.getMessage() for record in caplog.records]
    for name in ("absent", "unbounded"):
        assert sum(f"observation {name} not recorded" in m for m in messages) == 3
    assert sum("observation mem not recorded" in m for m in messages) == 1
    # Each warning is a block the console draws in the phase column, led by its trial.
    blocks = [r.msg for r in caplog.records if "observation" in r.getMessage()]
    assert all(isinstance(block, PhaseWarning) for block in blocks)
    heads = [
        block.render(100, color=False)[0].partition(" not recorded")[0]
        for block in blocks
        if isinstance(block, PhaseWarning)
    ]
    observed = [(0, "absent"), (0, "unbounded"), (1, "mem"), (1, "absent"), (1, "unbounded")]
    observed += [(2, "absent"), (2, "unbounded")]
    assert heads == [f"p  warning: trial {trial}: observation {name}" for trial, name in observed]

    # The best metric wins whatever was observed, and its own values are published.
    assert winners["p"].trial_number == 0
    assert winners["p"].observed == {"mem": 3.0}
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    assert yaml.safe_load(_generation_winner_path(experiment, generation_id, "p").read_text())[
        "observed"
    ] == {"mem": 3.0}
    _, (published,) = read_result(experiment)
    assert published is not None
    assert published.observed == {"mem": 3.0}

    with (_phase_dir(experiment, "p") / "trials.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["user_attr:observed:mem"] for row in rows] == ["3.0", "", "5.0"]
    assert "user_attr:observed:absent" not in rows[0]


def test_validate_and_dry_run_name_each_observation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Both previews print one line per observation, so a mistyped key shows before a run."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        n_trials=1,
        observe=[
            Observation(
                name="heldout_f05",
                extractor=JsonExtractor(type="json", path="result.json", key="heldout_f05"),
            ),
            _log_observation("mem", r"mem=(?P<value>[0-9.]+)"),
            Observation(
                name="envelope",
                extractor=JsonEnvelopeExtractor(
                    type="json_envelope", objective_name="loss", split="test", policy="final"
                ),
            ),
        ],
    )
    config = tmp_path / "experiment.yaml"
    write_experiment_config(config, experiment)
    expected = [
        "observe heldout_f05 (report-only): json: path result.json, key heldout_f05",
        "observe mem (report-only): log_regex: file stdout.log, "
        "pattern mem=(?P<value>[0-9.]+), select last",
        "observe envelope (report-only): json_envelope: path result.json, "
        "objective_name loss, split test, policy final, evaluation_axis step",
    ]

    result = invoke_cli(["validate", str(config)], env={"COLUMNS": "500"})
    assert all(f"{line}\n" in result.output for line in expected)

    with caplog.at_level(logging.INFO, logger="phasesweep"):
        run_experiment(experiment, dry_run=True)
    assert all(f"{line}\n" in caplog.text for line in expected)
    assert not (tmp_path / "runs").exists()
