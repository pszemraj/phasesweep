"""Read status and winners under their recorded semantics, including partial results."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
import yaml
from optuna import Study

import phasesweep.engine.ledger as engine_ledger
import phasesweep.engine.read as engine_read
from phasesweep import run_experiment
from phasesweep.config.models import Experiment, Metric, Observation, Phase
from phasesweep.config.search import CategoricalParam, IntParam, Sampler
from phasesweep.engine.errors import NoFeasibleTrialError, PublishedStudyMissingError
from phasesweep.engine.generation import InvocationGeneration
from phasesweep.engine.locking import EXPERIMENT_LOCK_FILENAME, _experiment_lock
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_path,
    _generation_winner_path,
    _last_successful_generation_path,
)
from phasesweep.engine.publication import _resolve_publication_pointer
from phasesweep.engine.read import experiment_status, read_result, read_trial_tables, read_winners
from phasesweep.evidence.models import JsonExtractor, LogRegexExtractor
from phasesweep.runtime.json import JsonObject, json_object
from tests.conftest import (
    invoke_cli_boundary,
    make_experiment,
    new_phase_study,
    read_status,
    write_constant_trainer,
    write_experiment_config,
    write_param_echo_trainer,
    write_trainer,
)
from tests.ledger_fixtures import materialize, published_generation_id, tree_snapshot


def _journal_experiment(tmp_path: Path, *, published: bool) -> tuple[Experiment, Path, Path]:
    """Return an experiment whose journal holds a current study, published or only created.

    :param Path tmp_path: Test-owned directory for the tree and the journal.
    :param bool published: Read the current-journal golden fixture, whose
        journal holds published trials, instead of only creating and stamping
        a study.
    :return tuple[Experiment, Path, Path]: The experiment, its journal file,
        and its artifact root, which exists.
    """
    if published:
        materialized = materialize("current-journal", tmp_path, mode="tree")
        experiment, ledger = materialized.experiment, materialized.ledger_path
    else:
        ledger = tmp_path / "study.journal"
        experiment = make_experiment(workdir=tmp_path / "runs", storage=f"journal:///{ledger}")
        new_phase_study(experiment, "p")
        _experiment_dir(experiment).mkdir(parents=True, exist_ok=True)
    return experiment, ledger, _experiment_dir(experiment)


def _status_phases(experiment: Experiment) -> list[JsonObject]:
    """Return the first phase of every status surface a journal read feeds."""
    from phasesweep.mcp.redaction import status_payload
    from phasesweep.mcp.snapshots import run_result_snapshot

    status = read_result(experiment)[0]
    mcp_status = status_payload(
        "exp",
        run_result_snapshot(status, [], represented_config_fingerprint=None).status,
        {"run_id": "mcp-run"},
        tracking_delivery=None,
        result_source="current_shared_study",
        elapsed_seconds=None,
    )
    payloads: tuple[Mapping[str, object], ...] = (
        status.payload(),
        experiment_status(experiment),
        mcp_status,
    )
    first_phases: list[JsonObject] = []
    for payload in payloads:
        phases = payload["phases"]
        assert isinstance(phases, list)
        first_phases.append(json_object(phases[0]))
    return first_phases


@pytest.mark.parametrize("published", [False, True], ids=["unpublished", "published"])
@pytest.mark.parametrize("keep_prefix", [False, True], ids=["clobbered", "valid-prefix"])
@pytest.mark.parametrize("damage", ["operation", "middle-garbage"])
def test_journal_malformed_record_before_its_end_never_means_absent(
    tmp_path: Path, published: bool, keep_prefix: bool, damage: str
) -> None:
    """A record Optuna cannot replay, or a bad line another line follows, is refused everywhere."""
    from phasesweep.engine.errors import StudyStorageUnavailableError
    from phasesweep.errors import ProcessCleanupUncertainError

    experiment, ledger, root = _journal_experiment(tmp_path, published=published)
    original = ledger.read_bytes()
    last_record = original.rstrip(b"\n").split(b"\n")[-1] + b"\n"
    tail = {
        "operation": b"{}\n",
        "middle-garbage": b"not a journal record\n" + last_record,
    }[damage]
    damaged = (original if keep_prefix else b"") + tail
    ledger.write_bytes(damaged)
    # Every run takes the experiment's lock in its root; nothing else may change.
    with _experiment_lock(experiment):
        pass
    before = tree_snapshot(root)

    surfaces = _status_phases(experiment)
    for surface, phase in enumerate(surfaces):
        assert phase["trial_data_available"] is False
        assert phase["published_study_unavailable"] is published
        if surface == 2:  # MCP distinguishes unavailable counts from a known empty study.
            assert phase["trials"] is None
        else:
            assert not any(phase["trials"].values())
    assert surfaces[0]["running_attempts"] is None
    with pytest.raises(StudyStorageUnavailableError):
        engine_ledger.open_existing_studies(engine_ledger.validate_ledger(experiment))
    with pytest.raises(ProcessCleanupUncertainError):
        run_experiment(experiment)

    assert ledger.read_bytes() == damaged
    assert tree_snapshot(root) == before


@pytest.mark.parametrize("published", [False, True], ids=["unpublished", "published"])
@pytest.mark.parametrize("keep_prefix", [False, True], ids=["clobbered", "valid-prefix"])
@pytest.mark.parametrize("damage", ["garbage", "partial-json", "missing-newline"])
def test_journal_partial_final_record_reads_as_optuna_does_and_is_repaired_before_writes(
    tmp_path: Path, published: bool, keep_prefix: bool, damage: str
) -> None:
    """Reads skip a bad final line exactly as Optuna does; a write repairs it and proceeds.

    When the repair leaves nothing of the journal (``keep_prefix=False``) and a
    generation already published a winner from this study, the truncation still
    leaves that publication's evidence gone -- a real, later, unrelated refusal
    the repair cannot paper over.
    """
    from phasesweep.engine.errors import PublishedStudyMissingError

    experiment, ledger, root = _journal_experiment(tmp_path, published=published)
    original = ledger.read_bytes()
    complete = _status_phases(experiment)
    tail = {
        "garbage": b"not a journal record\n",
        "partial-json": b"{",
        "missing-newline": original.rstrip(b"\n").split(b"\n")[-1],
    }[damage]
    prefix = original if keep_prefix else b""
    damaged = prefix + tail
    ledger.write_bytes(damaged)
    before = tree_snapshot(root)

    for phase, undamaged in zip(_status_phases(experiment), complete, strict=True):
        assert phase["trial_data_available"] is True
        if keep_prefix:
            assert phase["trials"] == undamaged["trials"]
            assert phase["published_study_unavailable"] is False
        else:
            # Nothing before the bad line: Optuna reads no study at all.
            assert not any(phase["trials"].values())
            assert phase["published_study_unavailable"] is published
    loaded = engine_ledger.open_existing_studies(engine_ledger.validate_ledger(experiment))
    assert (experiment.phases[0].name in loaded) is keep_prefix

    if published and not keep_prefix:
        with pytest.raises(PublishedStudyMissingError):
            engine_ledger.claim_ledger(engine_ledger.validate_ledger(experiment))
        assert tree_snapshot(root) == before
    else:
        run_experiment(experiment)

    assert ledger.read_bytes().startswith(prefix)
    assert engine_ledger.validate_ledger(experiment).format_scan_failure is None


def test_journal_snapshot_stops_at_its_captured_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent append after the size check appears only in the next read."""
    journal = tmp_path / "study.journal"
    first = b'{"op_code": 0, "study_name": "first"}\n'
    second = b'{"op_code": 0, "study_name": "second"}\n'
    journal.write_bytes(first)
    fstat = engine_ledger.os.fstat

    def append_after_size_check(fd: int) -> engine_ledger.os.stat_result:
        captured = fstat(fd)
        with journal.open("ab") as output:
            output.write(second)
        return captured

    with monkeypatch.context() as boundary:
        boundary.setattr(engine_ledger.os, "fstat", append_after_size_check)
        captured = engine_ledger._read_journal(journal)
    assert captured is not None
    assert captured[0] == first
    assert captured[1] == [{"op_code": 0, "study_name": "first"}]
    assert journal.read_bytes() == first + second


@pytest.mark.parametrize("damage", ["missing", "corrupt", "rolled-back"])
@pytest.mark.integration
def test_published_status_distinguishes_absent_history_from_read_failure(
    tmp_path: Path, damage: str
) -> None:
    """A readable publication cannot authorize training against missing history."""
    from phasesweep.errors import PhaseSweepError, ProcessCleanupUncertainError

    experiment = make_experiment(
        persistent=tmp_path,
        n_trials=1,
        gpu_policy="none",
        trial_command="echo {overrides} x={trial_id}",
    )
    run_experiment(experiment)
    journal = tmp_path / "studies.journal"
    if damage == "rolled-back":
        backup = journal.read_bytes()
        experiment = _edited(experiment, n_trials=3)
        assert run_experiment(experiment)["p"].trial_number == 0
        journal.write_bytes(backup)
    elif damage == "missing":
        journal.unlink()
    else:
        journal.write_text("malformed journal\nnext record\n", encoding="utf-8")

    before = tree_snapshot(tmp_path)
    status = read_status(experiment)
    (phase,) = status["phases"]
    assert status["publication_integrity"] == "ok"
    assert phase["published_study_unavailable"] is True
    assert phase["trial_data_available"] is (damage != "corrupt")
    if damage == "rolled-back":
        assert phase["trials"] == {"COMPLETE": 1}
    if damage == "corrupt":
        # What a grid still retries is unknown without its trials, so the configured count stands.
        choices = CategoricalParam(type="categorical", choices=[1, 2])
        spare = _edited(
            experiment, n_trials=20, sampler=Sampler(type="grid"), search_space={"x": choices}
        )
        assert read_status(spare)["phases"][0]["n_trials"] == 20
    assert tree_snapshot(tmp_path) == before
    generation = _generation_path(experiment).read_bytes()
    pointer = _last_successful_generation_path(experiment).read_bytes()
    error = {
        # The tree's generation shows its journal existed, so the launch refuses before the lock.
        "missing": PhaseSweepError,
        "corrupt": ProcessCleanupUncertainError,
        "rolled-back": PublishedStudyMissingError,
    }[damage]
    with pytest.raises(error) as refused:
        run_experiment(experiment)
    if damage == "missing":
        assert f"Journal {journal.resolve()} is missing;" in str(refused.value)
    if damage == "rolled-back":
        assert "no longer holds all the trials it was selected from" in str(refused.value)
    assert _generation_path(experiment).read_bytes() == generation
    assert _last_successful_generation_path(experiment).read_bytes() == pointer


# --------------------------------------------------------------------------
# Published results are rendered under their own historical semantics, never
# reinterpreted through whatever config is loaded today. The golden fixture
# publishes phase ``p`` under the metric ``objective`` (minimize); each test
# edits the config that reads it.
# --------------------------------------------------------------------------


def _published(tmp_path: Path) -> Experiment:
    """Return the config that reads the golden fixture's published tree."""
    return materialize("current-journal", tmp_path, mode="tree").experiment


def _edited(experiment: Experiment, metric: Metric | None = None, **phase: object) -> Experiment:
    """Return ``experiment`` with its one phase, and optionally its metric, edited."""
    update: dict[str, object] = {"phases": [experiment.phases[0].model_copy(update=phase)]}
    if metric is not None:
        update["metric"] = metric
    return experiment.model_copy(update=update)


@pytest.mark.integration
def test_trial_table_marks_only_rows_in_the_winners_selecting_study(tmp_path: Path) -> None:
    """The same attempt can have different rankings in different reading studies."""
    metric = Metric(extractor=LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9]+)"))
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_param_echo_trainer(tmp_path),
        metric=metric,
        phases=[
            Phase(
                name="p",
                n_trials=2,
                gpu_policy="none",
                sampler=Sampler(type="grid"),
                search_space={"x": IntParam(type="int", low=1, high=2)},
            )
        ],
    )
    first = run_experiment(experiment)["p"]
    changed = experiment.model_copy(
        update={"metric": metric.model_copy(update={"goal": "maximize"})}
    )
    latest = run_experiment(changed)["p"]
    assert first.study_name != latest.study_name
    assert first.trial_number != latest.trial_number
    assert [row["trial"] for row in read_trial_tables(changed).phases[0].rows if row["winner"]] == [
        latest.trial_number
    ]

    historical = read_trial_tables(experiment)
    assert historical.winner_generations["p"][1]
    assert len(historical.phases[0].rows) == 2
    assert all(not row["winner"] for row in historical.phases[0].rows)


def test_pinned_generation_counts_the_verdicts_of_its_producing_study(tmp_path: Path) -> None:
    """The addressed study reports new readings while a generation retains its own outcomes."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=write_constant_trainer(tmp_path),
        metric=Metric(extractor=JsonExtractor(type="json", path="r.json", key="missing")),
        phases=[Phase(name="p", n_trials=1, gpu_policy="none")],
    )
    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)
    initial = read_status(experiment)
    generation = initial["current_generation_id"]
    assert generation is not None
    assert initial["phases"][0]["generation_trials"] == {"FAIL": 1}

    changed = experiment.model_copy(
        update={"metric": Metric(extractor=JsonExtractor(type="json", path="r.json", key="x"))}
    )
    run_experiment(changed)
    [phase] = read_status(changed, generation_id=generation)["phases"]
    assert phase["trials"] == {"COMPLETE": 1}
    assert phase["generation_trials"] == {"FAIL": 1}


def test_published_result_is_not_reinterpreted_by_config_drift(tmp_path: Path) -> None:
    """Publish objective/minimize, reload as y/maximize: the result keeps its own semantics.

    Status must not label the official generation with the *current* metric
    name and inverted goal, and winner parsing must not silently drop the
    actual winner because the current metric key is absent from the
    historical file.
    """
    drifted = _edited(
        _published(tmp_path),
        Metric(
            name="y",
            goal="maximize",
            extractor=LogRegexExtractor(type="log_regex", pattern=r"y=(?P<value>[0-9.eE+-]+)"),
        ),
        comment="new hypothesis",
        search_space={"a": IntParam(type="int", low=100, high=110)},
    )

    status = read_status(drifted)
    assert status["is_published"] is True
    assert status["metric"]["name"] == "objective"
    assert status["metric"]["goal"] == "minimize"
    assert status["result_context"] == "represented_generation"
    assert status["published_config_matches_current"] is False
    assert status["phases"][0]["winner_present"] is True

    result_status, winners = read_result(drifted)
    assert len(winners) == 1
    assert winners[0].config_matches_current is False
    assert result_status.published_config_matches_current is False
    assert winners[0].effective_overrides == {"a": 1}
    assert (result_status.metric["name"], result_status.metric["goal"]) == (
        "objective",
        "minimize",
    )


@pytest.mark.parametrize("change", ["append", "prepend", "phase"])
def test_config_agreement_uses_the_producing_phase_prefix(tmp_path: Path, change: str) -> None:
    """Live and frozen results preserve agreement only for an unchanged producing prefix."""
    from phasesweep.mcp.snapshots import capture_result_snapshot

    published = _published(tmp_path)
    extra = Phase(name="next", n_trials=1, gpu_policy="none")
    if change == "append":
        phases = [*published.phases, extra]
    elif change == "prepend":
        phases = [extra, *published.phases]
    else:
        phases = [published.phases[0].model_copy(update={"fixed_overrides": {"changed": True}})]
    comparison = published.model_copy(update={"phases": phases})

    status, (winner,) = read_result(published, comparison_experiment=comparison)

    assert status.published_config_matches_current is (change == "append")
    assert winner.config_matches_current is (change == "append")
    original_snapshot = capture_result_snapshot(published)
    assert isinstance(original_snapshot["represented_config_fingerprint"], str)
    comparison_snapshot = capture_result_snapshot(comparison)
    assert comparison_snapshot["represented_config_fingerprint"] == (
        original_snapshot["represented_config_fingerprint"] if change == "append" else None
    )


def test_published_result_keeps_its_own_phase_plan_after_a_rename(tmp_path: Path) -> None:
    """A phase renamed after publication must not hide the published winner.

    ``phases`` stays the *current* config's progress view -- a run would have
    to produce a winner for ``q`` -- while ``result_phase_plan`` reports the
    plan the publication actually used, so a reader can enumerate it instead
    of concluding the publication is empty.
    """
    renamed = _edited(_published(tmp_path), name="q", comment="renamed phase")

    status = read_status(renamed)
    assert status["is_published"] is True
    assert status["result_phase_plan"] == ["p"]
    assert status["published_config_matches_current"] is False
    assert [phase["phase"] for phase in status["phases"]] == ["q"]
    assert status["phases"][0]["winner_present"] is False

    generation_id = status["represented_generation_id"]
    # Result readers follow the historical generation's recorded plan, not today's phases.
    result_status, (winner,) = read_result(renamed, generation_id=generation_id)
    assert winner.phase == "p"
    assert (result_status.metric["name"], result_status.metric["goal"]) == (
        "objective",
        "minimize",
    )


@pytest.mark.integration
def test_read_status_addresses_child_from_the_validated_parent_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Winner views and a child's study share parent records captured before the journal."""

    def plan(parent_trials: int) -> Experiment:
        return make_experiment(
            persistent=tmp_path,
            trainer=write_constant_trainer(tmp_path),
            phases=[
                Phase(
                    name="parent",
                    n_trials=parent_trials,
                    gpu_policy="none",
                    allow_partial_grid=True,
                    sampler=Sampler(type="grid"),
                    search_space={"x": CategoricalParam(type="categorical", choices=[1, 2])},
                ),
                Phase(name="child", n_trials=1, gpu_policy="none", inherits=["parent"]),
            ],
        )

    run_experiment(plan(1))
    experiment = plan(2)
    publication = _resolve_publication_pointer(experiment)
    assert publication.state == "ok"
    generation_id = publication.generation_id
    assert generation_id is not None

    path = _generation_winner_path(experiment, generation_id, "parent")
    swapped = yaml.safe_load(path.read_text())
    published_x = swapped["effective_overrides"]["x"]
    swapped["effective_overrides"]["x"] = 500
    path.write_text(yaml.safe_dump(swapped), encoding="utf-8")
    monkeypatch.setattr(engine_read, "_resolve_publication_pointer", lambda _exp: publication)

    status = read_status(experiment)
    assert status["publication_integrity"] == "ok"
    assert status["phases"][1]["phase"] == "child"
    assert status["phases"][1]["trials"] == {"COMPLETE": 1}
    assert _resolve_publication_pointer(experiment).state == "failed"

    live_id = InvocationGeneration(
        experiment, requested_id="live", from_phase=None, config_file=None
    ).claim()
    live = _generation_winner_path(experiment, live_id, "parent")
    live.parent.mkdir(parents=True)
    swapped["effective_overrides"]["x"] = 3 - published_x
    live_winner = yaml.safe_dump(swapped)
    original_capture = engine_read.read_every_phase_study

    def capture_then_publish_parent(
        ledger: engine_ledger.ValidatedLedger,
        phase_names: Iterable[str],
        *,
        failures: dict[str, Exception] | None = None,
    ) -> dict[str, list[Study]]:
        """Finish the live parent just after the journal capture."""
        studies = original_capture(ledger, phase_names, failures=failures)
        live.write_text(live_winner)
        return studies

    monkeypatch.setattr(engine_read, "read_every_phase_study", capture_then_publish_parent)
    assert read_status(experiment)["phases"][1]["trials"] == {"COMPLETE": 1}
    live.unlink()
    trial_tables = read_trial_tables(experiment, latest=True)
    assert len(trial_tables.phases[1].rows) == 1
    assert trial_tables.winner_generations["parent"] == (generation_id, True)
    live.unlink()
    status = experiment_status(experiment)
    assert status["phases"][0]["winner_generation_id"] == generation_id
    live.unlink()
    status, winners = read_result(experiment, generation_id=live_id)
    assert not status.phases[0].winner_present and winners == []
    live.unlink()
    shown = read_winners(experiment).phases[0].winner
    assert shown is not None and shown.generation_id == generation_id
    status, (winner,) = read_result(experiment, generation_id=live_id)
    assert status.phases[0].winner_present and winner.generation_id == live_id


def _trial_id_trainer(tmp_path: Path, *, mem: dict[str, str] | None = None) -> Path:
    """Write a trainer by trial: 0 logs x=0.5, 1 logs x=2.0, and 2 exits nonzero.

    :param Path tmp_path: Directory to write the trainer into.
    :param dict[str, str] | None mem: Trial id to the ``mem=`` value it also logs, if any.
    :return Path: The trainer script.
    """
    logged = mem or {}
    return write_trainer(
        tmp_path / "trainer.py",
        f"""
        import os
        import sys

        trial = os.environ["PHASESWEEP_TRIAL_ID"]
        if trial == "2":
            sys.exit(1)
        print("x=" + {{"0": "0.5", "1": "2.0"}}[trial])
        mem = {logged!r}.get(trial)
        if mem is not None:
            print("mem=" + mem)
        """,
    )


_X_METRIC = LogRegexExtractor(type="log_regex", pattern=r"x=(?P<value>[0-9.eE+-]+)")


@pytest.mark.integration
def test_read_trial_tables_marks_winner_and_infeasible(tmp_path: Path) -> None:
    """Each trial reads under its real state, and only the published winner is starred."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_trial_id_trainer(tmp_path),
        metric=Metric(extractor=_X_METRIC, max=1.5),
        n_trials=3,
    )
    run_experiment(experiment)

    tables = read_trial_tables(experiment)

    assert tables.experiment == "t"
    assert tables.publication_integrity == "ok" and tables.publication_error is None
    assert tables.published_generation_id == published_generation_id(experiment)
    (table,) = tables.phases
    assert table.available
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
    rows = table.rows
    assert [row["trial"] for row in rows] == [0, 1, 2]
    # Trial 1 completed but breached the metric's max, so it never ranked; trial 2 failed.
    assert [row["state"] for row in rows] == ["COMPLETE", "INFEASIBLE", "FAIL"]
    assert [row["value"] for row in rows] == [0.5, 2.0, None]
    assert [row["winner"] for row in rows] == ["*", "", ""]
    for row in rows:
        assert isinstance(row["params"], dict) and set(row["params"]) == {"x"}
    duration = rows[0]["duration_s"]
    assert isinstance(duration, float) and duration > 0
    directories = [Path(str(row["trial_dir"])) for row in rows]
    assert [path.name.split("__")[0] for path in directories] == [
        "trial_00000",
        "trial_00001",
        "trial_00002",
    ]
    assert all(path.is_dir() for path in directories)
    assert rows[0]["reason"] is None
    assert "max=1.5" in str(rows[1]["reason"])
    assert "non-zero exit code 1" in str(rows[2]["reason"])


@pytest.mark.integration
def test_read_trial_tables_adds_one_column_per_observed_name(tmp_path: Path) -> None:
    """Every ``observed:<name>`` any trial recorded is a column, empty where a trial lacked it."""
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=_trial_id_trainer(tmp_path, mem={"0": "3.0", "1": "4.0"}),
        metric=Metric(extractor=_X_METRIC),
        observe=[
            Observation(
                name="mem",
                extractor=LogRegexExtractor(type="log_regex", pattern=r"mem=(?P<value>[0-9.]+)"),
            ),
            Observation(
                name="absent", extractor=JsonExtractor(type="json", path="never.json", key="v")
            ),
        ],
        n_trials=3,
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
        "observed:mem",
        "reason",
        "winner",
    )
    assert [row["observed:mem"] for row in table.rows] == [3.0, 4.0, None]


def test_experiment_status_has_a_publication_and_trial_counts(tmp_path: Path) -> None:
    """Report the published generation and phase counts from a real ledger."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    status = experiment_status(materialized.experiment)
    assert status["kind"] == "experiment"
    assert status["publication_integrity"] == "ok"
    assert status["published_generation_id"] == status["current_generation_id"]
    assert status["ledger_path"] == str(materialized.ledger_path.resolve())
    (phase,) = status["phases"]
    assert phase["trials"] == {"COMPLETE": 2}
    assert phase["winner"] is not None


def test_status_keeps_running_trials_visible_when_lock_probe_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unreadable experiment lock leaves readable trial data and disables idle-run advice."""
    experiment = make_experiment(persistent=tmp_path)
    new_phase_study(experiment, "p").ask()
    config = write_experiment_config(tmp_path / "config.yaml", experiment)
    # A directory where the lock file belongs cannot be opened as one.
    (_experiment_dir(experiment) / EXPERIMENT_LOCK_FILENAME).mkdir(parents=True)

    for flags, text in (([], "RUNNING: 1"), (["--trials"], "RUNNING")):
        assert invoke_cli_boundary(["status", str(config), *flags], monkeypatch) == 0
        captured = capsys.readouterr()
        assert text in captured.out
        assert "No run is active" not in captured.out
        assert not captured.err


@pytest.mark.integration
def test_status_reports_a_refused_parent_and_says_what_its_childs_counts_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both status forms print the parent's refusal once and say that the child's counts use the winner a run selects again."""
    parent = Phase(
        name="parent",
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"x": IntParam(type="int", low=0, high=9)},
    )
    child = Phase(name="child", n_trials=1, inherits=["parent"], gpu_policy="none")
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), phases=[parent, child]
    )
    run_experiment(experiment)
    lowered = experiment.model_copy(
        update={"phases": [parent.model_copy(update={"n_trials": 1}), child]}
    )
    config = write_experiment_config(tmp_path / "lowered.yaml", lowered)

    for flags in ([], ["--trials"]):
        assert invoke_cli_boundary(["status", str(config), *flags], monkeypatch) == 0
        output = " ".join(capsys.readouterr().out.replace("# ", " ").split())
        refusal = "Phase 'parent' already has 2 finished trials; the config requests n_trials=1."
        assert output.count(refusal) == 1
        assert (
            "Phase 'child': counts use the last recorded winner of 'parent', which the next run "
            "selects again." in output
        )
