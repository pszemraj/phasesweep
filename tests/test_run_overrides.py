"""Derive a run from one config without editing or copying that config."""

import datetime
import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

import phasesweep.cli as cli_module
import phasesweep.engine.read as read_module
from phasesweep import load_experiment, run_experiment
from phasesweep.config.io import load_yaml_mapping
from phasesweep.config.models import Experiment, Phase
from phasesweep.config.run_overrides import apply_set
from phasesweep.engine.errors import (
    NoFeasibleTrialError,
    StudyFingerprintMismatchError,
    StudyStorageUnavailableError,
)
from phasesweep.engine.ledger import ValidatedLedger
from phasesweep.engine.locking import EXPERIMENT_LOCK_FILENAME
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_config_snapshot_path,
    _generation_dir,
    _generation_path,
    _last_successful_generation_path,
)
from phasesweep.engine.read import experiment_status, read_result
from phasesweep.engine.run import TerminalReport
from phasesweep.engine.state import PHASE_DECISION_ATTR, PHASE_RECOVERY_ATTR, Winner
from phasesweep.runtime.files import file_sha256
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    phase_study,
    record_accepted_partial_timeout,
    write_experiment_config,
    write_trainer,
)
from tests.experiments import phase_payload, write_experiment
from tests.ledger_fixtures import materialize, published_generation_id


def test_run_overrides_are_typed_validated_and_leave_yaml_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated dotted assignments update phase lists and top-level fields in memory."""
    path = write_experiment(
        tmp_path / "sweep.yaml",
        storage="auto",
        workdir="original",
        execution={"cwd": "."},
        phases=[phase_payload(n_trials=0)],
    )
    original = path.read_bytes()
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)

    experiment = _derived(
        path,
        monkeypatch,
        "workdir=derived",
        "experiment=smoke",
        "phases.0.n_trials=2",
        "phases.0.fixed_overrides={seed: 9, enabled: true}",
        "env.NOTE='a=b'",
    )
    assert experiment.experiment == "smoke"
    assert Path(experiment.workdir) == tmp_path / "derived"
    assert experiment.execution.cwd == str(tmp_path)
    assert experiment.phases[0].n_trials == 2
    assert experiment.phases[0].fixed_overrides == {"seed": 9, "enabled": True}
    assert experiment.env == {"NOTE": "a=b"}
    assert path.read_bytes() == original
    assert not (caller / "derived").exists()


def test_set_replaces_a_value_the_json_model_cannot_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A YAML date the config would refuse is no obstacle to an assignment that replaces it."""
    path = write_experiment(
        tmp_path / "sweep.yaml",
        phases=[phase_payload(fixed_overrides={"when": datetime.date(2024, 1, 1)})],
    )
    experiment = _derived(path, monkeypatch, "phases.0.fixed_overrides={seed: 9}")
    assert experiment.phases[0].fixed_overrides == {"seed": 9}


def test_derived_run_writes_its_overrides_to_the_config_snapshot(tmp_path: Path) -> None:
    """A real one-trial run uses the derived namespace and records its effective config."""
    path = write_experiment(
        tmp_path / "sweep.yaml",
        storage="auto",
        workdir="original",
        trial_command="echo x=0.5 {overrides}",
        metric={"extractor": {"type": "log_regex", "pattern": r"x=(?P<value>[0-9.]+)"}},
    )
    original = path.read_bytes()
    invoke_cli(
        [
            "run",
            str(path),
            "--set",
            "workdir=derived",
            "--set",
            "experiment=smoke",
            "--set",
            "phases.0.gpu_policy=none",
        ],
    )
    snapshots = list(
        (tmp_path / "derived" / "smoke" / "generations").glob("*/config.snapshot.yaml")
    )
    assert len(snapshots) == 1
    recorded = yaml.safe_load(snapshots[0].read_text(encoding="utf-8"))
    assert recorded["experiment"] == "smoke"
    assert recorded["workdir"] == str(tmp_path / "derived")
    assert path.read_bytes() == original
    assert not (tmp_path / "original").exists()

    for command in ("validate", "status", "show-winners"):
        inspected = invoke_cli(
            [command, str(path), "--set", "workdir=derived", "--set", "experiment=smoke"]
        )
        assert "smoke" in inspected.output or "trial_number: 0" in inspected.output


_MLFLOW_BLOCK = {"tracking_uri": "http://127.0.0.1:5000", "experiment_name": "t"}
_MLFLOW_METRIC = {"extractor": {"type": "mlflow", "metric_key": "x", "select": "last"}}


def test_sync_tracking_refuses_a_config_without_mlflow_before_looking_for_its_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no mlflow block and no run yet, the refusal is the one a finished run would also get."""
    path = write_experiment(tmp_path / "sweep.yaml", workdir="absent")

    assert invoke_cli_boundary(["sync-tracking", str(path)], monkeypatch) == 1

    message = capsys.readouterr().err
    assert message.startswith("phasesweep: This config has no `mlflow` block.\n")
    assert "No run has started" not in message


@pytest.mark.parametrize("empty_directory", [False, True])
@pytest.mark.parametrize("command", ["status", "show-winners", "sync-tracking"])
def test_study_reads_name_the_missing_directory(
    tmp_path: Path,
    command: str,
    empty_directory: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Study reads refuse a missing output tree instead of inventing empty results."""
    # sync-tracking refuses a config without an mlflow block before it looks for the study.
    tracked = (
        {"mlflow": _MLFLOW_BLOCK, "metric": _MLFLOW_METRIC} if command == "sync-tracking" else {}
    )
    path = write_experiment(tmp_path / "sweep.yaml", workdir="absent", **tracked)
    if empty_directory:
        (tmp_path / "absent" / "t").mkdir(parents=True)
    assert invoke_cli_boundary([command, str(path)], monkeypatch) == 1
    message = capsys.readouterr().err
    assert message == f"phasesweep: No run has started at {tmp_path / 'absent' / 't'}.\n"
    with pytest.raises(StudyStorageUnavailableError, match="No run has started at"):
        experiment_status(load_experiment(path))


@pytest.mark.integration
@pytest.mark.parametrize("continuation", ["topup", "append", "prepend_drift"])
def test_published_winner_survives_a_failed_later_generation(
    tmp_path: Path,
    continuation: str,
) -> None:
    """Failed continuations retain each winner's producing metric, annotations and trainer base."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import os, sys
        if os.environ['PHASESWEEP_TRIAL_ID'] != '0' or '--fail=1' in sys.argv or '--fail' in sys.argv:
            sys.exit(1)
        print('x=0.5')
    """,
    )
    experiment = make_experiment(
        persistent=tmp_path,
        trainer=trainer,
        n_trials=1,
        trainer_config={"caption": "original-base"},
        comment="original annotation",
    )
    run_experiment(experiment)
    published_id = published_generation_id(experiment)
    assert published_id is not None
    if continuation == "append":
        phases = [
            *experiment.phases,
            Phase(
                name="next",
                n_trials=1,
                gpu_policy="none",
                max_consecutive_failures=1,
                fixed_overrides={"fail": 1},
            ),
        ]
    elif continuation == "prepend_drift":
        phases = [
            Phase(name="lead", n_trials=1, gpu_policy="none"),
            experiment.phases[0].model_copy(update={"comment": "changed annotation"}),
        ]
    else:
        phases = [
            experiment.phases[0].model_copy(
                update={
                    "n_trials": 3,
                    "max_consecutive_failures": 1,
                }
            )
        ]
    changed = experiment.model_copy(update={"phases": phases})
    if continuation == "prepend_drift":
        changed = changed.model_copy(
            update={
                "metric": experiment.metric.model_copy(update={"name": "changed_metric"}),
                "trainer_config": {"caption": "changed-base"},
            }
        )
        with pytest.raises(StudyFingerprintMismatchError, match="different config"):
            run_experiment(changed)
    else:
        with pytest.raises(NoFeasibleTrialError, match="stopped after"):
            run_experiment(changed)
    path = tmp_path / "sweep.yaml"
    write_experiment_config(path, changed)
    winners = invoke_cli(["show-winners", str(path)])
    assert "trial_number: 0" in winners.output
    status = experiment_status(changed)
    expected_generation = (
        status["current_generation_id"] if continuation == "append" else published_id
    )
    expected_label = "unpublished" if continuation == "append" else "published"
    # The run refused before it started leaves the published generation the one shown, so its
    # winner needs no line of its own.
    named = f"# winner generation: {expected_generation} ({expected_label})" in winners.output
    assert named is (continuation != "prepend_drift")
    phases_payload = status["phases"]
    assert isinstance(phases_payload, list) and isinstance(phases_payload[0], dict)
    phase_payload = next(phase for phase in phases_payload if phase["name"] == "p")
    assert phase_payload["winner_generation_id"] == expected_generation
    assert phase_payload["winner_is_published"] is (continuation != "append")
    assert str(expected_generation) in str(phase_payload["winner"])
    if continuation == "prepend_drift":
        # The changed metric and base change p's recorded config, so the run is refused
        # before the prepended `lead` launches: p keeps its published winner, shown with
        # the metric, annotation and base that produced it, and `lead` has no result.
        assert "=== lead ===" not in winners.output
        published = winners.output.split("=== p ===", 1)[1]
        assert "objective: 0.5" in published and "changed_metric:" not in published
        assert "# original annotation" in published and "changed annotation" not in published
        assert "# This generation does not match the current config." in winners.output
        assert (
            "# Producing argparse trainer base, before phase overrides.\n"
            "trainer_config:\n  caption: original-base"
        ) in winners.output
        assert "changed-base" not in winners.output
        lead_payload = next(phase for phase in phases_payload if phase["name"] == "lead")
        assert lead_payload["trials"] == {}, lead_payload
    table = invoke_cli(["status", str(path), "--trials"])
    assert f"{expected_label} generation {expected_generation}" in table.output


def test_unpublished_winner_discloses_semantic_config_drift(tmp_path: Path) -> None:
    """An unpublished saved winner reports drift in both CLI labels and status facts."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    _last_successful_generation_path(materialized.experiment).unlink()
    path = materialized.config_path
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["provenance"]["revision"] = "changed-revision"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    result = invoke_cli(["show-winners", str(path)])
    assert "# This generation does not match the current config." in result.output
    assert "objective: 0.5" in result.output
    inspected = invoke_cli(["status", str(path)])
    status = yaml.safe_load(inspected.output)
    assert status["phases"][0]["winner_config_matches_current"] is False
    comparison = load_experiment(path)
    result_status, (winner,) = read_result(
        comparison, generation_id=status["represented_generation_id"]
    )
    assert result_status.published_config_matches_current is False
    assert winner.config_matches_current is False


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "yaml",
        "model",
        "digest",
        "missing-record",
        "invalid-record",
        "missing-digest",
        "path",
    ],
)
@pytest.mark.parametrize("command", ["status", "show-winners"])
def test_unpublished_snapshot_damage_uses_the_artifact_error_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    damage: str,
) -> None:
    """Damaged producing snapshots or their digest anchors yield one refusal that names the file."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    generation_id = published_generation_id(materialized.experiment)
    assert generation_id is not None
    _last_successful_generation_path(materialized.experiment).unlink()
    snapshot = _generation_config_snapshot_path(
        _experiment_dir(materialized.experiment), generation_id
    )
    reproducibility = snapshot.with_name("reproducibility.json")
    if damage == "missing":
        snapshot.unlink()
    elif damage in {"yaml", "model"}:
        snapshot.write_text(
            "broken: [" if damage == "yaml" else "experiment: invalid\n", encoding="utf-8"
        )
        record = json.loads(reproducibility.read_text())
        record["config_snapshot"]["sha256"] = file_sha256(snapshot)
        reproducibility.write_text(json.dumps(record))
    elif damage == "digest":
        config = yaml.safe_load(snapshot.read_text())
        config["metric"]["name"] = "altered metric"
        snapshot.write_text(yaml.safe_dump(config))
    elif damage == "missing-record":
        reproducibility.unlink()
    elif damage == "invalid-record":
        reproducibility.write_text("[invalid")
    else:
        record = json.loads(reproducibility.read_text())
        if damage == "missing-digest":
            del record["config_snapshot"]["sha256"]
        else:
            record["config_snapshot"]["path"] = "other.yaml"
        reproducibility.write_text(json.dumps(record))

    assert invoke_cli_boundary([command, str(materialized.config_path)], monkeypatch) == 1
    message = capsys.readouterr().err
    assert "Cannot read configuration snapshot for generation" in message
    assert generation_id in message and str(snapshot) in message
    assert "fix:" not in message
    assert "Traceback" not in message
    if damage == "digest":
        assert "snapshot hash mismatch" in message
    elif damage in {"yaml", "model"}:
        assert "hash mismatch" not in message
    elif damage == "missing-digest":
        assert "sha256" in message
    elif damage == "path":
        assert "reproducibility.json does not match config.snapshot.yaml" in message


def test_show_winners_reads_unpublished_phase_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finished phase results remain visible before the run publishes, and status validates the ledger once."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    experiment, config_path = materialized.experiment, materialized.config_path
    generation_id = published_generation_id(experiment)
    assert generation_id is not None
    generation_path = _generation_dir(_experiment_dir(experiment), generation_id)
    _generation_path(experiment).write_text("generation_id: interrupted\n")

    published = invoke_cli(["show-winners", str(config_path)])
    assert "trial_number: 0" in published.output
    assert f"# generation: {generation_path}" in published.output
    assert (generation_path / "summary.yaml").is_file()
    assert (generation_path / "phases/p/winner.yaml").is_file()

    _last_successful_generation_path(experiment).unlink()
    _generation_path(experiment).write_text(f"generation_id: {generation_id}\n")
    unpublished = invoke_cli(["show-winners", str(config_path)])
    assert "trial_number: 0" in unpublished.output
    assert "(unpublished)" in unpublished.output
    assert "ranked_trials:" not in unpublished.output

    status = invoke_cli(["status", str(config_path)])
    assert yaml.safe_load(status.output)["phases"][0]["winner_is_published"] is False

    validations: list[str] = []
    real_validate = cli_module.validate_ledger

    def counting_validate(config: Experiment) -> ValidatedLedger:
        validations.append(config.experiment)
        return real_validate(config)

    monkeypatch.setattr(cli_module, "validate_ledger", counting_validate)
    monkeypatch.setattr(read_module, "validate_ledger", counting_validate)
    invoke_cli(["status", str(config_path)])
    assert validations == [experiment.experiment]

    # A directory where the lock file belongs makes the probe fail without creating anything.
    unreadable_lock = _experiment_dir(experiment) / EXPERIMENT_LOCK_FILENAME
    unreadable_lock.unlink(missing_ok=True)
    unreadable_lock.mkdir()
    unavailable = invoke_cli(["status", str(config_path)])
    assert yaml.safe_load(unavailable.output) == yaml.safe_load(status.output)


@pytest.mark.integration
@pytest.mark.parametrize("attribute", [PHASE_RECOVERY_ATTR, PHASE_DECISION_ATTR])
def test_malformed_phase_policy_keeps_status_yaml_and_other_refusals(
    tmp_path: Path, attribute: str
) -> None:
    """A policy diagnostic leaves publication, trial counts and other phase refusals visible."""
    trainer = write_trainer(
        tmp_path / "trainer.py",
        "import os, sys\nprint('x=0.5')\nsys.exit(os.environ['PHASESWEEP_PHASE'] == 'next')",
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=1)
    run_experiment(experiment)
    changed = experiment.model_copy(
        update={
            "phases": [
                *experiment.phases,
                Phase(name="next", n_trials=1, gpu_policy="none", max_consecutive_failures=1),
            ]
        }
    )
    with pytest.raises(NoFeasibleTrialError, match="stopped after"):
        run_experiment(changed)
    config = write_experiment_config(tmp_path / "config.yaml", changed)
    study = phase_study(experiment)
    if attribute == PHASE_DECISION_ATTR:
        record_accepted_partial_timeout(study, experiment.phases[0].n_trials)
        study.set_user_attr(attribute, {**study.user_attrs[attribute], "timeout_scope": []})
    else:
        study.set_user_attr(attribute, {"malformed": True})
    diagnostic = f"Study '{study.study_name}' has a damaged '{attribute}' record"
    expected = experiment_status(changed)
    ledger = Path(str(expected["ledger_path"]))
    original = ledger.read_bytes()

    shown = invoke_cli(["status", str(config)])
    assert diagnostic in shown.stdout
    assert "# Phase 'next' stopped in an earlier run after 1 of 1 trials" in shown.stdout
    assert yaml.safe_load(shown.stdout) == expected
    assert expected["publication_integrity"] == "ok"

    tables = invoke_cli(["status", str(config), "--trials"])
    assert "p: 1 of 1 trial, objective" in tables.stdout
    assert diagnostic in " ".join(tables.stdout.split())
    assert "next: 1 of 1 trial, objective" in tables.stdout
    assert "Phase 'next' stopped in an earlier run after 1 of 1 trials" in tables.stdout
    assert ledger.read_bytes() == original


def test_unpublished_winners_keep_the_producing_config_metadata(tmp_path: Path) -> None:
    """Config edits cannot relabel an unfinished generation's objective, phases or base."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    _last_successful_generation_path(materialized.experiment).unlink()

    result = invoke_cli(
        [
            "show-winners",
            str(materialized.config_path),
            "--set",
            "metric.name=renamed_objective",
            "--set",
            "phases.0.name=renamed_phase",
            "--set",
            "phases.0.comment=Changed annotation",
            "--set",
            "trainer_config={changed_base: 17}",
        ],
    )
    assert "(unpublished)" in result.output
    assert "metric:\n  objective: 0.5" in result.output
    assert "=== p ===" in result.output
    assert "trainer_config: {}" in result.output
    for edited in ("renamed_objective", "renamed_phase", "Changed annotation", "changed_base"):
        assert edited not in result.output


def _two_phase_config(tmp_path: Path) -> Path:
    """Write a config with phases ``lr`` and ``wd``, a dotted search-space key and a trainer_config."""
    return write_experiment(
        tmp_path / "sweep.yaml",
        workdir="original",
        provenance={"revision": "r1"},
        trainer_config={"optimizer": {"lr": 0.1}},
        phases=[
            phase_payload(
                name="lr",
                search_space={"model.n_layers": {"type": "categorical", "choices": [4, 5]}},
            ),
            phase_payload(name="wd"),
        ],
    )


def _derived(path: Path, monkeypatch: pytest.MonkeyPatch, *settings: str) -> Experiment:
    """Run ``run --dry-run`` with the settings and return the experiment it would run."""
    received: list[Experiment] = []

    def capture(
        experiment: Experiment,
        *,
        from_phase: str | None,
        dry_run: bool,
        terminal_callback: Callable[[TerminalReport], None],
        config_file: Path,
    ) -> dict[str, Winner]:
        assert dry_run
        assert config_file == path
        assert from_phase is None
        received.append(experiment)
        return {}

    monkeypatch.setattr(cli_module, "run_experiment", capture)
    arguments = ["run", str(path), "--dry-run"]
    for setting in settings:
        arguments += ["--set", setting]
    invoke_cli(arguments)
    (experiment,) = received
    return experiment


def _refused(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
) -> str:
    """Run ``run --dry-run --set SETTING`` through the process boundary and return its stderr."""
    assert invoke_cli_boundary(["run", str(path), "--dry-run", "--set", setting], monkeypatch) == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("key", ["phases.1.n_trials", "phases[1].n_trials", "phases[wd].n_trials"])
def test_set_addresses_a_phase_by_dotted_index_bracket_index_or_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """The three spellings of the second phase change that phase and no other."""
    experiment = _derived(_two_phase_config(tmp_path), monkeypatch, f"{key}=3")

    assert [phase.n_trials for phase in experiment.phases] == [1, 3]
    assert [phase.name for phase in experiment.phases] == ["lr", "wd"]


def test_set_edits_only_the_addressed_phase_with_an_aliased_mapping() -> None:
    """An assignment through one phase leaves the other phase's anchored map alone."""
    payload = load_yaml_mapping(
        """
        phases:
          - name: warm
            fixed_overrides: &rates {learning_rate: 0.001}
          - name: fine
            fixed_overrides: *rates
        """,
        "sweep.yaml",
    )

    apply_set(payload, "phases[warm].fixed_overrides.learning_rate=0.004")

    assert payload["phases"] == [
        {"name": "warm", "fixed_overrides": {"learning_rate": 0.004}},
        {"name": "fine", "fixed_overrides": {"learning_rate": 0.001}},
    ]


def test_set_refuses_a_temporarily_ambiguous_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A later rename would make both names unique again, after the ambiguous edit."""
    code = invoke_cli_boundary(
        [
            "run",
            str(_two_phase_config(tmp_path)),
            "--dry-run",
            "--set",
            "phases[wd].name=lr",
            "--set",
            "phases[lr].n_trials=3",
            "--set",
            "phases[0].name=first",
        ],
        monkeypatch,
    )
    assert code == 2
    assert "2 elements of 'phases' are named 'lr'" in capsys.readouterr().err


def test_set_edits_only_the_addressed_phase_with_an_aliased_list() -> None:
    """An indexed assignment changes only the selected nested list under one phase."""
    payload = load_yaml_mapping(
        """
        phases:
          - name: warm
            fixed_overrides: {schedule: &stages [[1, 2], [3, 4]]}
          - name: fine
            fixed_overrides: {schedule: *stages}
        """,
        "sweep.yaml",
    )

    apply_set(payload, "phases[warm].fixed_overrides.schedule[0][1]=9")

    assert payload["phases"] == [
        {"name": "warm", "fixed_overrides": {"schedule": [[1, 9], [3, 4]]}},
        {"name": "fine", "fixed_overrides": {"schedule": [[1, 2], [3, 4]]}},
    ]


def test_dry_run_renders_distinct_commands_after_setting_aliased_override(tmp_path: Path) -> None:
    """The two example commands reflect the override and the unchanged alias separately."""
    shared_overrides = {"learning_rate": 0.001}
    path = write_experiment(
        tmp_path / "sweep.yaml",
        workdir="runs",
        phases=[
            phase_payload(
                name=name, gpu_policy="none", search_space={}, fixed_overrides=shared_overrides
            )
            for name in ("warm", "fine")
        ],
    )
    result = invoke_cli(
        ["run", str(path), "--dry-run", "--set", "phases[warm].fixed_overrides.learning_rate=0.004"]
    )
    commands = [
        line.strip()
        for line in result.output.splitlines()
        if line.lstrip().startswith("echo --learning_rate=")
    ]

    assert commands == ["echo --learning_rate=0.004", "echo --learning_rate=0.001"]


def test_set_bracket_addresses_a_search_space_key_that_contains_dots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[model.n_layers]`` is one mapping key, not a nested ``model`` mapping."""
    experiment = _derived(
        _two_phase_config(tmp_path),
        monkeypatch,
        "phases[lr].search_space[model.n_layers].choices=[6, 8]",
    )

    space = experiment.phases[0].search_space
    assert list(space) == ["model.n_layers"]
    assert space["model.n_layers"].model_dump()["choices"] == [6, 8]


@pytest.mark.parametrize(
    ("setting", "corrected", "value"),
    [
        (
            "phases[lr].fixed_overrides.optimizer.weight_decay=0.0123",
            "phases[lr].fixed_overrides[optimizer.weight_decay]",
            "0.0123",
        ),
        (
            "phases[lr].search_space.model.n_layers.choices=[6, 8]",
            "phases[lr].search_space[model.n_layers].choices",
            "[6, 8]",
        ),
    ],
)
def test_set_refuses_a_dotted_trainer_key_split_into_nested_mappings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
    corrected: str,
    value: str,
) -> None:
    """A dotted step that would create a fixed_overrides or search_space key is refused with the bracket form.

    Created there, ``optimizer`` would hold ``{weight_decay: ...}`` and replace the trainer's whole
    ``optimizer``, dropping its ``lr``. The corrected setting the refusal prints is accepted.
    """
    path = _two_phase_config(tmp_path)

    message = _refused(path, monkeypatch, capsys, setting)

    assert f"--set '{corrected}=VALUE'" in message
    assert value not in message
    experiment = _derived(path, monkeypatch, f"{corrected}={value}")
    dotted = corrected.rsplit("[", 1)[1].split("]", 1)[0]
    phase = experiment.phases[0]
    assert dotted in (phase.search_space if "search_space" in corrected else phase.fixed_overrides)


@pytest.mark.parametrize(
    ("setting", "refusal"),
    [
        ("phases[0].n_trial=2", "phases.0.n_trial: unknown key; closest: phases[].n_trials"),
        (
            "phases.0.serach_space.x.low=1",
            "phases.0.serach_space: unknown key; closest: phases[].search_space",
        ),
        (
            "phases[lr].sampler.sed=3",
            "phases.0.sampler.sed: unknown key; closest: phases[].sampler.seed",
        ),
        ("unknown=1", "unknown: unknown key"),
    ],
)
def test_set_refuses_a_key_the_config_does_not_have(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
    refusal: str,
) -> None:
    """A schema typo in ``--set`` is refused as the same typo in the file is."""
    message = _refused(_two_phase_config(tmp_path), monkeypatch, capsys, setting)

    assert message.rstrip().endswith(refusal)
    assert not (tmp_path / "original").exists()


@pytest.mark.parametrize(
    ("setting", "key"),
    [
        # A created key whose value validation rejects.
        ("env.ACCESS_TOKEN=123456789", "env.ACCESS_TOKEN"),
        # A path that addresses nothing.
        ("phases[nope].env.ACCESS_TOKEN=123456789", "phases[nope].env.ACCESS_TOKEN"),
        # A value that is not valid YAML, which the parser's own message would quote.
        ("env.ACCESS_TOKEN='123456789", "env.ACCESS_TOKEN"),
        # A '=' inside brackets belongs to the key.
        ("trainer_config[a=b]={c: 1, c: 123456789}", "trainer_config[a=b]"),
    ],
)
def test_set_diagnostics_name_the_key_but_never_the_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    setting: str,
    key: str,
) -> None:
    """Values can be credentials, so refusals name the key as config errors hide input."""
    message = _refused(_two_phase_config(tmp_path), monkeypatch, capsys, setting)

    assert key in message
    assert "123456789" not in message
