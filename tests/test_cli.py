"""CLI commands: validate, show-winners, --dry-run."""

from __future__ import annotations

import logging
import signal
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import (
    ExecutionContext,
    Metric,
    Phase,
)
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.engine.errors import StudyFingerprintMismatchError
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
)
from phasesweep.evidence.models import LogRegexExtractor, WandbExtractor
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.tracking.models import MlflowSettings
from tests.conftest import (
    invoke_cli,
    invoke_cli_boundary,
    make_experiment,
    stub_run_command,
    write_experiment_config,
    write_param_echo_trainer,
)
from tests.ledger_fixtures import materialize, published_generation_id
from tests.plan_helpers import example_commands, plan_text


@pytest.fixture(autouse=True)
def _wide_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give ``validate`` room to print each contract line whole, so a test reads it as one line."""
    monkeypatch.setenv("COLUMNS", "500")


@pytest.mark.parametrize(
    ("extractor", "details"),
    [
        (
            {"type": "wandb", "entity": "e", "project": "p", "metric_key": "eval/loss"},
            ["eval/loss", "evaluation_point check: axis '_step'"],
        ),
        (
            {
                "type": "json_envelope",
                "objective_name": "loss",
                "split": "validation",
                "policy": "final",
                "evaluation_axis": "tokens",
            },
            ["final", "evaluation_point check: axis 'tokens'"],
        ),
        (
            {"type": "mlflow", "metric_key": "eval/loss", "select": "min"},
            ["eval/loss", "evaluation_point check: n/a"],
        ),
    ],
    ids=["wandb", "json_envelope", "mlflow"],
)
def test_validate_and_dry_run_explain_scoring_without_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    extractor: dict[str, str],
    details: list[str],
) -> None:
    """Both previews say where the objective is read and whether its evaluation position is compared, with no tracker SDK installed."""
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setitem(sys.modules, "wandb.apis.public", None)
    monkeypatch.setitem(sys.modules, "mlflow", None)
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1).model_copy(
        update={
            "metric": Metric.model_validate(
                {"name": "loss", "goal": "minimize", "extractor": extractor}
            ),
            "mlflow": MlflowSettings(
                tracking_uri="http://127.0.0.1:5000", experiment_name="phasesweep"
            )
            if extractor["type"] == "mlflow"
            else None,
        }
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)

    validated = invoke_cli(["validate", str(config)]).output
    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)

    for output in (validated, caplog.text):
        for detail in ("loss, minimize", *details):
            assert detail in output
    assert not (tmp_path / "runs").exists()


def _row_lines(text: str, label: str, count: int) -> list[str]:
    """Return the ``count`` lines of a plan report's row ``label``, the label itself removed.

    :param str text: A plan report as plain text.
    :param str label: The row's label, at the start of its first line.
    :param int count: How many lines the row spans.
    :return list[str]: The row's lines, stripped.
    """
    lines = [line.strip() for line in text.splitlines()]
    start = next(index for index, line in enumerate(lines) if line.startswith(label))
    return [lines[start].removeprefix(label).strip(), *lines[start + 1 : start + count]]


def test_dry_run_logs_environment_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Validation and a dry run name the variables the trainer inherits and those compared with the study, passthrough names among the first only, beside the trainer's directory and the artifact root."""
    trainer_dir = tmp_path / "trainer"
    trainer_dir.mkdir()
    experiment = make_experiment(
        persistent=tmp_path,
        n_trials=1,
        execution=ExecutionContext(
            cwd=str(trainer_dir), inherit_env=["PATH", "HF_HOME"], passthrough_env=["HF_TOKEN"]
        ),
        env={"B_FLAG": "1", "TMPDIR": "/scratch"},
    )
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    monkeypatch.setenv("HF_TOKEN", "leak")

    output = invoke_cli(["validate", str(config)]).output
    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)

    for text in (output, plan_text(caplog)):
        assert _row_lines(text, "environment", 2) == [
            "inherits PATH, HOME, LANG, LC_ALL, USER, LOGNAME, TZ, HF_HOME, HF_TOKEN",
            "compared with the study: B_FLAG, HF_HOME, PATH",
        ]
        assert _row_lines(text, "trainer cwd", 1) == [str(trainer_dir.resolve())]
        assert _row_lines(text, "artifact root", 1) == [str(_experiment_dir(experiment))]
        assert "leak" not in text


def test_dry_run_names_the_placeholder_keys_by_parent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The note names the inherited keys that are stand-ins, two phases down too, grouped by the parent that must publish; a fixed value is real and goes unnamed."""
    caplog.set_level(logging.INFO)

    def grid(name: str, key: str, value: float, **fields: object) -> Phase:
        return Phase.model_validate(
            {
                "name": name,
                "n_trials": 1,
                "sampler": Sampler(type="grid"),
                "search_space": {key: CategoricalParam(type="categorical", choices=[value])},
                **fields,
            }
        )

    phases = [
        grid("a", "depth", 6),
        grid("b", "width", 2, fixed_overrides={"opt": "adam"}),
        grid("c", "lr", 0.1, inherits=["a", "b"]),
        grid("d", "wd", 0.01, inherits=["c"], fixed_overrides={"depth": 12}),
    ]
    exp = make_experiment(persistent=tmp_path, trial_command="echo {overrides}", phases=phases)
    run_experiment(exp, dry_run=True)

    commands = example_commands(caplog)
    assert [(name, placeholders) for name, placeholders, _ in commands] == [
        ("a", None),
        ("b", None),
        ("c", "until 'a' selects depth and 'b' selects width"),
        ("d", "until 'c' selects lr, width"),
    ]
    assert "--opt=adam" in commands[2][2]
    assert "--depth=12" in commands[3][2]


def test_show_winners_renders_historical_annotations_on_config_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A published result keeps its own comments and is labeled historical once the config no longer matches it."""
    trainer = write_param_echo_trainer(tmp_path)
    config_path = tmp_path / "exp.yaml"

    def write_config(comment: str, metric_name: str) -> None:
        pattern = f"{metric_name}=(?P<value>[0-9.eE+-]+)"
        experiment = make_experiment(
            experiment="drift_cli",
            workdir=tmp_path / "runs",
            trainer=trainer,
            metric=Metric(
                name=metric_name, extractor=LogRegexExtractor(type="log_regex", pattern=pattern)
            ),
            comment=comment,
            n_trials=1,
            sampler=Sampler(type="random", seed=0),
        )
        write_experiment_config(config_path, experiment)

    write_config("original hypothesis", "x")
    assert invoke_cli_boundary(["show-winners", str(config_path)], monkeypatch) == 1
    assert "No run has started at" in capsys.readouterr().err

    run_experiment(load_experiment(config_path))
    output = invoke_cli(["show-winners", str(config_path)]).output
    assert output.index("# original hypothesis") < output.index("trial_number: 0")

    write_config("new hypothesis", "y")

    result = invoke_cli(["show-winners", str(config_path)])
    assert "does not match the current config" in result.output
    assert "# original hypothesis" in result.output
    assert "new hypothesis" not in result.output


def test_status_and_show_winners_report_a_corrupt_publication_and_exit_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A published winner edited afterwards is reported by every read, never shown as a fresh tree or as the winner."""
    materialized = materialize("current-journal", tmp_path, mode="tree")
    config = str(materialized.config_path)
    generation_id = published_generation_id(materialized.experiment)
    assert generation_id is not None
    winner = (
        _generation_dir(_experiment_dir(materialized.experiment), generation_id)
        / "phases/p/winner.yaml"
    )
    winner.write_bytes(winner.read_bytes() + b"\n# edited after publication\n")

    outputs = {}
    for command in (("status",), ("status", "--trials"), ("show-winners",)):
        assert invoke_cli_boundary([*command, config], monkeypatch) == 1
        captured = capsys.readouterr()
        assert generation_id in captured.err
        assert "phases/p/winner.yaml changed after it was published." in captured.err
        outputs[command] = captured.out

    payload = yaml.safe_load(outputs["status",])
    assert payload["publication_integrity"] == "failed"
    assert payload["published_generation_id"] is None
    assert "no winner is marked" in outputs["status", "--trials"]
    assert "p: 2 of 2 trials" in outputs["status", "--trials"]


@pytest.mark.integration
def test_status_from_another_directory_judges_drift_where_the_trainer_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With ``execution.cwd`` unset, where a read runs changes no result: the publication still matches the config and no phase lists a refusal, while ``run`` from there is refused."""
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    experiment = make_experiment(
        experiment="cwd_read",
        persistent=project,
        trainer=write_param_echo_trainer(project),
        n_trials=1,
        sampler=Sampler(type="random", seed=0),
    )
    assert experiment.execution.cwd is None
    config_path = write_experiment_config(project / "exp.yaml", experiment)
    monkeypatch.chdir(project)
    run_experiment(load_experiment(config_path))
    monkeypatch.chdir(elsewhere)

    assert invoke_cli_boundary(["status", str(config_path), "--trials"], monkeypatch) == 0
    assert "different config" not in capsys.readouterr().out
    assert invoke_cli_boundary(["status", str(config_path)], monkeypatch) == 0
    phases = yaml.safe_load(capsys.readouterr().out)["phases"]
    assert [phase["winner_config_matches_current"] for phase in phases] == [True]
    output = invoke_cli(["show-winners", str(config_path)]).output
    assert "does not match the current config" not in output
    with pytest.raises(StudyFingerprintMismatchError, match="Changed: trainer directory: "):
        run_experiment(load_experiment(config_path), dry_run=True)


@pytest.mark.parametrize("published", [False, True])
def test_cli_only_explains_marked_post_publication_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    published: bool,
) -> None:
    """A signal exits with 128+N, and says the result was published only when it was."""
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("placeholder: true\n")
    shutdown = PhaseSweepShutdown(
        signal.SIGTERM,
        ShutdownCleanupReport(signum=signal.SIGTERM, cleanup_confirmed=True, child_pgids=()),
    )
    shutdown.published_result_committed = published
    stub_run_command(monkeypatch, shutdown)

    assert invoke_cli_boundary(["run", str(config_path)], monkeypatch) == 128 + signal.SIGTERM
    notice = "stopped after the result was published"
    assert (notice in capsys.readouterr().err) is published


def _example_config_text(change: Callable[[dict], None]) -> str:
    """Return the minimal starting example as YAML after a change to its mapping.

    :param Callable[[dict], None] change: Edit applied to the loaded example mapping.
    :return str: YAML text of the changed mapping.
    """
    example = Path(__file__).resolve().parent.parent / "examples" / "example.yaml"
    data = yaml.safe_load(example.read_text())
    change(data)
    return yaml.safe_dump(data)


def test_config_error_appends_explain_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A validation error names the reference key it points into, as a runnable command."""

    def bad_sampler(data: dict) -> None:
        data["phases"][0]["sampler"] = {"type": "bogus"}

    config_path = tmp_path / "bad_sampler.yaml"
    config_path.write_text(_example_config_text(bad_sampler))

    assert invoke_cli_boundary(["validate", str(config_path)], monkeypatch) == 2
    captured = capsys.readouterr()
    assert str(config_path) in captured.err
    assert captured.err.endswith("see: `phasesweep explain 'phases[].sampler.type'`\n")
    explained = invoke_cli(["explain", "phases[].sampler.type"])
    assert "\n\nphases[].sampler.type: " in explained.output


def test_a_yaml_error_gives_its_position_and_never_the_source_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A syntax error beside a credential names the file and position and quotes nothing of the file."""
    config = tmp_path / "secret.yaml"
    config.write_text(
        'experiment: demo\nenv:\n  WANDB_API_KEY: "sk-secret-333\ntrial_command: "echo {x}"\n',
        encoding="utf-8",
    )

    assert invoke_cli_boundary(["validate", str(config)], monkeypatch) == 2
    error = capsys.readouterr().err
    assert str(config) in error and "(line 4, column 17)" in error
    assert "sk-secret-333" not in error


@pytest.mark.parametrize(
    ("place", "suggestion"),
    [
        (("inherit_env",), "; closest: execution.inherit_env"),
        (("phases", 0, "n_trial"), "; closest: phases[].n_trials"),
        (("phases", 0, "zebra"), ""),
    ],
    ids=["wrong-level", "misspelt", "unrelated"],
)
def test_an_unknown_key_names_the_documented_key_it_resembles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    place: tuple[str | int, ...],
    suggestion: str,
) -> None:
    """A key at the wrong level or misspelt is refused with the documented key it resembles, and one that resembles none by its place alone."""

    def misplace(data: dict) -> None:
        target = data
        for part in place[:-1]:
            target = target[part]
        target[place[-1]] = []

    config_path = tmp_path / "unknown_key.yaml"
    config_path.write_text(_example_config_text(misplace))

    assert invoke_cli_boundary(["validate", str(config_path)], monkeypatch) == 2
    location = ".".join(str(part) for part in place)
    assert capsys.readouterr().err.endswith(f"{location}: unknown key{suggestion}\n")


def test_a_key_from_another_extractor_is_not_suggested_to_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A documented field of another extractor gets an unknown-key error without a self-suggestion."""

    def add_foreign_key(data: dict) -> None:
        data["metric"]["extractor"] = {
            "type": "json",
            "path": "result.json",
            "key": "loss",
            "objective_name": "validation_loss",
        }

    config = tmp_path / "wrong_extractor_field.yaml"
    config.write_text(_example_config_text(add_foreign_key), encoding="utf-8")

    assert invoke_cli_boundary(["validate", str(config)], monkeypatch) == 2
    streams = capsys.readouterr()
    assert streams.out == ""
    assert streams.err.endswith("metric.extractor.json.objective_name: unknown key\n")


def test_both_previews_report_a_busy_experiment(tmp_path: Path) -> None:
    """Both previews name a held experiment lock without creating study state."""
    experiment = make_experiment(persistent=tmp_path)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    busy = f"Another phasesweep process is using experiment {experiment.experiment!r}"
    with _experiment_lock(experiment):
        for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
            assert busy in invoke_cli(argv).output
    assert not (tmp_path / "studies.journal").exists()


def test_cli_boundary_rejects_ambient_offline_wandb_before_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """W&B scoring under an inherited ``WANDB_MODE=offline`` is refused before anything is written, since no trial could be scored."""
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        execution=ExecutionContext(inherit_env=["WANDB_MODE"]),
        metric=Metric(
            name="loss",
            goal="minimize",
            extractor=WandbExtractor(
                type="wandb", entity="entity", project="project", metric_key="eval/loss"
            ),
        ),
    )
    config_path = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    monkeypatch.setenv("WANDB_MODE", "offline")

    assert invoke_cli_boundary(["run", str(config_path)], monkeypatch) == 1
    assert "W&B evidence needs online logging" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("error", "exit_code"),
    [(RuntimeError("the-cause"), 70), (PermissionError("the-cause"), 1)],
    ids=["internal", "operational"],
)
def test_cli_boundary_separates_internal_errors_from_operational_failures(
    error: BaseException,
    exit_code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unexpected exception is a bug and exits 70 with a traceback; a failed read or write exits 1 without one."""
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("placeholder: true\n")
    stub_run_command(monkeypatch, error)

    assert invoke_cli_boundary(["run", str(config_path)], monkeypatch) == exit_code

    captured = capsys.readouterr()
    assert "the-cause" in captured.err
    assert ("Traceback" in captured.err) is (exit_code == 70)


def test_sync_tracking_new_store_refuses_a_generation_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Giving a store up applies to the whole experiment, so `--new-store` with `--generation` is a usage error before anything is read."""
    called: list[object] = []
    monkeypatch.setattr(
        "phasesweep.tracking.publication.sync_tracking", lambda *args, **kwargs: called.append(1)
    )
    config = tmp_path / "sweep.yaml"
    config.write_text("{}", encoding="utf-8")

    status = invoke_cli_boundary(
        ["sync-tracking", str(config), "--new-store", "--generation", "g"], monkeypatch
    )

    assert status == 2 and called == []
