"""CLI commands: validate, show-winners, --dry-run."""

from __future__ import annotations

import logging
import re
import shlex
import signal
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from phasesweep import load_experiment, run_experiment
from phasesweep.cli import cli as cli_main
from phasesweep.config.models import (
    ExecutionContext,
    Experiment,
    Metric,
    Phase,
)
from phasesweep.config.search import CategoricalParam, FloatParam, IntParam, Sampler
from phasesweep.engine.errors import StudyFingerprintMismatchError
from phasesweep.engine.locking import _experiment_lock
from phasesweep.engine.paths import (
    _experiment_dir,
    _generation_dir,
)
from phasesweep.errors import OperatorAction, PhaseSweepError
from phasesweep.evidence.models import JsonEnvelopeExtractor, LogRegexExtractor
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.runtime.terminal import PhaseWarning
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
            {"type": "json", "path": "r.json", "key": "eval.loss"},
            [
                "r.json",
                "eval.loss",
                "evaluation_point check: n/a (json objectives record no evaluation position)",
            ],
        ),
        (
            {"type": "wandb", "entity": "e", "project": "p", "metric_key": "eval/loss"},
            [
                "eval/loss",
                "api.wandb.ai",
                "evaluation_point check: supported (axis '_step' located in W&B run history; "
                "n/a when the history lookup finds no position)",
            ],
        ),
        (
            {"type": "log_regex", "pattern": "loss=(?P<value>[0-9.]+)"},
            [
                "select",
                "last",
                "stdout.log",
                "evaluation_point check: n/a (log_regex objectives record no evaluation position)",
            ],
        ),
        (
            {
                "type": "json_envelope",
                "objective_name": "loss",
                "split": "validation",
                "policy": "final",
                "expected_step": 20,
            },
            [
                "policy",
                "final",
                "expected_step",
                "20",
                "evaluation_point check: supported (axis 'step' from the envelope; any other "
                "axis from evaluation.progress)",
            ],
        ),
        (
            {
                "type": "json_envelope",
                "objective_name": "loss",
                "split": "validation",
                "policy": "final",
                "evaluation_axis": "tokens",
            },
            [
                "evaluation_point check: supported (axis 'tokens' from the envelope's "
                "evaluation.progress)",
            ],
        ),
        (
            {"type": "mlflow", "metric_key": "eval/loss", "select": "last"},
            [
                "eval/loss",
                "evaluation_point check: supported (position is the step of the selected "
                "observation)",
            ],
        ),
        (
            {"type": "mlflow", "metric_key": "eval/loss", "select": "min"},
            [
                "evaluation_point check: n/a (mlflow select: min records the step where the "
                "best value fell, not how far each trial trained)",
            ],
        ),
    ],
)
def test_validate_and_dry_run_explain_scoring_without_sdk(
    tmp_path, monkeypatch, caplog, extractor, details
):
    from phasesweep.config.models import Metric
    from phasesweep.tracking.models import MlflowSettings

    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setitem(sys.modules, "wandb.apis.public", None)
    monkeypatch.setitem(sys.modules, "mlflow", None)
    metric = Metric(name="loss", goal="minimize", extractor=extractor)
    if extractor["type"] == "mlflow":
        # The mlflow reader needs the top-level target block, which make_experiment cannot set.
        experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1).model_copy(
            update={
                "metric": metric,
                "mlflow": MlflowSettings(
                    tracking_uri="http://127.0.0.1:5000", experiment_name="phasesweep"
                ),
            }
        )
    else:
        experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1, metric=metric)
    config = tmp_path / "experiment.yaml"
    write_experiment_config(config, experiment)
    with monkeypatch.context() as env:
        if extractor["type"] == "wandb":
            env.setenv("WANDB_MODE", "offline")
        result = invoke_cli(["validate", str(config)])
    assert "loss, minimize" in result.output
    assert all(detail in result.output for detail in details)
    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)
    assert "loss, minimize" in caplog.text
    assert all(detail in caplog.text for detail in details)
    assert not (tmp_path / "runs").exists()


_BASE_LINE = "base: PATH, HOME, LANG, LC_ALL, USER, LOGNAME, TZ (inherited when set, not digested)"
_ENVIRONMENT_CONTRACT_CASES = [
    pytest.param(
        {},
        [
            "inherit_env: none (digested: none)",
            _BASE_LINE,
            "env keys: none",
            "passthrough_env: TMPDIR (built in, not digested)",
        ],
        id="default-in-memory",
    ),
    pytest.param(
        {
            "execution": ExecutionContext(
                inherit_env=["PATH", "HF_HOME"], passthrough_env=["HF_TOKEN"]
            ),
            "env": {"B_FLAG": "1", "A_FLAG": "2"},
            "persistent": True,
        },
        [
            "inherit_env: [PATH, HF_HOME] (digested: PATH, HF_HOME)",
            "base: HOME, LANG, LC_ALL, USER, LOGNAME, TZ (inherited when set, not digested)",
            "env keys: A_FLAG, B_FLAG",
            "passthrough_env: HF_TOKEN and built-in TMPDIR (not digested)",
        ],
        id="list-and-passthrough-persistent",
    ),
    pytest.param(
        {"execution": ExecutionContext(inherit_env="all")},
        [
            "inherit_env: all (every ambient variable inherited, none digested)",
            "env keys: none",
            "passthrough_env: TMPDIR (built in, not digested)",
        ],
        id="all",
    ),
    pytest.param(
        {"execution": ExecutionContext(passthrough_env=["TMPDIR"])},
        [
            "inherit_env: none (digested: none)",
            _BASE_LINE,
            "env keys: none",
            "passthrough_env: TMPDIR (built in, not digested)",
        ],
        id="listed-tmpdir-is-redundant",
    ),
    pytest.param(
        {"env": {"TMPDIR": "/scratch"}},
        [
            "inherit_env: none (digested: none)",
            _BASE_LINE,
            "env keys: TMPDIR",
            "passthrough_env: TMPDIR (built in, not digested)",
        ],
        id="configured-tmpdir-stays-passthrough",
    ),
    pytest.param(
        {"execution": ExecutionContext(passthrough_env=["HF_TOKEN"]), "env": {"TMPDIR": "/s"}},
        [
            "inherit_env: none (digested: none)",
            _BASE_LINE,
            "env keys: TMPDIR",
            "passthrough_env: HF_TOKEN and built-in TMPDIR (not digested)",
        ],
        id="configured-tmpdir-beside-a-listed-token",
    ),
]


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


def _environment_contract_experiment(tmp_path: Path, case: dict) -> Experiment:
    """Build the experiment behind one environment-contract case.

    :param Path tmp_path: Scratch directory for the workdir and, when persistent, the journal.
    :param dict case: Keyword arguments for :func:`make_experiment`, where ``persistent``
        is a flag that selects journal storage under ``tmp_path``.
    :return Experiment: The experiment for the case.
    """
    kwargs = dict(case)
    if kwargs.pop("persistent", False):
        kwargs["persistent"] = tmp_path
    return make_experiment(workdir=tmp_path / "runs", n_trials=1, **kwargs)


@pytest.mark.parametrize(("case", "expected"), _ENVIRONMENT_CONTRACT_CASES)
def test_dry_run_logs_environment_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: dict,
    expected: list[str],
) -> None:
    """Validation prints the environment contract without reading ambient secrets, and dry-run logs it."""
    experiment = _environment_contract_experiment(tmp_path, case)
    with monkeypatch.context() as env:
        env.setenv("PHASESWEEP_TEST_AMBIENT_SECRET", "leak")
        config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
        output = invoke_cli(["validate", str(config)]).output
    assert _row_lines(output, "environment", len(expected)) == expected
    assert "leak" not in output
    assert "PHASESWEEP_TEST_AMBIENT_SECRET" not in output

    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)

    assert _row_lines(plan_text(caplog), "environment", len(expected)) == expected


@pytest.mark.parametrize("configured", [False, True])
def test_validate_and_dry_run_disclose_the_trainer_cwd(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, configured: bool
) -> None:
    """Validation and dry runs disclose the trainer cwd and resolved artifact root."""
    trainer_dir = tmp_path / "trainer"
    trainer_dir.mkdir()
    execution = ExecutionContext(cwd=str(trainer_dir)) if configured else ExecutionContext()
    expected = (
        [str(trainer_dir.resolve()), "execution.cwd; part of the study identity"]
        if configured
        else [
            "follows the directory phasesweep runs from (the catalog cwd under MCP) and is part "
            "of the study identity; set execution.cwd to pin it"
        ]
    )
    experiment = make_experiment(workdir=tmp_path / "runs", n_trials=1, execution=execution)
    config = tmp_path / "experiment.yaml"
    write_experiment_config(config, experiment)

    result = invoke_cli(["validate", str(config)])
    with caplog.at_level(logging.INFO):
        run_experiment(experiment, dry_run=True)

    for text in (result.output, plan_text(caplog)):
        assert _row_lines(text, "trainer cwd", len(expected)) == expected
        assert _row_lines(text, "artifact root", 1)[0] == str(_experiment_dir(experiment))


def test_dry_run_does_not_launch(tmp_path, caplog, monkeypatch):
    """Dry-run should preview one coherent chain without launching anything."""

    caplog.set_level(logging.INFO)
    exp = make_experiment(
        experiment="dry",
        persistent=tmp_path,
        trial_command="false {overrides}",
        metric=Metric(
            name="loss",
            extractor=JsonEnvelopeExtractor(
                type="json_envelope", objective_name="loss", split="test", policy="test"
            ),
        ),
        phases=[
            Phase(
                name="a",
                n_trials=5,
                sampler=Sampler(type="random", seed=0),
                search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-2, log=True)},
            ),
            Phase(
                name="b",
                inherits=["a"],
                n_trials=5,
                sampler=Sampler(type="random", seed=0),
                search_space={"wd": FloatParam(type="float", low=0, high=0.3)},
            ),
        ],
    )
    monkeypatch.setattr(
        "phasesweep.engine.optuna._suggest",
        lambda _trial, _name, param: param.low,
    )
    winners = run_experiment(exp, dry_run=True)
    assert set(winners) == {"a", "b"}
    # No filesystem artifacts written.
    assert not (Path(tmp_path / "runs") / "dry").exists()
    assert not (Path(tmp_path / "runs") / "summary.yaml").exists()
    # An example command is reported for each phase.
    assert [name for name, _placeholders, _command in example_commands(caplog)] == ["a", "b"]
    # The sampler and what every phase shares are disclosed before any trial would run.
    text = plan_text(caplog)
    assert "random seed 0" in text
    assert "every phase is resumable, reproducible" in text
    assert winners["a"].params["lr"] == exp.phases[0].search_space["lr"].low
    assert winners["b"].effective_overrides["lr"] == winners["a"].params["lr"]


@pytest.mark.parametrize("fixed_parent", [False, True], ids=["placeholder-parents", "fixed-parent"])
def test_dry_run_names_the_placeholder_keys_by_parent(tmp_path, caplog, fixed_parent: bool):
    """The note names the inherited keys that are stand-ins, grouped by the parent that must publish.

    ``c`` inherits a key from each of two placeholder parents. ``d`` inherits from ``c`` alone,
    so it carries the key ``a`` and ``b`` gave ``c``, which stays a stand-in two phases down,
    and it fixes ``depth`` itself, which is then a real value and goes unnamed. ``b``'s fixed
    ``opt`` is real from the start.
    """
    caplog.set_level(logging.INFO)
    phases = [
        Phase(
            name="a",
            n_trials=1,
            sampler=Sampler(type="grid"),
            search_space={"depth": CategoricalParam(type="categorical", choices=[6])},
        ),
        Phase(
            name="b",
            n_trials=1,
            sampler=Sampler(type="grid"),
            fixed_overrides={"opt": "adam"},
            search_space={"width": CategoricalParam(type="categorical", choices=[2])},
        ),
        Phase(
            name="c",
            inherits=["a", "b"],
            n_trials=1,
            sampler=Sampler(type="grid"),
            search_space={"lr": CategoricalParam(type="categorical", choices=[0.1])},
        ),
        Phase(
            name="d",
            inherits=["c"],
            n_trials=1,
            sampler=Sampler(type="grid"),
            fixed_overrides={"depth": 12},
            search_space={"wd": CategoricalParam(type="categorical", choices=[0.01])},
        ),
    ]
    if fixed_parent:
        phases = [
            phases[1].model_copy(update={"name": "a", "search_space": {}}),
            phases[2].model_copy(update={"name": "b", "inherits": ["a"]}),
        ]
    exp = make_experiment(persistent=tmp_path, trial_command="echo {overrides}", phases=phases)
    run_experiment(exp, dry_run=True)

    commands = example_commands(caplog)
    if fixed_parent:
        assert [(name, placeholders) for name, placeholders, _ in commands] == [
            ("a", None),
            ("b", None),
        ]
        assert "--opt=adam" in commands[1][2]
        return
    assert [(name, placeholders) for name, placeholders, _ in commands] == [
        ("a", None),
        ("b", None),
        (
            "c",
            "until 'a' publishes a winner: depth; until 'b' publishes a winner: width",
        ),
        ("d", "until 'c' publishes a winner: lr, width"),
    ]
    assert "--opt=adam" in commands[2][2]
    assert "--depth=12" in commands[3][2]


def test_show_winners_renders_historical_annotations_on_config_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A published result keeps its own comments and is labeled historical on drift.

    The experiment CLI must not decorate a historical winner with the
    *current* phase comments; it uses the saved annotations and prints an
    explicit marker when the current config no longer matches the published
    one.
    """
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
    assert "No study directory at" in capsys.readouterr().err

    run_experiment(load_experiment(config_path))
    output = invoke_cli(["show-winners", str(config_path)]).output
    assert output.index("# original hypothesis") < output.index("trial_number: 0")

    # Semantic drift (metric rename) plus a new comment on the same phase.
    write_config("new hypothesis", "y")

    result = invoke_cli(["show-winners", str(config_path)])
    assert "Historical experiment result" in result.output
    assert "# original hypothesis" in result.output
    assert "new hypothesis" not in result.output


@pytest.mark.parametrize(
    ("artifact", "appended"),
    [
        pytest.param("phases/p/winner.yaml", b"\n# edited after publication\n", id="winner"),
        pytest.param("reproducibility.json", b"\n", id="reproducibility_record"),
    ],
)
def test_status_and_show_winners_report_a_corrupt_publication_and_exit_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    artifact: str,
    appended: bytes,
) -> None:
    """A corrupt publication is not a fresh tree.

    ``status`` must not print a payload byte-identical to a never-run workdir
    and exit 0, or the operator's natural next move -- re-run -- would advance
    the pointer and erase the only evidence of corruption. ``show-winners``
    must likewise not answer "no winner yet" over it. Both commands are read-only,
    so they share one corrupted tree. Editing a published winner artifact or
    the claim-time reproducibility record (which feeds the same reporting as
    any winner) stops the generation manifest from validating.
    """
    materialized = materialize("current-journal", tmp_path, mode="tree")
    config_path = materialized.config_path
    generation_id = published_generation_id(materialized.experiment)
    assert generation_id is not None
    heading = "p: 2 of 2 trials, objective (lower is better)"
    commands = [["status", str(config_path)], ["show-winners", str(config_path)]]
    if artifact == "phases/p/winner.yaml":
        monkeypatch.setenv("COLUMNS", "80")
        commands.append(["status", str(config_path), "--trials"])
        assert invoke_cli_boundary(commands[-1], monkeypatch) == 0
        lines = capsys.readouterr().out.splitlines()
        assert lines[:2] == ["t", f"published generation {generation_id}"]
        header, *rows = lines[lines.index(heading) + 1 :]
        assert header.split() == ["trial", "objective", "a", "state", "time"]
        assert [row.split()[:3] for row in rows[:2]] == [["winner", "0", "0.5"], ["1", "0.5", "10"]]
        assert rows[2] == "  winner trial 0 directory:"
        assert re.fullmatch(r"trial_00000__[0-9a-f]{32}", Path(rows[3].strip()).name)
        assert invoke_cli_boundary(commands[0], monkeypatch) == 0
        assert yaml.safe_load(capsys.readouterr().out)["kind"] == "experiment"

    tampered = _generation_dir(_experiment_dir(materialized.experiment), generation_id) / artifact
    tampered.write_bytes(tampered.read_bytes() + appended)
    for command in commands:
        assert invoke_cli_boundary(command, monkeypatch) == 1
        captured = capsys.readouterr()
        assert "Traceback" not in captured.err
        assert generation_id in captured.err
        assert "does not match its recorded hash" in captured.err
        assert "Inspect or restore the generation namespace under" in captured.err
        if command[0] == "show-winners":
            assert "no winner yet" not in captured.out
        elif "--trials" in command:
            assert "no generation is published, so no winner is marked" in captured.out
            assert heading in captured.out
            assert not any(line.lstrip().startswith("winner") for line in captured.out.splitlines())
        else:
            payload = yaml.safe_load(captured.out)
            assert payload["publication_integrity"] == "failed"
            assert "does not match its recorded hash" in payload["publication_error"]
            assert payload["published_generation_id"] is None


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
    generation_id = published_generation_id(load_experiment(config_path))
    monkeypatch.chdir(elsewhere)

    assert invoke_cli_boundary(["status", str(config_path), "--trials"], monkeypatch) == 0
    tables = capsys.readouterr().out
    assert tables.splitlines()[:2] == ["cwd_read", f"published generation {generation_id}"]
    assert "different config" not in tables
    assert invoke_cli_boundary(["status", str(config_path)], monkeypatch) == 0
    payload = capsys.readouterr().out
    assert payload.startswith("kind: experiment\n")
    phases = yaml.safe_load(payload)["phases"]
    assert [phase["winner_config_matches_current"] for phase in phases] == [True]
    output = invoke_cli(["show-winners", str(config_path)]).output
    assert "Historical experiment result" not in output
    with pytest.raises(StudyFingerprintMismatchError, match="Changed: execution.cwd"):
        run_experiment(load_experiment(config_path), dry_run=True)


@pytest.mark.parametrize(
    ("published_result_committed", "expects_notice"),
    [
        pytest.param(False, False, id="ordinary-pre-publication-shutdown"),
        pytest.param(True, True, id="post-publication-shutdown"),
    ],
)
def test_cli_only_explains_marked_post_publication_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    published_result_committed: bool,
    expects_notice: bool,
) -> None:
    """Only the engine's post-publication shutdown marker permits the CLI notice."""
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("placeholder: true\n")
    shutdown = PhaseSweepShutdown(
        signal.SIGTERM,
        ShutdownCleanupReport(
            signum=signal.SIGTERM,
            cleanup_confirmed=True,
            child_pgids=(),
        ),
    )
    assert shutdown.published_result_committed is False
    if published_result_committed:
        shutdown.published_result_committed = True
    stub_run_command(monkeypatch, shutdown)

    exit_code = invoke_cli_boundary(["run", str(config_path)], monkeypatch)

    captured = capsys.readouterr()
    assert exit_code == 128 + signal.SIGTERM
    notice = "stopped after the result was published"
    assert (notice in captured.err) is expects_notice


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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A validation error names the reference key it points into, as a runnable command."""

    def bad_sampler(data: dict) -> None:
        data["phases"][0]["sampler"] = {"type": "bogus"}

    config_path = tmp_path / "bad_sampler.yaml"
    config_path.write_text(_example_config_text(bad_sampler))

    hint = "see: `phasesweep explain 'phases[].sampler.type'`"
    for width in (60, 80):
        monkeypatch.setenv("COLUMNS", str(width))
        for tty in (False, True):
            monkeypatch.setattr(sys.stderr, "isatty", lambda tty=tty: tty)
            for no_color in (None, "", "0"):
                if no_color is None:
                    monkeypatch.delenv("NO_COLOR", raising=False)
                else:
                    monkeypatch.setenv("NO_COLOR", no_color)
                exit_code = invoke_cli_boundary(["validate", str(config_path)], monkeypatch)
                captured = capsys.readouterr()
                assert exit_code == 2
                assert captured.out == ""
                assert str(config_path) in captured.err
                assert "Traceback" not in captured.err
                lines = captured.err.rstrip().splitlines()
                assert lines[-1].strip() in {hint, hint.removeprefix("see: ")}
                if lines[-1].strip() != hint:
                    assert lines[-2].strip() == "see:"
    # The hint is a command the operator can paste.
    explained = invoke_cli(shlex.split(hint.removeprefix("see: `phasesweep ").removesuffix("`")))
    assert explained.output.startswith("Section Phases:\n")
    assert "\n\nphases[].sampler.type: " in explained.output


@pytest.mark.parametrize(
    ("place", "closest"),
    [
        (("inherit_env",), "execution.inherit_env"),
        (("phases", 0, "observe"), "observe"),
        (("phases", 0, "n_trial"), "phases[].n_trials"),
        (("execution", "env"), "env"),
    ],
    ids=["top-level", "inside-a-phase", "misspelt", "inside-execution"],
)
def test_an_unknown_key_names_the_documented_key_it_resembles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    place: tuple[str | int, ...],
    closest: str,
) -> None:
    """A key at the wrong level or misspelt is refused with the documented key and its explain command."""

    def misplace(data: dict) -> None:
        target = data
        for part in place[:-1]:
            target = target.setdefault(part, {}) if isinstance(part, str) else target[part]
        target[place[-1]] = []

    config_path = tmp_path / "unknown_key.yaml"
    config_path.write_text(_example_config_text(misplace))
    monkeypatch.setenv("COLUMNS", "200")

    assert invoke_cli_boundary(["validate", str(config_path)], monkeypatch) == 2
    lines = capsys.readouterr().err.rstrip().splitlines()
    location = ".".join(str(part) for part in place)
    assert lines[-2].endswith(f"{location}: Extra inputs are not permitted; closest key: {closest}")
    command = lines[-1].removeprefix("see: `phasesweep ").removesuffix("`")
    assert command != lines[-1]
    assert f"\n{closest}: " in "\n" + invoke_cli(shlex.split(command)).output


def test_an_unknown_key_that_resembles_no_documented_key_gets_no_suggestion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A key that only shares its parent with documented keys keeps the parent's hint."""

    def unknown(data: dict) -> None:
        data["phases"][0]["zebra"] = 1

    config_path = tmp_path / "unknown_key.yaml"
    config_path.write_text(_example_config_text(unknown))
    monkeypatch.setenv("COLUMNS", "200")

    assert invoke_cli_boundary(["validate", str(config_path)], monkeypatch) == 2
    lines = capsys.readouterr().err.rstrip().splitlines()
    assert lines[-2].endswith("phases.0.zebra: Extra inputs are not permitted")
    assert lines[-1] == "see: `phasesweep explain phases`"


def test_both_previews_report_a_busy_experiment(tmp_path: Path) -> None:
    """Both previews name a held experiment lock without creating study state.

    Only the dry run prints counts after the warning, so only it qualifies them.
    """
    experiment = make_experiment(persistent=tmp_path)
    config = write_experiment_config(tmp_path / "experiment.yaml", experiment)
    warnings = {
        "validate": "another operation is active. A run started now is refused until it ends.",
        "run": (
            "another operation is active. Counts below assume a restart from this snapshot. "
            "In-flight trials can still finish without a rerun."
        ),
    }
    with _experiment_lock(experiment):
        for argv in (["validate", str(config)], ["run", str(config), "--dry-run"]):
            result = invoke_cli(argv)
            assert result.exit_code == 0, result.output
            output = " ".join(result.output.split())
            assert output.count(warnings[argv[0]]) == 1
            assert output.count("another operation is active") == 1
    assert not (tmp_path / "studies.journal").exists()


@pytest.mark.parametrize(
    ("action", "remedy"),
    [
        (OperatorAction.FRESH_NAMESPACE, "set a new `experiment` name to start"),
        (OperatorAction.RESTORE_LEDGER, "restore or repair the storage ledger"),
        (OperatorAction.RESTORE_TREE, "restore the files and permissions identified in the error"),
        (
            OperatorAction.PROVISION_LOCK_DIR,
            "point PHASESWEEP_LOCK_DIR at the absolute path of an existing directory this user "
            "can write, a symlink to one included, and use that one path in every shell, MCP "
            "server, and sandbox on the host, or run on the host",
        ),
        (OperatorAction.RUN_RECOVER_RUN, "again with the same config for a CLI run"),
        (OperatorAction.FIX_CONFIG, "correct the experiment configuration"),
        (OperatorAction.RETRY, "retry once the reported blocker clears"),
        (OperatorAction.INSPECT_LOGS, "inspect the PhaseSweep run log"),
    ],
)
def test_cli_boundary_renders_action_once(
    action: OperatorAction,
    remedy: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Action advice is printed once without becoming part of translated diagnostics."""
    diagnostic = "required state is unavailable"
    original = PhaseSweepError(diagnostic, action=action)
    translated = PhaseSweepError.rewrap(original, str(original))
    translated = PhaseSweepError.rewrap(translated, str(translated))
    assert translated.args == (diagnostic,)
    assert str(translated) == diagnostic

    def fail(**_kwargs: object) -> None:
        raise translated

    monkeypatch.setattr(cli_main, "main", fail)
    assert invoke_cli_boundary([], monkeypatch) == (75 if action is OperatorAction.RETRY else 1)
    captured = capsys.readouterr()
    assert captured.out == ""
    diagnostic_line, fix_line = captured.err.splitlines()
    assert diagnostic_line == f"phasesweep: {diagnostic}"
    assert fix_line.startswith("fix: ")
    assert fix_line.count(remedy) == 1
    if action is OperatorAction.RUN_RECOVER_RUN:
        assert (
            "for an MCP run `phasesweep mcp recover-run --state-dir STATE_DIR --run-id RUN_ID "
            "--catalog CATALOG` (CATALOG is the MCP catalog whose entry names the run's project "
            "and `workdir` where they are now, STATE_DIR its `state_dir`, RUN_ID the run's id)"
            in fix_line
        )


@pytest.mark.parametrize(
    ("env_name", "env_value"),
    [("WANDB_MODE", "offline"), ("WANDB_DISABLED", "true")],
)
def test_cli_boundary_rejects_ambient_offline_wandb_before_generation(
    env_name: str,
    env_value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from phasesweep.config.models import Metric
    from phasesweep.evidence.models import WandbExtractor

    experiment = make_experiment(
        workdir=tmp_path / "runs",
        execution=ExecutionContext(inherit_env=[env_name]),
        metric=Metric(
            name="loss",
            goal="minimize",
            extractor=WandbExtractor(
                type="wandb", entity="entity", project="project", metric_key="eval/loss"
            ),
        ),
    )
    config_path = tmp_path / "experiment.yaml"
    write_experiment_config(config_path, experiment)
    monkeypatch.setenv(env_name, env_value)

    exit_code = invoke_cli_boundary(["run", str(config_path)], monkeypatch)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "W&B evidence requires online logging" in captured.err
    assert "internal error" not in captured.err
    assert "Traceback" not in captured.err
    assert not (tmp_path / "runs").exists()


def _unexpected_validation_error() -> ValidationError:
    """Build a real Pydantic error raised outside the config-loading layer.

    :return ValidationError: The error from validating an empty experiment payload.
    """
    with pytest.raises(ValidationError) as exc_info:
        Experiment.model_validate({})
    return exc_info.value


@pytest.mark.parametrize(
    ("error", "exit_code", "present", "absent"),
    [
        pytest.param(
            RuntimeError("injected-internal"),
            70,
            ["internal error", "Traceback", "injected-internal"],
            [],
            id="unexpected_failure",
        ),
        pytest.param(
            _unexpected_validation_error(),
            70,
            ["internal error", "Traceback"],
            [],
            id="unexpected_validation_error",
        ),
        pytest.param(
            PermissionError("workdir is not writable"),
            1,
            ["workdir is not writable"],
            ["Traceback", "internal error"],
            id="environmental_io_failure",
        ),
    ],
)
def test_cli_boundary_separates_internal_errors_from_operational_failures(
    error: BaseException,
    exit_code: int,
    present: list[str],
    absent: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An exception that is not an expected outcome is a bug: exit 70 with a traceback.

    Only the config-loading layer may classify Pydantic errors as bad input, so
    a validation error raised during a run is still an internal error. An
    environmental I/O failure is operational: exit 1, no traceback.
    """
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("placeholder: true\n")
    stub_run_command(monkeypatch, error)

    actual_exit_code = invoke_cli_boundary(["run", str(config_path)], monkeypatch)

    captured = capsys.readouterr()
    assert actual_exit_code == exit_code
    for text in present:
        assert text in captured.err
    for text in absent:
        assert text not in captured.err


def test_sync_tracking_with_uploads_still_pending_uses_the_standard_error_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Counts print first, then the failure is a `phasesweep:` line with a retry step naming the command as typed."""
    monkeypatch.setattr(
        "phasesweep.tracking.publication.sync_tracking",
        lambda *_args, **_kwargs: {"pending": 2, "delivered": 1},
    )
    monkeypatch.setattr(
        "phasesweep.tracking.publication.require_mlflow_block", lambda _experiment: None
    )
    config = materialize("current-journal", tmp_path, mode="tree").config_path

    status = invoke_cli_boundary(["sync-tracking", str(config)], monkeypatch)

    captured = capsys.readouterr()
    assert status == 1
    assert captured.out == "pending: 2\ndelivered: 1\n"
    assert captured.err == (
        "phasesweep: MLflow delivery remains pending: 2 records could not be sent or settled; "
        "the warnings above give each cause.\n"
        "fix: Once those causes are resolved, run this command again:\n"
        f"phasesweep sync-tracking {config}\n"
    )


def test_sync_tracking_new_store_refuses_a_generation_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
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
    assert "--new-store applies to the whole experiment" in capsys.readouterr().err


def test_sync_tracking_aligns_a_phase_warning_in_the_phase_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command loads the experiment, so a phase's warning pads its name like a run's lines."""
    phases = [
        Phase(
            name=name,
            n_trials=1,
            gpu_policy="none",
            sampler=Sampler(type="random", seed=0),
            search_space={"x": IntParam(type="int", low=0, high=3)},
        )
        for name in ("lr", "learning_rate")
    ]
    config = write_experiment_config(
        tmp_path / "sync.yaml", make_experiment(persistent=tmp_path, phases=phases)
    )

    def sync(*_args: object, **_kwargs: object) -> dict[str, int]:
        logging.getLogger("phasesweep.tracking.publication").warning(
            PhaseWarning("lr", "MLflow attempt outcomes are unresolved.")
        )
        return {"pending": 0, "delivered": 0}

    monkeypatch.setattr("phasesweep.cli.require_study", lambda _experiment: None)
    monkeypatch.setattr(
        "phasesweep.tracking.publication.require_mlflow_block", lambda _experiment: None
    )
    monkeypatch.setattr("phasesweep.tracking.publication.sync_tracking", sync)
    assert invoke_cli_boundary(["sync-tracking", str(config)], monkeypatch) == 0

    column = f"  {'lr':<13}  warning: MLflow attempt outcomes are unresolved.\n"
    assert column in capsys.readouterr().err
