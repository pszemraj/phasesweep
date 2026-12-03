from __future__ import annotations

import argparse
import datetime
import json
import shlex
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Sampler
from phasesweep.runtime.commands import (
    TRAINER_INPUT_FILENAMES,
    compose_trainer_input,
    flatten_trainer_config,
    format_cli_overrides,
    render_command,
)
from tests.conftest import (
    FAKE_TRAIN_METRIC,
    assert_invalid_experiment_yaml,
    copy_fake_train,
    invoke_cli_boundary,
    make_experiment,
    write_yaml,
)


def test_argparse():
    s = format_cli_overrides({"lr": 3e-4, "weight_decay": 0.05}, "argparse")
    assert s == "--lr=0.0003 --weight_decay=0.05"


@pytest.mark.parametrize("tag", ["--other-option", "-x", "two words", "a=b", "", "$(echo hi)"])
def test_argparse_round_trips_option_like_values(tag):
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--offset", type=float)
    parser.add_argument("--tag")

    parsed = parser.parse_args(
        shlex.split(format_cli_overrides({"offset": -1e-5, "tag": tag}, "argparse"))
    )

    assert parsed.offset == -1e-5
    assert parsed.tag == tag


def test_argparse_renders_the_documented_wire_forms():
    """The accepted value set renders exactly what config_reference.yaml promises."""
    s = format_cli_overrides(
        {
            "none": None,
            "flag": True,
            "n": 3,
            "ratio": 2.5,
            "tag": "s",
            "items": [1, "a", False],
        },
        "argparse",
    )

    assert shlex.split(s) == [
        "--flag=true",
        "--items=[1,a,false]",
        "--n=3",
        "--none=None",
        "--ratio=2.5",
        "--tag=s",
    ]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"depth": 2}, id="mapping"),
        pytest.param(datetime.date(2024, 1, 1), id="date"),
        pytest.param([1, {"depth": 2}], id="nested-mapping"),
        pytest.param(float("nan"), id="non-finite-float"),
    ],
)
def test_argparse_rendering_rejects_values_outside_the_wire_contract(value):
    """Unsupported literals fail before a command can be rendered."""
    with pytest.raises(TypeError, match="yaml_file"):
        format_cli_overrides({"model": value}, "argparse")


def test_yaml_file_materializes_one_complete_trainer_config(tmp_path: Path) -> None:
    """The launch path writes one complete trainer YAML and the command names it.

    ``render_command`` never writes the file itself: the trial writer does, and
    passes its exact path back as ``materialized_input_path``, as mirrored here.
    """
    trial_dir = tmp_path / "work-{phase}" / "trial-{trial_id}"
    trial_dir.mkdir(parents=True)
    base = {
        "model": {"name": "tiny", "depth": 4, "dropout": 0.1},
        "optimizer": {"name": "adamw", "lr": 3e-4},
        "data": {"path": "data/train.jsonl"},
        "output_dir": "{trial_dir}/trainer/{phase}-{trial_id}",
    }
    overrides = {
        "model.depth": 8,
        "optimizer.lr": 1e-4,
        "trainer.seed": 17,
        "trainer.label": "{trial_dir}",
    }

    config_path = trial_dir / TRAINER_INPUT_FILENAMES["yaml_file"]
    config_text = compose_trainer_input(
        base,
        overrides,
        "yaml_file",
        substitutions={
            "{trial_dir}": str(trial_dir),
            "{trial_id}": "3",
            "{phase}": "depth",
            "{run_name}": "x-depth-3",
        },
    )
    assert isinstance(config_text, str)
    config_path.write_text(config_text, encoding="utf-8")

    command = render_command(
        "python train.py {config_path}",
        overrides,
        "yaml_file",
        trial_dir=trial_dir,
        trial_id=3,
        phase="depth",
        run_name="x-depth-3",
        trainer_config=base,
        materialized_input_path=config_path,
    )

    assert shlex.split(command) == ["python", "train.py", str(config_path)]
    assert yaml.safe_load(config_path.read_text()) == {
        "data": {"path": "data/train.jsonl"},
        "model": {"name": "tiny", "depth": 8, "dropout": 0.1},
        "optimizer": {"name": "adamw", "lr": 1e-4},
        "output_dir": f"{trial_dir}/trainer/depth-3",
        "trainer": {"label": "{trial_dir}", "seed": 17},
    }
    assert base["model"]["depth"] == 4


def test_yaml_file_dump_is_deterministic_across_mapping_order() -> None:
    left = {"z": 1, "nested": {"b": 2, "a": [True, None]}, "a": "first"}
    right = {"a": "first", "nested": {"a": [True, None], "b": 2}, "z": 1}

    assert compose_trainer_input(left, {}, "yaml_file") == compose_trainer_input(
        right, {}, "yaml_file"
    )


def test_compose_trainer_input_replaces_exact_leaf_but_rejects_scalar_descent() -> None:
    composed = compose_trainer_input(
        {"model": {"depth": 4, "legacy": True}}, {"model": "pretrained/model"}, "json_file"
    )
    assert isinstance(composed, str)
    assert json.loads(composed) == {"model": "pretrained/model"}

    with pytest.raises(ValueError, match=r"path 'model'.*not a mapping"):
        compose_trainer_input({"model": "pretrained/model"}, {"model.depth": 8}, "json_file")


def test_yaml_file_is_the_default_and_requires_config_path(tmp_path: Path) -> None:
    valid = write_yaml(
        tmp_path,
        """
        experiment: yaml_first
        trial_command: "python train.py {config_path}"
        trainer_config:
          model: {depth: 4}
          optimizer: {lr: 0.001}
        metric:
          name: loss
          goal: minimize
          extractor: {type: json_envelope, objective_name: loss, split: test, policy: test}
        phases:
          - name: depth
            n_trials: 1
            search_space:
              model.depth: {type: int, low: 4, high: 8}
        """,
    )

    experiment = load_experiment(valid)
    assert experiment.override_format == "yaml_file"
    assert experiment.trainer_config["model"]["depth"] == 4

    invalid = valid.with_name("missing-placeholder.yaml")
    invalid.write_text(valid.read_text().replace("{config_path}", "--fixed"))
    with pytest.raises(ValidationError, match=r"trial_command lacks \{config_path\}"):
        load_experiment(invalid)


def test_validate_refuses_a_recursive_yaml_trainer_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A recursive base list gets a config error even when command validation expands placeholders."""
    config = write_yaml(
        tmp_path,
        """
        experiment: t
        storage: null
        trial_command: "echo {config_path}"
        trainer_config:
          values: &loop ["{phase}", *loop]
        metric:
          extractor: {type: log_regex, pattern: "loss=(?P<value>.*)"}
        phases:
          - {name: p, n_trials: 1}
        """,
    )

    assert invoke_cli_boundary(["validate", str(config)], monkeypatch) == 2
    diagnostic = capsys.readouterr().err
    assert "trainer_config.values" in diagnostic
    assert "contains a recursive YAML container" in diagnostic


@pytest.mark.parametrize(
    ("body", "error_match"),
    [
        pytest.param(
            """
        experiment: bad_base
        trial_command: "python train.py {config_path}"
        trainer_config:
          model: pretrained/model
        metric:
          name: loss
          goal: minimize
          extractor: {type: json_envelope, objective_name: loss, split: test, policy: test}
        phases:
          - name: depth
            n_trials: 1
            search_space:
              model.depth: {type: int, low: 4, high: 8}
        """,
            r"trainer_config path 'model'.*not a mapping",
            id="sampled-path-crosses-scalar-base",
        ),
        pytest.param(
            """
        experiment: bad_value
        trial_command: "python train.py {config_path}"
        trainer_config:
          cutoff: 2024-01-01
        metric:
          name: loss
          goal: minimize
          extractor: {type: json_envelope, objective_name: loss, split: test, policy: test}
        phases: [{name: p, n_trials: 1}]
        """,
            r"trainer_config\.cutoff.*unsupported type date:.*quote YAML dates or timestamps",
            id="nonportable-yaml-date",
        ),
    ],
)
def test_yaml_file_rejects_invalid_trainer_config(
    tmp_path: Path,
    body: str,
    error_match: str,
) -> None:
    assert_invalid_experiment_yaml(tmp_path, body, error_match)


_CLI_BASE = {
    "model": {"name": "tiny", "depth": 4},
    "optimizer": {"lr": 3e-4},
    "layers": [1, 2],
    "output_dir": "{trial_dir}/out/{phase}-{trial_id}",
}
_CLI_OVERRIDES = {"model.depth": 8, "trainer.seed": 17}


def test_trainer_config_is_the_base_for_every_format(tmp_path: Path) -> None:
    """Every format renders the base with the overrides applied and expands its placeholders."""
    trial_dir = tmp_path / "trial"
    render = {
        "trial_dir": trial_dir,
        "trial_id": 3,
        "phase": "depth",
        "run_name": "x-depth-3",
        "trainer_config": _CLI_BASE,
    }
    output_dir = f"{trial_dir}/out/depth-3"

    argparse_command = render_command("train {overrides}", _CLI_OVERRIDES, "argparse", **render)
    assert shlex.split(argparse_command)[1:] == [
        "--layers=[1,2]",
        "--model.depth=8",
        "--model.name=tiny",
        "--optimizer.lr=0.0003",
        f"--output_dir={output_dir}",
        "--trainer.seed=17",
    ]

    hydra_command = render_command("train {overrides}", _CLI_OVERRIDES, "hydra", **render)
    assert shlex.split(hydra_command)[1:] == [
        "layers=[1,2]",
        "model.depth=8",
        'model.name="tiny"',
        "optimizer.lr=0.0003",
        f'output_dir="{output_dir}"',
        "trainer.seed=17",
    ]

    json_input = compose_trainer_input(
        _CLI_BASE,
        _CLI_OVERRIDES,
        "json_file",
        substitutions={
            "{trial_dir}": str(trial_dir),
            "{trial_id}": "3",
            "{phase}": "depth",
            "{run_name}": "x-depth-3",
        },
    )
    assert isinstance(json_input, str)
    assert json.loads(json_input) == {
        "model": {"name": "tiny", "depth": 8},
        "optimizer": {"lr": 3e-4},
        "layers": [1, 2],
        "output_dir": output_dir,
        "trainer": {"seed": 17},
    }
    json_command = render_command("train {overrides_path}", _CLI_OVERRIDES, "json_file", **render)
    assert shlex.split(json_command) == ["train", str(trial_dir / "overrides.json")]


def test_empty_trainer_config_leaves_overrides_untouched() -> None:
    """Without a base the overrides pass through in their own order, as a json_file base-less dump."""
    overrides = {"a.x": 1, "b": 2, "a.y": 3}

    cli_input = compose_trainer_input({}, overrides, "argparse")
    assert isinstance(cli_input, dict)
    assert list(cli_input) == ["a.x", "b", "a.y"]
    json_input = compose_trainer_input({}, overrides, "json_file")
    assert isinstance(json_input, str)
    assert json.loads(json_input) == {"a": {"x": 1, "y": 3}, "b": 2}


@pytest.mark.parametrize("override_format", ["argparse", "hydra"])
@pytest.mark.parametrize(
    ("trainer_config", "overrides"),
    [
        pytest.param(_CLI_BASE, _CLI_OVERRIDES, id="nested-base-with-new-and-replaced-leaves"),
        pytest.param(_CLI_BASE, {"model": "pretrained/tiny"}, id="override-replaces-subtree"),
        pytest.param({"a": {"b": {"c": 1}}}, {"a.b.d": 2, "a.e": [1, 2]}, id="deep-merge"),
    ],
)
def test_flattened_merge_agrees_with_the_nested_json_composition(
    override_format: str, trainer_config: dict, overrides: dict
) -> None:
    """argparse and hydra see the same values json_file nests, only dotted."""
    json_input = compose_trainer_input(trainer_config, overrides, "json_file")
    assert isinstance(json_input, str)
    nested = json.loads(json_input)

    assert compose_trainer_input(
        trainer_config, overrides, override_format
    ) == flatten_trainer_config(nested)


@pytest.mark.parametrize(
    "mapping",
    [
        pytest.param({"a.b": 1, "a": {"b": 2}}, id="literal-key-first"),
        pytest.param({"a": {"b": 2}, "a.b": 1}, id="nested-first"),
    ],
)
def test_flatten_trainer_config_rejects_duplicate_flat_keys(mapping: dict) -> None:
    with pytest.raises(ValueError, match=r"dotted key 'a\.b' twice"):
        flatten_trainer_config(mapping)


def test_flatten_trainer_config_keeps_lists_and_empty_mappings_as_leaves() -> None:
    assert flatten_trainer_config({"a": {"b": [{"c": 1}], "d": {}}, "e": None}) == {
        "a.b": [{"c": 1}],
        "a.d": {},
        "e": None,
    }
    with pytest.raises(TypeError, match="non-string mapping key 1"):
        flatten_trainer_config({"a": {1: "x"}})


def test_yaml_file_base_leaf_is_checked_only_as_composed() -> None:
    """A yaml_file trainer_config leaf no trainer receives is accepted; one it receives is refused."""
    base = {"when": datetime.date(2024, 1, 1)}
    command = "train --config {config_path}"
    replaced = Phase(name="p", n_trials=1, fixed_overrides={"when": "2024-01-01"})
    make_experiment(
        override_format="yaml_file", trial_command=command, trainer_config=base, phases=[replaced]
    )
    with pytest.raises(ValidationError, match=r"phases\[p\]: the trainer input cannot be built"):
        make_experiment(
            override_format="yaml_file",
            trial_command=command,
            trainer_config=base,
            phases=[Phase(name="p", n_trials=1)],
        )


@pytest.mark.parametrize("override_format", ["argparse", "hydra"])
@pytest.mark.parametrize(
    ("leaf", "hint"),
    [
        pytest.param(
            [{"x": 1}], "Use the default override_format='yaml_file'", id="list-of-mappings"
        ),
        pytest.param({}, "Use the default override_format='yaml_file'", id="empty-mapping"),
        pytest.param(datetime.date(2024, 1, 1), "Quote YAML dates or timestamps", id="date"),
        pytest.param(float("inf"), 'quote it in YAML (e.g. "inf")', id="nonfinite"),
    ],
)
def test_cli_format_rejects_unrenderable_trainer_config_leaf(
    override_format: str, leaf: object, hint: str
) -> None:
    with pytest.raises(
        ValidationError,
        match=rf"trainer_config\.opt\.leaf: override_format='{override_format}' supports",
    ) as caught:
        make_experiment(
            override_format=override_format,
            trial_command="echo {overrides}",
            trainer_config={"opt": {"leaf": leaf}},
        )
    assert hint in str(caught.value)


@pytest.mark.parametrize(
    ("override_format", "placeholder"),
    [("argparse", "overrides"), ("hydra", "overrides"), ("json_file", "overrides_path")],
)
def test_cli_format_requires_overrides_placeholder_when_trainer_config_is_set(
    override_format: str, placeholder: str
) -> None:
    constant = {"override_format": override_format, "n_trials": 1, "search_space": {}}

    make_experiment(trial_command="echo constant", **constant)
    with pytest.raises(ValidationError, match=rf"trial_command lacks \{{{placeholder}\}}"):
        make_experiment(
            trial_command="echo constant", trainer_config={"model": {"depth": 4}}, **constant
        )
    make_experiment(
        trial_command=f"echo {{{placeholder}}}", trainer_config={"model": {"depth": 4}}, **constant
    )


def test_cli_format_reports_a_base_the_overrides_cannot_descend_through() -> None:
    with pytest.raises(ValidationError, match=r"phases\[p\]: the trainer input cannot be built"):
        make_experiment(
            override_format="argparse",
            trial_command="echo {overrides}",
            trainer_config={"model": "pretrained/tiny"},
            search_space={"model.depth": CategoricalParam(type="categorical", choices=[4, 8])},
        )


@pytest.mark.parametrize("selector", ["hydra", "json_file"])
def test_restored_override_format_is_validated_without_artifacts(
    tmp_path: Path, selector: str
) -> None:
    p = write_yaml(
        tmp_path,
        f"""
        experiment: t
        workdir: {tmp_path / "runs"}
        trial_command: "echo {{{"overrides_path" if selector == "json_file" else "overrides"}}}"
        override_format: {selector}
        metric:
          name: x
          goal: minimize
          extractor: {{ type: json_envelope, objective_name: x, split: test, policy: test }}
        phases: [{{name: p, n_trials: 1}}]
        """,
    )

    assert load_experiment(p).override_format == selector
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        3,
        -4,
        2.5,
        -1e-5,
        "null",
        "true",
        "3",
        "2.5",
        "",
        "two words",
        "quote\"and'quote",
        "C:\\data\\file",
        "trailing\\",
        'backslash\\"quote',
        "two\\\\slashes",
        "a,b",
        "{a: b}",
        "$money",
        "unicode café",
        [None, "false", [True, "a,b", "C:\\data"]],
    ],
)
def test_hydra_values_round_trip_real_parser_and_omegaconf(value):
    pytest.importorskip("hydra")
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from omegaconf import OmegaConf

    argument = shlex.split(format_cli_overrides({"value": value}, "hydra"))[0]
    parsed = OverridesParser.create().parse_override(argument)
    assert not parsed.is_sweep_override()
    actual = OmegaConf.to_container(OmegaConf.create({"value": parsed.value()}), resolve=True)[
        "value"
    ]
    assert actual == value
    assert type(actual) is type(value)
    assert json.dumps(actual) == json.dumps(value)


@pytest.mark.parametrize(
    ("phase", "message"),
    [
        pytest.param(
            Phase(name="p", n_trials=1, fixed_overrides={"value": value}),
            r"Hydra cannot pass literal strings.*interpolation",
            id=f"fixed-{label}",
        )
        for label, value in [
            ("environment", "${oc.env:HOME}"),
            ("embedded", "literal ${other}"),
            ("nested", ["${x}"]),
            ("newline", "line\nbreak"),
        ]
    ]
    + [
        pytest.param(
            Phase(
                name="p",
                n_trials=1,
                search_space={"value": CategoricalParam(type="categorical", choices=["ok", value])},
            ),
            r"phases\[p\]\.search_space\.value\.choices\[1\]:.*Hydra cannot pass literal strings.*interpolation",
            id=f"categorical-{label}",
        )
        for label, value in [("environment", "${oc.env:HOME}"), ("newline", "line\nbreak")]
    ],
)
def test_hydra_unsupported_literals_fail_before_artifacts(
    tmp_path: Path, phase: Phase, message: str
) -> None:
    """Unsupported fixed and categorical literals fail before creating the trial tree."""
    with pytest.raises(ValueError, match=message):
        make_experiment(
            workdir=str(tmp_path / "runs"),
            override_format="hydra",
            trial_command="echo {overrides}",
            phases=[phase],
        )
    assert not (tmp_path / "runs").exists()


def test_yaml_exponent_scalars_preserve_declared_types(tmp_path):
    """YAML's scalar typing remains visible to fixed and categorical overrides."""
    experiment = load_experiment(
        write_yaml(
            tmp_path,
            """
            experiment: exponent_scalars
            workdir: runs
            trial_command: "python train.py {overrides}"
            override_format: argparse
            metric:
              name: loss
              goal: minimize
              extractor: {type: json_envelope, objective_name: loss, split: validation, policy: final}
            phases:
              - name: p
                n_trials: 1
                fixed_overrides:
                  plain_exponent: 1e-3
                  decimal_exponent: 1.0e-3
                search_space:
                  learning_rate:
                    type: categorical
                    choices: [1e-3, 1.0e-3]
            """,
        )
    )

    phase = experiment.phases[0]
    assert phase.fixed_overrides["plain_exponent"] == "1e-3"
    assert type(phase.fixed_overrides["plain_exponent"]) is str
    assert phase.fixed_overrides["decimal_exponent"] == 0.001
    assert type(phase.fixed_overrides["decimal_exponent"]) is float
    choices = phase.search_space["learning_rate"].choices
    assert choices == ["1e-3", 0.001]
    assert type(choices[0]) is str
    assert type(choices[1]) is float


@pytest.mark.parametrize("overrides", [{"x": 1, "x.y": 2}, {"x.y": 2, "x": 1}, {"x": {}, "x.y": 2}])
def test_json_file_rejects_dotted_collisions(overrides):
    with pytest.raises(ValueError, match="parent key"):
        compose_trainer_input({}, overrides, "json_file")


@pytest.mark.parametrize("override_format", ["yaml_file", "json_file"])
@pytest.mark.parametrize(
    ("problem", "diagnostic"),
    [
        ("tuple", "unsupported type tuple"),
        ("date", "unsupported type date"),
        ("timestamp", "unsupported type datetime"),
        ("non-string-key", "non-string mapping key 1 (int)"),
        ("nonfinite", "must be finite; got float: inf"),
        ("recursive", "contains a recursive YAML container"),
    ],
)
def test_file_input_rejects_nonportable_values(override_format, problem, diagnostic):
    if problem == "recursive":
        value = []
        value.append(value)
    else:
        value = {
            "tuple": (1, 2),
            "date": datetime.date(2024, 1, 1),
            "timestamp": datetime.datetime(2024, 1, 1, 12, 30),
            "non-string-key": {1: "x"},
            "nonfinite": float("inf"),
        }[problem]
    with pytest.raises(ValueError, match="payload") as caught:
        compose_trainer_input({"dict": [{"payload": {"[key]": value}}]}, {}, override_format)
    message = str(caught.value)
    root = "trainer_config" if override_format == "yaml_file" else "JSON overrides"
    assert f"{root}.dict[0].payload.[key]" in message
    assert diagnostic in message
    assert "tagged-union" not in message
    if problem in {"date", "timestamp"}:
        assert "quote YAML dates or timestamps to keep them strings" in message


@pytest.mark.parametrize("selector", ["hydra", "json_file"])
@pytest.mark.integration
def test_restored_input_real_consumer_inherits_and_replays(tmp_path, selector):
    from phasesweep.config.models import ExecutionContext, Metric
    from phasesweep.config.search import CategoricalParam, Sampler
    from phasesweep.evidence.models import LogRegexExtractor

    trainer = tmp_path / "trainer.py"
    if selector == "hydra":
        # The trainer below imports Hydra in a subprocess, where a missing
        # package would surface as a failed trial rather than a skip.
        pytest.importorskip("hydra")
        (tmp_path / "config.yaml").write_text(
            "model: {depth: 0}\nrate: 0.0\ntag: ''\n", encoding="utf-8"
        )
        trainer.write_text(
            "import hydra, json, os\nfrom pathlib import Path\n"
            "from omegaconf import OmegaConf\n"
            "@hydra.main(version_base=None, config_path='.', config_name='config')\n"
            "def main(cfg):\n"
            "    values = OmegaConf.to_container(cfg, resolve=True)\n"
            "    Path(os.environ['PHASESWEEP_TRIAL_DIR'], 'consumed.json').write_text(json.dumps(values))\n"
            "    print('loss=' + str(10 - values['model']['depth']))\n"
            "main()\n",
            encoding="utf-8",
        )
        placeholder = "{overrides} hydra.run.dir={trial_dir}/hydra hydra.output_subdir=null"
    else:
        trainer.write_text(
            "import json, sys, os\nfrom pathlib import Path\n"
            "values = json.loads(Path(sys.argv[1]).read_text())\n"
            "Path(os.environ['PHASESWEEP_TRIAL_DIR'], 'consumed.json').write_text(json.dumps(values))\n"
            "print('loss=' + str(10 - values['model']['depth']))\n",
            encoding="utf-8",
        )
        placeholder = "{overrides_path}"
    experiment = make_experiment(
        workdir=str(tmp_path / "runs"),
        storage="auto",
        provenance={"trainer": "fixture"},
        override_format=selector,
        execution=ExecutionContext(inherit_env="none"),
        trial_command=f"{shlex.quote(sys.executable)} {shlex.quote(str(trainer))} {placeholder}",
        metric=Metric(
            name="loss",
            goal="minimize",
            extractor=LogRegexExtractor(type="log_regex", pattern=r"loss=(?P<value>[0-9.]+)"),
        ),
        phases=[
            Phase(
                name="depth",
                n_trials=2,
                gpu_policy="none",
                sampler=Sampler(type="grid"),
                fixed_overrides={"tag": 'space,quote"backslash\\'},
                search_space={"model.depth": CategoricalParam(type="categorical", choices=[2, 4])},
            ),
            Phase(
                name="rate",
                inherits=["depth"],
                n_trials=2,
                gpu_policy="none",
                sampler=Sampler(type="grid"),
                search_space={"rate": CategoricalParam(type="categorical", choices=[0.1, 0.2])},
            ),
        ],
    )
    winners = run_experiment(experiment)
    root = Path(experiment.workdir) / experiment.experiment
    receipts = sorted((root / "rate").glob("trial_*/consumed.json"))
    assert len(receipts) == 2
    for receipt in receipts:
        consumed = json.loads(receipt.read_text())
        assert consumed["model"]["depth"] == 4
        assert type(consumed["model"]["depth"]) is int
        assert consumed["tag"] == 'space,quote"backslash\\'
    run_experiment(experiment, from_phase="rate")
    assert sorted((root / "rate").glob("trial_*/consumed.json")) == receipts
    assert winners["depth"].effective_overrides["model.depth"] == 4


@pytest.mark.parametrize("override_format", ["argparse", "hydra"])
def test_packaged_fake_trainer_consumes_dotted_cli_overrides(
    tmp_path: Path, override_format: str
) -> None:
    trainer = copy_fake_train(tmp_path)
    experiment = make_experiment(
        workdir=tmp_path / "runs",
        override_format=override_format,
        trial_command=f"{shlex.quote(sys.executable)} {shlex.quote(str(trainer))} {{overrides}}",
        metric=FAKE_TRAIN_METRIC,
        phases=[
            Phase(
                name="p",
                n_trials=1,
                fixed_overrides={
                    "model.n_layers": 6,
                    "optimizer.lr": 0.001,
                    "optimizer.weight_decay": 0.2,
                    "model.dropout": 0.25,
                },
            )
        ],
    )

    run_experiment(experiment)

    (result_path,) = (Path(experiment.workdir) / experiment.experiment / "p").glob(
        "trial_*/result.json"
    )
    assert json.loads(result_path.read_text())["config"] == {
        "n_layers": 6,
        "lr": 0.001,
        "weight_decay": 0.2,
        "dropout": 0.25,
    }


def _override_yaml(tmp_path, override_format: str, body: str):
    """Write a minimal override config with caller-supplied phase/contract body."""
    assert override_format in {"argparse", "hydra"}
    trial_command = "python train.py {overrides}"
    return write_yaml(
        tmp_path,
        f"""
        experiment: t
        trial_command: "{trial_command}"
        override_format: {override_format}
        metric:
          name: x
          goal: minimize
          extractor: {{ type: json_envelope, objective_name: x, split: test, policy: test }}
{body}
        """,
    )


# ``knob`` holds a value with no faithful argparse wire form in every case:
# a mapping renders through str() while the fingerprint dumps JSON-normalized
# keys, and a YAML-native date/non-finite float has no canonical rendering at
# all.
_UNRENDERABLE_ARGPARSE_VALUES = [
    pytest.param("{1: x}", r"phases\[t\]\.fixed_overrides\.knob:.*dict:", id="int-keyed-mapping"),
    pytest.param(
        '{1: x, "1": y}', r"phases\[t\]\.fixed_overrides\.knob:.*dict:", id="mixed-key-mapping"
    ),
    pytest.param("2024-01-01", r"phases\[t\]\.fixed_overrides\.knob:.*date:", id="yaml-date"),
    pytest.param(".nan", r"phases\[t\]\.fixed_overrides\.knob:.*float:", id="non-finite-float"),
    pytest.param(
        "[2024-01-01]",
        r"phases\[t\]\.fixed_overrides\.knob:.*at position \[0\].*date:",
        id="nested-date-in-list",
    ),
]


@pytest.mark.parametrize(("value", "expected"), _UNRENDERABLE_ARGPARSE_VALUES)
@pytest.mark.parametrize("override_format", ["argparse", "hydra"])
def test_validate_rejects_unrenderable_cli_fixed_override(
    tmp_path, value, expected, override_format
):
    p = _override_yaml(
        tmp_path,
        override_format,
        "        phases:\n"
        "          - name: t\n"
        "            n_trials: 1\n"
        "            fixed_overrides:\n"
        f"              knob: {value}\n",
    )

    with pytest.raises(ValidationError, match=expected) as caught:
        load_experiment(p)
    assert f"override_format='{override_format}' supports" in str(caught.value)
    assert "Use the default override_format='yaml_file'" in str(caught.value)
    if "2024-01-01" in value:
        assert "Quote YAML dates or timestamps to send them as strings" in str(caught.value)
    if value == ".nan":
        assert 'quote it in YAML (e.g. "inf")' in str(caught.value)


def test_validate_rejects_argparse_categorical_wire_collision() -> None:
    """Distinct categorical points must not launch byte-identical argparse values."""
    with pytest.raises(ValidationError, match="both render as '1' under override_format argparse"):
        make_experiment(
            n_trials=2,
            sampler=Sampler(type="grid"),
            search_space={"knob": CategoricalParam(type="categorical", choices=[1, "1"])},
        )


def test_argparse_fixed_override_values_keep_distinct_phase_fingerprints():
    """With the value contract enforced, distinct Python values always produce
    distinct JSON-mode dumps — so no two configs that render different commands
    can share a study identity."""
    from phasesweep.engine.fingerprints import _phase_fingerprint

    fingerprints: dict[str, str] = {}
    for label, value in {"int": 1, "str": "1", "bool": True, "float": 1.0}.items():
        exp = make_experiment(n_trials=1, search_space={}, fixed_overrides={"knob": value})
        fingerprints[label] = _phase_fingerprint(exp, exp.phases[0], {})

    assert len(set(fingerprints.values())) == len(fingerprints)


@pytest.mark.parametrize("override_format", ["argparse", "hydra"])
@pytest.mark.integration
def test_effective_overrides_include_fixed(tmp_path, override_format):
    """The packaged trainer consumes dotted inherited CLI values in both supported forms."""
    trainer = copy_fake_train(tmp_path)

    exp = make_experiment(
        experiment="eff_override_test",
        persistent=tmp_path,
        trial_command=f"python {trainer} {{overrides}}",
        override_format=override_format,
        metric=FAKE_TRAIN_METRIC,
        phases=[
            Phase(
                name="arch",
                n_trials=2,
                sampler=Sampler(type="grid"),
                fixed_overrides={"model.dropout": 0.2},
                search_space={
                    "model.n_layers": CategoricalParam(type="categorical", choices=[4, 8])
                },
            ),
            Phase(
                name="opt",
                inherits=["arch"],
                n_trials=2,
                sampler=Sampler(type="grid"),
                search_space={
                    "optimizer.lr": CategoricalParam(type="categorical", choices=[1.0e-5, 0.0003])
                },
            ),
        ],
    )
    winners = run_experiment(exp)

    # The opt phase winner should have the parent's fixed override and sampled
    # dotted key. The 1e-5 categorical value is rendered in exponent form,
    # which the fake trainer must parse on both compatibility wires.
    opt_winner = winners["opt"]
    assert opt_winner.effective_overrides["model.dropout"] == 0.2
    assert opt_winner.effective_overrides["model.n_layers"] == 8
    assert opt_winner.effective_overrides["optimizer.lr"] == 0.0003

    result_paths = sorted((Path(exp.workdir) / exp.experiment / "opt").glob("trial_*/result.json"))
    assert len(result_paths) == 2
    consumed = [json.loads(path.read_text())["config"] for path in result_paths]
    assert {values["lr"] for values in consumed} == {1e-5, 0.0003}
    assert {values["n_layers"] for values in consumed} == {8}


def test_transitive_inherited_search_key_cannot_be_resampled() -> None:
    """A grandchild may not re-sample a key locked two levels up."""
    with pytest.raises(
        ValidationError,
        match=(
            r"phases\[reg\]\.search_space re-samples n_layers from 'arch', which an inherited "
            r"phase already sampled; remove the key from search_space or drop the inherit\."
        ),
    ):
        make_experiment(
            phases=[
                Phase(
                    name="arch",
                    n_trials=1,
                    search_space={"n_layers": CategoricalParam(type="categorical", choices=[4, 8])},
                ),
                Phase(
                    name="lr",
                    inherits=["arch"],
                    n_trials=1,
                    search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-3, log=True)},
                ),
                Phase(
                    name="reg",
                    inherits=["lr"],
                    n_trials=1,
                    search_space={
                        "n_layers": CategoricalParam(type="categorical", choices=[12, 16])
                    },
                ),
            ]
        )


def test_runtime_allows_resampling_a_key_the_parent_only_fixed() -> None:
    """A sampled value replaces an inherited value the parent only fixed."""
    from phasesweep.engine.phase import _composed_overrides
    from phasesweep.engine.state import Winner

    experiment = make_experiment(
        trial_command="echo {overrides}",
        phases=[
            Phase(name="base", n_trials=1, fixed_overrides={"epochs": 1}),
            Phase(
                name="child",
                n_trials=1,
                inherits=["base"],
                search_space={"epochs": CategoricalParam(type="categorical", choices=[2, 4])},
            ),
        ],
    )
    inherited = {
        "base": Winner(
            trial_number=0,
            params={},
            effective_overrides={"epochs": 1},
            metric=1.0,
        )
    }

    composed = _composed_overrides(experiment.phases[1], {"epochs": 4}, inherited, winner=False)

    assert composed == {"epochs": 4}


def test_grandparent_sampled_then_parent_fixed_key_may_be_searched() -> None:
    """A parent that re-fixes a key takes over its origin, which unlocks the key."""
    experiment = make_experiment(
        phases=[
            Phase(
                name="arch",
                n_trials=1,
                search_space={"n_layers": CategoricalParam(type="categorical", choices=[4, 8])},
            ),
            Phase(name="pin", n_trials=1, inherits=["arch"], fixed_overrides={"n_layers": 6}),
            Phase(
                name="reg",
                n_trials=1,
                inherits=["pin"],
                search_space={"n_layers": CategoricalParam(type="categorical", choices=[12, 16])},
            ),
            Phase(name="final", n_trials=1, inherits=["reg"]),
        ]
    )

    assert "n_layers" in experiment.phases[2].search_space


def test_diamond_after_resample_requires_explicit_fix() -> None:
    """Two parents with different origins for a key need a child fix, which stays unsearchable."""
    base = Phase(name="base", n_trials=1, fixed_overrides={"epochs": 1})
    resampled = Phase(
        name="resampled",
        n_trials=1,
        inherits=["base"],
        search_space={"epochs": CategoricalParam(type="categorical", choices=[2, 4])},
    )
    join = Phase(name="join", n_trials=1, inherits=["base", "resampled"])

    with pytest.raises(ValidationError, match=r"inherits 'epochs' from .* with different origins"):
        make_experiment(phases=[base, resampled, join])

    fixed_join = join.model_copy(update={"fixed_overrides": {"epochs": 3}})
    experiment = make_experiment(phases=[base, resampled, fixed_join])

    assert experiment.phases[2].fixed_overrides == {"epochs": 3}
