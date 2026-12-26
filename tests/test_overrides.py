from __future__ import annotations

import argparse
import datetime
import json
import shlex
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from phasesweep import load_experiment, run_experiment
from phasesweep.config.models import Phase
from phasesweep.config.search import CategoricalParam, Sampler
from phasesweep.runtime.commands import compose_trainer_input, format_cli_overrides
from tests.conftest import invoke_cli_boundary, make_experiment, write_yaml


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
    assert "has unsupported type list" in diagnostic


def test_yaml_file_base_leaf_is_checked_only_as_composed() -> None:
    """A yaml_file trainer_config leaf no trainer receives is accepted; one it receives is refused."""
    base = {"when": datetime.date(2024, 1, 1)}
    command = "train --config {config_path}"
    replaced = Phase(name="p", n_trials=1, fixed_overrides={"when": "2024-01-01"})
    make_experiment(
        override_format="yaml_file", trial_command=command, trainer_config=base, phases=[replaced]
    )
    with pytest.raises(ValidationError, match=r"phases\[p\]: trainer_config\.when "):
        make_experiment(
            override_format="yaml_file",
            trial_command=command,
            trainer_config=base,
            phases=[Phase(name="p", n_trials=1)],
        )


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


@pytest.mark.parametrize("override_format", ["yaml_file", "json_file"])
@pytest.mark.parametrize(
    ("problem", "diagnostic"),
    [
        ("tuple", "unsupported type tuple"),
        ("date", "unsupported type date"),
        ("timestamp", "unsupported type datetime"),
        ("non-string-key", "non-string key 1 (int)"),
        ("nonfinite", "must be finite; got float: inf"),
        ("recursive", "unsupported type list"),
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


@pytest.mark.parametrize("override_format", ["yaml_file", "json_file", "argparse", "hydra"])
def test_an_override_beside_its_key_written_with_dots_is_refused(override_format):
    """The trainer would receive the literal key with one value for every trial beside the nested one that is searched."""
    with pytest.raises(ValueError, match="'optimizer.lr' as a literal key .* Write it nested only"):
        compose_trainer_input({"optimizer.lr": 5}, {"optimizer.lr": 1}, override_format)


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
        r"phases\[t\]\.fixed_overrides\.knob:.*date: .*at position \[0\]",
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
    assert f"override_format='{override_format}' cannot pass" in str(caught.value)


def test_validate_rejects_argparse_categorical_wire_collision() -> None:
    """Distinct categorical points must not launch byte-identical argparse values."""
    with pytest.raises(ValidationError, match="both render as '1' under override_format argparse"):
        make_experiment(
            n_trials=2,
            sampler=Sampler(type="grid"),
            search_space={"knob": CategoricalParam(type="categorical", choices=[1, "1"])},
        )
