"""Guard documented config paths/signatures, the reference parser and the starting configurations.

Shared blocks are expanded before the comparison with the schema, so every key
path a block covers is checked at each place that uses the block.
"""

from __future__ import annotations

import json
import re

import phasesweep.config.models as config_models
import phasesweep.config.search as search_models
import phasesweep.evidence.models as evidence_models
import phasesweep.tracking.models as tracking_models
from phasesweep.config.io import load_experiment, load_experiment_bytes
from phasesweep.config.models import Experiment
from phasesweep.config.reference import packaged_reference
from phasesweep.mcp.registry import _Allow, _Catalog, _Entry
from phasesweep.runtime.json import JsonObject
from tests.conftest import REPO


def _type_signature(node: JsonObject) -> str:
    """Render schema types in the reference's user-facing notation.

    :param JsonObject node: JSON-schema node of one field.
    :return str: The type as the reference spells it.
    """
    if "$ref" in node:
        return "any" if node["$ref"].endswith("/JsonValue") else "object"
    if "const" in node:
        return json.dumps(node["const"])
    if "enum" in node:
        return " | ".join(json.dumps(value) for value in node["enum"])
    if "discriminator" in node:
        return " | ".join(node["discriminator"]["mapping"])
    for union in ("anyOf", "oneOf"):
        if union in node:
            return " | ".join(_type_signature(item) for item in node[union])
    kind = node.get("type")
    if kind == "array":
        return f"list[{_type_signature(node['items'])}]"
    if kind == "object":
        if "properties" in node:
            return "object"
        values = node.get("additionalProperties")
        value_type = _type_signature(values) if isinstance(values, dict) else "any"
        return f"map[string, {value_type}]"
    return {
        "integer": "int",
        "number": "float",
        "boolean": "bool",
        "string": "string",
        "null": "null",
    }.get(kind, "any")


def _schema_inventory() -> dict[str, str]:
    """Inventory all model fields and discriminated variants, including map values."""
    schema = Experiment.model_json_schema()
    inventory: dict[str, str] = {}

    def children(node: JsonObject, path: str) -> None:
        """Descend into the model, variants, list items or map values below one field.

        :param JsonObject node: JSON-schema node of the field.
        :param str path: Inventory path of the field.
        """
        if "$ref" in node:
            model(schema["$defs"][node["$ref"].rsplit("/", 1)[1]], path)
        elif "discriminator" in node:
            for reference in node["discriminator"]["mapping"].values():
                children({"$ref": reference}, path)
        elif "anyOf" in node:
            for option in node["anyOf"]:
                if "$ref" in option:
                    children(option, path)
        elif node.get("type") == "array":
            children(node["items"], path + "[]")
        elif isinstance(node.get("additionalProperties"), dict):
            values = node["additionalProperties"]
            if "discriminator" in values:
                inventory[path + ".<key>"] = _type_signature(values) + " (required)"
                children(values, path + ".<key>")

    def model(node: JsonObject, prefix: str) -> None:
        """Record every field of one model schema under a path prefix.

        :param JsonObject node: JSON-schema node of the model.
        :param str prefix: Inventory path of the model, with its variant tag if any.
        """
        name = node["title"]
        model_type = next(
            getattr(module, name)
            for module in (config_models, search_models, evidence_models, tracking_models)
            if hasattr(module, name)
        )
        tag = node["properties"].get("type", {}).get("const")
        if tag is not None:
            prefix += f"[type={tag}]"
        for key, value in node["properties"].items():
            field = model_type.model_fields[key]
            if field.is_required():
                suffix = " (required)"
            else:
                default = field.get_default(call_default_factory=True)
                # A default model block is spelled {} with its defaults nested below.
                if hasattr(default, "model_dump"):
                    default = {}
                suffix = " = " + json.dumps(default)
            kind = _type_signature(value)
            if name == "CategoricalParam" and key == "choices":
                # The reference spells this scalar domain null-first, unlike the schema's order.
                kind = "list[null | bool | int | float | string]"
            path = f"{prefix}.{key}" if prefix else key
            inventory[path] = kind + suffix
            children(value, path)

    model(schema, "")
    return inventory


_BLOCK_NAME = re.compile(r"\b[A-Z][A-Za-z0-9]*\b")
_VARIANT_TYPE = re.compile(r"\[type=([^\]]+)\]\.type$")


def _reference_inventory() -> dict[str, str]:
    """Map each documented path, with its discriminator alternative, to its signature.

    A signature that names shared blocks, such as ``JsonExtractor | WandbExtractor``, is
    rewritten to the variant tags those blocks declare in their ``type`` field, which is how
    the schema spells the union.

    :return dict[str, str]: Signature per documented path, every shared block expanded.
    """
    entries = packaged_reference().entries
    tags = {
        entry.blocks[-1]: match[1]
        for entry in entries
        if entry.blocks and (match := _VARIANT_TYPE.search(entry.path))
    }
    inventory: dict[str, str] = {}
    for entry in entries:
        assert entry.comments, f"Description missing at {entry.path}"
        assert re.search(r" = .+| \(required\)$", entry.signature), entry.path
        inventory[entry.path] = _BLOCK_NAME.sub(lambda name: tags[name[0]], entry.signature)
    return inventory


def test_reference_matches_every_config_path_variant_type_and_default() -> None:
    """Fail for missing/extra keys, variant drift, or changed defaults/types."""
    expected = _schema_inventory()
    actual = _reference_inventory()
    assert actual.keys() == expected.keys(), {
        "missing": sorted(expected.keys() - actual.keys()),
        "extra": sorted(actual.keys() - expected.keys()),
    }
    assert actual == expected


def test_minimal_starting_example_loads_through_real_loader() -> None:
    """Validate the checked-in starting file without launching its trainer."""
    experiment = load_experiment(REPO / "examples/example.yaml")
    assert experiment.experiment == "first_trial"
    assert len(experiment.phases) == 1
    assert experiment.phases[0].n_trials == 1
    assert experiment.phases[0].gpu_policy == "none"
    assert experiment.phases[0].gates == []
    assert experiment.metric.extractor.type == "json_envelope"
    assert experiment.storage is None
    assert experiment.mlflow is None


def test_configuration_guide_complete_yaml_examples_load_through_real_loader() -> None:
    """Validate complete guide examples while leaving partial illustrations alone."""
    blocks = re.findall(r"```yaml\n(.*?)\n```", (REPO / "docs/config.md").read_text(), re.DOTALL)
    complete = [block for block in blocks if re.search(r"^experiment:", block, re.MULTILINE)]
    assert complete, "The configuration guide must retain a complete experiment example"
    for index, block in enumerate(complete):
        load_experiment_bytes(block.encode("utf-8"), source=f"docs/config.md YAML example {index}")


def test_mcp_catalog_table_matches_all_catalog_paths() -> None:
    """Keep the separate catalog field table complete in both directions."""
    expected = {
        *_Catalog.model_fields,
        *(f"experiments[].{key}" for key in _Entry.model_fields),
        *(f"experiments[].allow.{key}" for key in _Allow.model_fields),
    }
    # The catalog is the only three-column table whose first column is a code-spelled key.
    paths = re.findall(
        r"^\| `([^`]+)` \| [^|]+ \| [^|]+ \|$",
        (REPO / "docs/mcp.md").read_text(),
        re.MULTILINE,
    )
    assert len(paths) == len(set(paths)), "Duplicate catalog table paths"
    actual = set(paths)
    assert actual == expected, {
        "missing": sorted(expected - actual),
        "extra": sorted(actual - expected),
    }
