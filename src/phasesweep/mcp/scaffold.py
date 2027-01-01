"""Catalog scaffolding for ``phasesweep mcp init-catalog``.

Each config gets a read-only entry with ``visible_params: none`` and no ``allow`` block, so
side effects stay a deliberate operator edit.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

import yaml

from phasesweep.config.reference import pin_documentation_links
from phasesweep.mcp.errors import CatalogError
from phasesweep.runtime.files import phasesweep_home, xdg_home
from phasesweep.runtime.terminal import command_line

_UNSAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


def derive_experiment_id(config: Path) -> str:
    """Derive an agent-visible experiment id from a config filename.

    :param Path config: Experiment config whose stem names the entry.
    :return str: Catalog-safe id (``[A-Za-z0-9_-]+``).
    :raises CatalogError: If nothing id-safe remains after sanitizing.
    """
    derived = _UNSAFE_ID_CHARS.sub("-", config.stem).strip("-")
    if not derived:
        raise CatalogError(
            f"{config.name!r} gives no experiment id, which holds only letters, digits, '-' and '_'"
        )
    return derived


def _yaml_string_scalar(value: str | Path) -> str:
    """Render a string value as one YAML-safe double-quoted scalar.

    :param str | Path value: String-like value to serialize.
    :return str: YAML scalar that round-trips punctuation and line breaks.
    """
    return yaml.safe_dump(str(value), default_style='"', allow_unicode=True).strip()


def scaffold_catalog_text(output: Path, configs: Sequence[Path]) -> str:
    """Render an annotated catalog for ``configs``, addressed from ``output``.

    :param Path output: Catalog file the text will be written to; anchors the
        absolute ``state_dir`` and the relative ``config:`` paths.
    :param Sequence[Path] configs: Experiment configs, one catalog entry each.
    :return str: Complete catalog YAML with explanatory comments.
    :raises CatalogError: Two configs derive the same experiment id, or
        ``PHASESWEEP_HOME`` is relative or cannot be created. A missing
        ``PHASESWEEP_HOME`` is created owner-only.
    """
    catalog_dir = output.parent.resolve()
    seen: dict[str, Path] = {}
    entries: list[str] = []
    for config in configs:
        experiment_id = derive_experiment_id(config)
        if experiment_id in seen:
            raise CatalogError(
                f"configs {seen[experiment_id]} and {config} both give the experiment id "
                f"{experiment_id!r}, which comes from the file name"
            )
        seen[experiment_id] = config
        experiment_id_scalar = _yaml_string_scalar(experiment_id)
        if not config.resolve().is_relative_to(catalog_dir):
            # A project outside the catalog's directory keeps the registry's default, its own directory.
            config_ref = str(config.resolve())
            config_note = "absolute"
            cwd_line = (
                "# cwd unset: the config's directory, where the trainer starts unless "
                "execution.cwd is set"
            )
        else:
            config_ref = f"./{config.resolve().relative_to(catalog_dir)}"
            config_note = "relative to this catalog file"
            cwd_line = (
                'cwd: "."                     # relative to this catalog; where the trainer starts '
                "unless execution.cwd is set"
            )
        config_path = _yaml_string_scalar(config_ref)
        entries.append(
            f"""\
  - id: {experiment_id_scalar}
    config: {config_path}   # {config_note}
    {cwd_line}
    # description: "One line shown to the agent"
    visible_params: none        # none, all, or a list of keys; hidden winner values return <redacted>
    # Side effects default to false. Uncomment to let the agent act:
    # allow:
    #   launch: true
    #   cancel: true
    #   from_phase: true
"""
        )
    digest = hashlib.sha256(str(output.resolve()).encode("utf-8")).hexdigest()[:12]
    try:
        root = phasesweep_home()
    except (OSError, ValueError) as exc:
        raise CatalogError(str(exc)) from exc
    if root is None:
        root = xdg_home("XDG_STATE_HOME", Path.home() / ".local" / "state") / "phasesweep"
    state_dir = root / "mcp" / digest
    check_command = command_line("mcp", "check", "--catalog", str(output.resolve()))
    catalog_docs = pin_documentation_links("../../../docs/mcp.md#the-catalog")
    header = f"""\
# MCP catalog. Edit the entries, then run:
#   {check_command}
# Entry fields: {catalog_docs}

state_dir: {_yaml_string_scalar(state_dir)}   # run records and logs
experiments:
"""
    return header + "".join(entries)
