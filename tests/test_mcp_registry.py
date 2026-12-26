"""Catalog registry: the id -> config trust boundary and its startup validation."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from phasesweep.mcp.registry import RegisteredExperiment, Registry
from phasesweep.mcp.runs import RunStore
from phasesweep.tracking.records import WINNER_GENERATION_TAG_PREFIX
from tests.conftest import REPO
from tests.mcp_helpers import mcp_experiment_config_text, write_mcp_catalog


def _write(path: Path, body: str) -> Path:
    path.write_text(textwrap.dedent(body).lstrip())
    return path


def _experiment_yaml(tmp_path: Path, *, name: str = "reg_ok", with_storage: bool = True) -> str:
    phases = """\
  - name: warmup
    n_trials: 2
    sampler: { type: random, seed: 0 }
    search_space:
      lr: { type: float, low: 1.0e-5, high: 1.0e-2, log: true }
  - name: tune
    inherits: [warmup]
    n_trials: 3
    sampler: { type: random, seed: 1 }
    search_space:
      wd: { type: float, low: 0.0, high: 0.3 }
"""
    return mcp_experiment_config_text(tmp_path, name=name, phases=phases, with_storage=with_storage)


def _catalog(
    tmp_path: Path,
    config: Path,
    *,
    entry_id: str = "reg_ok",
    allow: dict | None = None,
    cwd: dict[str, Path] | None = None,
) -> Path:
    return write_mcp_catalog(
        tmp_path,
        {entry_id: config},
        allow=allow,
        cwd=cwd,
    )


@pytest.mark.parametrize(
    ("catalog_path", "experiment_id"),
    [
        ("examples/catalog.yaml", "tiny-lm"),
        (
            "examples/tiny_decoder_enwik8/catalog.yaml",
            "tiny-decoder-enwik8-hparams",
        ),
    ],
)
def test_checked_in_catalog_loads(
    catalog_path: str,
    experiment_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "state"
    monkeypatch.setattr(
        "phasesweep.mcp.registry._prepare_state_dir",
        lambda _base, _configured: state_dir,
    )
    registry = Registry.load(REPO / catalog_path)

    entry = registry.get(experiment_id)
    assert entry.id == experiment_id


def test_catalog_paths_resolve_against_catalog_file(tmp_path: Path) -> None:
    """State and trainer paths resolve beside the catalog file."""
    _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    run_cwd = tmp_path / "run-cwd"
    run_cwd.mkdir()
    catalog_dir = tmp_path / "catalogs"
    catalog_dir.mkdir()
    catalog = _write(
        catalog_dir / "catalog.yaml",
        """\
        state_dir: .mcp
        experiments:
          - id: reg_ok
            config: ../exp.yaml
            cwd: ../run-cwd
        """,
    )

    registry = Registry.load(catalog)
    reg = registry.get("reg_ok")

    assert registry.state_dir == (catalog_dir / ".mcp").resolve()
    assert reg.cwd == run_cwd.resolve()
    assert reg.experiment.execution.cwd == str(run_cwd.resolve())


def _registered_nested_config(tmp_path: Path, body: str) -> tuple[RegisteredExperiment, Path]:
    """Register an experiment whose configuration lives below the catalog directory."""
    config_dir = tmp_path / "configs"
    config_dir.mkdir(exist_ok=True)
    config = _write(config_dir / "exp.yaml", body)
    return Registry.load(_catalog(tmp_path, config)).get("reg_ok"), config_dir


def test_relative_journal_resolves_against_the_config_for_mcp(tmp_path: Path) -> None:
    registered, config_dir = _registered_nested_config(
        tmp_path,
        _experiment_yaml(tmp_path).replace(
            f"journal:///{tmp_path}/reg_ok.journal", '"journal:///relative.journal"'
        ),
    )

    assert registered.experiment.storage == f"journal:///{config_dir.resolve()}/relative.journal"


def test_nonpersistent_storage_rejected_for_mcp(tmp_path: Path) -> None:
    """The catalog refuses unmapped in-memory studies for detached execution."""
    config = _write(
        tmp_path / "exp.yaml",
        _experiment_yaml(tmp_path).replace(f"journal:///{tmp_path}/reg_ok.journal", "null"),
    )

    registry = Registry.load(_catalog(tmp_path, config))

    (failure,) = registry.failures
    assert failure.experiment_id == "reg_ok"
    assert "storage is null, and an MCP experiment needs a ledger" in (failure.error or "")


def test_mlflow_generation_names_fit_tracking_limits(tmp_path: Path) -> None:
    """The largest accepted catalog id leaves room for the full MLflow generation tag."""
    config = _write(
        tmp_path / "exp.yaml",
        (REPO / "src/phasesweep/templates/mlflow.yaml").read_text(),
    )
    entry_id = "a" * 188
    accepted = Registry.load(_catalog(tmp_path, config, entry_id=entry_id))
    assert accepted.get(entry_id).id == entry_id
    assert len(WINNER_GENERATION_TAG_PREFIX + RunStore.new_run_id(entry_id)) == 250

    rejected = Registry.load(_catalog(tmp_path, config, entry_id=entry_id + "a"))
    (failure,) = rejected.failures
    assert failure.experiment_id == entry_id + "a"
    assert "the limit is 188" in (failure.error or "")
