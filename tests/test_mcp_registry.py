"""Catalog registry: the id -> config trust boundary and its startup validation."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from phasesweep.engine.run import run_experiment
from phasesweep.mcp.errors import CatalogEntryInvalidError, CatalogError
from phasesweep.mcp.registry import RegisteredExperiment, Registry
from phasesweep.mcp.runs import _MAX_RUN_ID_LENGTH, RunStore
from phasesweep.tracking import session
from phasesweep.tracking.records import WINNER_GENERATION_TAG_PREFIX
from tests.conftest import REPO
from tests.mcp_helpers import make_run_handle, mcp_experiment_config_text, write_mcp_catalog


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


def _assert_catalog_rejected(
    tmp_path: Path,
    catalog_body: str,
    match: str,
) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    catalog = _write(
        tmp_path / "catalog.yaml",
        catalog_body.format(state=tmp_path / "state", config=config),
    )
    with pytest.raises(CatalogError, match=match):
        Registry.load(catalog)


def test_get_returns_registered_experiment_with_internal_fields(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    registry = Registry.load(_catalog(tmp_path, config))

    reg = registry.get("reg_ok")
    assert reg.config_path == config.resolve()
    assert reg.cwd == config.resolve().parent
    assert reg.experiment.execution.cwd == str(config.resolve().parent)
    assert len(reg.config_sha256) == 64
    assert reg.phase_names == ["warmup", "tune"]
    assert not reg.allow_launch
    assert not reg.allow_cancel
    assert not reg.allow_from_phase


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


@pytest.mark.parametrize("field", ["config", "cwd"])
def test_catalog_path_expansion_error_names_the_entry_and_field(tmp_path: Path, field: str) -> None:
    """Startup identifies which field of which entry could not resolve."""
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    invalid = Path("~phasesweep-test-no-such-user/sweep")
    catalog = (
        _catalog(tmp_path, invalid)
        if field == "config"
        else _catalog(tmp_path, config, cwd={"reg_ok": invalid})
    )

    with pytest.raises(CatalogError, match=rf"'reg_ok': {field}"):
        Registry.load(catalog)


def test_catalog_rejects_invalid_visible_params_policy(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))

    with pytest.raises(CatalogError, match="visible_params"):
        Registry.load(
            write_mcp_catalog(
                tmp_path,
                {"reg_ok": config},
                visible_params={"reg_ok": "sometimes"},
            )
        )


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


@pytest.mark.parametrize(
    ("storage", "error_match"),
    [
        pytest.param(
            '"postgresql://host/db"',
            "storage must be null, auto, or a journal",
            id="external-db-refused-at-config-load",
        ),
        pytest.param(
            '"sqlite:///relative.db"',
            "storage must be null, auto, or a journal",
            id="sqlite-refused-at-config-load",
        ),
        pytest.param(
            '":memory:"',
            "storage must be null, auto, or a journal",
            id="memory-shorthand-refused-at-config-load",
        ),
        pytest.param(
            '"journal://"',
            "journal URL names no file",
            id="empty-journal-url-refused-at-config-load",
        ),
        pytest.param(
            '"journal:///"',
            "journal URL names no file",
            id="empty-journal-path-refused-at-config-load",
        ),
        # Valid at config load; the registry refuses it because a detached run
        # cannot be monitored or resumed without a durable ledger.
        pytest.param("null", "storage must be persistent", id="in-memory"),
    ],
)
def test_nonpersistent_storage_rejected_for_mcp(
    tmp_path: Path,
    storage: str,
    error_match: str,
) -> None:
    config = _write(
        tmp_path / "exp.yaml",
        _experiment_yaml(tmp_path).replace(f"journal:///{tmp_path}/reg_ok.journal", storage),
    )

    with pytest.raises(CatalogError, match=error_match):
        Registry.load(_catalog(tmp_path, config))


def test_collecting_load_records_failed_entries_and_serves_the_rest(tmp_path: Path) -> None:
    """A failing entry is recorded and refused by id while the others load; it is never unchanged."""
    good = _write(tmp_path / "good.yaml", _experiment_yaml(tmp_path, name="good"))
    bad = _write(tmp_path / "bad.yaml", _experiment_yaml(tmp_path, name="bad", with_storage=False))
    catalog = write_mcp_catalog(tmp_path, {"good": good, "bad": bad})
    with pytest.raises(CatalogError, match="storage must be persistent"):
        Registry.load(catalog)

    registry = Registry.load(catalog, collect_errors=True)

    assert [failure.experiment_id for failure in registry.failures] == ["bad"]
    assert "storage must be persistent" in (registry.failures[0].error or "")
    assert [summary["id"] for summary in registry.summaries(launch_refused=False)] == ["good"]
    assert registry.get("good").id == "good"
    with pytest.raises(CatalogEntryInvalidError, match="failed to load") as caught:
        registry.get("bad")
    assert str(tmp_path) not in str(caught.value)
    assert registry.unchanged_on_disk() is False
    assert Registry.load(write_mcp_catalog(tmp_path, {"good": good})).unchanged_on_disk()


def test_collecting_load_serves_neither_entry_of_a_repeated_id(tmp_path: Path) -> None:
    """A repeated id fails as one entry, and neither of its entries is served."""
    good = _write(tmp_path / "good.yaml", _experiment_yaml(tmp_path, name="good"))
    catalog = write_mcp_catalog(tmp_path, {"good": good})
    catalog.write_text(catalog.read_text() + f"  - id: good\n    config: {good}\n")

    registry = Registry.load(catalog, collect_errors=True)

    assert [failure.experiment_id for failure in registry.failures] == ["good"]
    assert "duplicate catalog id" in (registry.failures[0].error or "")
    assert len(registry) == 0
    with pytest.raises(CatalogEntryInvalidError):
        registry.get("good")


def test_invalid_config_error_points_at_the_reference(tmp_path: Path) -> None:
    """An operator authoring a catalog config is told which key to explain."""
    bad = _experiment_yaml(tmp_path).replace(
        "sampler:\n    type: random\n    seed: 0", "sampler:\n    type: nope", 1
    )
    config = _write(tmp_path / "exp.yaml", bad)
    with pytest.raises(CatalogError, match="invalid config") as caught:
        Registry.load(_catalog(tmp_path, config))
    assert str(caught.value).endswith("see: phasesweep explain 'phases[].sampler.type'")


def test_malformed_config_yaml_raises_catalog_error(tmp_path: Path) -> None:
    config = _write(tmp_path / "broken.yaml", "experiment: [\n")
    with pytest.raises(CatalogError, match="invalid config"):
        Registry.load(_catalog(tmp_path, config))


@pytest.mark.parametrize(
    ("catalog_body", "match"),
    [
        pytest.param(
            """
        state_dir: {state}
        state_dir: {state}/other
        experiments:
          - id: reg_ok
            config: {config}
        """,
            "duplicate key",
            id="duplicate-top-level-key",
        ),
        pytest.param(
            """
        state_dir: {state}
        experiments:
          - id: reg_ok
            config: {config}
            config: {config}
        """,
            "duplicate key",
            id="duplicate-entry-key",
        ),
        pytest.param(
            """
        state_dir: {state}
        experiments:
          - id: reg_ok
            config: {config}
            allow:
              launch: false
              launch: true
        """,
            "duplicate key",
            id="duplicate-allow-key",
        ),
        pytest.param(
            """
        state_dir: {state}
        extra: true
        experiments:
          - id: reg_ok
            config: {config}
        """,
            "Extra inputs are not permitted",
            id="unknown-top-level-key",
        ),
        pytest.param(
            """
        state_dir: {state}
        experiments:
          - id: reg_ok
            config: {config}
            cancle: false
        """,
            "Extra inputs are not permitted",
            id="unknown-entry-key",
        ),
        pytest.param(
            """
        state_dir: {state}
        experiments:
          - id: reg_ok
            config: {config}
            allow:
              from-phase: false
        """,
            "Extra inputs are not permitted",
            id="unknown-allow-key",
        ),
    ],
)
def test_invalid_catalog_keys_rejected(tmp_path: Path, catalog_body: str, match: str) -> None:
    _assert_catalog_rejected(tmp_path, catalog_body, match)


def test_unsafe_catalog_id_rejected(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    with pytest.raises(CatalogError):
        Registry.load(_catalog(tmp_path, config, entry_id="bad-id.evil"))


def test_mlflow_generation_names_fit_tracking_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An MLflow-backed run admits only IDs it can tag and keeps the full ID in its display name."""
    config = _write(
        tmp_path / "exp.yaml",
        (REPO / "src/phasesweep/templates/mlflow.yaml")
        .read_text()
        .replace("experiment: native_mlflow", "experiment: long-experiment-name"),
    )
    entry_id = "a" * 188
    experiment = (
        Registry.load(_catalog(tmp_path, config, entry_id=entry_id)).get(entry_id).experiment
    )
    generation_id = RunStore.new_run_id(entry_id)
    assert len(WINNER_GENERATION_TAG_PREFIX + generation_id) == 250
    with pytest.raises(CatalogError, match="at most 188.*MLflow"):
        Registry.load(_catalog(tmp_path, config, entry_id=entry_id + "a"))

    def create(_experiment, _generation_id, request, _environment, _deadline):
        assert request["action"] == "create"
        assert len(request["run_name"]) == 250
        assert request["run_name"].endswith(f"-generation-{generation_id}")
        assert request["binding"]["generation_id"] == generation_id
        return {**request["binding"], "run_id": "summary"}

    monkeypatch.setattr(session, "call_tracking", create)
    with pytest.raises(ValueError, match="MLflow generation IDs.*at most 221"):
        run_experiment(experiment, generation_id=generation_id + "a")
    assert not Path(experiment.workdir).exists()

    binding = session.prepare_generation(
        experiment, generation_id=generation_id, environment={}, deadline=None, experiment_id="1"
    )
    assert binding["run_id"] == "summary"


def test_catalog_id_limit_fits_launch_and_cleanup_records(tmp_path: Path) -> None:
    """The largest catalog id supports launch and cleanup records, and a longer id is refused."""
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    limit = 199
    longest = "a" * limit
    registry = Registry.load(_catalog(tmp_path, config, entry_id=longest))
    entry = registry.get(longest)
    store = RunStore(registry.state_dir)
    run_id = store.new_run_id(entry.id)
    assert len(run_id) == _MAX_RUN_ID_LENGTH
    pending = make_run_handle(
        run_id=run_id,
        experiment_id=entry.id,
        config_sha256=entry.config_sha256,
        config_path=str(entry.config_path),
        launch_state="launching",
    )
    preparation = store.prepare_launch(pending, config.read_bytes())
    try:
        assert store.get(run_id) == pending
        assert store.load_config_snapshot(pending).experiment == entry.experiment.experiment
        store.mark_cleanup_uncertain(pending)
        assert store.cleanup_uncertain(pending)
    finally:
        preparation.close()
    with pytest.raises(CatalogError, match=f"has {limit + 1} characters, but at most {limit}"):
        Registry.load(_catalog(tmp_path, config, entry_id=longest + "a"))
