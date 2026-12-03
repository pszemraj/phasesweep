"""Catalog registry: the id -> config trust boundary and its startup validation."""

from __future__ import annotations

import hashlib
import textwrap
from pathlib import Path

import pytest

from phasesweep.engine.run import run_experiment
from phasesweep.mcp.errors import CatalogEntryInvalidError, CatalogError, UnknownExperimentError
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


def _suite_yaml(tmp_path: Path) -> str:
    return f"""\
        suite: reg_suite
        defaults:
          workdir: {tmp_path}/runs
          trial_command: "echo {{overrides}}"
          override_format: argparse
          metric:
            name: x
            goal: minimize
            extractor: {{ type: json_envelope, path: r.json, objective_name: x, split: test, policy: test }}
        studies:
          - name: a
            phases:
              - name: p
                n_trials: 1
                fixed_overrides: {{ score: 1.0 }}
                search_space: {{}}
    """


def _catalog(
    tmp_path: Path,
    config: Path,
    *,
    entry_id: str = "reg_ok",
    allow: dict | None = None,
    cwd: dict[str, Path] | None = None,
    max_concurrent_runs: int | None = None,
) -> Path:
    return write_mcp_catalog(
        tmp_path,
        {entry_id: config},
        allow=allow,
        cwd=cwd,
        max_concurrent_runs=max_concurrent_runs,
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


def test_valid_catalog_loads_and_summaries_are_path_free(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    registry = Registry.load(_catalog(tmp_path, config))

    summaries = registry.summaries(launch_refused=False)
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["id"] == "reg_ok"
    assert summary["phases"] == ["warmup", "tune"]
    assert summary["metric"] == {
        "name": "loss",
        "goal": "minimize",
        "objective_evidence": {"kind": "json_envelope"},
    }
    assert summary["capabilities"] == {
        "launch": False,
        "cancel": False,
        "from_phase": False,
    }

    # The summary must carry no path, command, or storage URL.
    blob = str(summaries)
    for needle in ("train.py", "journal", str(config), str(tmp_path / "runs" / "reg_ok")):
        assert needle not in blob


def test_auto_storage_is_absolute_for_mcp(tmp_path: Path) -> None:
    import yaml

    from phasesweep.config.io import load_experiment_snapshot
    from phasesweep.config.models import Experiment
    from phasesweep.runtime.files import file_sha256, storage_locator

    payload = yaml.safe_load(_experiment_yaml(tmp_path))
    payload["storage"] = "auto"
    payload["phases"][0].update(n_jobs=2, allow_no_gpu_isolation=True)
    config = _write(tmp_path / "exp.yaml", yaml.safe_dump(payload))
    registered = Registry.load(write_mcp_catalog(tmp_path, {"auto": config})).get("auto")
    assert registered.experiment.storage == "auto"
    resolved_storage = registered.experiment.resolved_storage
    assert resolved_storage is not None
    assert resolved_storage.startswith("journal:///")
    assert not Path(registered.experiment.workdir).exists()
    snapshot = load_experiment_snapshot(
        config, file_sha256(config), source="test", config_dir=config.resolve().parent
    )
    assert isinstance(snapshot, Experiment)
    assert storage_locator(snapshot.resolved_storage) == storage_locator(
        registered.experiment.resolved_storage
    )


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


def test_catalog_cwd_must_exist(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))

    with pytest.raises(CatalogError, match="cwd is not an existing directory"):
        Registry.load(_catalog(tmp_path, config, cwd={"reg_ok": tmp_path / "missing"}))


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


def test_catalog_visible_params_policy(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))

    all_policy = Registry.load(
        write_mcp_catalog(tmp_path, {"reg_ok": config}, visible_params={"reg_ok": "all"})
    ).get("reg_ok")
    allowlist_policy = Registry.load(
        write_mcp_catalog(
            tmp_path,
            {"reg_ok": config},
            visible_params={"reg_ok": ["lr", "dataset"]},
            filename="allowlist.catalog.yaml",
        )
    ).get("reg_ok")

    assert all_policy.visible_params == "all"
    assert allowlist_policy.visible_params == ["lr", "dataset"]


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


def test_relative_workdir_resolves_against_the_config_for_mcp(tmp_path: Path) -> None:
    registered, config_dir = _registered_nested_config(
        tmp_path,
        _experiment_yaml(tmp_path).replace(f"workdir: {tmp_path}/runs/reg_ok", "workdir: runs"),
    )
    assert registered.experiment.workdir == str(config_dir.resolve() / "runs")


def test_relative_execution_cwd_resolves_against_the_config_for_mcp(tmp_path: Path) -> None:
    """A relative trainer cwd names one directory for the CLI and the detached runner."""
    (tmp_path / "configs" / "trainer").mkdir(parents=True)
    registered, config_dir = _registered_nested_config(
        tmp_path,
        _experiment_yaml(tmp_path) + "execution:\n  cwd: trainer\n",
    )
    assert registered.experiment.execution.cwd == str(config_dir.resolve() / "trainer")


def test_relative_journal_resolves_against_the_config_for_mcp(tmp_path: Path) -> None:
    registered, config_dir = _registered_nested_config(
        tmp_path,
        _experiment_yaml(tmp_path).replace(
            f"journal:///{tmp_path}/reg_ok.journal", '"journal:///relative.journal"'
        ),
    )

    assert registered.experiment.storage == f"journal:///{config_dir.resolve()}/relative.journal"


def test_absolute_execution_cwd_accepted_for_mcp(tmp_path: Path) -> None:
    """An absolute execution.cwd that exists is kept as the trainer's directory."""
    trainer_cwd = tmp_path / "trainer"
    trainer_cwd.mkdir()
    config = _write(
        tmp_path / "exp.yaml",
        _experiment_yaml(tmp_path) + f"execution:\n  cwd: {trainer_cwd}\n",
    )

    registry = Registry.load(_catalog(tmp_path, config))

    assert registry.get("reg_ok").experiment.execution.cwd == str(trainer_cwd)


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


def test_home_expanded_journal_storage_is_accepted_for_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Journal paths retain their established home-directory expansion."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    config = _write(
        tmp_path / "exp.yaml",
        _experiment_yaml(tmp_path).replace(
            f"journal:///{tmp_path}/reg_ok.journal", '"journal:///~/reg_ok.journal"'
        ),
    )

    registry = Registry.load(_catalog(tmp_path, config))

    assert registry.get("reg_ok").experiment.resolved_storage == "journal:///~/reg_ok.journal"


def test_config_hash_and_model_come_from_same_startup_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path, name="mutated"))
    snapshot_bytes = textwrap.dedent(_experiment_yaml(tmp_path, name="snapshot")).lstrip().encode()
    original_read_bytes = Path.read_bytes
    calls = 0

    def read_bytes_once(path: Path) -> bytes:
        nonlocal calls
        if path == config:
            calls += 1
            return snapshot_bytes
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes_once)

    reg = Registry.load(_catalog(tmp_path, config, entry_id="snapshot")).get("snapshot")

    assert calls == 1
    assert reg.experiment.experiment == "snapshot"
    assert reg.config_sha256 == hashlib.sha256(snapshot_bytes).hexdigest()


def test_unknown_id_raises(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    registry = Registry.load(_catalog(tmp_path, config))
    with pytest.raises(UnknownExperimentError):
        registry.get("does-not-exist")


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


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("goal: minimize", "goal: sideways"),
        ("sampler:\n    type: random\n    seed: 0", "sampler:\n    type: nope"),
    ],
    ids=["invalid_goal", "unknown_sampler"],
)
def test_invalid_config_raises_catalog_error(tmp_path: Path, old: str, new: str) -> None:
    bad = _experiment_yaml(tmp_path).replace(old, new, 1)
    config = _write(tmp_path / "exp.yaml", bad)
    with pytest.raises(CatalogError, match="invalid config"):
        Registry.load(_catalog(tmp_path, config))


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


def test_suite_config_rejected(tmp_path: Path) -> None:
    config = _write(tmp_path / "suite.yaml", _suite_yaml(tmp_path))
    with pytest.raises(CatalogError, match="suite"):
        Registry.load(_catalog(tmp_path, config))


def test_missing_storage_rejected(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path, with_storage=False))
    with pytest.raises(CatalogError, match="storage"):
        Registry.load(_catalog(tmp_path, config))


def test_config_not_found_rejected(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="not found"):
        Registry.load(_catalog(tmp_path, tmp_path / "nope.yaml"))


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


@pytest.mark.parametrize(
    ("max_concurrent_runs", "expected"),
    [
        pytest.param(None, 1, id="defaults_to_one"),
        pytest.param(3, 3, id="override"),
    ],
)
def test_max_concurrent_runs(
    tmp_path: Path, max_concurrent_runs: int | None, expected: int
) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    reg = Registry.load(_catalog(tmp_path, config, max_concurrent_runs=max_concurrent_runs))
    assert reg.max_concurrent_runs == expected


def test_permission_flags_propagate(tmp_path: Path) -> None:
    config = _write(tmp_path / "exp.yaml", _experiment_yaml(tmp_path))
    catalog = _catalog(
        tmp_path,
        config,
        allow={"launch": True, "cancel": True, "from_phase": True},
    )
    reg = Registry.load(catalog).get("reg_ok")
    assert reg.allow_launch is True
    assert reg.allow_cancel is True
    assert reg.allow_from_phase is True
