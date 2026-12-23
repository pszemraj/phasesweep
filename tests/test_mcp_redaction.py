"""The redaction invariant: no payload ever contains the trial command, the
storage URL, the workdir, or any env value.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from phasesweep.config.models import ExecutionContext, Metric, Phase
from phasesweep.config.search import CategoricalParam, FloatParam, Sampler
from phasesweep.engine.errors import NoFeasibleTrialError
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import read_result
from phasesweep.engine.run import run_experiment
from phasesweep.evidence.models import JsonEnvelopeExtractor
from phasesweep.mcp.redaction import (
    status_payload,
    winners_payload,
)
from phasesweep.mcp.snapshots import (
    INHERITED_ADVISORY_NOTE,
    capture_result_snapshot,
    run_result_snapshot,
)
from phasesweep.mcp.tools import RUNNER_STRIPPED_ENV, _runner_environment
from phasesweep.runtime.json import json_text
from tests.conftest import (
    make_experiment,
    write_constant_trainer,
    write_experiment_config,
    write_trainer,
)
from tests.experiments import phase_payload
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    assert_no_sensitive,
    call_mcp_tool,
    make_mcp_app,
    patch_popen_capture,
    write_mcp_catalog,
    write_run_status,
)


def _write_catalog(
    tmp_path: Path,
    *,
    allow: dict[str, bool] | None = None,
) -> Path:
    # Dangerous fields carry unmistakable sentinels so a leak is unambiguous.
    experiment = make_experiment(
        experiment="redact_me",
        workdir=tmp_path / "SECRET_WORKDIR",
        storage=f"journal:///{tmp_path}/SECRET_DB.journal",
        trial_command=(
            "python /opt/secret/train.py --token DANGER_TOKEN --out {trial_dir}/r.json {overrides}"
        ),
        metric=Metric(
            name="loss",
            goal="minimize",
            extractor=JsonEnvelopeExtractor(
                type="json_envelope",
                path="r.json",
                objective_name="loss",
                split="test",
                policy="test",
            ),
        ),
        env={"HF_TOKEN": "SECRET_ENV_VALUE"},
        n_trials=1,
        search_space={"lr": FloatParam(type="float", low=1.0e-5, high=1.0e-2, log=True)},
    )
    config = tmp_path / "exp.yaml"
    write_experiment_config(config, experiment)
    return write_mcp_catalog(tmp_path, {"redact_me": config}, allow=allow)


def test_run_workflow_payloads_never_leak_sensitive_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, registry, store = make_mcp_app(_write_catalog(tmp_path, allow=ALLOW_SIDE_EFFECTS))
    reg = registry.get("redact_me")
    patch_popen_capture(monkeypatch)
    sensitive = [
        reg.experiment.trial_command,
        reg.experiment.storage,
        *reg.experiment.env.values(),
        str(reg.config_path),
        "SECRET_WORKDIR",
        "DANGER_TOKEN",
        "SECRET_ENV_VALUE",
    ]

    launched = app.launch(reg.id)
    run_id = launched["run_id"]
    live_status = app.status(run_id=run_id)
    live_winners = app.winners(run_id=run_id)

    def fake_kill_stale_group(*args: object, **kwargs: object) -> bool:
        write_run_status(
            store,
            run_id,
            returncode=143,
            error_class="cancelled",
            cleanup_confirmed=True,
            result_snapshot_state="complete",
            result_snapshot=capture_result_snapshot(
                reg.experiment,
                generation_id=run_id,
            ),
        )
        return True

    monkeypatch.setattr("phasesweep.mcp.tools.kill_stale_group", fake_kill_stale_group)
    cancelled = app.cancel(run_id)
    terminal_status = app.status(run_id=run_id)
    awaited = asyncio.run(app.await_run(run_id))
    terminal_winners = app.winners(run_id=run_id)
    latest = app.latest_run(reg.id)

    assert_no_sensitive(
        [
            app.list_experiments(),
            app.validate(reg.id),
            launched,
            live_status,
            live_winners,
            cancelled,
            terminal_status,
            awaited,
            terminal_winners,
            latest,
        ],
        sensitive,
    )


def test_winners_payload_applies_visible_params_policy(tmp_path: Path) -> None:
    """Advisory text cannot disclose parameters masked by a restricted catalog, and the inherited-configuration advisory, whose values are fixed or inherited, never reaches an MCP record with them."""
    experiment = make_experiment(
        persistent=tmp_path, trainer=write_constant_trainer(tmp_path), n_trials=1
    )
    run_experiment(experiment)
    status, (view,) = read_result(experiment)
    # Live and frozen results are both this projection of the engine's views.
    snapshot = run_result_snapshot(
        status,
        [replace(view, inherited_advisory="measured save_steps=SECRET_FIXED")],
        represented_config_fingerprint=None,
    )
    (projected,) = snapshot.winners
    assert "SECRET_FIXED" not in json_text(snapshot.model_dump(mode="json"))
    winner = projected.model_copy(
        update={
            "cost_advisory": "cheaper dataset=SECRET_DATASET",
            "edge_advisory": "tried size=SECRET_SIZE",
        }
    )

    for policy in ("all", "none"):
        payload = winners_payload(
            "redact_me",
            snapshot.status,
            [winner],
            result_source="frozen_run_snapshot",
            run_id=None,
            visible_params=policy,
        )
        (phase,) = payload["phases"]
        assert ("SECRET_DATASET" in phase["cost_advisory"]) == (policy == "all")
        assert ("SECRET_SIZE" in phase["edge_advisory"]) == (policy == "all")
        assert phase["inherited_advisory"] == INHERITED_ADVISORY_NOTE


def test_trial_failure_reasons_and_their_stderr_quote_never_reach_status_or_snapshots(
    tmp_path: Path,
) -> None:
    """A failed trial's reason quotes trainer stderr, and no MCP status surface carries any reason.

    The reason stays in ``run.log``, ``trials.csv`` and the ledger the operator owns. The
    status payloads are built from trial counts and winner facts alone.
    """
    trainer = write_trainer(
        tmp_path / "trainer.py",
        """
        import sys

        print("RuntimeError: STDERR_SENTINEL leaked-credential-123", file=sys.stderr)
        sys.exit(1)
        """,
    )
    experiment = make_experiment(persistent=tmp_path, trainer=trainer, n_trials=2)

    with pytest.raises(NoFeasibleTrialError):
        run_experiment(experiment)

    run_log = (_experiment_dir(experiment) / "run.log").read_text()
    assert "reason: non-zero exit code 1; stderr: RuntimeError: STDERR_SENTINEL" in run_log
    capture = read_result(experiment)[0]
    status = capture.payload()
    payloads = [
        status,
        status_payload(
            "srv",
            run_result_snapshot(capture, [], represented_config_fingerprint=None).status,
            {"run_id": "run-1"},
            tracking_delivery=None,
            result_source="current_shared_study",
            elapsed_seconds=None,
        ),
        capture_result_snapshot(experiment),
    ]
    assert status["phases"][0]["trials"]["FAIL"] == 2
    for payload in payloads:
        assert_no_sensitive(payload, ["STDERR_SENTINEL", "leaked-credential-123", "non-zero exit"])


_UNSET = "PS_TEST_MCP_UNSET_TOKEN"


def _inspected_warnings(tmp_path: Path, **fields: object) -> list[str]:
    """Inspect a catalog experiment built from ``fields`` and return its warnings."""
    config = write_experiment_config(
        tmp_path / "exp.yaml", make_experiment(persistent=tmp_path / "tree", **fields)
    )
    app, _registry, _store = make_mcp_app(write_mcp_catalog(tmp_path, {"srv": config}))
    payload = app.validate("srv")
    over_the_wire = call_mcp_tool(app, "inspect_experiment", {"experiment_id": "srv"})
    assert over_the_wire.structuredContent is not None
    assert over_the_wire.structuredContent["warnings"] == payload["warnings"]
    warnings = payload["warnings"]
    assert isinstance(warnings, list)
    return [str(warning) for warning in warnings]


def test_inspection_returns_the_sampler_warning_of_a_phase_inside_its_startup_trials(
    tmp_path: Path,
) -> None:
    """A tpe phase whose ``n_trials`` is at or below the startup count gets the plan's sampler sentence."""
    warnings = _inspected_warnings(
        tmp_path, n_trials=2, sampler=Sampler(type="tpe", seed=0), gpu_policy="none"
    )

    assert warnings == [
        "Phase 'p': tpe with n_trials=2 <= n_startup_trials=10 samples every trial at random; "
        "set sampler.n_startup_trials below n_trials so TPE adapts, or, before the first trial, "
        "use sampler type random with a seed."
    ]


def test_inspection_names_a_grid_that_trains_its_parents_result_again_and_no_value(
    tmp_path: Path,
) -> None:
    """A grid child whose searched key only the trainer sets gets the plan's sentence, which holds key names and no choice."""
    phases = [
        Phase.model_validate(phase_payload(name="a", gpu_policy="none")),
        Phase.model_validate(
            phase_payload(
                name="b",
                inherits=["a"],
                n_trials=2,
                sampler={"type": "grid"},
                search_space={"lr": {"type": "categorical", "choices": [0.0625, 0.4375]}},
                gpu_policy="none",
            )
        ),
    ]

    warnings = _inspected_warnings(tmp_path, phases=phases)

    assert warnings == [
        "Phase 'b': search_space lr has no value in trainer_config or an inherited phase, so a "
        "grid cell at the trainer's default trains again what its parent measured; set lr in "
        "trainer_config before the first trial."
    ]
    assert_no_sensitive(warnings, ["0.0625", "0.4375", str(tmp_path)])


def test_inspection_without_anything_to_relay_returns_no_warnings(tmp_path: Path) -> None:
    """A plan with no sampler advice and no unset listed name returns an empty list."""
    assert _inspected_warnings(tmp_path, n_trials=2, gpu_policy="none") == []


def test_inspection_names_a_listed_variable_the_server_does_not_have_and_no_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unset pass-through name is reported in the MCP wording, which points at the client's server entry."""
    monkeypatch.delenv(_UNSET, raising=False)

    warnings = _inspected_warnings(
        tmp_path, execution=ExecutionContext(passthrough_env=[_UNSET]), env={"OTHER": "SECRET_ENV"}
    )

    assert warnings == [
        f"execution.passthrough_env lists `{_UNSET}`, which is not set in the environment the MCP "
        "server runs trials with, so the trainer starts without it; set it in the client's "
        "server entry, or remove the name if the trainer does not need it."
    ]
    assert_no_sensitive(warnings, ["SECRET_ENV", str(tmp_path)])


def test_inspection_skips_a_listed_variable_the_server_has_or_the_config_supplies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name set in the server's environment, or given by ``env``, is not reported."""
    monkeypatch.setenv(_UNSET, "value")
    monkeypatch.delenv("PS_TEST_MCP_FROM_ENV", raising=False)

    warnings = _inspected_warnings(
        tmp_path,
        execution=ExecutionContext(passthrough_env=[_UNSET, "PS_TEST_MCP_FROM_ENV"]),
        env={"PS_TEST_MCP_FROM_ENV": "x"},
    )

    assert warnings == []


def test_inspection_reports_a_listed_pythonpath_even_when_the_server_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner never receives ``PYTHONPATH``, so listing it is reported with advice that works, and without its value."""
    monkeypatch.setenv("PYTHONPATH", "/SECRET_SOURCE_TREE")

    warnings = _inspected_warnings(tmp_path, execution=ExecutionContext(inherit_env=["PYTHONPATH"]))

    assert warnings == [
        "execution.inherit_env lists `PYTHONPATH`, which the MCP server's runner never "
        "receives, so the trainer starts without it; set it in the config's env, or remove the "
        "name if the trainer does not need it."
    ]
    assert_no_sensitive(warnings, ["/SECRET_SOURCE_TREE"])


def test_inspection_warnings_quote_no_search_space_choice_or_fixed_value(
    tmp_path: Path,
) -> None:
    """Numeric-looking string choices warn in the plan, but the MCP list leaves out that sentence and every config value."""
    warnings = _inspected_warnings(
        tmp_path,
        n_trials=2,
        gpu_policy="none",
        search_space={
            "opt": CategoricalParam(type="categorical", choices=["1e-4", "SECRET_CHOICE"])
        },
        trainer_config={"fixed": "SECRET_FIXED_VALUE"},
        env={"HF_TOKEN": "SECRET_ENV_VALUE"},
    )

    assert_no_sensitive(
        warnings, ["1e-4", "SECRET_CHOICE", "SECRET_FIXED_VALUE", "SECRET_ENV_VALUE", "opt"]
    )


def test_the_runner_environment_drops_exactly_the_stripped_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one constant names what the runner launch and the inspection both treat as absent."""
    for name in RUNNER_STRIPPED_ENV:
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("PS_TEST_KEPT", "y")

    environment = _runner_environment()

    assert not set(RUNNER_STRIPPED_ENV) & set(environment)
    assert environment["PS_TEST_KEPT"] == "y"
