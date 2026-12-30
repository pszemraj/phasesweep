"""End-to-end MCP flow: launch a real detached sweep, monitor it to completion,
read winners, and exercise the launch -> cancel -> relaunch cycle.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from phasesweep.config.models import Phase
from phasesweep.config.search import FloatParam, Sampler
from phasesweep.mcp import agent_prompt_text
from phasesweep.mcp.errors import (
    ExperimentBusyError,
    LaunchInProgressError,
    SweepsRunningError,
)
from phasesweep.mcp.server import CATALOG_RESOURCE_URI, PROMPT_RUN_AND_MONITOR
from phasesweep.mcp.tool_names import (
    TOOL_AWAIT_RUN,
    TOOL_CANCEL_RUN,
    TOOL_EXPLAIN_CONFIG,
    TOOL_GET_GUIDE,
    TOOL_GET_LATEST_RUN,
    TOOL_GET_RUN_RESULTS,
    TOOL_GET_RUN_STATUS,
    TOOL_INSPECT_EXPERIMENT,
    TOOL_LAUNCH_RUN,
    TOOL_LIST_EXPERIMENTS,
    TOOL_NAMES,
)
from phasesweep.mcp.tools import (
    AWAIT_MIN_TIMEOUT_SECONDS,
)
from tests.conftest import copy_fake_train
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    call_mcp_tool,
    cancel_mcp_run_quietly,
    make_mcp_app,
    side_effect_app,
    slow_mcp_config_text,
    wait_for_mcp_run,
    write_mcp_catalog,
    write_mcp_config_catalog,
)
from tests.recovery_helpers import RerunHarness

MONITOR_DEADLINE_SECONDS = 300.0
DISPATCH_DEADLINE_SECONDS = 30.0

pytestmark = pytest.mark.integration


def _chained_config(tmp_path: Path) -> str:
    trainer = copy_fake_train(tmp_path)
    return f"""\
experiment: e2e_lm
storage: journal:///{tmp_path}/phases.journal
provenance: {{revision: test-fixture-v1}}
workdir: {tmp_path}/runs
trial_command: "{sys.executable} {trainer} {{overrides}}"
override_format: argparse
metric:
  name: eval_loss
  goal: minimize
  extractor: {{ type: json_envelope, path: result.json, objective_name: eval_loss, split: validation, policy: synthetic }}
constraints:
  - name: param_bytes
    extractor: {{ type: json, path: result.json, key: param_bytes }}
    max: 16777216
phases:
  - name: depth
    n_trials: 2
    sampler: {{ type: grid }}
    search_space:
      n_layers: {{ type: categorical, choices: [4, 8] }}
  - name: lr
    inherits: [depth]
    n_trials: 3
    sampler: {{ type: tpe, seed: 0 }}
    search_space:
      lr: {{ type: float, low: 1.0e-5, high: 1.0e-2, log: true }}
"""


def test_list_validate_launch_monitor_winners(tmp_path: Path) -> None:
    """Exercise the real list -> validate -> launch -> poll -> winners pipeline."""
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"e2e_lm": _chained_config(tmp_path)},
        allow=ALLOW_SIDE_EFFECTS,
    )
    app, _registry, store = make_mcp_app(catalog)

    # Catalog metadata is path-free and well-formed.
    summaries = app.list_experiments()["experiments"]
    assert summaries[0]["id"] == "e2e_lm"
    assert summaries[0]["phases"] == ["depth", "lr"]
    assert summaries[0]["capabilities"] == {
        "launch": True,
        "cancel": True,
        "from_phase": True,
    }
    structure = app.validate("e2e_lm")
    assert structure["capabilities"] == summaries[0]["capabilities"]
    assert [p["name"] for p in structure["phases"]] == ["depth", "lr"]
    assert structure["phases"][0]["sampler"] == "grid"
    assert structure["phases"][1]["search_space"] == ["lr"]  # keys only

    run_id = app.launch("e2e_lm")["run_id"]
    try:
        deadline = time.monotonic() + MONITOR_DEADLINE_SECONDS
        state = "unobserved"
        while state not in {"succeeded", "failed", "cancelled"}:
            if time.monotonic() > deadline:
                pytest.fail(
                    f"run {run_id} never reached a terminal state within "
                    f"{MONITOR_DEADLINE_SECONDS}s; last state {state!r}; log:\n"
                    f"{store.log_path(run_id).read_text()}"
                )
            awaited = asyncio.run(app.await_run(run_id))
            state = awaited["run"]["state"]
        log = store.log_path(run_id).read_text()
        assert state == "succeeded", f"run ended {state}; log:\n{log}"

        winners = app.winners(run_id=run_id)
        assert winners["result_source"] == "frozen_run_snapshot"
        assert "objective_evidence" in winners["metric"]
        # A frozen run reports its own recorded semantics, and they match the
        # config it executed - the drift disclosure is silent here because
        # there is nothing to disclose.
        assert winners["result_context"] == "represented_generation"
        assert winners["published_config_matches_current"] is True
        assert awaited["result_phase_plan"] == ["depth", "lr"]
        assert awaited["published_config_matches_current"] is True
        # The historical phase plan is read from the generation summary, whose
        # per-phase records carry composed overrides; only names may cross into
        # a tool payload.
        assert "effective_overrides" not in json.dumps([winners, awaited], default=str)
        phases = winners["phases"]
        assert phases  # winners were actually produced
        assert [p["phase"] for p in phases] == ["depth", "lr"]
        for p in phases:
            assert "winner_generation" in p
            assert isinstance(p["metric"], float)
            assert p["metric"] == p["metric"]  # not NaN
            assert "params" in p
            assert set(p["params"].values()) == {"<redacted>"}
            assert "effective_overrides" not in p
        # The chained phase reports only its sampled winner params; inherited
        # fixed/effective values stay out of MCP tool output.
        assert set(phases[1]["params"]) == {"lr"}
        for phase_status in awaited["phases"]:
            target = phase_status["target_finished_trials"]
            assert phase_status["attempts_this_run"] == target
            assert phase_status["finished_trials_this_run"] == target
            assert phase_status["finished_trials_before_run"] == 0
            assert phase_status["target_already_satisfied"] is False
    finally:
        cancel_mcp_run_quietly(app, run_id)


def test_launch_then_cancel_from_restarted_server_then_relaunch(tmp_path: Path) -> None:
    trainer = copy_fake_train(tmp_path)
    catalog = write_mcp_config_catalog(
        tmp_path,
        {"slow": slow_mcp_config_text(tmp_path, trainer=trainer)},
        allow=ALLOW_SIDE_EFFECTS,
    )
    app, _registry, _store = make_mcp_app(catalog)

    run_id = app.launch("slow")["run_id"]
    second_run_id = None
    try:
        got = wait_for_mcp_run(app, run_id, timeout=30, until_running_trial=True)
        assert got == "running", f"expected a running trial, got {got}"
        # A second launch while one is live is refused.
        with pytest.raises(ExperimentBusyError, match="already has a running sweep"):
            app.launch("slow")

        # A fresh server process has only durable state to go on: it must
        # still find the detached run live and be able to cancel it.
        restarted_app, _restarted_registry, _restarted_store = make_mcp_app(catalog)
        status = restarted_app.status(run_id=run_id)
        assert status["run"]["state"] == "running"

        result = restarted_app.cancel(run_id)
        assert result["state"] == "cancelled"
        assert result["cleanup_confirmed"] is True

        # Once the prior run is terminal the lock is released and relaunch works.
        second = app.launch("slow")
        second_run_id = second["run_id"]
        assert second["state"] == "running"
    finally:
        cancel_mcp_run_quietly(app, run_id)
        if second_run_id is not None:
            cancel_mcp_run_quietly(app, second_run_id)


@pytest.mark.parametrize("resume_with_cli", [False, True], ids=["mcp", "cli-then-mcp"])
def test_a_new_launch_keeps_the_trainer_of_a_killed_runner(
    harness: RerunHarness, resume_with_cli: bool
) -> None:
    """The next authorized sweep waits for useful orphan training and settles the trial once."""
    phase = Phase(
        name="lr",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-2, log=True)},
    )
    second = Phase(
        name="decay",
        inherits=["lr"],
        n_trials=2,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"weight_decay": FloatParam(type="float", low=0.0, high=0.1)},
    )
    experiment = harness.experiment("killed", phase).model_copy(update={"phases": [phase, second]})
    config = harness.config(experiment)
    catalog = write_mcp_catalog(harness.root, {"srv": config}, allow=ALLOW_SIDE_EFFECTS)
    app, _registry, store = make_mcp_app(catalog)
    (harness.gate / "hold-1").touch()
    first = app.launch("srv")["run_id"]
    assert isinstance(first, str)
    final = None
    try:
        deadline = time.monotonic() + 15
        while not (harness.gate / "reached-1").exists():
            assert time.monotonic() < deadline, store.log_path(first).read_text()
            time.sleep(0.05)
        handle = store.get(first)
        assert handle is not None and handle.pid is not None
        os.kill(handle.pid, signal.SIGKILL)
        while store.launch_lease_held(first) is not False:
            assert time.monotonic() < deadline, store.log_path(first).read_text()
            time.sleep(0.05)
        app, _registry, store = make_mcp_app(catalog)
        stopped_result = app.winners(first)
        assert stopped_result["represented_generation_id"] == first
        assert stopped_result["winner_count"] == 1
        assert stopped_result["missing_phases"] == ["decay"]

        if resume_with_cli:
            proc = harness.spawn(config, cwd=config.parent)
            resumed_log = harness.log
        else:
            final = app.launch("srv")["run_id"]
            assert isinstance(final, str)
            resumed_log = store.log_path(final)
        while "left by an earlier run; waiting for its result" not in resumed_log.read_text():
            if resume_with_cli:
                assert proc.poll() is None, resumed_log.read_text()
            assert time.monotonic() < deadline, resumed_log.read_text()
            time.sleep(0.05)
        harness.release()

        if resume_with_cli:
            assert proc.wait(timeout=15) == 0, resumed_log.read_text()
            final = app.launch("srv")["run_id"]
        assert isinstance(final, str)
        finished = wait_for_mcp_run(app, final, timeout=15, until_running_trial=False)
        assert finished == "succeeded", store.log_path(final).read_text()
        assert len(list((harness.gate / "launches").glob("*/*"))) == 3
        result = app.winners(final)
        assert result["winner_count"] == 2
        assert app.status(first)["run"]["recovery_required"] is False
    finally:
        harness.release()
        cancel_mcp_run_quietly(app, first)
        if isinstance(final, str):
            cancel_mcp_run_quietly(app, final)


def test_cancelled_top_up_keeps_the_previous_publication_available(harness: RerunHarness) -> None:
    """A stopped top-up reports its own completeness and links the retained publication."""
    phase = Phase(
        name="lr",
        n_trials=1,
        gpu_policy="none",
        sampler=Sampler(type="random", seed=0),
        search_space={"lr": FloatParam(type="float", low=1e-5, high=1e-2, log=True)},
    )
    experiment = harness.experiment("top_up", phase)
    config = harness.config(experiment)
    catalog = write_mcp_catalog(harness.root, {"srv": config}, allow=ALLOW_SIDE_EFFECTS)
    app, _registry, store = make_mcp_app(catalog)
    published = app.launch("srv")["run_id"]
    assert isinstance(published, str)
    try:
        finished = wait_for_mcp_run(app, published, timeout=15, until_running_trial=False)
        assert finished == "succeeded", store.log_path(published).read_text()
    finally:
        cancel_mcp_run_quietly(app, published)
    top_up = experiment.model_copy(update={"phases": [phase.model_copy(update={"n_trials": 2})]})
    harness.config(top_up)
    (harness.gate / "hold-1").touch()

    run_id = app.launch("srv")["run_id"]
    assert isinstance(run_id, str)
    try:
        deadline = time.monotonic() + 15
        while not (harness.gate / "reached-1").exists():
            assert time.monotonic() < deadline, store.log_path(run_id).read_text()
            time.sleep(0.05)
        assert app.cancel(run_id)["state"] == "cancelled"
        latest = app.winners(run_id)
        assert latest["represented_generation_id"] == run_id
        assert latest["published_generation_id"] == published
        assert latest["winner_count"] == 0
        assert latest["failure"]["code"] == "cancelled"
        last_success = app.winners(run_id, published_generation_id=published)
        assert last_success["represented_generation_id"] == published
        assert last_success["winner_count"] == 1
        assert last_success["failure"] is None
    finally:
        cancel_mcp_run_quietly(app, run_id)


def test_sweep_guard_serializes_mcp_sweeps(tmp_path: Path) -> None:
    """A different experiment waits for a live MCP sweep, named by run_id, and starts once it ends."""
    trainer = copy_fake_train(tmp_path)
    catalog = write_mcp_config_catalog(
        tmp_path,
        {
            "slowa": slow_mcp_config_text(tmp_path, trainer=trainer, name="slowa"),
            "slowb": slow_mcp_config_text(tmp_path, trainer=trainer, name="slowb"),
        },
        allow=ALLOW_SIDE_EFFECTS,
        filename="multi.catalog.yaml",
    )
    app, _registry, _store = make_mcp_app(catalog)

    run_a = app.launch("slowa")["run_id"]
    run_b = None
    try:
        assert wait_for_mcp_run(app, run_a, timeout=30, until_running_trial=True) == "running"
        with pytest.raises(SweepsRunningError) as exc_info:
            app.launch("slowb")
        assert repr(run_a) in str(exc_info.value)
        # Once the first sweep ends, the other experiment launches.
        assert app.cancel(run_a)["state"] == "cancelled"
        result = app.launch("slowb")
        run_b = result["run_id"]
        assert result["state"] == "running"
    finally:
        cancel_mcp_run_quietly(app, run_a)
        if run_b is not None:
            cancel_mcp_run_quietly(app, run_b)


def test_launch_refused_while_launch_lock_held(tmp_path: Path) -> None:
    """A launch beside another that is still deciding is refused rather than racing past the busy check."""
    _config, app, _registry, store = side_effect_app(tmp_path)

    with store.launch_lock() as acquired:
        assert acquired
        with pytest.raises(LaunchInProgressError):
            app.launch("srv")


def test_fastmcp_registers_its_tools(tmp_path: Path) -> None:
    """The SDK exposes the supported commands and a redacted catalog resource."""
    pytest.importorskip("mcp")
    from phasesweep.mcp.server import build_server

    catalog = write_mcp_config_catalog(tmp_path, {"e2e_lm": _chained_config(tmp_path)})
    app, _registry, _store = make_mcp_app(catalog)
    server = build_server(app)

    tools = asyncio.run(server.list_tools())
    assert {tool.name for tool in tools} == {
        TOOL_GET_GUIDE,
        TOOL_LIST_EXPERIMENTS,
        TOOL_EXPLAIN_CONFIG,
        TOOL_INSPECT_EXPERIMENT,
        TOOL_GET_LATEST_RUN,
        TOOL_GET_RUN_STATUS,
        TOOL_AWAIT_RUN,
        TOOL_GET_RUN_RESULTS,
        TOOL_LAUNCH_RUN,
        TOOL_CANCEL_RUN,
    }
    assert {tool.name for tool in tools} == set(TOOL_NAMES)

    resources = asyncio.run(server.list_resources())
    assert {str(resource.uri) for resource in resources} == {CATALOG_RESOURCE_URI}
    resource = str(asyncio.run(server.read_resource(CATALOG_RESOURCE_URI)))
    assert "e2e_lm" in resource
    assert "trial_command" not in resource

    prompt = asyncio.run(server.get_prompt(PROMPT_RUN_AND_MONITOR, {}))
    assert [message.content.text for message in prompt.messages] == [agent_prompt_text()]


def test_fastmcp_blocking_tools_do_not_delay_concurrent_await(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real SDK dispatch answers await_run while a cancellation still blocks."""
    pytest.importorskip("mcp")
    from mcp import types

    from phasesweep.mcp.server import build_server
    from phasesweep.runtime.time import utc_now_iso

    catalog = write_mcp_config_catalog(tmp_path, {"e2e_lm": _chained_config(tmp_path)})
    app, _registry, _store = make_mcp_app(catalog)
    awaited = {
        "experiment_id": "e2e_lm",
        "catalog_status": {"stale": False, "reload_refusal": None, "remediation": None},
        "result_source": "current_shared_study",
        "current_generation_id": "r1",
        "published_generation_id": None,
        "represented_generation_id": "r1",
        "is_published": False,
        "run_wrote_generation": True,
        "publication_integrity": "absent",
        "result_context": "current_config",
        "published_config_matches_current": True,
        "result_phase_plan": ["pretrain", "finetune"],
        "metric": {
            "name": "loss",
            "goal": "minimize",
            "objective_evidence": {"kind": "json_envelope"},
        },
        "phases": [],
        "summary_present": False,
        "run": {
            "run_id": "r1",
            "state": "running",
            "started_at": utc_now_iso(),
            "recovery_required": False,
            "failure": None,
        },
        "elapsed_seconds": 0,
        "changed": False,
        "reason": "timeout",
    }

    cancel_started = threading.Event()
    release_cancel = threading.Event()

    async def quick_await(_run_id: str, timeout_seconds: int = 120) -> dict:
        del timeout_seconds
        deadline = time.monotonic() + DISPATCH_DEADLINE_SECONDS
        while not cancel_started.is_set():
            assert time.monotonic() < deadline, "the cancellation never started"
            await asyncio.sleep(0)
        return awaited

    def blocking_cancel(run_id: str) -> dict:
        cancel_started.set()
        assert release_cancel.wait(timeout=1.0), "the cancellation monopolized the event loop"
        return {
            "run_id": run_id,
            "state": "cancelled",
            "cleanup_confirmed": True,
            "recovery_required": False,
        }

    monkeypatch.setattr(app, "await_run", quick_await)
    monkeypatch.setattr(app, "cancel", blocking_cancel)
    server = build_server(app)
    handler = server._mcp_server.request_handlers[types.CallToolRequest]
    await_request = types.CallToolRequest(
        params=types.CallToolRequestParams(
            name=TOOL_AWAIT_RUN,
            arguments={"run_id": "r1", "timeout_seconds": AWAIT_MIN_TIMEOUT_SECONDS},
        )
    )
    cancel_request = types.CallToolRequest(
        params=types.CallToolRequestParams(name=TOOL_CANCEL_RUN, arguments={"run_id": "r1"})
    )

    async def dispatch_concurrently() -> None:
        await_task = asyncio.create_task(handler(await_request))
        cancel_task = asyncio.create_task(handler(cancel_request))
        assert (await await_task).root.isError is False
        assert not cancel_task.done()
        release_cancel.set()
        assert (await cancel_task).root.isError is False

    asyncio.run(dispatch_concurrently())


def test_fastmcp_explain_config_dispatch_returns_structured_entries(tmp_path: Path) -> None:
    """The tool answers through the real SDK dispatch for an indexed key, no key and a misplaced one."""
    pytest.importorskip("mcp")
    catalog = write_mcp_config_catalog(tmp_path, {"e2e_lm": _chained_config(tmp_path)})
    app, _registry, _store = make_mcp_app(catalog)

    found = call_mcp_tool(app, TOOL_EXPLAIN_CONFIG, {"key": "phases.0.sampler.type"})
    assert found.structuredContent is not None
    assert found.structuredContent["found"] is True
    assert [entry["path"] for entry in found.structuredContent["entries"]] == [
        "phases[].sampler.type"
    ]

    top_level = call_mcp_tool(app, TOOL_EXPLAIN_CONFIG, {})
    assert top_level.structuredContent is not None
    assert top_level.structuredContent["entries"][0]["path"] == "experiment"

    missing = call_mcp_tool(app, TOOL_EXPLAIN_CONFIG, {"key": "inherit_env"})
    assert missing.structuredContent is not None
    assert missing.structuredContent["found"] is False
    assert missing.structuredContent["closest"] == ["execution.inherit_env"]


@pytest.mark.parametrize(
    ("arguments", "expected_text"),
    [
        pytest.param(
            {"experiment_id": "missing"},
            "unknown experiment id 'missing'",
            id="unknown_experiment_id",
        ),
        pytest.param(
            {"experiment_id": "e2e_lm", "unexpected": True}, "unexpected", id="extra_argument"
        ),
    ],
)
def test_fastmcp_tool_errors_are_is_error_results(
    tmp_path: Path, arguments: dict[str, object], expected_text: str
) -> None:
    """A rejected call, such as an unknown id or an extra argument, is an ``isError`` result."""
    pytest.importorskip("mcp")
    catalog = write_mcp_config_catalog(tmp_path, {"e2e_lm": _chained_config(tmp_path)})
    app, _registry, _store = make_mcp_app(catalog)

    result = call_mcp_tool(app, TOOL_INSPECT_EXPERIMENT, arguments)

    assert result.isError is True
    assert expected_text in result.content[0].text


def test_fastmcp_unexpected_errors_do_not_leak_internal_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mcp")
    catalog = write_mcp_config_catalog(tmp_path, {"e2e_lm": _chained_config(tmp_path)})
    app, _registry, _store = make_mcp_app(catalog)
    monkeypatch.setattr(
        app,
        "validate",
        lambda _experiment_id: (_ for _ in ()).throw(
            OSError("/tmp/SECRET_PATH/private-config.yaml")
        ),
    )

    leaked = call_mcp_tool(app, TOOL_INSPECT_EXPERIMENT, {"experiment_id": "e2e_lm"})

    assert leaked.isError is True
    assert "internal server error" in leaked.content[0].text
    assert "SECRET_PATH" not in leaked.content[0].text
