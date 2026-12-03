"""The redaction invariant: no payload ever contains the trial command, the
storage URL, the workdir, or any env value.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from phasesweep.config.models import Metric
from phasesweep.config.search import FloatParam
from phasesweep.engine.confound import _confound_summary
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.read import PhaseWinnerView, ResultContext, read_status
from phasesweep.engine.repeats import RepeatsSummary
from phasesweep.engine.run import run_experiment
from phasesweep.engine.selection import NoFeasibleTrialError
from phasesweep.engine.state import WinnerSource
from phasesweep.evidence.models import JsonEnvelopeExtractor
from phasesweep.mcp.redaction import (
    intersect_visible_params,
    status_payload,
    winners_payload,
)
from phasesweep.mcp.registry import VisibleParamsPolicy
from phasesweep.mcp.snapshots import (
    MetricSnapshot,
    ObjectiveEvidenceSnapshot,
    StatusSnapshot,
    WinnerSnapshot,
    capture_result_snapshot,
    run_result_snapshot,
)
from phasesweep.runtime.json import json_object
from phasesweep.tracking.publication import DeliveryCounts
from tests.conftest import (
    make_experiment,
    single_trial_confound,
    write_experiment_config,
    write_trainer,
)
from tests.mcp_helpers import (
    ALLOW_SIDE_EFFECTS,
    assert_no_sensitive,
    make_mcp_app,
    mcp_experiment_config_text,
    patch_popen_capture,
    write_mcp_catalog,
    write_mcp_config_catalog,
    write_run_status,
)

_METRIC = MetricSnapshot(
    name="loss", goal="minimize", objective_evidence=ObjectiveEvidenceSnapshot(kind="json")
)


def _status(
    result_phase_plan: list[str],
    *,
    current_generation_id: str | None = None,
    represented_generation_id: str | None = None,
    result_context: ResultContext = "current_config",
    published_config_matches_current: bool | None = None,
) -> StatusSnapshot:
    """Build a status with no phase counts, as the winners payload reads it."""
    return StatusSnapshot(
        current_generation_id=current_generation_id,
        represented_generation_id=represented_generation_id,
        publication_integrity="ok",
        metric=_METRIC,
        phases=[],
        summary_present=False,
        result_context=result_context,
        published_config_matches_current=published_config_matches_current,
        result_phase_plan=result_phase_plan,
    )


def _winner(view: PhaseWinnerView) -> WinnerSnapshot:
    """Project a hand-built read view as a live read does, with one-trial confound verdicts."""
    confound = _confound_summary(
        single_trial_confound(view.trial_number),
        winner_trial=view.trial_number,
        extractor_kind="json",
        persistent=False,
    )
    status = {
        "current_generation_id": None,
        "published_generation_id": None,
        "represented_generation_id": None,
        "is_published": False,
        "publication_integrity": "absent",
        "result_context": "current_config",
        "published_config_matches_current": None,
        "result_phase_plan": [],
        "metric": _METRIC.model_dump(),
        "phases": [],
        "summary_present": False,
    }
    snapshot = run_result_snapshot(
        status, [replace(view, confound=confound)], represented_config_fingerprint=None
    )
    return snapshot.winners[0]


def _winners_payload(
    experiment_id: str,
    views: list[PhaseWinnerView],
    *,
    visible_params: VisibleParamsPolicy = "none",
) -> dict[str, object]:
    return winners_payload(
        experiment_id,
        _status(["p"]),
        [_winner(view) for view in views],
        result_source="current_shared_study",
        run_id=None,
        visible_params=visible_params,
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


def test_payloads_never_leak_sensitive_fields(tmp_path: Path) -> None:
    app, registry, _store = make_mcp_app(_write_catalog(tmp_path))
    reg = registry.get("redact_me")
    sensitive = [
        reg.experiment.trial_command,
        reg.experiment.storage,
        *reg.experiment.env.values(),
        "SECRET_WORKDIR",
        "DANGER_TOKEN",
        "SECRET_ENV_VALUE",
    ]

    winners = _winners_payload(
        reg.id,
        [
            PhaseWinnerView(
                "p",
                0,
                0.1,
                {"lr": 3e-4},
                {"lr": 3e-4, "token": "SECRET_FIXED_OVERRIDE", "data": "/private/data"},
                None,
                False,
                source=WinnerSource(
                    kind="phase_trial",
                    phase="p",
                    trial_number=0,
                    generation_id="generation-1",
                    attempt_id="attempt-1",
                ),
            )
        ],
    )
    assert_no_sensitive(winners, sensitive)
    assert str(reg.config_path) not in str(winners)  # the catalog path is never exposed
    assert "effective_overrides" not in winners["phases"][0]
    assert "SECRET_FIXED_OVERRIDE" not in str(winners)
    assert "/private/data" not in str(winners)

    tool_results = [
        app.list_experiments(),
        app.validate(reg.id),
        app.latest_run(reg.id),
    ]
    assert_no_sensitive(tool_results, sensitive)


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


def test_assert_no_sensitive_actually_catches_a_leak() -> None:
    leaky = {"experiment_id": "x", "note": "token=DANGER_TOKEN"}

    with pytest.raises(AssertionError):
        assert_no_sensitive(leaky, ["DANGER_TOKEN"])


@pytest.mark.parametrize(
    ("params", "policy", "expected", "redacted"),
    [
        (
            {"dataset": "SECRET_DATASET", "lr": 3e-4},
            "none",
            {"dataset": "<redacted>", "lr": "<redacted>"},
            True,
        ),
        (
            {"dataset": "SECRET_DATASET", "lr": 3e-4},
            ["lr"],
            {"dataset": "<redacted>", "lr": 3e-4},
            True,
        ),
        (
            {"dataset": "SECRET_DATASET", "lr": 3e-4},
            "all",
            {"dataset": "SECRET_DATASET", "lr": 3e-4},
            False,
        ),
        ({}, "none", {}, False),
        ({"lr": 3e-4}, ["lr", "depth"], {"lr": 3e-4}, False),
        ({"note": "<redacted>"}, "all", {"note": "<redacted>"}, False),
    ],
)
def test_winners_payload_applies_visible_params_policy(
    params: dict[str, object],
    policy: VisibleParamsPolicy,
    expected: dict[str, object],
    redacted: bool,
) -> None:
    view = PhaseWinnerView(
        "p",
        0,
        0.1,
        dict(params),
        dict(params),
        None,
        False,
        source=WinnerSource(
            kind="phase_trial",
            phase="p",
            trial_number=0,
            generation_id="generation-1",
            attempt_id="attempt-1",
        ),
        cost_advisory="cost advisory: dataset=SECRET_DATASET is cheaper than the winner's ...",
        edge_advisory="no trial ran above the winner's dataset_size=SECRET_SIZE (tried 1..9)",
        edge_advisory_status="available",
        tie_groups=[
            {
                "trial_number": 2,
                "params": json_object(params),
                "gap": 0.01,
                "combined_se": 0.008,
                "threshold": 0.016,
            }
        ],
    )
    phase = _winners_payload("redact_me", [view], visible_params=policy)["phases"][0]
    assert phase["params"] == expected
    assert phase["params_redacted"] is redacted
    assert "cost_advisory" in phase
    assert ("SECRET_DATASET" in phase["cost_advisory"]) == (policy == "all")
    assert ("SECRET_SIZE" in phase["edge_advisory"]) == (policy == "all")
    assert phase["edge_advisory_status"] == "available"
    assert phase["tie_groups"][0]["params"] == expected
    assert phase["tie_groups"][0]["threshold"] == 0.016


@pytest.mark.parametrize(
    ("launch_policy", "current_policy", "expected"),
    [
        ("none", "all", "none"),
        ("all", "none", "none"),
        ("all", ["lr"], ["lr"]),
        (["lr", "depth"], "all", ["lr", "depth"]),
        (["lr", "depth"], ["depth", "dropout"], ["depth"]),
        ([], "all", []),
    ],
)
def test_visible_params_intersection_never_broadens_either_policy(
    launch_policy: VisibleParamsPolicy,
    current_policy: VisibleParamsPolicy,
    expected: VisibleParamsPolicy,
) -> None:
    assert intersect_visible_params(launch_policy, current_policy) == expected


def test_winners_payload_computes_phase_completeness_and_provenance() -> None:
    payload = winners_payload(
        "exp",
        _status(
            ["p1", "p2"],
            current_generation_id="generation-new",
            represented_generation_id="generation-new",
            result_context="represented_generation",
            published_config_matches_current=False,
        ),
        [
            _winner(
                PhaseWinnerView(
                    "p1",
                    2,
                    0.1,
                    {},
                    {},
                    None,
                    False,
                    source=WinnerSource(
                        kind="phase_trial",
                        phase="p1",
                        trial_number=2,
                        generation_id="generation-old",
                        attempt_id="attempt-old",
                    ),
                )
            )
        ],
        result_source="frozen_run_snapshot",
        run_id="exp-run",
        visible_params="none",
    )

    assert payload["run_id"] == "exp-run"
    assert payload["run_wrote_generation"] is False
    assert payload["result_source"] == "frozen_run_snapshot"
    assert payload["represented_generation_id"] == "generation-new"
    # Completeness is measured against the plan the caller supplied, which for
    # a published result is that generation's own.
    assert payload["declared_phase_count"] == 2
    assert payload["winner_count"] == 1
    assert payload["missing_phases"] == ["p2"]
    assert payload["all_phases_have_winners"] is False
    assert payload["phases"][0]["winner_generation"] == "prior_generation"
    assert payload["result_context"] == "represented_generation"
    assert payload["published_config_matches_current"] is False


def test_winners_payload_exposes_observed_values() -> None:
    """Report-only values reach the agent-visible phase payload and default to none."""
    source = WinnerSource(
        kind="phase_trial",
        phase="p1",
        trial_number=2,
        generation_id="generation-1",
        attempt_id="attempt-1",
    )
    payload = winners_payload(
        "exp",
        _status(
            ["p1", "p2"],
            current_generation_id="generation-1",
            represented_generation_id="generation-1",
        ),
        [
            _winner(
                PhaseWinnerView(
                    "p1", 2, 0.1, {}, {}, None, False, source=source, observed={"peak": 7.5}
                )
            ),
            _winner(PhaseWinnerView("p2", 3, 0.2, {}, {}, None, False, source=source)),
        ],
        result_source="frozen_run_snapshot",
        run_id="exp-run",
        visible_params="none",
    )

    assert [phase["observed"] for phase in payload["phases"]] == [{"peak": 7.5}, {}]
    assert [phase["repeats"] for phase in payload["phases"]] == [None, None]


def test_winner_payload_exposes_repeats_spread_but_not_repeat_key() -> None:
    """An agent sees that metric is a reduction over members, never the repeat key or values."""
    source = WinnerSource(
        kind="phase_trial",
        phase="p1",
        trial_number=5,
        generation_id="generation-1",
        attempt_id="attempt-5",
    )
    summary: RepeatsSummary = {
        "reduce": "mean",
        "n": 3,
        "mean": 0.3,
        "sd": 0.1,
        "min": 0.2,
        "max": 0.4,
        "member_trials": [3, 4, 5],
    }
    payload = winners_payload(
        "exp",
        _status(
            ["p1"],
            current_generation_id="generation-1",
            represented_generation_id="generation-1",
        ),
        [
            _winner(
                PhaseWinnerView(
                    "p1",
                    5,
                    0.3,
                    {"lr": 0.1},
                    {"lr": 0.1},
                    None,
                    False,
                    source=source,
                    repeats=summary,
                )
            )
        ],
        result_source="frozen_run_snapshot",
        run_id="exp-run",
        visible_params="none",
    )

    (phase,) = payload["phases"]
    assert phase["repeats"] == summary
    assert phase["metric"] == summary["mean"]
    assert set(phase["params"]) == {"lr"}
    assert "key" not in phase["repeats"]


def test_validate_reports_the_repeat_count_but_not_the_repeat_key(tmp_path: Path) -> None:
    phases = """\
  - name: p
    n_trials: 6
    sampler: { type: random, seed: 0 }
    search_space:
      lr: { type: float, low: 1.0e-5, high: 1.0e-2, log: true }
    repeats: { key: trainer.secret_repeat_key, values: [rv_alpha, rv_beta, rv_gamma] }
"""
    catalog = write_mcp_config_catalog(
        tmp_path, {"srv": mcp_experiment_config_text(tmp_path, phases=phases)}
    )
    app, _registry, _store = make_mcp_app(catalog)

    structure = app.validate("srv")

    assert [phase["repeats"] for phase in structure["phases"]] == [3]
    assert structure["phases"][0]["search_space"] == ["lr"]
    assert_no_sensitive(structure, ["secret_repeat_key", "rv_beta"])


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
    status = read_status(experiment)
    payloads = [
        status,
        status_payload(
            "srv",
            run_result_snapshot(status, [], represented_config_fingerprint=None).status,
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


def test_the_delivery_remedy_counts_records_and_run_creations_apart(tmp_path: Path) -> None:
    """``pending`` sums the two, and the remedy words them as a run's closing line does, once the run has ended."""
    status = run_result_snapshot(
        read_status(make_experiment(persistent=tmp_path)), [], represented_config_fingerprint=None
    ).status

    def delivery(counts: DeliveryCounts, state: str) -> dict[str, object]:
        payload = status_payload(
            "srv",
            status,
            {"state": state, "run_id": "run-1"},
            tracking_delivery=counts,
            result_source="current_shared_study",
            elapsed_seconds=None,
        )["tracking_delivery"]
        assert isinstance(payload, dict)
        return payload

    both = delivery(DeliveryCounts(records=2, creations=1, delivered=3), "stopped")
    creations = delivery(DeliveryCounts(records=0, creations=1, delivered=0), "stopped")
    running = delivery(DeliveryCounts(records=2, creations=1, delivered=3), "running")

    assert (both["pending"], both["delivered"]) == (3, 3)
    assert isinstance(both["remedy"], str) and both["remedy"].startswith(
        "MLflow: 2 records and 1 unconfirmed run creation pending for this run; "
    )
    assert "`phasesweep sync-tracking CONFIG --generation run-1`" in both["remedy"]
    assert (creations["pending"], creations["delivered"]) == (1, 0)
    assert isinstance(creations["remedy"], str) and creations["remedy"].startswith(
        "MLflow: 1 unconfirmed run creation pending for this run; "
    )
    assert (running["pending"], running["remedy"]) == (3, None)
