"""Local trial gate evaluation: artifact size, digest, JSON equality, and dispatch."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from phasesweep import load_experiment
from phasesweep.config.models import Phase
from phasesweep.evidence.baseline import read_evidence_baseline, write_evidence_baseline
from phasesweep.evidence.evaluation import ExtractorError, evaluate_gates, run_extractor
from phasesweep.evidence.models import (
    ArtifactSizeGate,
    JsonEqualsGate,
    JsonExtractor,
    JsonScalarBoundGate,
    RequiredFileGate,
    Sha256Gate,
)
from tests.conftest import (
    make_experiment,
    make_trial_context,
    patch_path_method_failure,
    requires_nonroot,
    write_yaml,
)


def test_reread_presence_and_size_gates_follow_unchanged_external_links(tmp_path: Path) -> None:
    """A re-read applies the same link policy as a live read and checks the next launch's stamps."""
    trial_dir, attempt_dir = tmp_path / "trial", tmp_path / "attempt"
    trial_dir.mkdir()
    attempt_dir.mkdir()
    checkpoints = tmp_path / "outside" / "checkpoints"
    checkpoints.mkdir(parents=True)
    payload = b'{"value": 1}'
    result_file = checkpoints / "result.json"
    result_file.write_bytes(payload)
    (trial_dir / "external").symlink_to(checkpoints.parent, target_is_directory=True)
    relative = "external/checkpoints/result.json"
    gates = [
        RequiredFileGate(type="required_file", path=relative),
        ArtifactSizeGate(type="artifact_size", source="file", path=relative, min_bytes=1),
        ArtifactSizeGate(
            type="artifact_size", source="directory", path="external/checkpoints", min_bytes=1
        ),
        Sha256Gate(type="sha256", path=relative, sha256=hashlib.sha256(payload).hexdigest()),
    ]
    phase = Phase(name="p", n_trials=1, gpu_policy="none", gates=gates)
    experiment = make_experiment(persistent=tmp_path, phases=[phase])
    write_evidence_baseline(experiment, phase, trial_dir, attempt_dir, reused=True)
    ctx = replace(
        make_trial_context(tmp_path),
        trial_dir=trial_dir,
        attempt_dir=attempt_dir,
        next_launch=read_evidence_baseline(attempt_dir),
    )

    assert [result.passed for result in evaluate_gates(ctx, gates)] == [True, True, True, False]
    with pytest.raises(ExtractorError, match="outside the trial"):
        run_extractor(ctx, JsonExtractor(type="json", path=relative, key="value"))
    result_file.write_bytes(b'{"value": 10}')
    for result in evaluate_gates(ctx, gates[:3]):
        assert not result.passed and "another attempt reused" in result.detail


def test_artifact_size_gate_supports_file_directory_and_json_estimate(tmp_path: Path) -> None:
    """Artifact byte gates cover materialized artifacts and trainer-reported estimates."""
    (tmp_path / "model.bin").write_bytes(b"abcd")
    artifact_dir = tmp_path / "bundle"
    nested = artifact_dir / "nested"
    nested.mkdir(parents=True)
    (artifact_dir / "a.bin").write_bytes(b"abc")
    (nested / "b.bin").write_bytes(b"defg")
    (tmp_path / "result.json").write_text('{"artifact_estimate_bytes": 7}')
    ctx = make_trial_context(tmp_path, experiment="e")

    results = evaluate_gates(
        ctx,
        [
            ArtifactSizeGate(
                type="artifact_size",
                source="file",
                path="model.bin",
                min_bytes=4,
                max_bytes=4,
            ),
            ArtifactSizeGate(
                type="artifact_size",
                source="directory",
                path="bundle",
                min_bytes=7,
                max_bytes=7,
            ),
            ArtifactSizeGate(
                type="artifact_size",
                source="json",
                path="result.json",
                key="artifact_estimate_bytes",
                max_bytes=7,
            ),
        ],
    )

    assert [result.passed for result in results] == [True, True, True]


def test_sha256_gate_streams_file_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = (b"phasesweep" * 131_072) + b"tail"
    (tmp_path / "model.bin").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    def fail_read_bytes(self: Path) -> bytes:
        raise AssertionError("sha256 gate must stream instead of Path.read_bytes()")

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)

    results = evaluate_gates(
        make_trial_context(tmp_path),
        [Sha256Gate(type="sha256", path="model.bin", sha256=digest)],
    )

    assert results[0].passed is True


@pytest.mark.parametrize(
    ("gate_kind", "path_method", "error_detail"),
    [
        pytest.param("sha256", "open", "could not read model.bin", id="sha256-open"),
        pytest.param("artifact_size", "stat", "could not read model.bin", id="size-stat"),
    ],
)
def test_file_gate_io_failures_are_failed_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate_kind: str,
    path_method: str,
    error_detail: str,
) -> None:
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"payload")
    patch_path_method_failure(
        monkeypatch,
        model_path,
        path_method,
        OSError("artifact metadata unavailable"),
    )

    if gate_kind == "sha256":
        gate = Sha256Gate(
            type="sha256",
            path="model.bin",
            sha256=hashlib.sha256(b"payload").hexdigest(),
        )
    else:
        gate = ArtifactSizeGate(
            type="artifact_size",
            source="file",
            path="model.bin",
            max_bytes=1024,
        )
    result = evaluate_gates(make_trial_context(tmp_path), [gate])[0]

    assert result.passed is False
    assert error_detail in result.detail


def test_json_equals_gate_requires_matching_json_type(tmp_path: Path) -> None:
    """Protocol equality is type-strict; numeric tolerance belongs in scalar bounds."""
    (tmp_path / "result.json").write_text('{"flag": true, "count": 1}')
    ctx = make_trial_context(tmp_path)

    results = evaluate_gates(
        ctx,
        [
            JsonEqualsGate(type="json_equals", path="result.json", key="flag", value=True),
            JsonEqualsGate(type="json_equals", path="result.json", key="flag", value=1),
            JsonEqualsGate(type="json_equals", path="result.json", key="count", value=1.0),
        ],
    )

    assert [result.passed for result in results] == [True, False, False]
    assert "bool" in results[1].detail
    assert "float" in results[2].detail


def test_json_scalar_gate_rejects_overflowed_number(tmp_path: Path) -> None:
    """A JSON numeric literal that overflows fails the finite-number guard."""
    (tmp_path / "result.json").write_text('{"value": 1e999}')
    gate = JsonScalarBoundGate(type="json_scalar_bound", path="result.json", key="value", min=0)

    result = evaluate_gates(make_trial_context(tmp_path), [gate])[0]

    assert result.passed is False
    assert result.detail == "value was non-finite: inf"


def _json_equals_gate_yaml(value_literal: str) -> str:
    """Return an experiment body whose only gate compares against ``value_literal``."""
    return f"""
    experiment: t
    storage: null
    provenance: {{revision: test-fixture-v1}}
    trial_command: "echo {{overrides}}"
    override_format: argparse
    metric:
      name: loss
      goal: minimize
      extractor: {{ type: json_envelope, objective_name: loss, split: test, policy: test }}
    phases:
      - name: a
        n_trials: 1
        search_space: {{ x: {{ type: float, low: 0, high: 1 }} }}
        gates:
          - type: json_equals
            path: result.json
            key: k
            value: {value_literal}
    """


@pytest.mark.parametrize(
    ("value_literal", "message"),
    [
        ("2024-01-01", "must be a JSON scalar"),
        ("{1: x}", "must be a JSON scalar"),
        ("[1, 2]", "must be a JSON scalar"),
        (".nan", "must be finite"),
        (".inf", "must be finite"),
    ],
    ids=["yaml_date", "mapping", "sequence", "nan", "inf"],
)
def test_json_equals_gate_rejects_non_json_scalars(
    tmp_path: Path, value_literal: str, message: str
) -> None:
    """Non-JSON gate values fail at load, not silently at every trial."""
    path = write_yaml(tmp_path, _json_equals_gate_yaml(value_literal))

    with pytest.raises(ValueError, match=message) as excinfo:
        load_experiment(path)

    assert "phases.0.gates.0.json_equals.value" in str(excinfo.value)


def test_json_equals_gate_accepts_quoted_date(tmp_path: Path) -> None:
    """The documented fix for a rejected YAML date is to quote it."""
    experiment = load_experiment(write_yaml(tmp_path, _json_equals_gate_yaml("'2024-01-01'")))

    assert experiment.phases[0].gates[0].value == "2024-01-01"


def test_artifact_size_gate_reports_bad_sources(tmp_path: Path) -> None:
    (tmp_path / "result.json").write_text('{"artifact_estimate_bytes": "7"}')
    ctx = make_trial_context(tmp_path, experiment="e")

    results = evaluate_gates(
        ctx,
        [
            ArtifactSizeGate(type="artifact_size", source="file", path="missing.bin", max_bytes=1),
            ArtifactSizeGate(
                type="artifact_size",
                source="json",
                path="result.json",
                key="artifact_estimate_bytes",
                max_bytes=10,
            ),
        ],
    )

    assert results[0].passed is False
    assert results[0].detail == "missing.bin is missing"
    assert results[1].passed is False
    assert "not a non-negative integer: '7'" in results[1].detail


@requires_nonroot
def test_artifact_size_directory_gate_rejects_unreadable_subtree(tmp_path: Path) -> None:
    """An incomplete traversal cannot establish a checkpoint-size bound."""
    private = tmp_path / "checkpoint" / "weights"
    private.mkdir(parents=True)
    (private / "model.bin").write_bytes(b"x" * 16_384)
    private.chmod(0)
    try:
        result = evaluate_gates(
            make_trial_context(tmp_path),
            [
                ArtifactSizeGate(
                    type="artifact_size",
                    path="checkpoint",
                    source="directory",
                    max_bytes=1024,
                )
            ],
        )[0]
    finally:
        private.chmod(0o700)

    assert result.passed is False
    assert "could not read checkpoint" in result.detail


def test_artifact_size_directory_gate_counts_file_symlinks_not_directory_symlinks(
    tmp_path: Path,
) -> None:
    """File-link targets count, while linked directories are not traversed."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "metadata.bin").write_bytes(b"meta")
    external = tmp_path / "external"
    external.mkdir()
    (external / "weights.bin").write_bytes(b"x" * 16_384)
    (external / "metadata-link.bin").write_bytes(b"linked!")
    (checkpoint / "linked-weights").symlink_to(external, target_is_directory=True)
    (checkpoint / "linked-metadata.bin").symlink_to(external / "metadata-link.bin")

    result = evaluate_gates(
        make_trial_context(tmp_path),
        [
            ArtifactSizeGate(
                type="artifact_size",
                path="checkpoint",
                source="directory",
                max_bytes=11,
            )
        ],
    )[0]

    assert result.passed is True
    assert "directory size 11 within bounds" in result.detail


@pytest.mark.parametrize(
    ("failing", "fail_when_following", "message"),
    [
        pytest.param("checkpoint", False, "root metadata unavailable", id="root"),
        pytest.param(
            "checkpoint/model.bin", True, "descendant metadata unavailable", id="descendant"
        ),
    ],
)
def test_artifact_size_directory_gate_reports_stat_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
    fail_when_following: bool,
    message: str,
) -> None:
    """A root or child metadata error is failed evidence with its original path detail.

    The root is inspected without following symlinks and a child with them, so each
    case fails the one ``stat`` call its path takes. A child metadata error in
    particular cannot be silently excluded from a directory size.
    """
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"payload")
    failing_path = tmp_path / failing
    real_stat = Path.stat

    def fail_stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == failing_path and follow_symlinks is fail_when_following:
            raise OSError(message)
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", fail_stat)

    result = evaluate_gates(
        make_trial_context(tmp_path),
        [
            ArtifactSizeGate(
                type="artifact_size",
                path="checkpoint",
                source="directory",
                max_bytes=1024,
            )
        ],
    )[0]

    assert result.passed is False
    assert failing in result.detail
    assert message in result.detail


@pytest.mark.parametrize("deadline", [0.0, float("nan")], ids=["expired", "nan"])
def test_gate_results_mark_expired_local_gate(tmp_path: Path, deadline: float) -> None:
    """An expired deadline marks an unevaluated local gate as exhausted."""
    gate = JsonEqualsGate(type="json_equals", path="result.json", key="ok", value=True)

    expired = evaluate_gates(make_trial_context(tmp_path), [gate], deadline=deadline)[0]
    ordinary = evaluate_gates(make_trial_context(tmp_path), [gate])[0]

    assert expired.deadline_exhausted is True
    assert ordinary.deadline_exhausted is False
