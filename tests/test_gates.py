"""Local trial gate evaluation: artifact size, digest, JSON equality, and dispatch."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from phasesweep.engine.attempts import _gate_key, _implied_artifact_verdict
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
    make_trial_context,
    patch_path_method_failure,
)


def test_presence_and_size_gates_follow_external_links(tmp_path: Path) -> None:
    """Presence and size gates follow a link out of the trial directory; a digest gate and a value reader refuse it."""
    trial_dir, attempt_dir = tmp_path / "trial", tmp_path / "attempt"
    trial_dir.mkdir()
    attempt_dir.mkdir()
    checkpoints = tmp_path / "outside" / "checkpoints"
    checkpoints.mkdir(parents=True)
    payload = b'{"value": 1}'
    (checkpoints / "result.json").write_bytes(payload)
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
    ctx = replace(make_trial_context(tmp_path), trial_dir=trial_dir, attempt_dir=attempt_dir)

    assert [result.passed for result in evaluate_gates(ctx, gates)] == [True, True, True, False]
    with pytest.raises(ExtractorError, match="outside the trial"):
        run_extractor(ctx, JsonExtractor(type="json", path=relative, key="value"))


def test_directory_size_gate_follows_a_link_at_its_root(tmp_path: Path) -> None:
    """A directory gate whose own path is a link measures the directory it names, without following links inside it."""
    checkpoint = tmp_path / "checkpoint-500"
    checkpoint.mkdir()
    (checkpoint / "model.bin").write_bytes(b"abcd")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "big.bin").write_bytes(b"x" * 100)
    (checkpoint / "linked-dir").symlink_to(elsewhere, target_is_directory=True)
    (tmp_path / "latest").symlink_to(checkpoint, target_is_directory=True)
    gate = ArtifactSizeGate(
        type="artifact_size", source="directory", path="latest", min_bytes=4, max_bytes=4
    )

    (result,) = evaluate_gates(make_trial_context(tmp_path), [gate])

    assert result.passed, result.detail


def test_a_failed_size_check_cannot_prove_a_weaker_bound_after_prune(tmp_path: Path) -> None:
    """A passing upper bound cannot combine with a failed lower bound to admit the file."""
    (tmp_path / "model.bin").write_bytes(b"abcd")
    lower = ArtifactSizeGate(type="artifact_size", source="file", path="model.bin", min_bytes=8)
    upper = ArtifactSizeGate(type="artifact_size", source="file", path="model.bin", max_bytes=10)
    checks = [lower, upper]
    results = evaluate_gates(make_trial_context(tmp_path), checks)
    assert [result.passed for result in results] == [False, True]
    judged = {_gate_key(gate): result for gate, result in zip(checks, results, strict=True)}

    wanted = lower.model_copy(update={"min_bytes": 5})
    assert _implied_artifact_verdict(wanted, judged) is None
    assert _implied_artifact_verdict(wanted.model_copy(update={"max_bytes": 12}), judged) is None


def test_artifact_size_gate_supports_file_directory_and_json_estimate(tmp_path: Path) -> None:
    """Artifact byte gates cover materialized artifacts and trainer-reported estimates."""
    (tmp_path / "model.bin").write_bytes(b"abcd")
    artifact_dir = tmp_path / "bundle"
    nested = artifact_dir / "nested"
    nested.mkdir(parents=True)
    (artifact_dir / "a.bin").write_bytes(b"abc")
    (nested / "b.bin").write_bytes(b"defg")
    (tmp_path / "result.json").write_text('{"artifact_estimate_bytes": 7}')
    ctx = make_trial_context(tmp_path)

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
    (tmp_path / "result.json").write_text('{"flag": true, "count": 1, "unused": NaN}')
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


@pytest.mark.parametrize("token, number", [("1e999", "inf"), ("NaN", "nan")])
def test_json_scalar_gate_rejects_nonfinite_number(tmp_path: Path, token: str, number: str) -> None:
    """A nonfinite selected value fails the numeric gate."""
    (tmp_path / "result.json").write_text(f'{{"value": {token}}}')
    gate = JsonScalarBoundGate(type="json_scalar_bound", path="result.json", key="value", min=0)

    result = evaluate_gates(make_trial_context(tmp_path), [gate])[0]

    assert result.passed is False
    assert result.detail == f"value was non-finite: {number}"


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
