"""Storage URL parsing and canonicalization: absolute vs. relative path preservation, and the same-host lock identity that equivalent URLs must share."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from phasesweep import load_experiment
from phasesweep.config.io import describe_validation_error
from phasesweep.config.models import ExecutionContext, Experiment
from phasesweep.config.search import Sampler
from phasesweep.engine.ledger import _resolve_storage
from phasesweep.engine.read import read_status
from phasesweep.engine.run import run_experiment
from phasesweep.runtime.files import storage_locator
from tests.conftest import make_experiment, study_name
from tests.experiments import json_metric, phase_payload, write_experiment


@pytest.mark.parametrize("invalid", ["provenance", "seed"])
def test_auto_storage_requires_persistent_contract(invalid: str) -> None:
    payload = make_experiment(storage="auto").model_dump()
    if invalid == "provenance":
        payload["provenance"] = {}
    else:
        payload["phases"][0]["sampler"] = Sampler(type="random").model_dump()
    with pytest.raises(ValidationError, match="provenance|seed"):
        Experiment.model_validate(payload)


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.integration
def test_auto_storage_preserves_paths_across_run_resume_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_jobs: int
) -> None:
    import optuna

    root = tmp_path / "runs ? # %20 🚀"
    exp = make_experiment(
        workdir=root,
        storage="auto",
        n_jobs=n_jobs,
        allow_no_gpu_isolation=True,
        trial_command="echo x=0.5 {overrides}",
        execution=ExecutionContext(cwd=str(tmp_path), inherit_env="none"),
    )
    run_experiment(exp)
    database = root / exp.experiment / "study.journal"
    assert database.is_file()
    assert (root / exp.experiment / ".gitignore").read_text() == "*\n"
    assert not (tmp_path / "runs ").exists()
    locator = storage_locator(exp.resolved_storage)
    monkeypatch.chdir(tmp_path)
    assert storage_locator(locator) == locator
    stored = optuna.load_study(study_name=study_name(exp), storage=_resolve_storage(locator))
    assert len(stored.trials) == 2
    topup = exp.model_copy(update={"phases": [exp.phases[0].model_copy(update={"n_trials": 3})]})
    run_experiment(topup)
    assert len(stored.trials) == 3
    assert read_status(topup)["publication_integrity"] == "ok"


def _storage_policy_config(
    tmp_path: Path,
    *,
    storage: str,
    n_jobs: int,
) -> Path:
    phase = phase_payload()
    if n_jobs > 1:
        phase.update(n_jobs=n_jobs, allow_no_gpu_isolation=True)
    return write_experiment(
        tmp_path / "exp.yaml",
        storage=yaml.safe_load(storage),
        workdir=str(tmp_path / "runs"),
        metric={"name": "x", "goal": "minimize", **json_metric(path="r.json")},
        phases=[phase],
    )


@pytest.mark.parametrize(
    "storage",
    [
        "sqlite:///x.db",
        "sqlite:///:memory:",
        "sqlite://",
        ":memory:",
        "postgresql://user:pass@host/db",
        "mysql://user@host/db",
        "JOURNAL:///tmp/x.journal",
        "Journal:////tmp/x.journal",
        "journal+file:///tmp/x.journal",
    ],
)
def test_non_journal_storage_is_refused_at_config_load(tmp_path: Path, storage: str) -> None:
    """Every spelling but null, auto, and lowercase journal:/// is refused, naming the value."""
    path = _storage_policy_config(tmp_path, storage=json.dumps(storage), n_jobs=1)

    with pytest.raises(ValidationError) as excinfo:
        load_experiment(path)

    message = str(excinfo.value)
    assert "storage must be null, auto, or a journal:/// URL" in message
    assert repr(storage) in message
    assert "see: phasesweep explain storage" in describe_validation_error(excinfo.value)


@pytest.mark.parametrize(
    ("storage", "match"),
    [
        pytest.param(
            "journal:///tmp/a?b.journal", "cannot carry a query or fragment", id="question_mark"
        ),
        pytest.param(
            "journal:////tmp/a.journal?timeout=30", "cannot carry a query or fragment", id="query"
        ),
        pytest.param(
            "journal:////tmp/a.journal#frag", "cannot carry a query or fragment", id="fragment"
        ),
        pytest.param(
            "journal:///file:/tmp/a.journal?uri=true",
            "cannot carry a query or fragment",
            id="escaped_file_uri",
        ),
        pytest.param("journal:///", "names no file", id="empty_path"),
        pytest.param("journal://", "names no file", id="empty_authority_and_path"),
    ],
)
def test_malformed_journal_storage_is_refused_at_config_load(
    tmp_path: Path, storage: str, match: str
) -> None:
    """A journal URL must name its file: ``?``/``#`` would silently truncate the path."""
    path = _storage_policy_config(tmp_path, storage=json.dumps(storage), n_jobs=1)

    with pytest.raises(ValidationError, match=match):
        load_experiment(path)
