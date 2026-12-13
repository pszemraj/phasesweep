from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from phasesweep import load_experiment
from phasesweep.config.composition import parent_layer, trial_overrides, winner_overrides
from phasesweep.config.io import ConfigError
from phasesweep.config.models import (
    Constraint,
    ExecutionContext,
    Experiment,
    Metric,
    Observation,
    Phase,
)
from phasesweep.engine.fingerprints import _phase_fingerprint
from phasesweep.evidence.models import (
    JsonExtractor,
    WandbExtractor,
    WandbSummaryRequiredGate,
    compile_wandb_query,
)
from phasesweep.runtime.json import JsonObject, JsonValue
from tests.conftest import make_experiment, write_yaml


def test_persistent_storage_loads_without_provenance(tmp_path: Path) -> None:
    """``storage: auto`` needs no ``provenance``; a given value still joins the study fingerprint, and a blank one is refused."""
    config = write_yaml(
        tmp_path,
        """
        experiment: t
        storage: auto
        trial_command: "echo {overrides}"
        override_format: argparse
        metric:
          extractor: { type: log_regex, pattern: "x=(?P<value>[0-9.]+)" }
        phases:
          - name: p
            n_trials: 2
            sampler: { type: grid }
            search_space: { x: { type: int, low: 0, high: 1 } }
        """,
    )
    bare = load_experiment(config)
    assert bare.persistent and bare.provenance == {}
    dated = bare.model_copy(update={"provenance": {"data_revision": "v1"}})
    phase = bare.phases[0]
    assert _phase_fingerprint(dated, phase, {}) != _phase_fingerprint(bare, phase, {})
    with pytest.raises(ValidationError, match="have a blank key or value"):
        Experiment.model_validate({**bare.model_dump(mode="json"), "provenance": {"data": " "}})


@pytest.mark.parametrize("metric_key", ["eval/loss", "eval/loss.mean", ".min", ".max"])
def test_wandb_merge_attempts_requires_a_named_min_or_max_series(metric_key: str) -> None:
    """Exact summary keys require a named min/max series only when merging is enabled."""
    exact = WandbExtractor(type="wandb", entity="e", project="p", metric_key=metric_key)
    assert exact.merge_attempts is False
    with pytest.raises(ValidationError, match="merge_attempts"):
        WandbExtractor.model_validate({**exact.model_dump(), "merge_attempts": True})


def test_config_load_normalizes_evidence_paths_and_refuses_one_outside_the_trial(
    tmp_path: Path,
) -> None:
    """Load stores ``./x.json`` as ``x.json`` and refuses a path that is absolute or has a ``..`` part."""
    payload = make_experiment(
        metric=Metric(extractor=JsonExtractor(type="json", path="x.json", key="loss"))
    ).model_dump(mode="json")
    payload["metric"]["extractor"]["path"] = "./x.json"
    loaded = load_experiment(write_yaml(tmp_path, yaml.safe_dump(payload)))
    assert isinstance(loaded.metric.extractor, JsonExtractor)
    assert loaded.metric.extractor.path == "x.json"

    for outside in ("/tmp/x.json", "a/../x.json"):
        payload["metric"]["extractor"]["path"] = outside
        with pytest.raises(ValidationError, match="trial-relative path required"):
            load_experiment(write_yaml(tmp_path, yaml.safe_dump(payload)))


def test_wandb_numeric_duplicates_must_agree_on_merging_attempts() -> None:
    """An objective and a constraint using the same key must agree on its numeric policy."""
    objective = WandbExtractor(
        type="wandb", entity="e", project="p", metric_key="eval/loss.min", merge_attempts=True
    )
    exact = WandbExtractor(type="wandb", entity="e", project="p", metric_key="eval/loss.min")
    with pytest.raises(ValidationError, match="merge_attempts"):
        make_experiment(
            metric=Metric(extractor=objective),
            constraints=[Constraint(name="loss", extractor=exact, max=1)],
        )


def test_wandb_readers_may_poll_differently_and_share_the_most_patient_capture() -> None:
    """A phase's W&B readers must name one run, but the one capture takes the shortest poll and the longest timeout among them."""
    objective = WandbExtractor(
        type="wandb", entity="e", project="p", metric_key="eval/loss", timeout_seconds=1800
    )
    constraint = WandbExtractor(
        type="wandb", entity="e", project="p", metric_key="eval/acc", poll_seconds=0.5
    )
    gate = WandbSummaryRequiredGate(
        type="wandb_summary_required", entity="e", project="p", keys=["done"], poll_seconds=1
    )
    phase = Phase(name="lr", n_trials=1, gates=[gate])
    experiment = make_experiment(
        metric=Metric(extractor=objective),
        constraints=[Constraint(name="acc", extractor=constraint, min=0)],
        phases=[phase],
    )

    query = compile_wandb_query(experiment, phase.gates)
    assert query is not None
    assert (query.source.poll_seconds, query.source.timeout_seconds) == (0.5, 1800)
    assert query.source.destination == objective.destination

    elsewhere = WandbSummaryRequiredGate.model_validate({**gate.model_dump(), "project": "q"})
    with pytest.raises(ValidationError, match=r"gates\[0\]\.project conflicts with"):
        make_experiment(
            metric=Metric(extractor=objective),
            phases=[Phase(name="lr", n_trials=1, gates=[elsewhere])],
        )


@pytest.mark.parametrize(
    "env",
    [
        {"WANDB_RUN_ID": "foreign"},
        {"WANDB_RESUME": "allow"},
        {"WANDB_RESUME": "never"},
        {"WANDB_PROJECT": "foreign"},
        {"WANDB_ENTITY": "foreign"},
        {"WANDB_BASE_URL": "https://foreign.test"},
        {"WANDB_MODE": "offline"},
        {"WANDB_MODE": "disabled"},
        {"WANDB_DISABLED": "true"},
    ],
)
def test_wandb_managed_conflicts_fail_during_config_validation(env: dict[str, str]) -> None:
    """Managed W&B variables are rejected even if they match the policy PhaseSweep sets."""
    message = (
        r"env\.WANDB_RESUME conflicts with the resume policy PhaseSweep sets: every attempt "
        r"starts a new W&B run; remove it\."
        if "WANDB_RESUME" in env
        else "W&B|WANDB"
    )
    with pytest.raises(ValueError, match=message):
        make_experiment(
            env=env,
            metric=Metric(
                extractor=WandbExtractor(
                    type="wandb", entity="e", project="p", metric_key="eval/loss"
                )
            ),
        )


def _winner_exports(experiment: Experiment, params: dict[str, JsonObject]) -> dict[str, JsonObject]:
    """Compose what each phase's winner exports, given its winning values.

    :param Experiment experiment: The experiment.
    :param dict[str, JsonObject] params: Winning values by phase; a missing phase sampled nothing.
    :return dict[str, JsonObject]: Exported overrides by phase.
    """
    exports: dict[str, JsonObject] = {}
    for phase in experiment.phases:
        layer = parent_layer(phase, exports)
        own = params.get(phase.name, {})
        exports[phase.name] = winner_overrides(phase, layer, phase.fixed_overrides, own)
    return exports


def test_phase_composition_accepts_child_fixed_resolution_as_new_origin() -> None:
    """A child's fixed value settles parents that disagree, reaches its trainer and is the value a diamond below it carries."""
    experiment = make_experiment(
        phases=[
            Phase(name="left", n_trials=1, fixed_overrides={"learning_rate": 1e-4}),
            Phase(name="right", n_trials=1, fixed_overrides={"learning_rate": 2e-4}),
            Phase(
                name="resolved",
                n_trials=1,
                inherits=["left", "right"],
                fixed_overrides={"learning_rate": 5e-4},
            ),
            Phase(name="branch_a", n_trials=1, inherits=["resolved"]),
            Phase(name="branch_b", n_trials=1, inherits=["resolved"]),
            Phase(name="join", n_trials=1, inherits=["branch_a", "branch_b"]),
        ]
    )

    exports = _winner_exports(experiment, {})
    resolved, join = experiment.phase("resolved"), experiment.phase("join")
    assert trial_overrides(resolved, parent_layer(resolved, exports), {}) == {"learning_rate": 5e-4}
    assert trial_overrides(join, parent_layer(join, exports), {}) == {"learning_rate": 5e-4}


def test_diamond_carrying_one_sampled_origin_is_valid_and_reaches_the_child() -> None:
    """Both paths of a diamond carry the root's sampled value, so the join validates and its trainer receives that value."""
    experiment = make_experiment(
        phases=[
            Phase(
                name="root",
                n_trials=1,
                search_space={"model.depth": {"type": "categorical", "choices": [6, 12]}},
            ),
            Phase(name="left", n_trials=1, inherits=["root"], fixed_overrides={"lr": 0.1}),
            Phase(name="right", n_trials=1, inherits=["root"], fixed_overrides={"wd": 0.01}),
            Phase(name="join", n_trials=1, inherits=["left", "right"]),
        ]
    )

    exports = _winner_exports(experiment, {"root": {"model.depth": 12}})
    join = experiment.phase("join")
    assert trial_overrides(join, parent_layer(join, exports), {}) == {
        "model.depth": 12,
        "lr": 0.1,
        "wd": 0.01,
    }


@pytest.mark.parametrize(
    ("phases", "match"),
    [
        pytest.param(
            [
                Phase(name="left", n_trials=1, fixed_overrides={"lr": 1e-4}),
                Phase(name="right", n_trials=1, fixed_overrides={"lr": 2e-4}),
                Phase(name="join", n_trials=1, inherits=["left", "right"]),
            ],
            "with different origins",
            id="unresolved-origins",
        ),
        pytest.param(
            [
                Phase(
                    name="base",
                    n_trials=1,
                    search_space={"lr": {"type": "float", "low": 1e-5, "high": 1e-3}},
                ),
                Phase(
                    name="child",
                    n_trials=1,
                    inherits=["base"],
                    search_space={"lr": {"type": "float", "low": 1e-5, "high": 1e-3}},
                ),
            ],
            "re-samples lr",
            id="inherited-resampling",
        ),
        pytest.param(
            [
                Phase(
                    name="arch",
                    n_trials=1,
                    search_space={"n_layers": {"type": "categorical", "choices": [4, 8]}},
                ),
                Phase(
                    name="lr",
                    inherits=["arch"],
                    n_trials=1,
                    search_space={"lr": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True}},
                ),
                Phase(
                    name="reg",
                    inherits=["lr"],
                    n_trials=1,
                    search_space={"n_layers": {"type": "categorical", "choices": [12, 16]}},
                ),
            ],
            r"phases\[reg\]\.search_space re-samples n_layers from 'arch', which an inherited "
            r"phase already sampled; remove the key from search_space or drop the inherit\.",
            id="transitive-resampling",
        ),
    ],
)
def test_phase_composition_rejects_invalid_origins(phases: list[Phase], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        make_experiment(phases=phases)


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        pytest.param(
            ("metric", "extractor"),
            {"type": "log_regex", "pattern": "("},
            "Invalid metric regex",
            id="metric_regex_does_not_compile",
        ),
        pytest.param(
            ("metric", "extractor"),
            {"type": "log_regex", "pattern": r"loss=(?P<loss>\S+)"},
            "requires a named",
            id="metric_regex_lacks_the_value_group",
        ),
        *(
            pytest.param(
                ("phases", 0, "name"),
                name,
                f"phase name '{name}' is reserved for PhaseSweep's records",
                id=f"reserved_{name}",
            )
            for name in ("attempts", "Attempts", "generations", "Generations", "tracking")
        ),
    ],
)
def test_config_rejects_invalid_content_before_creating_workdir(
    tmp_path, path: tuple[str | int, ...], value: JsonValue, match: str
):
    """An invalid metric regex or reserved phase name fails the load before any workdir exists.

    ``path`` addresses the key of the dumped experiment payload to overwrite with ``value``.
    """
    payload = make_experiment(workdir=tmp_path / "work").model_dump(mode="json")
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    config_path = write_yaml(tmp_path, yaml.safe_dump(payload))

    with pytest.raises(ValueError, match=match):
        load_experiment(config_path)

    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize(
    "env",
    [
        {"PHASESWEEP_TRIAL_DIR": "ignored"},
        {"PHASESWEEP_TRIAL_ID": "ignored"},
        {"PHASESWEEP_PHASE": "ignored"},
        {"PHASESWEEP_RUN_NAME": "ignored"},
        {"PHASESWEEP_GENERATION_ID": "ignored"},
        {"PHASESWEEP_ATTEMPT_ID": "ignored"},
        {"PHASESWEEP_OVERRIDES_SHA256": "ignored"},
        {"PHASESWEEP_OBJECTIVE_PATH": "ignored"},
        {"PHASESWEEP_PHASE": "p", "PHASESWEEP_TRIAL_ID": "123"},
    ],
)
def test_env_rejects_per_attempt_variables(env: dict[str, str]) -> None:
    with pytest.raises(ValidationError) as caught:
        make_experiment(env=env)
    message = str(caught.value)
    assert all(name in message for name in env)
    assert "PhaseSweep sets" in message
    assert "every attempt" in message
    assert "remove them" in message


def test_execution_rejects_ambiguous_environment_classification() -> None:
    with pytest.raises(ValidationError, match=r"both list \['HF_TOKEN'\]; keep each name in one"):
        ExecutionContext(inherit_env=["HF_TOKEN"], passthrough_env=["HF_TOKEN"])


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            """
experiment: t
storage: null
provenance: {revision: test-fixture-v1}
trial_command: "first {overrides}"
trial_command: "second {overrides}"
override_format: argparse
metric:
  name: loss
  goal: minimize
  extractor: { type: json_envelope, objective_name: loss, split: test, policy: test }
phases:
  - name: a
    n_trials: 1
    search_space: { x: { type: float, low: 0, high: 1 } }
""",
            "duplicate key",
        ),
        (
            """
experiment: t
storage: null
provenance: {revision: test-fixture-v1}
trial_command: "echo {overrides}"
override_format: argparse
metric:
  name: loss
  goal: minimize
  extractor: { type: json_envelope, objective_name: loss, split: test, policy: test }
phases:
  - name: a
    n_trials: 1
    search_space:
      lr: {type: float, low: 1e-5, high: 1e-3, log: true}
      lr: {type: float, low: 1e-4, high: 1e-2, log: true}
""",
            "duplicate key",
        ),
        (
            """
experiment: t
storage: null
provenance: {revision: test-fixture-v1}
trial_command: "echo {overrides}"
override_format: argparse
metric:
  name: loss
  goal: minimize
  extractor: { type: json_envelope, objective_name: loss, split: test, policy: test }
phases:
  - name: a
    n_trials: 1
    n_trials: 5
    search_space: { x: { type: float, low: 0, high: 1 } }
""",
            "duplicate key",
        ),
        (
            """
experiment: t
storage: null
provenance: {revision: test-fixture-v1}
trial_command: "echo"
metric:
  name: loss
  goal: minimize
  extractor: { type: json_envelope, objective_name: loss, split: test, policy: test }
phases:
  - &first
    name: first
    n_trials: 1
  - &second
    name: second
    n_trials: 2
  - <<: *first
    <<: *second
    name: merged
""",
            r"duplicate key '<<'",
        ),
    ],
    ids=["top_level", "search_space", "phase_mapping", "merge_key"],
)
def test_duplicate_yaml_keys_rejected(tmp_path: Path, body: str, match: str) -> None:
    """Duplicate keys fail loudly anywhere in the config tree, merge keys included."""
    with pytest.raises(ValueError, match=match):
        load_experiment(write_yaml(tmp_path, body))


def test_yaml_merge_keys_allow_explicit_overrides(tmp_path: Path) -> None:
    """Explicit keys may override values inherited through a YAML merge key."""
    body = """
experiment: t
storage: null
provenance: {revision: test-fixture-v1}
trial_command: "echo {overrides}"
override_format: argparse
metric:
  name: loss
  goal: minimize
  extractor: { type: json_envelope, objective_name: loss, split: test, policy: test }
phases:
  - &phase_defaults
    name: baseline
    n_trials: 1
    sampler: { type: random, seed: 0 }
    search_space: { x: { type: int, low: 0, high: 9 } }
  - <<: *phase_defaults
    name: tuned
    n_trials: 2
"""
    exp = load_experiment(write_yaml(tmp_path, body))

    assert [(phase.name, phase.n_trials) for phase in exp.phases] == [
        ("baseline", 1),
        ("tuned", 2),
    ]


@pytest.mark.parametrize(
    "env_line",
    ['env: { A: "x\\ud800" }\n', 'env: { "\\ud800": x }\n'],
    ids=["value", "key"],
)
def test_lone_surrogate_escape_is_rejected_at_load(tmp_path: Path, env_line: str) -> None:
    """A ``\\ud800`` escape loads as text that cannot reach a trainer's environment."""
    body = (
        "experiment: t\n"
        'trial_command: "echo {overrides}"\n'
        "override_format: argparse\n"
        f"{env_line}"
        "metric:\n"
        "  extractor: { type: json_envelope, objective_name: x, split: test, policy: test }\n"
        "phases:\n"
        "  - name: p\n"
        "    n_trials: 1\n"
    )
    config_path = write_yaml(tmp_path, body)

    with pytest.raises(ConfigError, match="lone surrogate") as excinfo:
        load_experiment(config_path)

    assert str(config_path) in str(excinfo.value)


def _sampler_policy_experiment(
    *,
    storage: str | None,
    sampler: JsonObject | None = None,
    n_trials: int = 2,
    search_space: JsonObject | None = None,
) -> Experiment:
    """Build a one-phase experiment for the persistent-storage sampler policy.

    The phase is explicit because ``make_experiment`` seeds a default phase's
    sampler on persistent storage, which would hide the policy under test.

    :param str | None storage: Storage URL to declare, or ``None`` for in-memory.
    :param JsonObject | None sampler: Sampler mapping, or ``None`` to leave the default.
    :param int n_trials: Trial budget for the single phase.
    :param JsonObject | None search_space: Search space; ``None`` means one float ``lr``,
        and an empty mapping means a fixed configuration.
    :return Experiment: Validated experiment.
    """
    phase: JsonObject = {
        "name": "lr",
        "n_trials": n_trials,
        "search_space": (
            {"lr": {"type": "float", "low": 0.1, "high": 1.0}}
            if search_space is None
            else search_space
        ),
    }
    if sampler is not None:
        phase["sampler"] = sampler
    return make_experiment(storage=storage, phases=[phase])


@pytest.mark.parametrize(
    ("sampler", "message"),
    [
        pytest.param(None, "sampler.type tpe needs on persistent", id="default_tpe_unseeded"),
        pytest.param({"type": "tpe"}, "sampler.type tpe needs on persistent", id="tpe_unseeded"),
        pytest.param({"type": "cmaes"}, "type cmaes needs on persistent", id="cmaes_unseeded"),
        pytest.param({"type": "random"}, "type random needs on persistent", id="random_unseeded"),
    ],
)
def test_persistent_storage_rejects_unseeded_samplers(
    tmp_path: Path, sampler: JsonObject | None, message: str
) -> None:
    """Persistent storage refuses an unseeded stochastic sampler at config load.

    The seed keys every draw by its position in the study, which is what lets
    a durable study resume and grow without drawing a configuration twice.
    """
    storage = f"journal:///{tmp_path}/phases.journal"
    with pytest.raises(ValueError, match=message) as excinfo:
        _sampler_policy_experiment(storage=storage, sampler=sampler)
    assert "phases[lr].sampler.seed is unset" in str(excinfo.value)


@pytest.mark.parametrize(
    "sampler", [{"type": "tpe"}, {"type": "random", "seed": 0}, {"type": "grid"}]
)
def test_in_memory_fixed_configuration_refuses_identical_trials(
    tmp_path: Path, sampler: JsonObject
) -> None:
    """With ``storage: null`` nothing is ever retried, so load refuses what every launch would.

    Several runs of one fixed configuration are repeats, so only repeats may ask for them. A
    persistent study may hold failed attempts for the extra trials to replace, which only a
    launch can see, so the same phase loads there.
    """
    phase = Phase.model_validate({"name": "x", "n_trials": 3, "sampler": sampler})
    with pytest.raises(ValidationError) as excinfo:
        make_experiment(phases=[phase])
    assert (
        "phases[x].n_trials=3 with an empty search_space would run 3 identical trials. Use "
        "n_trials: 1."
    ) in str(excinfo.value)

    persistent = make_experiment(storage=f"journal:///{tmp_path}/phases.journal", phases=[phase])
    assert persistent.phases[0].n_trials == 3

    fixed = make_experiment(phases=[Phase.model_validate({"name": "x", "n_trials": 1})])
    assert fixed.phases[0].n_trials == 1
    audit = Phase.model_validate(
        {"name": "x", "n_trials": 3, "sampler": {"type": "grid"}, "repeats": _SEEDS}
    )
    assert make_experiment(phases=[audit]).phases[0].repeats is not None


_LOG_EXTRACTOR: JsonObject = {"type": "log_regex", "pattern": r"m=(?P<value>[0-9.]+)"}


def _observation(name: str) -> Observation:
    """Return a local ``log_regex`` observation called ``name``."""
    return Observation.model_validate({"name": name, "extractor": _LOG_EXTRACTOR})


def test_observation_reports_a_non_string_extractor_type() -> None:
    """A malformed observation tag is a field error the CLI can report."""
    with pytest.raises(ValidationError) as error:
        Observation.model_validate({"name": "peak", "extractor": {"type": ["json"]}})
    (detail,) = error.value.errors()
    assert detail["loc"] == ("extractor",)
    assert detail["type"] == "union_tag_invalid"


def test_observe_names_are_distinct_from_metric_and_constraints() -> None:
    """One namespace covers the metric, constraints and observations."""
    metric = Metric.model_validate({"name": "loss", "extractor": _LOG_EXTRACTOR})
    memory = Constraint.model_validate({"name": "memory", "extractor": _LOG_EXTRACTOR, "max": 5})

    def build(*names: str) -> Experiment:
        return make_experiment(
            metric=metric,
            constraints=[memory],
            observe=[_observation(name) for name in names],
        )

    for clash in (("loss",), ("memory",), ("peak", "peak")):
        with pytest.raises(ValidationError, match="Metric, constraint and observe names"):
            build(*clash)
    assert [o.name for o in build("peak", "temperature").observe] == ["peak", "temperature"]
    assert make_experiment().observe == []


_SEEDS: JsonObject = {"key": "seed", "values": [0, 1, 2]}


def _repeats_phase(name: str = "p", **fields: JsonValue) -> Phase:
    """Return a seeded random phase over two configurations x three seeds, with ``fields`` applied."""
    spec: JsonObject = {
        "name": name,
        "n_trials": 6,
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"lr": {"type": "categorical", "choices": [0.1, 0.2]}},
        "repeats": _SEEDS,
    }
    spec.update(fields)
    return Phase.model_validate(spec)


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        pytest.param(
            {"sampler": {"type": "grid"}, "n_trials": 3},
            r"phases\[p\]\.n_trials=3 is below the grid size 6 \(2 configurations x 3 repeats\); "
            r"a grid with repeats runs every cell, so set n_trials: 6\.",
            id="grid-short",
        ),
        pytest.param(
            {"sampler": {"type": "grid"}, "n_trials": 9},
            r"n_trials=9 exceeds the grid size 6 \(2 configurations x 3 repeats\)\. "
            r"Set phases\[[^\]]+\]\.n_trials to at most 6, or add values to its search_space",
            id="grid-over",
        ),
        pytest.param(
            {"n_trials": 2},
            r"phases\[p\]\.n_trials=2 must be at least the 3 repeats.values, because "
            r"seeded random runs each configuration once per value\.",
            id="random-short",
        ),
        pytest.param(
            {"sampler": {"type": "grid"}, "search_space": {}, "n_trials": 6},
            r"phases\[p\]\.n_trials=6 must equal the 3 repeats.values, because an empty "
            r"search_space runs one configuration once per repeat value\.",
            id="empty-space",
        ),
        pytest.param(
            {"sampler": {"type": "grid"}, "n_trials": 3, "allow_partial_grid": True},
            "allow_partial_grid and repeats cannot be combined",
            id="partial-grid",
        ),
    ],
)
def test_repeats_trial_count_covers_every_repeat(fields: JsonObject, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        make_experiment(phases=[_repeats_phase(**fields)])
    assert make_experiment(phases=[_repeats_phase(n_trials=7)]).phases[0].n_trials == 7


def test_repeats_key_overrides_inherited_value_and_is_never_exported() -> None:
    """The repeat key settles conflicting parents and reaches the trainer in place of their values, and descendants never inherit it."""
    parents = [
        Phase(name="a", n_trials=1, fixed_overrides={"data.shard": 1}),
        Phase(name="b", n_trials=1, fixed_overrides={"data.shard": 2}),
    ]
    with pytest.raises(ValidationError, match="with different origins"):
        make_experiment(phases=[*parents, Phase(name="c", n_trials=1, inherits=["a", "b"])])
    repeats: JsonObject = {"key": "data.shard", "values": [0, 1, 2]}
    child = _repeats_phase("c", inherits=["a", "b"], repeats=repeats)
    # data.shard is not exported, so its prefix is free below the repeats phase.
    grandchild = Phase(name="d", n_trials=1, inherits=["c"], fixed_overrides={"data": "full"})
    experiment = make_experiment(phases=[*parents, child, grandchild])
    assert [phase.name for phase in experiment.phases] == ["a", "b", "c", "d"]
    repeated = experiment.phase("c")
    layer = parent_layer(repeated, _winner_exports(experiment, {}))
    winning: JsonObject = {"lr": 0.2, "data.shard": 1}
    assert trial_overrides(repeated, layer, winning) == winning
    assert winner_overrides(repeated, layer, repeated.fixed_overrides, winning) == {"lr": 0.2}
    with pytest.raises(ValidationError, match="keys that are dotted prefixes of each other"):
        make_experiment(
            phases=[*parents, grandchild.model_copy(update={"inherits": ["a"]})],
        )


@pytest.mark.parametrize(
    "key",
    [
        "seed",
        "trainer.seed",
        "data_seed",
        "random_state",
        "trainer.data_seed",
        "model.random_state",
    ],
)
def test_seed_search_keys_say_how_to_fix_the_seed(key: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        Phase(name="p", n_trials=2, search_space={key: {"type": "int", "low": 0, "high": 9}})
    assert (
        f"search_space key '{key}' is a seed, and a searched seed lets noise win; "
        "fix it in fixed_overrides or trainer_config, or use repeats."
    ) in str(excinfo.value)
    assert Phase(
        name="p", n_trials=2, search_space={"seedling": {"type": "int", "low": 0, "high": 9}}
    )
    with pytest.raises(ValidationError, match="allow_seed_search"):
        Phase.model_validate({"name": "p", "n_trials": 1, "allow_seed_search": True})
