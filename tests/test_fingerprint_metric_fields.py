"""Which configuration edits change the phase study or the published experiment identity."""

import pytest

from phasesweep.config.models import Constraint, Experiment, Metric, Observation, Phase
from phasesweep.config.search import IntParam, Repeats, Sampler
from phasesweep.engine.fingerprints import _experiment_semantic_fingerprint, _phase_fingerprint
from phasesweep.evidence.evaluation import extractor_config_fingerprint
from phasesweep.evidence.models import (
    JsonEqualsGate,
    LogRegexExtractor,
    WandbExtractor,
    WandbSummaryRequiredGate,
)
from tests.conftest import bounded_metric, make_experiment

_BOUNDS = {
    # Metric bounds, constraint bounds.
    "unbounded": ({}, {"max": 1.0}),
    "metric-max": ({"max": 2.0}, {"max": 1.0}),
    "metric-max-moved": ({"max": 3.0}, {"max": 1.0}),
    "metric-min": ({"min": 0.5}, {"max": 1.0}),
    "constraint-max-moved": ({}, {"max": 5.0}),
    "constraint-min": ({}, {"min": 0.1, "max": 1.0}),
}
_REPEATS = {
    "no-repeats": None,
    "repeat-seeds": Repeats(key="seed", values=[0, 1, 2]),
    "repeat-values": Repeats(key="seed", values=[3, 4, 5]),
    "repeat-key": Repeats(key="data.seed", values=[0, 1, 2]),
    "repeat-median": Repeats(key="seed", values=[0, 1, 2], reduce="median"),
}
_GATES = {"gate-int": 1, "gate-str": "1", "gate-bool": True, "gate-float": 1.0, "gate-null": None}


def _wandb_experiment(name: str, poll: float, timeout: float) -> Experiment:
    """Give the metric, constraint and gate the same W&B read controls.

    :param str name: Metric label.
    :param float poll: Poll interval in seconds.
    :param float timeout: Read timeout in seconds.
    :return Experiment: Experiment with a single W&B source.
    """
    source = {"entity": "e", "project": "p", "poll_seconds": poll, "timeout_seconds": timeout}
    return make_experiment(
        metric=Metric(name=name, extractor=WandbExtractor(type="wandb", metric_key="m", **source)),
        constraints=[
            Constraint(
                name="c", extractor=WandbExtractor(type="wandb", metric_key="c", **source), max=1
            )
        ],
        gates=[WandbSummaryRequiredGate(type="wandb_summary_required", keys=["k"], **source)],
    )


@pytest.fixture(scope="module")
def variants(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Experiment]:
    """Build the configurations compared by the fingerprint tests.

    :param pytest.TempPathFactory tmp_path_factory: Scratch directory source for comment edits.
    :return dict[str, Experiment]: Configurations keyed by the names in the mutation table.
    """
    workdir = tmp_path_factory.mktemp("comments") / "wd"
    wandb = _wandb_experiment("loss", 2.0, 120.0)
    peak = Observation(
        name="peak", extractor=LogRegexExtractor(type="log_regex", pattern=r"p=(?P<value>[0-9.]+)")
    )
    other_peak = Observation(
        name="peak", extractor=LogRegexExtractor(type="log_regex", pattern=r"q=(?P<value>[0-9.]+)")
    )
    temp = Observation(
        name="temp", extractor=LogRegexExtractor(type="log_regex", pattern=r"t=(?P<value>[0-9.]+)")
    )
    return {
        "base": make_experiment(),
        "trials-4": make_experiment(n_trials=4),
        "trials-64": make_experiment(n_trials=64),
        "one-job": make_experiment(n_jobs=1),
        "parallel": make_experiment(
            n_jobs=4,
            gpu_devices=["GPU-deadbeef"],
            allow_no_gpu_isolation=True,
            allow_incomplete_on_timeout=True,
        ),
        **{
            f"env-{size}": make_experiment(
                n_trials=4, env={"CUBLAS_WORKSPACE_CONFIG": f":{size}:8"}
            )
            for size in (4096, 16)
        },
        **{
            f"revision-{v}": make_experiment(provenance={"revision": f"trainer-v{v}"})
            for v in (1, 2)
        },
        **{
            f"trainer-{d}": make_experiment(
                trial_command="echo {config_path}",
                override_format="yaml_file",
                trainer_config={"model": {"depth": d}},
            )
            for d in (4, 8)
        },
        **{
            f"space-{high}": make_experiment(
                search_space={"x": IntParam(type="int", low=0, high=high)}
            )
            for high in (10, 20)
        },
        **{
            f"timeout-{sec}": make_experiment(timeout_seconds_per_trial=float(sec))
            for sec in (60, 3600)
        },
        "single-policy": make_experiment(gpu_policy="single_per_trial"),
        "whole-one": make_experiment(gpu_policy="whole_node", gpu_ids=[0]),
        "whole-four": make_experiment(gpu_policy="whole_node", gpu_ids=[0, 1, 2, 3]),
        "whole-ids": make_experiment(gpu_policy="whole_node", gpu_ids=[0, 1]),
        "whole-devices": make_experiment(gpu_policy="whole_node", gpu_devices=["GPU-a", "GPU-b"]),
        "single-one": make_experiment(gpu_ids=[0]),
        "single-four": make_experiment(gpu_ids=[0, 1, 2, 3]),
        **{
            name: make_experiment(workdir=workdir, n_trials=4, comment=comment)
            for name, comment in (
                ("comment-first", "First version"),
                ("comment-reworded", "Reworded later"),
                ("comment-removed", None),
            )
        },
        "unconstrained": make_experiment(metric=bounded_metric()),
        **{
            name: make_experiment(
                metric=bounded_metric(**metric),
                constraints=[
                    Constraint(
                        name="c",
                        extractor=LogRegexExtractor(type="log_regex", pattern=r"c=(?P<value>.+)"),
                        **constraint,
                    )
                ],
            )
            for name, (metric, constraint) in _BOUNDS.items()
        },
        "wandb": wandb,
        "wandb-read-controls": _wandb_experiment("loss", 0.5, 600.0),
        "wandb-metric-name": _wandb_experiment("eval_loss", 2.0, 120.0),
        "wandb-goal": wandb.model_copy(
            update={"metric": wandb.metric.model_copy(update={"goal": "maximize"})}
        ),
        "observe-peak": make_experiment(observe=[peak]),
        "observe-other-peak": make_experiment(observe=[other_peak]),
        "observe-two": make_experiment(observe=[peak, temp]),
        **{
            name: make_experiment(
                phases=[
                    Phase(
                        name="p",
                        n_trials=6,
                        sampler=Sampler(type="random", seed=0),
                        search_space={"x": {"type": "int", "low": 0, "high": 9}},
                        repeats=repeats,
                    )
                ]
            )
            for name, repeats in _REPEATS.items()
        },
        **{
            name: make_experiment(
                gates=[JsonEqualsGate(type="json_equals", path="result.json", key="k", value=value)]
            )
            for name, value in _GATES.items()
        },
    }


@pytest.mark.parametrize(
    ("mutation", "moves_phase", "moves_experiment"),
    [
        pytest.param(("trials-4", "trials-64"), False, False, id="n_trials_top_up"),
        pytest.param(("one-job", "parallel"), False, False, id="throughput_run_control"),
        pytest.param(("env-4096", "env-16"), True, True, id="env"),
        pytest.param(("revision-1", "revision-2"), True, True, id="provenance"),
        pytest.param(("trainer-4", "trainer-8"), True, True, id="trainer_config"),
        pytest.param(("space-10", "space-20"), True, True, id="search_space"),
        pytest.param(
            ("timeout-60", "timeout-3600"),
            False,
            False,
            id="timeout_seconds_per_trial_is_run_control",
        ),
        pytest.param(("single-policy", "whole-one"), True, True, id="gpu_policy"),
        pytest.param(("whole-one", "whole-four"), True, True, id="whole_node_device_count"),
        pytest.param(("whole-ids", "whole-devices"), False, False, id="whole_node_device_spelling"),
        pytest.param(
            ("single-one", "single-four"),
            False,
            False,
            id="single_per_trial_gpu_ids_are_run_control",
        ),
        pytest.param(("comment-first", "comment-reworded"), False, False, id="comment-reworded"),
        pytest.param(("comment-reworded", "comment-removed"), False, False, id="comment-removed"),
        pytest.param(("unconstrained", "unbounded"), True, True, id="add-constraint"),
        *(
            pytest.param(("unbounded", name), False, True, id=name)
            for name in _BOUNDS
            if name != "unbounded"
        ),
        pytest.param(("wandb", "wandb-read-controls"), False, False, id="tracker-read-controls"),
        pytest.param(("wandb", "wandb-metric-name"), False, False, id="metric-name"),
        pytest.param(("wandb", "wandb-goal"), True, True, id="metric-goal"),
        *(
            pytest.param(("base", name), False, False, id=name)
            for name in ("observe-peak", "observe-other-peak", "observe-two")
        ),
        *(
            pytest.param(("no-repeats", name), True, True, id=name)
            for name in _REPEATS
            if name != "no-repeats"
        ),
        *(pytest.param(("base", name), True, True, id=name) for name in _GATES),
    ],
)
def test_fingerprint_mutation(
    variants: dict[str, Experiment],
    mutation: tuple[str, str],
    moves_phase: bool,
    moves_experiment: bool,
) -> None:
    """The study and publication identities each move only for edits that affect their semantics."""
    before, after = (variants[name] for name in mutation)
    assert (
        _phase_fingerprint(before, before.phases[0], {})
        != _phase_fingerprint(after, after.phases[0], {})
    ) is moves_phase
    assert (
        _experiment_semantic_fingerprint(before) != _experiment_semantic_fingerprint(after)
    ) is moves_experiment


def test_bounds_judge_results_so_only_a_published_result_records_them(
    variants: dict[str, Experiment],
) -> None:
    """All bound configurations reuse one study and each selects under a distinct publication identity."""
    bounds = [variants[name] for name in _BOUNDS]
    assert len({_phase_fingerprint(e, e.phases[0], {}) for e in bounds}) == 1
    assert len({_experiment_semantic_fingerprint(e) for e in bounds}) == len(bounds)


def test_tracker_read_controls_and_the_metric_name_are_not_semantic(
    variants: dict[str, Experiment],
) -> None:
    """Changing read controls or the displayed metric name also preserves the extractor identity."""
    sources = [
        variants[name].metric.extractor
        for name in ("wandb", "wandb-read-controls", "wandb-metric-name")
    ]
    assert len({extractor_config_fingerprint(source) for source in sources}) == 1


def test_repeats_block_is_semantic(variants: dict[str, Experiment]) -> None:
    """Every pair of repeat configurations yields distinct study and publication identities."""
    repeats = [variants[name] for name in _REPEATS]
    assert len({_phase_fingerprint(e, e.phases[0], {}) for e in repeats}) == len(repeats)
    assert len({_experiment_semantic_fingerprint(e) for e in repeats}) == len(repeats)


def test_json_equals_gate_scalar_types_move_the_phase_fingerprint(
    variants: dict[str, Experiment],
) -> None:
    """JSON equality compares scalar types, so even true, 1 and 1.0 need distinct study identities."""
    fingerprints = {
        name: _phase_fingerprint(variants[name], variants[name].phases[0], {}) for name in _GATES
    }
    assert len(set(fingerprints.values())) == len(fingerprints), fingerprints
