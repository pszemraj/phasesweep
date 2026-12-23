"""A run that wins two phases in one generation carries both; a taken row has no run of its own."""

from __future__ import annotations

import signal
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import pytest

from phasesweep.config.models import Experiment, Phase
from phasesweep.engine import phase as phase_ops
from phasesweep.engine.ledger import validate_ledger
from phasesweep.engine.paths import _experiment_dir
from phasesweep.engine.publication import _validate_generation
from phasesweep.engine.run import TerminalReport, run_experiment
from phasesweep.engine.state import Winner
from phasesweep.runtime.json import JsonObject
from phasesweep.runtime.shutdown import PhaseSweepShutdown, ShutdownCleanupReport
from phasesweep.tracking import mlflow as worker
from phasesweep.tracking import publication, session
from phasesweep.tracking.mlflow import OperationUnavailableError
from phasesweep.tracking.records import WINNER_GENERATION_TAG_PREFIX, TrackingAction
from phasesweep.tracking.session import BINDING_FILE, attempt_tracking_records
from tests.tracking_helpers import remote_mlflow_example

pytestmark = pytest.mark.integration

_PARENT_LOSS = 1.0


def _chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    child_loss: float,
    names: tuple[str, str] = ("depth", "rate"),
) -> tuple[Experiment, list[JsonObject]]:
    """Build the packaged MLflow depth-then-rate chain, whose child starts at the parent's measured cell.

    The parent alone has the ``mlflow_required`` gate, as the template ships it, so the child's cell at the parent's baseline is the parent winner's measurement and is taken, not trained. The child's other cell trains and scores ``child_loss``; the parent's trials score 1.0, so the taken cell wins the child when ``child_loss`` is above that.

    :param Path tmp_path: Scratch root for the runs.
    :param pytest.MonkeyPatch monkeypatch: Replaces the MLflow answers with in-process ones.
    :param float child_loss: The loss a trained child cell scores.
    :param tuple[str, str] names: The parent's and the child's phase names.
    :return tuple[Experiment, list[JsonObject]]: The experiment and the list collecting every upload.
    """
    config, uploads = remote_mlflow_example(tmp_path, monkeypatch)
    parent, child = config["phases"]
    child["inherits"] = [names[0]]
    parent["name"], child["name"] = names
    config["storage"] = "auto"
    respond = session.request_operation

    def capture(request: JsonObject, **kwargs: object) -> JsonObject:
        result = respond(request, **kwargs)
        if request["action"] == "capture":
            for key, observation in result["observations"].items():
                if "eval/loss" in key:
                    trained = request["binding"]["phase"]
                    observation["value"] = (
                        child_loss if trained.endswith(names[1]) else _PARENT_LOSS
                    )
        return result

    monkeypatch.setattr(session, "request_operation", capture)
    monkeypatch.setattr(worker, "request_operation", capture)
    return Experiment.model_validate(config), uploads


class _Run:
    """What MLflow shows of one run once the uploads reach it."""

    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.artifacts: set[str] = set()


def _shown(uploads: list[JsonObject]) -> dict[str, _Run]:
    """Fold the uploads in order to what each run shows, as the worker applies them.

    :param list[JsonObject] uploads: Every upload request, in sending order.
    :return dict[str, _Run]: The tags and the artifact names of each run, by run ID.
    """
    runs: dict[str, _Run] = defaultdict(_Run)
    for upload in uploads:
        run = runs[upload["binding"]["run_id"]]
        tags = upload["projection"]["tags"]
        if upload.get("historical"):
            tags = {k: v for k, v in tags.items() if k.startswith(WINNER_GENERATION_TAG_PREFIX)}
        run.tags.update(tags)
        if not upload.get("historical"):
            run.artifacts.add(upload["name"])
    return dict(runs)


def _winner_run(uploads: list[JsonObject], phase: str) -> str:
    """Name the run a phase's winner record was sent to."""
    (run_id,) = {u["binding"]["run_id"] for u in uploads if u["name"] == f"winner-{phase}"}
    return run_id


def _published(
    experiment: Experiment, *, from_phase: str | None = None
) -> tuple[dict[str, Winner], str]:
    """Run the chain, from ``from_phase`` if given, and return its winners and generation ID."""
    reports: list[TerminalReport] = []
    winners = run_experiment(experiment, from_phase=from_phase, terminal_callback=reports.append)
    return winners, reports[0].generation_id


@pytest.mark.parametrize(
    "names", [("depth", "rate"), ("z_depth", "a_rate")], ids=["alphabetical", "config-order"]
)
def test_a_taken_cell_that_wins_the_child_leaves_one_run_that_wins_both_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, str]
) -> None:
    """The taken cell creates no run; the parent's run carries both winner artifacts and lists both phases in config order in its generation tag, with no inherits tag pointing at itself."""
    experiment, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0, names=names)
    parent, child = names

    winners, generation = _published(experiment)

    assert winners[child].attempt_id == winners[parent].attempt_id
    # The child has none of the parent's gates, so its taken winner carries no verdict.
    assert [gate["type"] for gate in winners[parent].gates] == ["mlflow_required"]
    assert winners[child].gates == []
    # Two parent trials and the child's one trained cell: the taken row has no run.
    assert len(attempt_tracking_records(experiment, BINDING_FILE, None)) == 3
    shared = _winner_run(uploads, parent)
    assert _winner_run(uploads, child) == shared
    run = _shown(uploads)[shared]
    assert run.tags[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == f"{parent},{child}"
    assert {f"winner-{parent}", f"winner-{child}"} <= run.artifacts
    assert not [key for key in run.tags if key.startswith("phasesweep.inherits.")]
    assert _shown(uploads)[shared].tags["phasesweep.winner"] == "true"


def test_a_taken_run_never_inherits_from_the_childs_other_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child of two independent phases takes the first one's winner. That run trained before the second phase and gets no tag naming it as a parent."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    config = chain.model_dump(mode="json", exclude_unset=True)
    config["trainer_config"]["optimizer"]["decay"] = 0
    config["phases"][1] |= {
        "inherits": [],
        "n_trials": 1,
        "search_space": {"optimizer.rate": {"type": "categorical", "choices": [0]}},
    }
    config["phases"].append(
        config["phases"][1]
        | {
            "name": "decay",
            "inherits": ["depth", "rate"],
            "search_space": {"optimizer.decay": {"type": "categorical", "choices": [0]}},
        }
    )
    experiment = Experiment.model_validate(config)

    winners, generation = _published(experiment)

    assert winners["decay"].attempt_id == winners["depth"].attempt_id
    run = _shown(uploads)[_winner_run(uploads, "depth")]
    assert run.tags[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == "depth,decay"
    assert not [key for key in run.tags if key.startswith("phasesweep.inherits.")]


def test_a_trained_child_cell_that_wins_keeps_one_phase_per_run_and_its_inherits_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two winning runs each name their own phase, and the child's winner points at the parent's."""
    experiment, uploads = _chain(tmp_path, monkeypatch, child_loss=0.0)

    _, generation = _published(experiment)

    depth_run, rate_run = _winner_run(uploads, "depth"), _winner_run(uploads, "rate")
    assert depth_run != rate_run
    shown = _shown(uploads)
    tag = f"{WINNER_GENERATION_TAG_PREFIX}{generation}"
    assert shown[depth_run].tags[tag] == "depth"
    assert shown[rate_run].tags[tag] == "rate"
    assert shown[rate_run].tags["phasesweep.inherits.depth"] == depth_run
    assert "phasesweep.inherits.depth" not in shown[depth_run].tags


def test_replaying_the_finished_chain_changes_no_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A launch-free replay, a second save of the generation's records and a repeated sync leave the run's tags as the first publication set them."""
    experiment, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    _, generation = _published(experiment)
    shared = _winner_run(uploads, "depth")
    before = dict(_shown(uploads)[shared].tags)
    delivery = session.tracking_root(experiment) / generation / "delivery"
    saved = {path.name: path.read_bytes() for path in delivery.glob("winner-*.json")}

    run_experiment(experiment)
    publication._save_reading(experiment, validate_ledger(experiment), generation, ended=True)
    assert publication.sync_tracking(experiment)["pending"] == 0

    assert {path.name: path.read_bytes() for path in delivery.glob("winner-*.json")} == saved
    assert _shown(uploads)[shared].tags == before
    assert before[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == "depth,rate"


def test_a_publication_cut_after_the_first_phase_tag_ends_with_both_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first winner record reaches the run before the second is lost; sync resends the second, and both phases are listed once, however many times it runs."""
    experiment, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    sent = session.call_tracking

    def unanswered(
        experiment: Experiment,
        generation_id: str,
        request: TrackingAction,
        environment: Mapping[str, str],
        deadline: float | None = None,
    ) -> JsonObject:
        if request["name"] == "winner-rate":
            raise OperationUnavailableError("tracking server did not answer in time")
        return sent(experiment, generation_id, request, environment, deadline)

    monkeypatch.setattr(publication, "call_tracking", unanswered)
    _, generation = _published(experiment)
    shared = _winner_run(uploads, "depth")
    tag = f"{WINNER_GENERATION_TAG_PREFIX}{generation}"
    assert "winner-rate" not in {upload["name"] for upload in uploads}
    assert _shown(uploads)[shared].tags[tag] == "depth,rate"

    monkeypatch.setattr(publication, "call_tracking", sent)
    assert publication.sync_tracking(experiment, generation)["pending"] == 0
    assert publication.sync_tracking(experiment, generation)["pending"] == 0
    run = _shown(uploads)[shared]
    assert run.tags[tag] == "depth,rate"
    assert {"winner-depth", "winner-rate"} <= run.artifacts


@pytest.mark.parametrize(
    "names", [("depth", "rate"), ("z_depth", "a_rate")], ids=["alphabetical", "config-order"]
)
def test_a_reading_resolves_the_taken_row_to_the_parents_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, str]
) -> None:
    """Whichever phase sorts first, the attempt behind a taken row is read from the parent's own row and never from the child's copy."""
    experiment, _ = _chain(tmp_path, monkeypatch, child_loss=5.0, names=names)
    winners, generation = _published(experiment)
    parent = names[0]

    _, trials = publication._reading_attempts(
        experiment, validate_ledger(experiment), _validate_generation(experiment, generation)
    )

    attempt_id = winners[parent].attempt_id
    assert attempt_id is not None
    # Both rows name the parent's directory, so only the searched key tells them apart.
    assert trials[attempt_id].trial.params == winners[parent].params != winners[names[1]].params


def test_a_childs_winner_newer_than_its_parents_publication_reaches_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another trial of the parent's configuration scores better, and a stop right after the child takes it leaves the parent's publication ending before that trial. A run from the child publishes the parent's earlier winner beside the child's newer one, whose run gets the child's winner artifact and the winner tag and keeps its own trial number."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    config = chain.model_dump(mode="json", exclude_unset=True)
    cells = {"depth": ("model.depth", 2), "rate": ("optimizer.rate", 0)}
    for phase in config["phases"]:
        key, value = cells[phase["name"]]
        phase |= {
            "n_trials": 1,
            "sampler": {"type": "random", "seed": 0},
            "search_space": {key: {"type": "categorical", "choices": [value]}},
        }
    earlier, first = _published(Experiment.model_validate(config))
    for phase in config["phases"]:
        phase["n_trials"] = 2
    experiment = Experiment.model_validate(config)
    respond, adopt = session.request_operation, phase_ops.adopt_kept_attempts

    def improve(request: JsonObject, **kwargs: object) -> JsonObject:
        """Halve the loss of every trial trained after the first publication.

        :param JsonObject request: The worker request.
        :param object kwargs: The request's transport settings.
        :return JsonObject: The worker's answer.
        """
        result = respond(request, **kwargs)
        if request["action"] == "capture" and request["binding"]["generation_id"] != first:
            for key, observation in result["observations"].items():
                if "eval/loss" in key:
                    observation["value"] = _PARENT_LOSS / 2
        return result

    def stop(experiment: Experiment, phase: Phase, *args: object, **kwargs: object) -> object:
        """Interrupt the child once its takes are written.

        :param Experiment experiment: The config.
        :param Phase phase: The phase about to adopt its earlier attempts.
        :param object args: Remaining positional arguments.
        :param object kwargs: Remaining keyword arguments.
        :raises PhaseSweepShutdown: The phase is the child.
        :return object: The parent's adoption result.
        """
        if phase.name == "rate":
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        return adopt(experiment, phase, *args, **kwargs)

    monkeypatch.setattr(session, "request_operation", improve)
    monkeypatch.setattr(worker, "request_operation", improve)
    with monkeypatch.context() as interruption, pytest.raises(PhaseSweepShutdown):
        interruption.setattr(phase_ops, "adopt_kept_attempts", stop)
        run_experiment(experiment)

    winners, generation = _published(experiment, from_phase="rate")

    assert publication.sync_tracking(experiment)["pending"] == 0
    assert winners["depth"].attempt_id == earlier["depth"].attempt_id
    assert winners["rate"].metric == _PARENT_LOSS / 2
    run = _shown(uploads)[f"run-{winners['rate'].attempt_id}"]
    assert "winner-rate" in run.artifacts
    assert run.tags["phasesweep.winner"] == "true"
    assert run.tags[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == "rate"
    assert run.tags["phasesweep.trial_number"] == "1"


@pytest.mark.parametrize("change", ["name-only", "re-read", "rejected"])
def test_a_renamed_parents_run_shows_the_childs_reading_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """After the parent is renamed, only the child still reads the run it took. Its run gets the winner artifact and tag while it wins, with the value of a changed metric key. A gate of the child that rejects it takes the winner tag away and leaves the run finished, since the phase that trained it had no such gate."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    earlier, _ = _published(chain)
    taken = earlier["rate"].attempt_id
    assert taken == earlier["depth"].attempt_id
    config = chain.model_dump(mode="json", exclude_unset=True)
    config["phases"][0]["name"] = "layers"
    config["phases"][1]["inherits"] = ["layers"]
    if change == "re-read":
        # The renamed parent lacks this gate, so it lends nothing that would replace the copy.
        config["phases"][1]["gates"] = [{"type": "mlflow_required", "params": ["rate"]}]
        config["metric"]["extractor"]["metric_key"] = "cost"
        respond = session.request_operation

        def cheaper(request: JsonObject, **kwargs: object) -> JsonObject:
            """Lower the cost of the taken run alone.

            :param JsonObject request: The worker request.
            :param object kwargs: The request's transport settings.
            :return JsonObject: The worker's answer.
            """
            result = respond(request, **kwargs)
            if request["action"] == "capture" and request["binding"]["attempt_id"] == taken:
                for key, observation in result["observations"].items():
                    if "cost" in key:
                        observation["value"] = 0.5
            return result

        monkeypatch.setattr(session, "request_operation", cheaper)
        monkeypatch.setattr(worker, "request_operation", cheaper)
    elif change == "rejected":
        config["phases"][1]["gates"] = [{"type": "required_file", "path": "report.txt"}]
        (trained,) = _experiment_dir(chain).glob("rate/trial_*")
        (trained / "report.txt").touch()
    experiment = Experiment.model_validate(config)
    sent = len(uploads)

    winners, generation = _published(experiment)

    assert publication.sync_tracking(experiment)["pending"] == 0
    # The delivery record holds the reading even when the run already showed it.
    record = session.read_record(
        session.delivery_record_path(experiment, generation, f"attempt-{taken}")
    )
    projection = record["projection"]
    assert record["finish"] == "FINISHED"
    assert projection["metrics"]["phasesweep.objective"] == (0.5 if change == "re-read" else 1.0)
    assert projection["tags"]["phasesweep.trial_number"] == "0"
    if change == "rejected":
        assert winners["rate"].attempt_id != taken
        assert "phasesweep.winner" not in projection["tags"]
        return
    assert winners["rate"].attempt_id == taken
    run = _shown(uploads[sent:])[f"run-{taken}"]
    assert "winner-rate" in run.artifacts
    assert run.tags["phasesweep.winner"] == "true"
    assert run.tags[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == "rate"


def _cost_key(monkeypatch: pytest.MonkeyPatch, taken: str | None, cost: float) -> None:
    """Score the taken attempt ``cost`` under the metric key ``cost``, and leave every other answer alone.

    :param pytest.MonkeyPatch monkeypatch: Replaces the MLflow answers.
    :param str | None taken: The attempt the child took.
    :param float cost: Its value under the key.
    """
    respond = session.request_operation

    def capture(request: JsonObject, **kwargs: object) -> JsonObject:
        result = respond(request, **kwargs)
        if request["action"] == "capture" and request["binding"]["attempt_id"] == taken:
            for key, observation in result["observations"].items():
                if "cost" in key:
                    observation["value"] = cost
        return result

    monkeypatch.setattr(session, "request_operation", capture)
    monkeypatch.setattr(worker, "request_operation", capture)


def _objectives(uploads: list[JsonObject], attempt_id: str | None) -> list[float]:
    """List the objectives sent to an attempt's run, in order."""
    return [
        upload["projection"]["metrics"]["phasesweep.objective"]
        for upload in uploads
        if upload["binding"]["run_id"] == f"run-{attempt_id}"
        and "phasesweep.objective" in upload["projection"]["metrics"]
    ]


@pytest.mark.parametrize("rejecting", ["a_rate", "z_rate"])
@pytest.mark.parametrize("parent", ["renamed", "rejects"])
def test_a_run_shows_the_reading_of_the_phase_that_accepts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rejecting: str, parent: str
) -> None:
    """Two children took the same result. Under a new metric key one selects it, and the other's own gate rejects it. Its run shows the value the first child selected, whichever name sorts first, and also when the phase that trained it now rejects it with a gate of its own."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    config = chain.model_dump(mode="json", exclude_unset=True)
    child = config["phases"].pop()
    # Both parent trials run one configuration, so the children read one study whichever wins.
    config["phases"][0] |= {
        "sampler": {"type": "random", "seed": 0},
        "search_space": {"model.depth": {"type": "categorical", "choices": [2]}},
    }
    config["phases"] += [child | {"name": name} for name in ("a_rate", "z_rate")]
    earlier, _ = _published(Experiment.model_validate(config))
    taken = earlier["a_rate"].attempt_id
    assert taken == earlier["z_rate"].attempt_id == earlier["depth"].attempt_id
    accepting = "z_rate" if rejecting == "a_rate" else "a_rate"
    missing: JsonObject = {"type": "required_file", "path": "report.txt"}
    config["metric"]["extractor"]["metric_key"] = "cost"
    for trained in _experiment_dir(chain).glob("*/trial_*"):
        if taken not in trained.name:
            (trained / "report.txt").touch()
    for phase in config["phases"]:
        if phase["name"] == rejecting or (phase["name"] == "depth" and parent == "rejects"):
            phase["gates"] = [*phase.get("gates", []), missing]
        elif phase["name"] == accepting:
            # The parent lacks this gate, so it lends nothing that would replace the copy.
            phase["gates"] = [{"type": "mlflow_required", "params": ["rate"]}]
        if parent == "renamed":
            phase["inherits"] = ["layers" for _ in phase.get("inherits", [])]
    if parent == "renamed":
        config["phases"][0]["name"] = "layers"
    _cost_key(monkeypatch, taken, 0.5)
    experiment = Experiment.model_validate(config)
    sent = len(uploads)

    winners, _ = _published(experiment)

    assert publication.sync_tracking(experiment)["pending"] == 0
    assert (winners[accepting].attempt_id, winners[accepting].metric) == (taken, 0.5)
    assert winners[rejecting].attempt_id != taken
    assert _objectives(uploads[sent:], taken) == [0.5]
    assert _shown(uploads)[f"run-{taken}"].tags["phasesweep.winner"] == "true"


def test_a_child_that_rejects_a_taken_result_leaves_its_runs_objective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the child still reads the run it took, after its parent is renamed. A new metric key moves the run's objective to 0.5. A gate that then rejects the result takes the winner tag away and sends no objective, so the run keeps 0.5."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    earlier, _ = _published(chain)
    taken = earlier["rate"].attempt_id
    config = chain.model_dump(mode="json", exclude_unset=True)
    config["phases"][0]["name"] = "layers"
    config["phases"][1] |= {
        "inherits": ["layers"],
        "gates": [{"type": "mlflow_required", "params": ["rate"]}],
    }
    config["metric"]["extractor"]["metric_key"] = "cost"
    _cost_key(monkeypatch, taken, 0.5)
    reread, _ = _published(Experiment.model_validate(config))
    assert (reread["rate"].attempt_id, reread["rate"].metric) == (taken, 0.5)
    for trained in _experiment_dir(chain).glob("rate/trial_*"):
        (trained / "report.txt").touch()
    config["phases"][1]["gates"].append({"type": "required_file", "path": "report.txt"})
    experiment = Experiment.model_validate(config)

    winners, _ = _published(experiment)

    assert publication.sync_tracking(experiment)["pending"] == 0
    assert winners["rate"].attempt_id != taken
    shown = [upload for upload in uploads if upload["binding"]["run_id"] == f"run-{taken}"]
    assert set(_objectives(uploads, taken)[1:]) == {0.5}
    assert "phasesweep.winner" not in shown[-1]["projection"]["tags"]
    assert shown[-1]["finish"] == "FINISHED"
