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
            if upload["name"].startswith("attempt-") and "phasesweep.winner" not in tags:
                run.tags.pop("phasesweep.winner", None)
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
    """The parent alone is published, then its other depth, which the child fixes, scores better and a stop right after the child takes that trial leaves the publication ending before it. A run from the child publishes the parent's earlier winner beside the child's newer one, whose run gets the child's winner artifact and the winner tag and keeps its own trial number."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    config = chain.model_dump(mode="json", exclude_unset=True)
    parent, child = config["phases"]
    parent |= {
        "n_trials": 1,
        "allow_partial_grid": True,
        "search_space": {"model.depth": {"type": "categorical", "choices": [2, 3]}},
    }
    earlier, first = _published(Experiment.model_validate({**config, "phases": [parent]}))
    parent["n_trials"] = 2
    child["fixed_overrides"] = {"model.depth": 5 - earlier["depth"].params["model.depth"]}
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
        :param Phase phase: The phase that adopts its earlier attempts.
        :param object args: Remaining positional arguments.
        :param object kwargs: Remaining keyword arguments.
        :raises PhaseSweepShutdown: The phase is the child.
        :return object: The parent's adoption result.
        """
        adoption = adopt(experiment, phase, *args, **kwargs)
        if phase.name == "rate":
            raise PhaseSweepShutdown(signal.SIGINT, ShutdownCleanupReport(signal.SIGINT, True, ()))
        return adoption

    monkeypatch.setattr(session, "request_operation", improve)
    monkeypatch.setattr(worker, "request_operation", improve)
    with monkeypatch.context() as interruption, pytest.raises(PhaseSweepShutdown):
        interruption.setattr(phase_ops, "adopt_kept_attempts", stop)
        run_experiment(experiment)

    winners, generation = _published(experiment, from_phase="rate")

    assert publication.sync_tracking(experiment)["pending"] == 0
    assert winners["depth"].attempt_id == earlier["depth"].attempt_id
    assert winners["rate"].metric == _PARENT_LOSS / 2
    assert str(winners["rate"].trial_dir).startswith("depth/")
    run = _shown(uploads)[f"run-{winners['rate'].attempt_id}"]
    assert "winner-rate" in run.artifacts
    assert run.tags["phasesweep.winner"] == "true"
    assert run.tags[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == "rate"
    assert run.tags["phasesweep.trial_number"] == "1"


@pytest.mark.parametrize("beaten", [False, True], ids=["selected", "beaten"])
def test_a_renamed_parents_run_names_the_phases_that_select_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beaten: bool
) -> None:
    """A renamed parent takes the runs it trained under its old name, so the run it selects keeps its objective, trial number and winner tag. The tag of the generation names the child too, until a new value of the child beats it."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    earlier, first = _published(chain)
    taken = earlier["rate"].attempt_id
    assert taken == earlier["depth"].attempt_id
    config = chain.model_dump(mode="json", exclude_unset=True)
    config["phases"][0]["name"] = "layers"
    child = config["phases"][1]
    child["inherits"] = ["layers"]
    if beaten:
        child["n_trials"] = 3
        child["search_space"]["optimizer.rate"]["choices"].append(7)
        respond = session.request_operation

        def improve(request: JsonObject, **kwargs: object) -> JsonObject:
            """Halve the loss of the child's trials trained after the first publication.

            :param JsonObject request: The worker request.
            :param object kwargs: The request's transport settings.
            :return JsonObject: The worker's answer.
            """
            result = respond(request, **kwargs)
            if request["action"] == "capture":
                binding = request["binding"]
                if binding["phase"] == "rate" and binding["generation_id"] != first:
                    for key, observation in result["observations"].items():
                        if "eval/loss" in key:
                            observation["value"] = _PARENT_LOSS / 2
            return result

        monkeypatch.setattr(session, "request_operation", improve)
        monkeypatch.setattr(worker, "request_operation", improve)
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
    assert projection["metrics"]["phasesweep.objective"] == _PARENT_LOSS
    assert projection["tags"]["phasesweep.trial_number"] == "0"
    assert (winners["rate"].attempt_id == taken) != beaten
    run = _shown(uploads[sent:])[f"run-{taken}"]
    assert "winner-layers" in run.artifacts
    assert ("winner-rate" in run.artifacts) != beaten
    assert run.tags["phasesweep.winner"] == "true"
    won = "layers" if beaten else "layers,rate"
    assert run.tags[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == won


@pytest.mark.parametrize("together", [False, True], ids=["separate", "one-edit"])
def test_the_winner_tag_moves_off_the_run_a_renamed_phase_stops_selecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, together: bool
) -> None:
    """Narrowing a renamed phase's search moves both current winners and keeps their history."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    earlier, first = _published(chain)
    taken = earlier["depth"].attempt_id
    assert earlier["rate"].attempt_id == taken
    config = chain.model_dump(mode="json", exclude_unset=True)
    parent, child = config["phases"]
    parent["name"] = "layers"
    child["inherits"] = ["layers"]
    child["name"] = "learning_rate"
    old_run = f"run-{taken}"
    if not together:
        renamed, second = _published(Experiment.model_validate(config))
        assert renamed["layers"].attempt_id == renamed["learning_rate"].attempt_id == taken
        assert _shown(uploads)[old_run].tags["phasesweep.winner"] == "true"

    axis = parent["search_space"]["model.depth"]
    selected_depth = earlier["depth"].params["model.depth"]
    axis["choices"] = [depth for depth in axis["choices"] if depth != selected_depth]
    parent["n_trials"] = 1
    experiment = Experiment.model_validate(config)

    winners, third = _published(experiment)

    assert publication.sync_tracking(experiment)["pending"] == 0
    assert winners["layers"].attempt_id == winners["learning_rate"].attempt_id != taken
    new_run = f"run-{winners['layers'].attempt_id}"
    runs = _shown(uploads)
    assert {run_id for run_id, run in runs.items() if "phasesweep.winner" in run.tags} == {new_run}
    assert runs[old_run].tags[f"{WINNER_GENERATION_TAG_PREFIX}{first}"] == "depth,rate"
    if not together:
        assert (
            runs[old_run].tags[f"{WINNER_GENERATION_TAG_PREFIX}{second}"] == "layers,learning_rate"
        )
    assert runs[new_run].tags[f"{WINNER_GENERATION_TAG_PREFIX}{third}"] == "layers,learning_rate"


def test_a_run_its_parent_rejected_finishes_again_once_a_child_selects_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate rejects the parent's winner and moves the child to another study, so the run is marked failed. Without the gate, and with the parent renamed, the child returns to the study that took the run, whose reading replaces the failure."""
    chain, _ = _chain(tmp_path, monkeypatch, child_loss=5.0)
    earlier, _ = _published(chain)
    taken = earlier["rate"].attempt_id
    assert taken == earlier["depth"].attempt_id

    def delivered(config: JsonObject) -> tuple[dict[str, Winner], JsonObject]:
        """Publish the config and return its winners and the record of the taken run."""
        experiment = Experiment.model_validate(config)
        winners, generation = _published(experiment)
        assert publication.sync_tracking(experiment)["pending"] == 0
        path = session.delivery_record_path(experiment, generation, f"attempt-{taken}")
        return winners, session.read_record(path)

    gated = chain.model_dump(mode="json", exclude_unset=True)
    gated["phases"][0].setdefault("gates", []).append(
        {"type": "required_file", "path": "report.txt"}
    )
    for trained in _experiment_dir(chain).glob("depth/trial_*"):
        if str(taken) not in trained.name:
            (trained / "report.txt").touch()
    winners, failed = delivered(gated)
    assert taken not in {winner.attempt_id for winner in winners.values()}
    assert failed["finish"] == "FAILED"
    renamed = chain.model_dump(mode="json", exclude_unset=True)
    renamed["phases"][0]["name"] = "layers"
    renamed["phases"][1]["inherits"] = ["layers"]

    winners, finished = delivered(renamed)

    assert winners["rate"].attempt_id == taken
    assert finished["finish"] == "FINISHED"
    tags = finished["projection"]["tags"]
    assert "phasesweep.outcome" not in tags
    assert (tags["phasesweep.winner"], tags["phasesweep.trial_number"]) == ("true", "0")
    assert finished["projection"]["metrics"]["phasesweep.objective"] == _PARENT_LOSS


def _objectives(uploads: list[JsonObject], attempt_id: str | None) -> list[float]:
    """List the objectives sent to an attempt's run, in order."""
    return [
        upload["projection"]["metrics"]["phasesweep.objective"]
        for upload in uploads
        if upload["binding"]["run_id"] == f"run-{attempt_id}"
        and "phasesweep.objective" in upload["projection"]["metrics"]
    ]


def test_a_parents_later_gate_never_fails_the_run_its_child_still_selects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent has one configuration, so when a gate rejects its winner, the retry a raised target buys leaves the child's study, and its winner, as they were. The run keeps the objective and the winner tag, and the parent's new winner gets the tag too."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=5.0)
    config = chain.model_dump(mode="json", exclude_unset=True)
    reports = tmp_path / "reports"
    config["trial_command"] = (
        f"if [ -e {reports} ]; then touch {{trial_dir}}/report.txt; fi; {config['trial_command']}"
    )
    parent = config["phases"][0]
    parent["search_space"] = {"model.depth": {"type": "categorical", "choices": [2]}}
    earlier, _ = _published(Experiment.model_validate(config))
    taken = earlier["depth"].attempt_id
    assert taken == earlier["rate"].attempt_id
    parent["gates"] = [*parent.get("gates", []), {"type": "required_file", "path": "report.txt"}]
    parent["n_trials"] += 1
    reports.touch()
    experiment = Experiment.model_validate(config)

    winners, generation = _published(experiment)

    assert publication.sync_tracking(experiment)["pending"] == 0
    assert winners["depth"].attempt_id != taken == winners["rate"].attempt_id
    assert set(_objectives(uploads, taken)) == {_PARENT_LOSS}
    runs = _shown(uploads)
    for phase in ("depth", "rate"):
        tags = runs[f"run-{winners[phase].attempt_id}"].tags
        assert tags["phasesweep.winner"] == "true"
        assert tags[f"{WINNER_GENERATION_TAG_PREFIX}{generation}"] == phase
    assert {
        upload["finish"] for upload in uploads if upload["binding"]["run_id"] == f"run-{taken}"
    } <= {"FINISHED", None}


def test_the_winner_tag_leaves_the_run_a_childs_former_study_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate that moves the parent's winner gives the child another study, and only the run that study selects keeps the child's winner tag; removing the gate moves the tag back. Each move sends the former run one record, without changing its objective."""
    chain, uploads = _chain(tmp_path, monkeypatch, child_loss=0.0)
    first, _ = _published(chain)
    gated = chain.model_dump(mode="json", exclude_unset=True)
    parent = gated["phases"][0]
    parent["gates"] = [*parent.get("gates", []), {"type": "required_file", "path": "report.txt"}]
    for trained in _experiment_dir(chain).glob("depth/trial_*"):
        if str(first["depth"].attempt_id) not in trained.name:
            (trained / "report.txt").touch()

    def tagged(winners: dict[str, Winner]) -> bool:
        """Say whether the runs that show the winner tag are exactly the winners'."""
        return {
            run for run, shown in _shown(uploads).items() if "phasesweep.winner" in shown.tags
        } == {f"run-{winner.attempt_id}" for winner in winners.values()}

    assert tagged(first)
    moved, _ = _published(Experiment.model_validate(gated))
    assert moved["depth"].attempt_id != first["depth"].attempt_id
    assert moved["rate"].attempt_id != first["rate"].attempt_id
    assert tagged(moved)
    back, _ = _published(chain)
    assert back["rate"].attempt_id == first["rate"].attempt_id
    assert tagged(back)
    assert set(_objectives(uploads, first["rate"].attempt_id)) == {0.0}
    sent = len(uploads)
    _published(chain)
    assert publication.sync_tracking(chain)["pending"] == 0
    assert len(uploads) == sent
