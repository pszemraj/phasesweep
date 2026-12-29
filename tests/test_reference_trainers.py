"""The reference trainers under a real ``phasesweep run``: a clean sweep, and an interrupted trial that resumes in place.

Every directory under ``examples/reference_trainers`` that holds a ``train.py`` is one trainer, run
through its own ``experiment.yaml`` with ``--set workdir=`` pointing into scratch. Each trainer
appends one row per optimizer update to ``trace.jsonl`` in its trial directory. The interrupted
run gets SIGINT, as Ctrl-C sends it, once that trace shows the trial past its first checkpoint;
the same command then runs again. The first row the resumed attempt writes must carry the
``step`` and ``lr`` of the clean run's row with the same update number. A variant config beside
``experiment.yaml`` runs the same trainer logging to a tracker: ``hf_trainer/experiment_mlflow.yaml``
logs through Transformers' own MLflow callback into the run PhaseSweep supplies, against a local
MLflow server the module starts, and PhaseSweep scores the objective from that run's history.
docs/development.md ("Reference trainers") lists the trainers and the behavior each one records.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import signal
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from tests.conftest import REPO
from tests.recovery_helpers import PhasesweepRuns
from tests.tracking_helpers import migrated_mlflow_store, mlflow_http_server

if TYPE_CHECKING:
    from mlflow import MlflowClient

pytestmark = [pytest.mark.reference_trainers, pytest.mark.integration]

TRAINERS_ROOT = REPO / "examples" / "reference_trainers"
#: The modules each trainer needs from the ``dev-trainers`` extra or the host's own install.
REQUIRES: dict[str, tuple[str, ...]] = {
    "accelerate_loop": ("torch", "accelerate"),
    "flax_optax": ("flax", "optax", "jax"),
    "hf_trainer": ("torch", "transformers"),
    "torch_loop": ("torch",),
    "torchtitan": ("torch", "torchtitan"),
    "trl_grpo": ("trl", "transformers", "datasets", "tokenizers"),
}
#: Free memory, in GiB, that a trainer leasing CUDA device 0 (``gpu_ids: [0]``) needs there: its
#: measured peak plus a margin. These trainers run only on a host whose GPU the test can see.
GPU_FREE_GIB: dict[str, float] = {"torchtitan": 3.0}
TRAINERS = sorted(path.parent.name for path in TRAINERS_ROOT.glob("*/train.py"))
#: Each trainer's ``experiment.yaml``, plus a variant config beside it where the same ``train.py``
#: logs to a tracker, such as ``hf_trainer/experiment_mlflow.yaml``.
CONFIGS = [
    pytest.param(trainer, path.name, id=f"{trainer}{path.stem.removeprefix('experiment')}")
    for trainer in TRAINERS
    for path in sorted((TRAINERS_ROOT / trainer).glob("experiment*.yaml"))
]


@dataclass(frozen=True)
class Sweep:
    """One trainer's sweep in a scratch workdir, and the facts its config fixes."""

    config: Path
    options: tuple[str, ...]
    artifact_root: Path
    phase: str
    n_trials: int
    max_steps: int
    save_steps: int
    #: Updates between evaluations during training; 0 when the trainer evaluates only at the end.
    eval_steps: int
    #: The MLflow client and experiment ID of a config with an ``mlflow`` block.
    mlflow: tuple[MlflowClient, str] | None

    @classmethod
    def of(
        cls, trainer: str, config_name: str, root: Path, mlflow: MlflowServer, *options: str
    ) -> Sweep:
        """Read ``trainer``'s config and point its workdir at ``root/runs``.

        A config with an ``mlflow`` block logs into a new experiment named after ``root`` on the
        module's local MLflow server.

        :param str trainer: The trainer's directory name.
        :param str config_name: The config file in the trainer's directory.
        :param Path root: Scratch directory of the sweep.
        :param MlflowServer mlflow: Starts the module's MLflow server on first use.
        :param str options: Further ``run`` arguments.
        :return Sweep: The sweep.
        """
        config = TRAINERS_ROOT / trainer / config_name
        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        (phase,) = raw["phases"]
        workdir = root / "runs"
        tracker = None
        if "mlflow" in raw:
            uri, client = mlflow()
            tracker = (client, client.create_experiment(root.name))
            options = (
                *("--set", f"mlflow.tracking_uri={uri}"),
                *("--set", f"mlflow.experiment_name={root.name}"),
                *options,
            )
        return cls(
            config=config,
            options=(
                *("--set", f"workdir={workdir}"),
                # torchtitan compiles FlexAttention, and Inductor and Triton cache the kernels
                # under TMPDIR by default; the sweep's own directory keeps the run off shared state.
                *("--set", f"env.TORCHINDUCTOR_CACHE_DIR={root / 'inductor'}"),
                *options,
            ),
            artifact_root=workdir / raw["experiment"],
            phase=phase["name"],
            n_trials=phase["n_trials"],
            max_steps=raw["trainer_config"]["max_steps"],
            save_steps=raw["trainer_config"]["save_steps"],
            eval_steps=raw["trainer_config"].get("eval_steps", 0),
            mlflow=tracker,
        )

    def run_id(self, attempt: str) -> str:
        """Return the ID of the MLflow run PhaseSweep supplied to ``attempt``, which it tags with the attempt."""
        assert self.mlflow is not None
        client, experiment_id = self.mlflow
        (run,) = client.search_runs(
            [experiment_id], filter_string=f"tags.`phasesweep.attempt_id` = '{attempt}'"
        )
        return run.info.run_id

    def eval_history(self, attempt: str) -> list[tuple[int, float]]:
        """Return the ``eval_loss`` points that ``attempt``'s MLflow run holds, by step and time.

        :param str attempt: The attempt's ID.
        :return list[tuple[int, float]]: ``(step, value)`` pairs.
        """
        assert self.mlflow is not None
        points = self.mlflow[0].get_metric_history(self.run_id(attempt), "eval_loss")
        return [
            (point.step, point.value)
            for point in sorted(points, key=lambda p: (p.step, p.timestamp))
        ]

    def trial_dirs(self) -> list[Path]:
        """Return the phase's trial directories so far, in trial order."""
        return sorted((self.artifact_root / self.phase).glob("trial_*"))

    def objectives(self) -> dict[int, float]:
        """Return the objective of each completed trial in the phase's table, by trial number.

        A rerun of an interrupted trial runs in the same directory under a new trial number.
        """
        with (self.artifact_root / self.phase / "trials.csv").open(encoding="utf-8") as table:
            return {
                int(row["number"]): float(row["value"])
                for row in csv.DictReader(table)
                if row["state"] == "COMPLETE"
            }

    def winner(self) -> Path:
        """Return the published winner record of the sweep's one phase."""
        pointer = self.artifact_root / "last_successful_generation.yaml"
        generation = yaml.safe_load(pointer.read_text(encoding="utf-8"))["generation_id"]
        return (
            self.artifact_root / "generations" / generation / "phases" / self.phase / "winner.yaml"
        )


def trace(trial_dir: Path) -> list[dict[str, object]]:
    """Read a trial's trace, one row per optimizer update."""
    lines = (trial_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


class MlflowServer:
    """The module's local MLflow server, started for the first sweep whose config has an ``mlflow`` block."""

    def __init__(self, factory: pytest.TempPathFactory, stack: contextlib.ExitStack) -> None:
        self.factory = factory
        self.stack = stack
        self.server: tuple[str, MlflowClient] | None = None

    def __call__(self) -> tuple[str, MlflowClient]:
        """Return the server's URI and a client for it, skipping the test without MLflow's server."""
        if self.server is None:
            store = migrated_mlflow_store(self.factory)
            served = mlflow_http_server(self.factory.mktemp("mlflow-server"), store)
            uri, client, _process = self.stack.enter_context(served)
            self.server = (uri, client)
        return self.server


@pytest.fixture(scope="module")
def mlflow_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[MlflowServer]:
    with contextlib.ExitStack() as stack:
        yield MlflowServer(tmp_path_factory, stack)


class _CleanSweeps:
    """Each config's uninterrupted sweep, run once per module and only read afterwards."""

    def __init__(self, factory: pytest.TempPathFactory, mlflow: MlflowServer) -> None:
        self.factory = factory
        self.mlflow = mlflow
        self.done: dict[tuple[str, str], Sweep] = {}

    def __call__(self, trainer: str, config_name: str) -> Sweep:
        """Return the finished clean sweep of ``trainer``'s config, running it on first use under the asking test's isolation."""
        if (trainer, config_name) not in self.done:
            root = self.factory.mktemp(f"clean-{trainer}-{Path(config_name).stem}")
            sweep = Sweep.of(trainer, config_name, root, self.mlflow)
            runs = PhasesweepRuns(root)
            try:
                runs.complete(sweep.config, *sweep.options)
            finally:
                runs.kill_survivors()
            self.done[trainer, config_name] = sweep
        return self.done[trainer, config_name]


@pytest.fixture(scope="module")
def clean_sweeps(
    tmp_path_factory: pytest.TempPathFactory, mlflow_server: MlflowServer
) -> _CleanSweeps:
    return _CleanSweeps(tmp_path_factory, mlflow_server)


@pytest.fixture(autouse=True)
def trial_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a trial's ``python`` the interpreter these tests run in, where the import checks ran."""
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")


def require(trainer: str) -> None:
    """Skip unless ``trainer``'s libraries are installed and, for a GPU trainer, its device has room."""
    for module in REQUIRES[trainer]:
        pytest.importorskip(module)
    if trainer in GPU_FREE_GIB:
        require_free_gpu(GPU_FREE_GIB[trainer])


def require_free_gpu(needed_gib: float) -> None:
    """Skip unless CUDA device 0 has ``needed_gib`` free.

    NVML reads the device through the driver: the suite hides GPUs from this process with an
    empty ``CUDA_VISIBLE_DEVICES``, and a CUDA context here would hold device memory for the
    whole session. The spawned ``phasesweep run`` still leases the device, because a phase's
    explicit ``gpu_ids`` win over that ambient value.
    """
    nvml = pytest.importorskip("cuda.bindings.nvml")
    try:
        nvml.init_v2()
    except nvml.NvmlError as error:
        pytest.skip(f"NVML cannot reach an NVIDIA driver ({error}); this trainer needs a GPU")
    try:
        if nvml.device_get_count_v2() == 0:
            pytest.skip("the NVIDIA driver reports no device; this trainer needs a GPU")
        memory = nvml.device_get_memory_info_v2(nvml.device_get_handle_by_index_v2(0))
    finally:
        nvml.shutdown()
    free_gib = memory.free / 2**30
    if free_gib < needed_gib:
        pytest.skip(
            f"CUDA device 0 has {free_gib:.1f} GiB free; this trainer needs {needed_gib} GiB"
        )


@pytest.mark.parametrize(("trainer", "config_name"), CONFIGS)
def test_clean_sweep_publishes_a_winner_and_traces_every_update(
    trainer: str, config_name: str, clean_sweeps: _CleanSweeps
) -> None:
    """A clean sweep publishes a winner, and each trial traces every update once, in one attempt."""
    require(trainer)
    sweep = clean_sweeps(trainer, config_name)

    assert sweep.winner().is_file()
    trial_dirs = sweep.trial_dirs()
    assert len(trial_dirs) == sweep.n_trials
    for trial_dir in trial_dirs:
        rows = trace(trial_dir)
        assert [row["update"] for row in rows] == list(range(1, sweep.max_steps + 1)), trial_dir
        assert len({row["attempt"] for row in rows}) == 1, trial_dir
    if sweep.mlflow is not None:
        # The Trainer's MLflow callback logs each evaluation at its optimizer-update count, the
        # final one twice: in the loop and from the evaluation after training.
        evaluations = list(range(sweep.eval_steps, sweep.max_steps + 1, sweep.eval_steps))
        for trial_dir in trial_dirs:
            history = sweep.eval_history(str(trace(trial_dir)[0]["attempt"]))
            assert [step for step, _ in history] == [*evaluations, sweep.max_steps], history


def test_stepped_warmup_matches_the_fixed_training_schedule(tmp_path: Path) -> None:
    """A sampled decimal warmup and a fixed reuse of that value select the same optimizer schedule."""
    require("torch_loop")
    trainer = TRAINERS_ROOT / "torch_loop"
    config = tmp_path / "experiment.yaml"
    raw = yaml.safe_load((trainer / config.name).read_text(encoding="utf-8"))
    raw["workdir"] = str(tmp_path / "runs")
    raw["execution"]["cwd"] = str(tmp_path)
    (tmp_path / "train.py").write_bytes((trainer / "train.py").read_bytes())
    raw["trainer_config"].update(
        learning_rate=0.01, max_steps=30, save_steps=5, seconds_per_update=0
    )
    raw["phases"] = [
        {
            "name": "baseline",
            "n_trials": 3,
            "gpu_policy": "none",
            "sampler": {"type": "random", "seed": 11},
            "search_space": {
                "warmup_ratio": {"type": "float", "low": 0.05, "high": 0.25, "step": 0.1}
            },
        },
        {
            "name": "comparison",
            "n_trials": 1,
            "gpu_policy": "none",
            "fixed_overrides": {"warmup_ratio": 0.15},
        },
    ]
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    runs = PhasesweepRuns(tmp_path)
    try:
        runs.complete(config)
    finally:
        runs.kill_survivors()

    root = tmp_path / "runs" / raw["experiment"]
    winner = next(root.glob("generations/*/phases/comparison/winner.yaml"))
    data = yaml.safe_load(winner.read_text(encoding="utf-8"))
    trial_dir = root / data["trial_dir"]
    assert trial_dir.parent.name == "baseline"
    overrides = json.loads((trial_dir / "overrides_resolved.json").read_text(encoding="utf-8"))
    assert data["effective_overrides"]["warmup_ratio"] == overrides["warmup_ratio"] == 0.15
    assert trace(trial_dir)[0]["lr"] == 0.0025


def test_accelerate_loop_reports_a_single_update(
    tmp_path: Path, mlflow_server: MlflowServer
) -> None:
    """A one-update budget ends the schedule after its warmup and publishes the result."""
    require("accelerate_loop")
    sweep = Sweep.of(
        "accelerate_loop",
        "experiment.yaml",
        tmp_path,
        mlflow_server,
        "--set",
        "trainer_config.max_steps=1",
        "--set",
        "phases[learning_rate].n_trials=1",
    )
    runs = PhasesweepRuns(tmp_path)
    try:
        runs.complete(sweep.config, *sweep.options)
    finally:
        runs.kill_survivors()

    (trial_dir,) = sweep.trial_dirs()
    (row,) = trace(trial_dir)
    assert row["step"] == row["update"] == 1
    overrides = json.loads((trial_dir / "overrides_resolved.json").read_text())
    assert row["lr"] == overrides["learning_rate"]
    assert (trial_dir / "checkpoints" / "step_000001").is_dir()
    assert sweep.winner().is_file()


@pytest.mark.parametrize(("trainer", "config_name"), CONFIGS)
def test_interrupted_trial_resumes_from_its_checkpoint_in_place(
    trainer: str,
    config_name: str,
    clean_sweeps: _CleanSweeps,
    mlflow_server: MlflowServer,
    tmp_path: Path,
) -> None:
    """A trial stopped by Ctrl-C past a checkpoint reruns in its directory and resumes where the clean run was.

    A config that evaluates during training is stopped past its first evaluation after that
    checkpoint, so the interrupted attempt has logged a point the rerun's restored model must
    log again. The local Transformers and GRPO configs stop past their second checkpoint, then
    leave its trainer state truncated so the rerun must use the preceding checkpoint.
    """
    require(trainer)
    clean = clean_sweeps(trainer, config_name)
    sweep = Sweep.of(
        trainer, config_name, tmp_path, mlflow_server, "--set", f"phases[{clean.phase}].n_trials=1"
    )
    tear_state = trainer in {"hf_trainer", "trl_grpo"} and config_name == "experiment.yaml"
    stop_after = sweep.save_steps + (sweep.save_steps if tear_state else sweep.eval_steps)

    def past_checkpoint() -> bool:
        trial_dirs = sweep.trial_dirs()
        if not trial_dirs:
            return False
        checkpoints = trial_dirs[0] / "checkpoints"
        trace_file = trial_dirs[0] / "trace.jsonl"
        # A row after a checkpoint's update means that save finished.
        return (
            checkpoints.is_dir()
            and any(checkpoints.iterdir())
            and trace_file.is_file()
            and trace_file.read_text(encoding="utf-8").count("\n") > stop_after
        )

    runs = PhasesweepRuns(tmp_path)
    restored_step = None
    try:
        runs.interrupt_when(
            sweep.config,
            past_checkpoint,
            signal.SIGINT,
            *sweep.options,
            waiting_for=f"the trial passed update {stop_after}",
        )
        if tear_state:
            (trial_dir,) = sweep.trial_dirs()
            newest = max(
                (trial_dir / "checkpoints").glob("checkpoint-*/trainer_state.json"),
                key=lambda state: int(state.parent.name.rsplit("-", 1)[1]),
            )
            step = int(newest.parent.name.rsplit("-", 1)[1])
            restored_step = step - sweep.save_steps
            assert restored_step >= sweep.save_steps
            # The Trainer writes this file in place after saving the rest of the checkpoint.
            newest.write_text("{", encoding="utf-8")
        runs.complete(sweep.config, *sweep.options)
    finally:
        runs.kill_survivors()

    (trial_dir,) = sweep.trial_dirs()
    clean_dir = clean.trial_dirs()[0]
    assert trial_dir.name.startswith("trial_00000__") and clean_dir.name.startswith("trial_00000__")
    assert (trial_dir / "overrides_resolved.json").read_text() == (
        clean_dir / "overrides_resolved.json"
    ).read_text()
    rows = trace(trial_dir)
    attempts = list(dict.fromkeys(row["attempt"] for row in rows))
    assert len(attempts) == 2, runs.log.read_text()
    resumed = [row for row in rows if row["attempt"] == attempts[1]]
    first = resumed[0]
    assert first["update"] != 1, "the rerun trained from update 1 instead of its checkpoint"
    if restored_step is not None:
        assert first["step"] == restored_step + 1
    assert resumed[-1]["update"] == sweep.max_steps
    expected = {row["update"]: row for row in trace(clean_dir)}[first["update"]]
    assert (first["step"], first["lr"]) == (expected["step"], expected["lr"]), (
        f"clean run: {expected}\nfirst row after restore: {first}"
    )
    assert sweep.winner().is_file()
    if sweep.mlflow is not None:
        # The rerun evaluates on its restored step, so it logs again every step the interrupted
        # attempt evaluated past the checkpoint, and the merged history keeps none of those
        # points (docs/mlflow.md, "Select metrics and require evidence").
        restored = int(first["step"]) - 1
        interrupted = sweep.eval_history(str(attempts[0]))
        rerun = sweep.eval_history(str(attempts[1]))
        past = [step for step, _ in interrupted if step > restored]
        assert past, f"the run was stopped before an evaluation past step {restored}: {interrupted}"
        assert rerun[0][0] == past[0], f"interrupted: {interrupted}\nrerun: {rerun}"
        # The objective is the rerun's own final evaluation, read from its own run.
        with (sweep.artifact_root / sweep.phase / "trials.csv").open(encoding="utf-8") as table:
            (scored,) = [row for row in csv.DictReader(table) if row["state"] == "COMPLETE"]
        source = json.loads(scored["user_attr:phasesweep_objective_provenance"])["source"]
        assert source["run_id"] == sweep.run_id(str(attempts[1]))
        assert source["evaluation"]["progress"] == {"axis": "step", "value": sweep.max_steps}
        assert float(scored["value"]) == rerun[-1][1]


@dataclass(frozen=True)
class FinalWindow:
    """How a test stops a trainer between its final checkpoint and its objective."""

    #: The file the trainer writes last into its final checkpoint, relative to ``checkpoints/``.
    last_file: str
    #: Extra ``run`` arguments that widen the window; torchtitan's own two-second wait needs none.
    pacing: tuple[str, ...]
    #: Whether the rerun's objective must equal the clean run's: GRPO's evaluation samples completions.
    reproducible: bool


FINAL_WINDOWS = {
    "torchtitan": FinalWindow("step-{n}/.metadata", (), True),
    "trl_grpo": FinalWindow(
        "checkpoint-{n}/trainer_state.json",
        ("--set", "trainer_config.seconds_per_update=0.3"),
        False,
    ),
}


@pytest.mark.parametrize("trainer", FINAL_WINDOWS)
def test_trial_stopped_after_its_final_checkpoint_reruns_without_training_and_reports(
    trainer: str, clean_sweeps: _CleanSweeps, mlflow_server: MlflowServer, tmp_path: Path
) -> None:
    """A trial stopped after its final checkpoint reruns on the restored weights, trains no further update and reports an objective.

    torchtitan saves the final checkpoint before its final validation and then waits two seconds
    before the script reports; the GRPO script waits one pacing interval before its evaluation.
    A run stopped once the checkpoint is complete holds finished weights and no objective, and
    its rerun has to produce the objective from them without running another update.
    """
    require(trainer)
    window = FINAL_WINDOWS[trainer]
    clean = clean_sweeps(trainer, "experiment.yaml")
    sweep = Sweep.of(
        trainer,
        "experiment.yaml",
        tmp_path,
        mlflow_server,
        *("--set", f"phases[{clean.phase}].n_trials=1"),
        *window.pacing,
    )

    def final_checkpoint_saved() -> bool:
        trial_dirs = sweep.trial_dirs()
        last_file = window.last_file.format(n=sweep.max_steps)
        return bool(trial_dirs) and (trial_dirs[0] / "checkpoints" / last_file).is_file()

    runs = PhasesweepRuns(tmp_path)
    try:
        runs.interrupt_when(
            sweep.config,
            final_checkpoint_saved,
            signal.SIGINT,
            *sweep.options,
            waiting_for="the trial saved its final checkpoint",
        )
        (trial_dir,) = sweep.trial_dirs()
        assert not (trial_dir / "result.json").exists(), "trial already reported its objective"
        runs.complete(sweep.config, *sweep.options)
    finally:
        runs.kill_survivors()

    rows = trace(trial_dir)
    assert [row["update"] for row in rows] == list(range(1, sweep.max_steps + 1))
    assert len({row["attempt"] for row in rows}) == 1, "the rerun trained instead of restoring"
    objectives = sweep.objectives()
    assert list(objectives) == [1]
    if window.reproducible:
        assert objectives[1] == pytest.approx(clean.objectives()[0], rel=1e-4)
