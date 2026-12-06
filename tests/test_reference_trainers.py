"""The reference trainers under a real ``phasesweep run``: a clean sweep, and an interrupted trial that resumes in place.

Every directory under ``examples/reference_trainers`` that holds a ``train.py`` is one trainer, run
through its own ``experiment.yaml`` with ``--set workdir=`` pointing into scratch. Each trainer
appends one row per optimizer update to ``trace.jsonl`` in its trial directory. The interrupted
run gets SIGINT, as Ctrl-C sends it, once that trace shows the trial past its first checkpoint;
the same command then runs again. The first row the resumed attempt writes must carry the
``step`` and ``lr`` of the clean run's row with the same update number. docs/development.md
("Reference trainers") lists the trainers and the behavior each one records.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from tests.conftest import REPO
from tests.recovery_helpers import PhasesweepRuns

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

    @classmethod
    def of(cls, trainer: str, root: Path, *options: str) -> Sweep:
        """Read ``trainer``'s config and point its workdir at ``root/runs``.

        :param str trainer: The trainer's directory name.
        :param Path root: Scratch directory of the sweep.
        :param str options: Further ``run`` arguments.
        :return Sweep: The sweep.
        """
        config = TRAINERS_ROOT / trainer / "experiment.yaml"
        raw = yaml.safe_load(config.read_text(encoding="utf-8"))
        (phase,) = raw["phases"]
        workdir = root / "runs"
        return cls(
            config=config,
            options=("--set", f"workdir={workdir}", *options),
            artifact_root=workdir / raw["experiment"],
            phase=phase["name"],
            n_trials=phase["n_trials"],
            max_steps=raw["trainer_config"]["max_steps"],
            save_steps=raw["trainer_config"]["save_steps"],
        )

    def trial_dirs(self) -> list[Path]:
        """Return the phase's trial directories so far, in trial order."""
        return sorted((self.artifact_root / self.phase).glob("trial_*"))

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


class _CleanSweeps:
    """Each trainer's uninterrupted sweep, run once per module and only read afterwards."""

    def __init__(self, factory: pytest.TempPathFactory) -> None:
        self.factory = factory
        self.done: dict[str, Sweep] = {}

    def __call__(self, trainer: str) -> Sweep:
        """Return ``trainer``'s finished clean sweep, running it on first use under the asking test's isolation."""
        if trainer not in self.done:
            root = self.factory.mktemp(f"clean-{trainer}")
            sweep = Sweep.of(trainer, root)
            runs = PhasesweepRuns(root)
            try:
                runs.complete(sweep.config, *sweep.options)
            finally:
                runs.kill_survivors()
            self.done[trainer] = sweep
        return self.done[trainer]


@pytest.fixture(scope="module")
def clean_sweeps(tmp_path_factory: pytest.TempPathFactory) -> _CleanSweeps:
    return _CleanSweeps(tmp_path_factory)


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


@pytest.mark.parametrize("trainer", TRAINERS)
def test_clean_sweep_publishes_a_winner_and_traces_every_update(
    trainer: str, clean_sweeps: _CleanSweeps
) -> None:
    """A clean sweep publishes a winner, and each trial traces every update once, in one attempt."""
    require(trainer)
    sweep = clean_sweeps(trainer)

    assert sweep.winner().is_file()
    trial_dirs = sweep.trial_dirs()
    assert len(trial_dirs) == sweep.n_trials
    for trial_dir in trial_dirs:
        rows = trace(trial_dir)
        assert [row["update"] for row in rows] == list(range(1, sweep.max_steps + 1)), trial_dir
        assert len({row["attempt"] for row in rows}) == 1, trial_dir


@pytest.mark.parametrize("trainer", TRAINERS)
def test_interrupted_trial_resumes_from_its_checkpoint_in_place(
    trainer: str, clean_sweeps: _CleanSweeps, tmp_path: Path
) -> None:
    """A trial stopped by Ctrl-C past a checkpoint reruns in its directory and resumes where the clean run was."""
    require(trainer)
    clean = clean_sweeps(trainer)
    sweep = Sweep.of(trainer, tmp_path, "--set", f"phases[{clean.phase}].n_trials=1")

    def past_first_checkpoint() -> bool:
        trial_dirs = sweep.trial_dirs()
        if not trial_dirs:
            return False
        checkpoints = trial_dirs[0] / "checkpoints"
        trace_file = trial_dirs[0] / "trace.jsonl"
        # A row after the first checkpoint's update means that save finished.
        return (
            checkpoints.is_dir()
            and any(checkpoints.iterdir())
            and trace_file.is_file()
            and trace_file.read_text(encoding="utf-8").count("\n") > sweep.save_steps
        )

    runs = PhasesweepRuns(tmp_path)
    try:
        runs.interrupt_when(
            sweep.config,
            past_first_checkpoint,
            signal.SIGINT,
            *sweep.options,
            waiting_for="the trial passed its first checkpoint",
        )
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
    assert resumed[-1]["update"] == sweep.max_steps
    expected = {row["update"]: row for row in trace(clean_dir)}[first["update"]]
    assert (first["step"], first["lr"]) == (expected["step"], expected["lr"]), (
        f"clean run: {expected}\nfirst row after restore: {first}"
    )
    assert sweep.winner().is_file()
