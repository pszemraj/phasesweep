#!/usr/bin/env python3
"""Reference trainer: a hand-written loop on Hugging Face Accelerate.

The loop is the one the Accelerate docs show: ``prepare`` the model, optimizer, dataloader and
scheduler, run each batch inside ``accelerator.accumulate`` with gradient accumulation of two,
and call ``optimizer.step()`` and ``scheduler.step()`` on every batch. The prepared scheduler
decides when it really steps. Checkpoints go through ``save_state`` and a start that finds one in
the trial directory resumes with ``load_state`` and ``skip_first_batches``, so a rerun of an
interrupted trial continues. The update count is read from the checkpoint's directory name, as
the Accelerate checkpointing example does.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from phasesweep.reporting import report_objective

GRAD_ACCUM_STEPS = 2
MICRO_BATCH = 32
FEATURES = 16
WIDTH = 64


def parse_args() -> argparse.Namespace:
    """Read the flags PhaseSweep renders from ``trainer_config`` and the phase's overrides.

    :return argparse.Namespace: The parsed flags.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--max_steps", type=int, required=True)
    parser.add_argument("--save_steps", type=int, required=True)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds_per_update", type=float, default=0.0)
    return parser.parse_args()


def synthetic_split(
    seed: int, split: int, micro_batches: int, teacher: torch.Tensor
) -> TensorDataset:
    """Generate one split of the synthetic regression task from the seed.

    The data depends only on the seed, so a resumed run sees the batches an uninterrupted one would.

    :param int seed: The run's seed.
    :param int split: 1 for training, 2 for validation.
    :param int micro_batches: Number of micro-batches in the split.
    :param torch.Tensor teacher: The fixed map from inputs to targets.
    :return TensorDataset: Inputs and targets.
    """
    generator = torch.Generator().manual_seed(seed * 1_000_003 + split)
    inputs = torch.randn(micro_batches * MICRO_BATCH, FEATURES, generator=generator)
    return TensorDataset(inputs, torch.sin(inputs @ teacher))


def latest_checkpoint(directory: Path) -> Path | None:
    """Return the newest complete checkpoint directory in ``directory``, if any.

    :param Path directory: The trainer's checkpoint directory.
    :return Path | None: The checkpoint with the highest update count, or None.
    """
    found = sorted(path for path in directory.glob("step_*") if path.suffix != ".partial")
    return found[-1] if found else None


def save_checkpoint(accelerator: Accelerator, directory: Path, update: int) -> None:
    """Save the accelerator's state under a name that exists only once the save is complete.

    ``save_state`` writes into its output directory as it goes, so a kill during the save would
    leave a half-written directory under the final name. The save goes to a ``.partial``
    directory that is renamed afterwards.

    :param Accelerator accelerator: The accelerator that prepared the training objects.
    :param Path directory: The trainer's checkpoint directory.
    :param int update: Optimizer updates completed.
    """
    final = directory / f"step_{update:06d}"
    partial = final.with_name(final.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    accelerator.save_state(str(partial))
    partial.replace(final)


def append_trace(path: Path, row: dict[str, int | float | str]) -> None:
    """Append one durable line to the trial's trace.

    :param Path path: ``trace.jsonl`` in the trial directory.
    :param dict[str, int | float | str] row: The update's record.
    """
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    """Train, checkpointing as it goes, then report the final validation loss.

    :return int: Exit status.
    """
    args = parse_args()
    trial_dir = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
    checkpoints = trial_dir / "checkpoints"
    trace = trial_dir / "trace.jsonl"
    attempt = os.environ["PHASESWEEP_ATTEMPT_ID"]
    # One thread: the model is tiny, and a fixed thread count keeps CPU reductions in one order.
    torch.set_num_threads(1)
    set_seed(args.seed)

    accelerator = Accelerator(gradient_accumulation_steps=GRAD_ACCUM_STEPS, cpu=True)
    teacher = torch.randn(FEATURES, 1, generator=torch.Generator().manual_seed(args.seed))
    train_data = synthetic_split(args.seed, 1, args.max_steps * GRAD_ACCUM_STEPS, teacher)
    validation_data = synthetic_split(args.seed, 2, 1, teacher)

    model = nn.Sequential(nn.Linear(FEATURES, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    warmup = max(1, round(args.warmup_ratio * args.max_steps))

    def lr_lambda(scheduler_step: int) -> float:
        """Return the multiplier at the scheduler's own step: linear warmup, then linear decay to zero."""
        if scheduler_step < warmup:
            return (scheduler_step + 1) / warmup
        return max(0.0, (args.max_steps - scheduler_step) / max(1, args.max_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    train_loader = DataLoader(train_data, batch_size=MICRO_BATCH)
    model, optimizer, train_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, scheduler
    )
    loss_fn = nn.MSELoss()

    update = 0
    batches = train_loader
    resume = latest_checkpoint(checkpoints)
    if resume is not None:
        accelerator.load_state(str(resume))
        update = int(resume.name.removeprefix("step_"))
        batches = accelerator.skip_first_batches(train_loader, update * GRAD_ACCUM_STEPS)
        print(f"resumed from {resume.name} at update {update}", flush=True)

    for inputs, targets in batches:
        with accelerator.accumulate(model):
            loss = loss_fn(model(inputs), targets)
            accelerator.backward(loss)
            lr_used = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        if not accelerator.sync_gradients:
            continue
        update += 1
        append_trace(
            trace,
            {
                "update": update,
                "step": scheduler.state_dict()["last_epoch"],
                "lr": lr_used,
                "attempt": attempt,
            },
        )
        if update % args.save_steps == 0 or update == args.max_steps:
            save_checkpoint(accelerator, checkpoints, update)
        time.sleep(args.seconds_per_update)

    model.eval()
    with torch.no_grad():
        inputs, targets = validation_data.tensors
        validation_loss = loss_fn(model(inputs), targets).item()
    report_objective(
        validation_loss,
        name="loss",
        split="validation",
        policy="final",
        checkpoint=f"step_{args.max_steps:06d}",
        step=args.max_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
