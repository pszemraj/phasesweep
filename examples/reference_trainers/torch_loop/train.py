#!/usr/bin/env python3
"""Reference trainer: a raw PyTorch loop in the pattern of nanochat's ``base_train.py``.

There is no scheduler object. Each iteration computes the learning rate (linear warmup, constant,
linear warmdown) and AdamW's beta1 (a momentum warmup) from the step integer and writes them into
the optimizer's param groups. Gradients accumulate over two micro-batches per update. A checkpoint
holds the model state, the optimizer state and the step integer, nothing else; a start that finds
one in the trial directory resumes from it, so a rerun of an interrupted trial continues.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn

from phasesweep.reporting import report_objective

GRAD_ACCUM_STEPS = 2
MICRO_BATCH = 32
FEATURES = 16
WIDTH = 64
#: Steps over which beta1 ramps from 0.85 to 0.95, as nanochat ramps Muon's momentum.
MOMENTUM_WARMUP_STEPS = 20


def parse_args() -> argparse.Namespace:
    """Read the flags PhaseSweep renders from ``trainer_config`` and the phase's overrides.

    :return argparse.Namespace: The parsed flags.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--max_steps", type=int, required=True)
    parser.add_argument("--save_steps", type=int, required=True)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--warmdown_ratio", type=float, default=0.4)
    parser.add_argument("--final_lr_frac", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds_per_update", type=float, default=0.0)
    return parser.parse_args()


def lr_multiplier(step: int, args: argparse.Namespace) -> float:
    """Return nanochat's learning-rate multiplier for the 0-based iteration ``step``.

    :param int step: Optimizer updates completed before this one.
    :param argparse.Namespace args: The run's flags.
    :return float: The multiplier on the base learning rate.
    """
    warmup = round(args.warmup_ratio * args.max_steps)
    warmdown = round(args.warmdown_ratio * args.max_steps)
    if step < warmup:
        return (step + 1) / warmup
    if step <= args.max_steps - warmdown:
        return 1.0
    progress = (args.max_steps - step) / warmdown
    return progress + (1 - progress) * args.final_lr_frac


def beta1(step: int) -> float:
    """Return AdamW's beta1 for the 0-based iteration ``step``.

    :param int step: Optimizer updates completed before this one.
    :return float: The first-moment decay.
    """
    frac = min(step / MOMENTUM_WARMUP_STEPS, 1.0)
    return (1 - frac) * 0.85 + frac * 0.95


def batch(seed: int, index: int, teacher: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate micro-batch ``index`` of the synthetic regression task from the seed.

    A batch depends only on the seed and its index, so a resumed run sees the batches an
    uninterrupted one would. Index -1 is the validation batch.

    :param int seed: The run's seed.
    :param int index: Micro-batch number, ``step * GRAD_ACCUM_STEPS + micro``.
    :param torch.Tensor teacher: The fixed map from inputs to targets.
    :return tuple[torch.Tensor, torch.Tensor]: Inputs and targets.
    """
    generator = torch.Generator().manual_seed(seed * 1_000_003 + index + 1)
    inputs = torch.randn(MICRO_BATCH, FEATURES, generator=generator)
    return inputs, torch.sin(inputs @ teacher)


def latest_checkpoint(directory: Path) -> Path | None:
    """Return the newest complete checkpoint in ``directory``, if any.

    :param Path directory: The trainer's checkpoint directory.
    :return Path | None: The checkpoint with the highest step, or None.
    """
    found = sorted(directory.glob("step_*.pt"))
    return found[-1] if found else None


def save_checkpoint(
    directory: Path, step: int, model: nn.Module, optimizer: torch.optim.Optimizer
) -> None:
    """Write the model state, the optimizer state and the step integer.

    The file appears under its final name only once complete, so a kill during the save
    leaves the previous checkpoint the newest.

    :param Path directory: The trainer's checkpoint directory.
    :param int step: Optimizer updates completed.
    :param nn.Module model: The model.
    :param torch.optim.Optimizer optimizer: The optimizer.
    """
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"step_{step:06d}.pt"
    partial = final.with_name(final.name + ".partial")
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, partial
    )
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

    teacher = torch.randn(FEATURES, 1, generator=torch.Generator().manual_seed(args.seed))
    torch.manual_seed(args.seed)
    model = nn.Sequential(nn.Linear(FEATURES, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.85, 0.95))
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    loss_fn = nn.MSELoss()

    step = 0
    resume = latest_checkpoint(checkpoints)
    if resume is not None:
        state = torch.load(resume, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resumed from {resume.name} at step {step}", flush=True)

    first_param = next(iter(model.parameters()))
    while step < args.max_steps:
        multiplier = lr_multiplier(step, args)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * multiplier
            group["betas"] = (beta1(step), group["betas"][1])
        for micro in range(GRAD_ACCUM_STEPS):
            inputs, targets = batch(args.seed, step * GRAD_ACCUM_STEPS + micro, teacher)
            loss = loss_fn(model(inputs), targets) / GRAD_ACCUM_STEPS
            loss.backward()
        optimizer.step()
        model.zero_grad(set_to_none=True)
        step += 1
        append_trace(
            trace,
            {
                "update": step,
                "step": int(optimizer.state[first_param]["step"].item()),
                "lr": optimizer.param_groups[0]["lr"],
                "attempt": attempt,
            },
        )
        if step % args.save_steps == 0 or step == args.max_steps:
            save_checkpoint(checkpoints, step, model, optimizer)
        time.sleep(args.seconds_per_update)

    model.eval()
    with torch.no_grad():
        inputs, targets = batch(args.seed, -1, teacher)
        validation_loss = loss_fn(model(inputs), targets).item()
    report_objective(
        validation_loss,
        name="loss",
        split="validation",
        policy="final",
        checkpoint=f"step_{args.max_steps:06d}.pt",
        step=args.max_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
