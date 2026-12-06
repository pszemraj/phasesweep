#!/usr/bin/env python3
"""Reference trainer: a plain Flax NNX loop with Optax.

The model is an ``nnx.Module``, the optimizer an ``nnx.Optimizer`` over an Optax chain whose
learning rate is a warmup-cosine schedule, wrapped in ``optax.MultiSteps`` to accumulate two
mini-batches per gradient update. The schedule is a function of a counter inside the Optax state,
not of anything the loop holds, and ``MultiSteps`` keeps its own ``mini_step`` and
``gradient_step`` there. A checkpoint is an Orbax save of the model state and the whole optimizer
state (schedule counter, ``mini_step``, ``gradient_step`` and ``nnx.Optimizer.step`` included),
nothing else; a start that finds one in the trial directory restores it and carries on from the
``gradient_step`` it holds, so a rerun of an interrupted trial continues.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax import nnx

from phasesweep.reporting import report_objective

ACCUMULATE = 2
MICRO_BATCH = 32
FEATURES = 16
WIDTH = 64
CHECKPOINT_NAME = re.compile(r"step_\d{6}")


class Mlp(nnx.Module):
    """A one-hidden-layer perceptron for the synthetic regression task."""

    def __init__(self, rngs: nnx.Rngs) -> None:
        """Create the two linear layers.

        :param nnx.Rngs rngs: Source of the initial parameters.
        """
        self.hidden = nnx.Linear(FEATURES, WIDTH, rngs=rngs)
        self.out = nnx.Linear(WIDTH, 1, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        """Map inputs of shape (B, FEATURES) to predictions of shape (B, 1).

        :param jax.Array x: Input batch.
        :return jax.Array: Predictions.
        """
        return self.out(nnx.gelu(self.hidden(x)))


def parse_args() -> argparse.Namespace:
    """Read the flags PhaseSweep renders from ``trainer_config`` and the phase's overrides.

    :return argparse.Namespace: The parsed flags.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--max_steps", type=int, required=True)
    parser.add_argument("--save_steps", type=int, required=True)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds_per_update", type=float, default=0.0)
    return parser.parse_args()


def batch(seed: int, index: int) -> tuple[jax.Array, jax.Array]:
    """Generate micro-batch ``index`` of the synthetic regression task from the seed.

    A batch depends only on the seed and its index, so a resumed run sees the batches an
    uninterrupted one would. Index -1 is the validation batch.

    :param int seed: The run's seed.
    :param int index: Micro-batch number, ``update * ACCUMULATE + micro``.
    :return tuple[jax.Array, jax.Array]: Inputs and targets.
    """
    teacher_key, data_key = jax.random.split(jax.random.key(seed))
    teacher = jax.random.normal(teacher_key, (FEATURES, 1))
    inputs = jax.random.normal(jax.random.fold_in(data_key, index + 1), (MICRO_BATCH, FEATURES))
    return inputs, jnp.sin(inputs @ teacher)


@nnx.jit
def train_step(model: Mlp, optimizer: nnx.Optimizer, inputs: jax.Array, targets: jax.Array) -> None:
    """Feed one mini-batch's gradients to the optimizer; ``MultiSteps`` decides when to update.

    :param Mlp model: The model, updated in place on an accumulation boundary.
    :param nnx.Optimizer optimizer: The optimizer, updated in place on every call.
    :param jax.Array inputs: Input batch.
    :param jax.Array targets: Regression targets.
    """

    def loss_fn(model: Mlp) -> jax.Array:
        return jnp.mean((model(inputs) - targets) ** 2)

    optimizer.update(model, nnx.grad(loss_fn)(model))


def optax_counters(optimizer: nnx.Optimizer) -> tuple[int, int, int]:
    """Read the counters the Optax state holds.

    :param nnx.Optimizer optimizer: The optimizer.
    :return tuple[int, int, int]: ``mini_step``, ``gradient_step`` and the schedule's own count.
    """
    state = nnx.as_pure(optimizer.opt_state)
    assert isinstance(state, optax.MultiStepsState)
    (schedule_state,) = (
        leaf
        for leaf in jax.tree.leaves(
            state.inner_opt_state, is_leaf=lambda leaf: isinstance(leaf, optax.ScaleByScheduleState)
        )
        if isinstance(leaf, optax.ScaleByScheduleState)
    )
    return int(state.mini_step), int(state.gradient_step), int(schedule_state.count)


def checkpoint_target(model: Mlp, optimizer: nnx.Optimizer) -> dict[str, object]:
    """Return the model and optimizer state as the pytree Orbax saves and restores.

    :param Mlp model: The model.
    :param nnx.Optimizer optimizer: The optimizer.
    :return dict[str, object]: Pure nested dicts of arrays.
    """
    return {
        "model": nnx.to_pure_dict(nnx.state(model)),
        "optimizer": nnx.to_pure_dict(nnx.state(optimizer)),
    }


def latest_checkpoint(directory: Path) -> Path | None:
    """Return the newest complete checkpoint in ``directory``, if any.

    Orbax writes into a temporary name and renames it once the save is complete, so only a
    finished checkpoint has the final name.

    :param Path directory: The trainer's checkpoint directory.
    :return Path | None: The checkpoint with the highest step, or None.
    """
    found = sorted(
        path for path in directory.glob("step_*") if CHECKPOINT_NAME.fullmatch(path.name)
    )
    return found[-1] if found else None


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

    warmup_steps = round(args.warmup_ratio * args.max_steps)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=args.learning_rate / 10,
        peak_value=args.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=args.max_steps,
    )
    tx = optax.MultiSteps(
        optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(schedule, weight_decay=args.weight_decay),
        ),
        every_k_schedule=ACCUMULATE,
    )
    model = Mlp(nnx.Rngs(args.seed))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    checkpointer = ocp.StandardCheckpointer()
    resume = latest_checkpoint(checkpoints)
    if resume is not None:
        target = checkpoint_target(model, optimizer)
        restored = checkpointer.restore(resume.resolve(), target)
        model_state, optimizer_state = nnx.state(model), nnx.state(optimizer)
        nnx.replace_by_pure_dict(model_state, restored["model"])
        nnx.replace_by_pure_dict(optimizer_state, restored["optimizer"])
        nnx.update(model, model_state)
        nnx.update(optimizer, optimizer_state)
        print(
            f"resumed from {resume.name} at gradient_step {optax_counters(optimizer)[1]}",
            flush=True,
        )

    # The update number the loop continues from is the optimizer's own count of gradient updates.
    update = optax_counters(optimizer)[1]
    while update < args.max_steps:
        # The schedule is evaluated at the count the state holds as the update starts.
        learning_rate = float(schedule(optax_counters(optimizer)[2]))
        for micro in range(ACCUMULATE):
            inputs, targets = batch(args.seed, update * ACCUMULATE + micro)
            train_step(model, optimizer, inputs, targets)
        mini_step, gradient_step, _ = optax_counters(optimizer)
        assert mini_step == 0 and gradient_step == update + 1, (mini_step, gradient_step, update)
        update = gradient_step
        append_trace(
            trace,
            {"update": update, "step": gradient_step, "lr": learning_rate, "attempt": attempt},
        )
        if update % args.save_steps == 0 or update == args.max_steps:
            final = checkpoints / f"step_{update:06d}"
            checkpoints.mkdir(parents=True, exist_ok=True)
            checkpointer.save(final.resolve(), checkpoint_target(model, optimizer))
            checkpointer.wait_until_finished()
        time.sleep(args.seconds_per_update)

    inputs, targets = batch(args.seed, -1)
    validation_loss = float(jnp.mean((model(inputs) - targets) ** 2))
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
