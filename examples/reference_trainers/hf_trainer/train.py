#!/usr/bin/env python3
"""Reference trainer: the Hugging Face ``Trainer`` on a tiny random-init GPT-2 and synthetic tokens.

The loop, the cosine schedule with linear warmup, the gradient accumulation over two micro-batches
and the checkpoints are the library's own. A callback appends one trace row per optimizer update,
reading ``state.global_step`` and the optimizer's learning rate from the Trainer. A start that finds
a checkpoint in the trial directory resumes from it through ``trainer.train(resume_from_checkpoint=...)``,
so a rerun of an interrupted trial continues. With ``--report_to=mlflow`` the Trainer's own MLflow
callback logs the losses into the run PhaseSweep supplies, and ``--eval_steps`` adds evaluations
during training.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from phasesweep.reporting import report_objective

GRAD_ACCUM_STEPS = 2
MICRO_BATCH = 8
SEQ_LEN = 16
VOCAB = 64
VALIDATION_EXAMPLES = 64


class SyntheticTokens(Dataset[dict[str, torch.Tensor]]):
    """Token sequences with learnable structure, each generated from the seed and its index."""

    def __init__(self, seed: int, size: int, offset: int = 0) -> None:
        """Fix the example count and the index range.

        :param int seed: The run's seed.
        :param int size: Number of examples.
        :param int offset: First example index, so a validation set never repeats a training example.
        """
        self.seed = seed
        self.size = size
        self.offset = offset

    def __len__(self) -> int:
        """Return the number of examples."""
        return self.size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return example ``index``: a start token counting upward modulo the vocabulary, plus noise.

        :param int index: Position in this dataset.
        :return dict[str, torch.Tensor]: ``input_ids`` and ``labels``.
        """
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + self.offset + index)
        start = int(torch.randint(VOCAB, (1,), generator=generator))
        ids = (start + torch.arange(SEQ_LEN)) % VOCAB
        noisy = torch.rand(SEQ_LEN, generator=generator) < 0.1
        ids = torch.where(noisy, torch.randint(VOCAB, (SEQ_LEN,), generator=generator), ids)
        return {"input_ids": ids, "labels": ids.clone()}


class TraceCallback(TrainerCallback):
    """Append one trace row per optimizer update and pace the loop."""

    def __init__(self, trace: Path, attempt: str, seconds_per_update: float) -> None:
        """Remember where to write and how long to sleep.

        :param Path trace: ``trace.jsonl`` in the trial directory.
        :param str attempt: ``PHASESWEEP_ATTEMPT_ID``.
        :param float seconds_per_update: Sleep after each optimizer update.
        """
        self.trace = trace
        self.attempt = attempt
        self.seconds_per_update = seconds_per_update
        self.updates = 0
        self.lr = 0.0

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Start the update count at the step a resumed run was restored to."""
        self.updates = state.global_step

    def on_optimizer_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        optimizer: torch.optim.Optimizer,
        **kwargs: object,
    ) -> None:
        """Read the learning rate the optimizer just stepped with, before the scheduler advances."""
        self.lr = optimizer.param_groups[0]["lr"]

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Write the update's row; the Trainer saves its checkpoint after this callback returns."""
        self.updates += 1
        row = {
            "update": self.updates,
            "step": state.global_step,
            "lr": self.lr,
            "attempt": self.attempt,
        }
        with self.trace.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        time.sleep(self.seconds_per_update)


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
    parser.add_argument("--report_to", choices=("none", "mlflow"), default="none")
    parser.add_argument("--eval_steps", type=int, default=0, help="0 evaluates only after training")
    return parser.parse_args()


def latest_complete_checkpoint(directory: Path) -> Path | None:
    """Return the newest checkpoint directory with a readable ``trainer_state.json``.

    The Trainer writes the state last and in place. A stop during the save can leave the state
    file absent or incomplete.

    :param Path directory: The Trainer's ``output_dir``.
    :return Path | None: The checkpoint with the highest step, or None.
    """
    for state in sorted(
        directory.glob(f"{PREFIX_CHECKPOINT_DIR}-*/trainer_state.json"),
        key=lambda path: int(path.parent.name.rsplit("-", 1)[1]),
        reverse=True,
    ):
        try:
            TrainerState.load_from_json(str(state))
        except json.JSONDecodeError:
            continue
        return state.parent
    return None


def main() -> int:
    """Train, logging to MLflow through the Trainer's own callback when ``--report_to=mlflow``.

    The callback ends a run it started itself when training ends, which would leave the final
    evaluation outside it, so the run PhaseSweep supplies in ``MLFLOW_RUN_ID`` is opened here
    first and the callback logs into it (docs/mlflow.md, "Choose run ownership").

    :return int: Exit status.
    """
    args = parse_args()
    if args.report_to == "mlflow":
        import mlflow

        with mlflow.start_run():
            return train(args)
    return train(args)


def train(args: argparse.Namespace) -> int:
    """Train with the Trainer, checkpointing as it goes, then evaluate on the validation set.

    The validation loss goes out through ``report_objective`` unless MLflow records it as
    ``eval_loss``, at the Trainer's ``global_step``.

    :param argparse.Namespace args: The parsed flags.
    :return int: Exit status.
    """
    trial_dir = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
    checkpoints = trial_dir / "checkpoints"
    # One thread: the model is tiny, and a fixed thread count keeps CPU reductions in one order.
    torch.set_num_threads(1)
    set_seed(args.seed)

    config = GPT2Config(
        vocab_size=VOCAB, n_positions=SEQ_LEN, n_embd=32, n_layer=2, n_head=2, use_cache=False
    )
    model = GPT2LMHeadModel(config)
    validation = SyntheticTokens(args.seed, VALIDATION_EXAMPLES, offset=-VALIDATION_EXAMPLES)
    # In-loop evaluations log the training loss and the validation loss at the same steps.
    cadence = "steps" if args.eval_steps else "no"
    training_args = TrainingArguments(
        output_dir=str(checkpoints),
        max_steps=args.max_steps,
        per_device_train_batch_size=MICRO_BATCH,
        per_device_eval_batch_size=MICRO_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_ratio,
        save_strategy="steps",
        save_steps=args.save_steps,
        use_cpu=True,
        seed=args.seed,
        report_to=args.report_to,
        eval_strategy=cadence,
        logging_strategy=cadence,
        eval_steps=args.eval_steps or None,
        logging_steps=args.eval_steps or 500,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=SyntheticTokens(args.seed, args.max_steps * GRAD_ACCUM_STEPS * MICRO_BATCH),
        eval_dataset=validation,
        callbacks=[
            TraceCallback(
                trial_dir / "trace.jsonl",
                os.environ["PHASESWEEP_ATTEMPT_ID"],
                args.seconds_per_update,
            )
        ],
    )
    resume = latest_complete_checkpoint(checkpoints) if checkpoints.is_dir() else None
    if resume is not None:
        print(f"resuming from {resume.name}", flush=True)
    trainer.train(resume_from_checkpoint=None if resume is None else str(resume))

    metrics = trainer.evaluate()
    if args.report_to == "mlflow":
        return 0
    report_objective(
        float(metrics["eval_loss"]),
        name="loss",
        split="validation",
        policy="final",
        checkpoint=f"{PREFIX_CHECKPOINT_DIR}-{args.max_steps}",
        step=args.max_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
