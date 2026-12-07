#!/usr/bin/env python3
"""Reference trainer: torchtitan's own ``Trainer`` on a two-layer Llama 3 debug model and synthetic tokens.

The loop, the AdamW optimizer, the warmup-then-linear-decay ``LambdaLR`` schedule, the gradient
accumulation over two micro-batches (derived from token counts), the validation pass, the
dataloader and the checkpoints are torchtitan's own, built from its config objects. The extension
points are the ones torchtitan's components are made for: a ``Configurable`` data source that
generates token rows from the seed and the row index, a tokenizer that the token rows never call,
a ``Trainer`` subclass whose ``train_step`` appends one trace row per optimizer update and paces
the loop, and a ``MetricsProcessor`` subclass that keeps the validation loss it is handed.

A start that finds a checkpoint in the trial directory resumes from it through torchtitan's own
path (``Trainer.train`` loads the newest ``step-N`` holding a ``.metadata`` file), so a rerun of an
interrupted trial continues. A rerun restored at the last step trains nothing and torchtitan
validates only inside the loop, so the script then runs the trainer's own validator once on the
restored weights. torchtitan's training engine selects an accelerator and has no CPU
path, so this trainer runs on the one GPU PhaseSweep leases it, as a single process whose rank
variables come from the experiment's ``env``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig, TextSequence
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.optim import Optim
from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optim.optimizer import AdamW, OptimizersContainer
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.components.validator import Validator
from torchtitan.config import Configurable
from torchtitan.config.configs import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.llama3 import build_model_config
from torchtitan.observability.logging import init_logger
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from phasesweep.reporting import report_objective

SEQ_LEN = 32
GRAD_ACCUM_STEPS = 2
#: The debug flavor's vocabulary; the synthetic rows count upward modulo it.
VOCAB = 2048
#: The debug flavor has six layers; two keep the model and its checkpoints small.
N_LAYERS = 2
VALIDATION_ROWS = 8


class TokenRows(Configurable):
    """Next-token rows with learnable structure, each generated from the seed and its index."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        """Where the rows come from.

        :param int seed: The run's seed.
        :param int size: Number of rows; the training loader repeats them.
        :param int offset: First row index; validation rows start after the training rows.
        """

        seed: int
        size: int
        offset: int = 0

    def __init__(self, config: Config) -> None:
        self.config = config

    def __len__(self) -> int:
        """Return the number of rows."""
        return self.config.size

    def __getitem__(self, index: int) -> TextSequence:
        """Return row ``index``: a start token counting upward modulo the vocabulary, plus noise.

        :param int index: Position in this source.
        :return TextSequence: Input ids and their next-token labels.
        """
        rng = np.random.default_rng([self.config.seed, self.config.offset + index])
        ids = (int(rng.integers(VOCAB)) + np.arange(SEQ_LEN + 1)) % VOCAB
        noisy = rng.random(SEQ_LEN + 1) < 0.1
        ids = np.where(noisy, rng.integers(VOCAB, size=SEQ_LEN + 1), ids).astype(np.int64)
        return TextSequence(input_ids=ids[:-1], labels=ids[1:])


class IntegerTokenizer(BaseTokenizer):
    """The tokenizer ``Trainer`` builds unconditionally; token rows need no text encoding."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        """No fields: the vocabulary is the debug flavor's."""

    def __init__(self, config: Config, *, tokenizer_path: str) -> None:
        super().__init__()

    def encode(self, text: str, *args, **kwargs) -> list[int]:
        """Read whitespace-separated integer token ids.

        :param str text: Token ids written as integers.
        :return list[int]: The ids.
        """
        return [int(token) for token in text.split()]

    def decode(self, ids: list[int], *args, **kwargs) -> str:
        """Write token ids as whitespace-separated integers.

        :param list[int] ids: Token ids.
        :return str: The ids as text.
        """
        return " ".join(str(token) for token in ids)

    def get_vocab_size(self) -> int:
        """Return the debug flavor's vocabulary size."""
        return VOCAB


class ValidationLossKeeper(MetricsProcessor):
    """torchtitan's metrics processor, keeping the last validation loss for the objective."""

    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        """No fields beyond torchtitan's."""

    validation_loss: float | None = None

    def log_validation(
        self, loss: float, step: int, extra_metrics: dict[str, object] | None = None
    ) -> None:
        """Keep ``loss``, then log it as torchtitan does.

        :param float loss: Mean validation loss per token.
        :param int step: Optimizer updates completed.
        :param dict[str, object] | None extra_metrics: Further metrics to log.
        """
        self.validation_loss = loss
        super().log_validation(loss, step, extra_metrics)


class TracingTrainer(Trainer):
    """torchtitan's ``Trainer`` with one trace row per optimizer update and a paced loop."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        """Where the trace goes and how long each update sleeps.

        :param str trace_path: ``trace.jsonl`` in the trial directory.
        :param str attempt: ``PHASESWEEP_ATTEMPT_ID``.
        :param float seconds_per_update: Sleep after each optimizer update.
        """

        trace_path: str
        attempt: str
        seconds_per_update: float = 0.0

    config: Config
    updates: int | None = None

    def train_step(self, data_iterator: Iterator[TrainingMicrobatch]) -> None:
        """Run torchtitan's step, then append the update's row before ``train`` checkpoints it.

        :param Iterator[TrainingMicrobatch] data_iterator: torchtitan's micro-batch stream.
        """
        if self.updates is None:
            # The step a resumed run was restored to; train() loaded it before the first step.
            self.updates = self.engine.num_completed_steps
        optimizer = self.engine.optim.optimizers.optimizers[0]
        # The scheduler advances inside the step, after the optimizer update.
        lr = float(optimizer.param_groups[0]["lr"])
        super().train_step(data_iterator)
        self.updates += 1
        row = {
            "update": self.updates,
            "step": self.engine.num_completed_steps,
            "lr": lr,
            "attempt": self.config.attempt,
        }
        with Path(self.config.trace_path).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        time.sleep(self.config.seconds_per_update)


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


def build_config(args: argparse.Namespace, trial_dir: Path) -> TracingTrainer.Config:
    """Map the flags onto torchtitan's config objects.

    :param argparse.Namespace args: The run's flags.
    :param Path trial_dir: The trial directory, torchtitan's dump folder.
    :return TracingTrainer.Config: The trainer's config.
    """
    model = build_model_config(
        "debugmodel", parallelism=ParallelismConfig(), seq_len=SEQ_LEN, attn_backend="flex"
    )
    # Fewer layers through the config's own fields; no locally compiled regions, so only
    # FlexAttention, which torchtitan always compiles, is compiled.
    model = dataclasses.replace(model, layers=model.layers[:N_LAYERS], local_compile_regions=[])
    rows = args.max_steps * GRAD_ACCUM_STEPS
    return TracingTrainer.Config(
        model=model,
        hf_assets_path=str(trial_dir),
        tokenizer=IntegerTokenizer.Config(),
        dataloader=GrainDataLoader.Config(
            dataset=SingleDatasetConfig(source=TokenRows.Config(seed=args.seed, size=rows)),
            seed=args.seed,
        ),
        validator=Validator.Config(
            freq=args.max_steps,
            dataloader=GrainDataLoader.Config(
                dataset=SingleDatasetConfig(
                    source=TokenRows.Config(seed=args.seed, size=VALIDATION_ROWS, offset=rows)
                ),
                shuffle=False,
            ),
        ),
        metrics=ValidationLossKeeper.Config(),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=SEQ_LEN,
            num_tokens_per_train_step=GRAD_ACCUM_STEPS * SEQ_LEN,
            max_context_length=SEQ_LEN,
            steps=args.max_steps,
            disable_cuda_graphs=True,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=".*", lr=args.learning_rate)]
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=round(args.warmup_ratio * args.max_steps)
            ),
        ),
        loss=CrossEntropyLoss.Config(),
        checkpointer=CheckpointManager.Config(
            folder="checkpoints",
            interval=args.save_steps,
            # A model-only final save still carries .metadata, so a rerun would pick it and
            # find no optimizer state; keep the last checkpoint resumable like the others.
            last_save_model_only=False,
            keep_latest_k=2,
        ),
        debug=DebugConfig(seed=args.seed),
        dump_folder=str(trial_dir),
        trace_path=str(trial_dir / "trace.jsonl"),
        attempt=os.environ["PHASESWEEP_ATTEMPT_ID"],
        seconds_per_update=args.seconds_per_update,
    )


def main() -> int:
    """Train with torchtitan's ``Trainer``, checkpointing as it goes, then report the validation loss.

    :return int: Exit status.
    """
    args = parse_args()
    trial_dir = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
    # As torchtitan's own entry point does, so its checkpoint and step messages reach the trial log.
    init_logger()
    trainer = build_config(args, trial_dir).build()
    metrics = trainer.metrics_processor
    if not isinstance(metrics, ValidationLossKeeper):
        raise TypeError(f"torchtitan built {type(metrics).__name__} instead of the metrics keeper")
    try:
        trainer.train()
        if metrics.validation_loss is None:
            # torchtitan saves the final checkpoint before its final validation, so a rerun of a
            # trial stopped in between restores the last step, trains nothing and never validates.
            trainer.validator.validate(
                trainer.engine.model_parts, trainer.engine.num_completed_steps
            )
    finally:
        trainer.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if metrics.validation_loss is None:
        raise RuntimeError("torchtitan ran no validation pass")
    report_objective(
        metrics.validation_loss,
        name="loss",
        split="validation",
        policy="final",
        checkpoint=f"step-{args.max_steps}",
        step=args.max_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
