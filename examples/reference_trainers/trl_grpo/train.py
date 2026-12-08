#!/usr/bin/env python3
"""Reference trainer: TRL's ``GRPOTrainer`` on a tiny random-init GPT-2 and a synthetic word task.

Nothing is downloaded: the model is built from a config, the tokenizer from a word list, the
prompts from the seed, and the reward is a pure-Python function. ``GRPOTrainer`` generates
completions for ``steps_per_generation`` micro-batches at once and reuses them for
``steps_per_generation * num_iterations`` micro-steps, with two micro-batches accumulated per
optimizer update. Checkpoints are the library's own ``checkpoint-N`` directories; a start that finds
a complete one resumes through ``trainer.train(resume_from_checkpoint=...)``, unless that is the
final step, which is loaded and evaluated without training. The objective is the
negated mean reward of the library's own evaluation pass, so that lower is better.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from datasets import Dataset
from safetensors.torch import load_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from trl import GRPOConfig, GRPOTrainer

from phasesweep.reporting import report_objective

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
N_WORDS = 60
PROMPT_WORDS = 4
N_PROMPTS = 64
N_EVAL_PROMPTS = 8
GRAD_ACCUM_STEPS = 2
NUM_GENERATIONS = 2
STEPS_PER_GENERATION = GRAD_ACCUM_STEPS
NUM_ITERATIONS = 3
MAX_COMPLETION_LENGTH = 8


def parse_args() -> argparse.Namespace:
    """Read the flags PhaseSweep renders from ``trainer_config`` and the phase's overrides.

    :return argparse.Namespace: The parsed flags.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--max_steps", type=int, required=True)
    parser.add_argument("--save_steps", type=int, required=True)
    parser.add_argument("--warmup_steps", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds_per_update", type=float, default=0.0)
    return parser.parse_args()


def build_tokenizer() -> PreTrainedTokenizerFast:
    """Build a whitespace word-level tokenizer over ``w0 .. w59`` plus the special tokens.

    :return PreTrainedTokenizerFast: The tokenizer, padding on the left as generation needs.
    """
    words = [f"w{index}" for index in range(N_WORDS)]
    vocab = {token: index for index, token in enumerate([*SPECIAL_TOKENS, *words])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        padding_side="left",
        truncation_side="left",
    )


def build_model(tokenizer: PreTrainedTokenizerFast) -> GPT2LMHeadModel:
    """Build a 2-layer random-init GPT-2 for the tokenizer's vocabulary.

    :param PreTrainedTokenizerFast tokenizer: The tokenizer the model shares ids with.
    :return GPT2LMHeadModel: The model.
    """
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config)


def build_prompts(seed: int, count: int) -> Dataset:
    """Draw ``count`` prompts of random words from the seed.

    :param int seed: The run's seed.
    :param int count: Number of prompts.
    :return Dataset: A dataset with the ``prompt`` column the trainer reads.
    """
    rng = random.Random(seed)
    prompts = [
        " ".join(f"w{rng.randrange(N_WORDS)}" for _ in range(PROMPT_WORDS)) for _ in range(count)
    ]
    return Dataset.from_dict({"prompt": prompts})


@runtime_checkable
class HasParamGroups(Protocol):
    """What the callback reads from the optimizer the trainer hands it, wrapped or not."""

    param_groups: list[dict[str, object]]


class RewardCalls:
    """Reward: the number of even-numbered words in a completion, counting its own calls."""

    __name__ = "even_word_count"

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, completions: list[str], **_: object) -> list[float]:
        """Score each completion; ``GRPOTrainer`` calls this once per generation round.

        :param list[str] completions: Decoded completions, one per sampled sequence.
        :return list[float]: One reward per completion.
        """
        self.calls += 1
        return [
            float(sum(word[1:].isdigit() and int(word[1:]) % 2 == 0 for word in text.split()))
            for text in completions
        ]


class TraceUpdates(TrainerCallback):
    """Append one trace row per optimizer update and pace the loop."""

    def __init__(self, path: Path, attempt: str, seconds_per_update: float) -> None:
        self.path = path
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
        """Start counting from the updates a restored checkpoint already holds.

        :param TrainingArguments args: The trainer's arguments.
        :param TrainerState state: The trainer state, restored from the checkpoint on a resume.
        :param TrainerControl control: The trainer control.
        """
        self.updates = state.global_step

    def on_pre_optimizer_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Read the learning rate this update steps with, before the scheduler advances it.

        :param TrainingArguments args: The trainer's arguments.
        :param TrainerState state: The trainer state.
        :param TrainerControl control: The trainer control.
        :param object kwargs: The trainer's objects, among them ``optimizer``.
        :raises TypeError: If the optimizer has no param groups.
        """
        optimizer = kwargs["optimizer"]
        if not isinstance(optimizer, HasParamGroups):
            raise TypeError(f"the trainer passed {type(optimizer).__name__} as its optimizer")
        lr = optimizer.param_groups[0]["lr"]
        if not isinstance(lr, float):
            raise TypeError(f"the optimizer's learning rate is a {type(lr).__name__}, not a float")
        self.lr = lr

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Record the update, before the trainer saves a checkpoint for it.

        :param TrainingArguments args: The trainer's arguments.
        :param TrainerState state: The trainer state, with ``global_step`` already advanced.
        :param TrainerControl control: The trainer control.
        """
        self.updates += 1
        row = {
            "update": self.updates,
            "step": state.global_step,
            "lr": self.lr,
            "attempt": self.attempt,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        time.sleep(self.seconds_per_update)


def latest_complete_checkpoint(directory: Path) -> str | None:
    """Return the newest checkpoint with a readable ``trainer_state.json``.

    The Trainer writes the state last and in place. A stop during the save can leave the state
    file absent or incomplete.

    :param Path directory: The trainer's output directory.
    :return str | None: The checkpoint path, or None when there is none.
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
        return str(state.parent)
    return None


def main() -> int:
    """Train with ``GRPOTrainer``, checkpointing as it goes, then report the validation score.

    :return int: Exit status.
    """
    args = parse_args()
    trial_dir = Path(os.environ["PHASESWEEP_TRIAL_DIR"])
    checkpoints = trial_dir / "checkpoints"
    # One thread: the model is tiny, and a fixed thread count keeps CPU reductions in one order.
    torch.set_num_threads(1)

    tokenizer = build_tokenizer()
    torch.manual_seed(args.seed)
    model = build_model(tokenizer)
    reward = RewardCalls()
    tracer = TraceUpdates(
        trial_dir / "trace.jsonl", os.environ["PHASESWEEP_ATTEMPT_ID"], args.seconds_per_update
    )
    config = GRPOConfig(
        output_dir=str(checkpoints),
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        per_device_train_batch_size=NUM_GENERATIONS,
        per_device_eval_batch_size=NUM_GENERATIONS,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        num_generations=NUM_GENERATIONS,
        num_iterations=NUM_ITERATIONS,
        max_completion_length=MAX_COMPLETION_LENGTH,
        seed=args.seed,
        use_cpu=True,
        report_to="none",
        logging_steps=args.max_steps,
        disable_tqdm=True,
        gradient_checkpointing=False,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=config,
        train_dataset=build_prompts(args.seed, N_PROMPTS),
        eval_dataset=build_prompts(args.seed + 1, N_EVAL_PROMPTS),
        processing_class=tokenizer,
        callbacks=[tracer],
    )

    resume = latest_complete_checkpoint(checkpoints)
    if resume is not None:
        print(f"resuming from {Path(resume).name}", flush=True)
    if resume is not None and int(Path(resume).name.rsplit("-", 1)[1]) >= args.max_steps:
        # transformers stops at max_steps only once an update has finished, so training from the
        # final checkpoint would run one more update: load its weights and evaluate them instead.
        load_model(model, Path(resume) / "model.safetensors")
    else:
        trainer.train(resume_from_checkpoint=resume)
    print(f"generation rounds this attempt: {reward.calls}", flush=True)
    # Paced like the loop, so an interruption can land between the final checkpoint and the objective.
    time.sleep(args.seconds_per_update)

    metrics = trainer.evaluate()
    report_objective(
        -float(metrics["eval_reward"]),
        name="loss",
        split="validation",
        policy="final",
        checkpoint=f"{PREFIX_CHECKPOINT_DIR}-{args.max_steps}",
        step=args.max_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
