#!/usr/bin/env python3
"""Run the decoder trainer and publish a final-checkpoint objective."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import math
import os
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import yaml

from phasesweep import report_objective

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE_ROOT = Path(__file__).resolve().parent / "upstream"


def _resolve_repo_path(path: str | Path) -> Path:
    """Resolve a possibly repo-relative path."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (REPO_ROOT / candidate).resolve()


def _read_yaml_mapping(path: Path) -> tuple[dict[str, object], str]:
    """Read a complete trainer YAML and hash the exact PhaseSweep bytes."""
    raw = path.read_bytes()
    data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data, hashlib.sha256(raw).hexdigest()


def _load_trainer(train_py: Path) -> ModuleType:
    """Load the pinned trainer module, which imports ``decoder_pytorch`` from the environment.

    :param Path train_py: Validated path to the checkout's trainer script.
    :raises ImportError: The script cannot be loaded as a module.
    :return ModuleType: Loaded trainer module.
    """
    spec = importlib.util.spec_from_file_location("_phasesweep_decoder_trainer", train_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load decoder trainer from {train_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _train(trainer: ModuleType, template_root: Path, config_path: Path) -> None:
    """Train in this process, as ``train.py --config`` would from the checkout.

    The trainer opens its relative ``data_path`` and ``run_dir`` against the working directory,
    so it runs with the checkout as that directory.

    :param ModuleType trainer: Loaded trainer module.
    :param Path template_root: Checkout directory the trainer's relative paths resolve against.
    :param Path config_path: Complete per-trial trainer YAML.
    """
    with contextlib.chdir(template_root):
        trainer.train(str(config_path))


def _evaluate_final_checkpoint(
    trainer: ModuleType, template_root: Path, trainer_run_dir: Path
) -> dict[str, object]:
    """Evaluate the saved final checkpoint with the trainer's validation semantics.

    :param ModuleType trainer: Loaded trainer module, whose data utilities the evaluation reuses.
    :param Path template_root: Checkout directory a relative ``data_path`` resolves against.
    :param Path trainer_run_dir: Directory containing the saved final checkpoint.
    :return dict[str, object]: Final-checkpoint metric and evaluation metadata.
    """
    torch = trainer.torch
    checkpoint_path = trainer_run_dir / "final.pt"
    device, device_type, amp_dtype = trainer.get_optimal_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{checkpoint_path} is missing its trainer config")

    flash_attn = config.get("flash_attn")
    supports_flash_attn = device_type in ("cuda", "mps")
    if flash_attn is None:
        flash_attn = supports_flash_attn
    elif flash_attn and not supports_flash_attn:
        flash_attn = False

    model = trainer.Llama(
        num_tokens=config.get("num_tokens", 256),
        dim=config.get("dim", 512),
        depth=config.get("depth", 16),
        heads=config.get("heads", 8),
        dim_head=config.get("dim_head", 64),
        tied_embedding=config.get("tied_embedding", True),
        ffn_dim_multiplier=config.get("ffn_dim_multiplier"),
        flash_attn=bool(flash_attn),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    if config.get("seed") is not None:
        torch.manual_seed(config["seed"])
    data_path = Path(config["data_path"])
    if not data_path.is_absolute():
        data_path = template_root / data_path
    _, val_data = trainer.load_data(str(data_path))
    val_dataset = trainer.SequenceDataset(val_data, config["seq_len"])
    val_loader = trainer.cycle(
        trainer.DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)
    )

    use_autocast = bool(config.get("use_autocast", True))

    def autocast_context() -> contextlib.AbstractContextManager[None]:
        if use_autocast:
            autocast = torch.autocast(device_type=device_type, dtype=amp_dtype)
            if not isinstance(autocast, contextlib.AbstractContextManager):
                raise TypeError(f"torch.autocast returned {type(autocast).__name__}")
            return autocast
        return contextlib.nullcontext()

    val_loss_sum = 0.0
    val_tokens = 0
    for _ in range(config.get("val_batches", 50)):
        data = next(val_loader).to(device)
        inputs = data[:, :-1]
        targets = data[:, 1:]
        with torch.no_grad(), autocast_context():
            logits = model(inputs, return_loss=False)
            loss_unreduced = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            )
            val_loss_sum += loss_unreduced.sum().item()
            val_tokens += targets.numel()

    if val_tokens == 0:
        raise ValueError(
            f"{checkpoint_path} evaluated no validation tokens "
            f"(val_batches={config.get('val_batches', 50)}); "
            "the objective would not be computed from any data"
        )

    return {
        "checkpoint": checkpoint_path.name,
        "device_type": device_type,
        "policy": "final_checkpoint",
        "step": checkpoint.get("step"),
        "val_loss": val_loss_sum / val_tokens,
    }


class FinalEvaluation(NamedTuple):
    """The fields of a validated final evaluation that are logged or reported."""

    val_loss: float
    step: int
    device_type: str


def _validate_final_evaluation(
    config_sha256: str,
    metric_record: Mapping[str, object],
) -> FinalEvaluation:
    """Reject a final evaluation that is malformed or from another attempt's config.

    :param str config_sha256: Digest of the config this trainer ran with.
    :param Mapping[str, object] metric_record: Record from ``_evaluate_final_checkpoint``.
    :raises ValueError: If a field is missing or mistyped, or the config is another attempt's.
    :return FinalEvaluation: The record's typed fields.
    """
    val_loss = metric_record.get("val_loss")
    if (
        isinstance(val_loss, bool)
        or not isinstance(val_loss, int | float)
        or not math.isfinite(val_loss)
    ):
        raise ValueError(f"Final evaluation is missing finite numeric val_loss: {metric_record!r}")
    step = metric_record.get("step")
    if isinstance(step, bool) or not isinstance(step, int):
        raise ValueError(f"Final evaluation is missing its integer step: {metric_record!r}")
    if (
        metric_record.get("policy") != "final_checkpoint"
        or metric_record.get("checkpoint") != "final.pt"
    ):
        raise ValueError(f"Final evaluation has unexpected checkpoint metadata: {metric_record!r}")
    device_type = metric_record.get("device_type")
    if not isinstance(device_type, str) or not device_type:
        raise ValueError(f"Final evaluation is missing its device type: {metric_record!r}")

    expected_config_sha256 = os.environ.get("PHASESWEEP_OVERRIDES_SHA256")
    if not expected_config_sha256 or config_sha256 != expected_config_sha256:
        raise ValueError("Trainer config does not match this PhaseSweep attempt")
    return FinalEvaluation(float(val_loss), step, device_type)


def _write_result(evaluation: FinalEvaluation) -> None:
    """Write an attempt-scoped final-checkpoint result artifact.

    :param FinalEvaluation evaluation: Fields ``_validate_final_evaluation`` returned.
    """
    report_objective(
        evaluation.val_loss,
        name="val_loss",
        split="validation",
        policy="final_checkpoint",
        checkpoint="final.pt",
        step=evaluation.step,
        extra={
            "runtime": {
                "device_type": evaluation.device_type,
                "accelerated": evaluation.device_type in {"cuda", "mps"},
            }
        },
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--template-root",
        default=os.environ.get("DECODER_TEMPLATE_ROOT", str(DEFAULT_TEMPLATE_ROOT)),
        help="Path to a decoder-pytorch-template checkout.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help=(
            'Complete per-trial trainer YAML. Set run_dir: "{trial_dir}/trainer" in the sweep '
            "config so each trial keeps its checkpoints."
        ),
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Log the final-checkpoint metric natively to the configured MLflow run.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one complete trainer config, evaluate its checkpoint, and publish."""
    args = build_parser().parse_args(argv)

    template_root = _resolve_repo_path(args.template_root)
    train_py = template_root / "train.py"
    if not train_py.is_file():
        raise FileNotFoundError(
            f"decoder-pytorch-template checkout not found at {template_root}; expected {train_py}"
        )
    config_path = Path(args.config).resolve()
    config, config_sha256 = _read_yaml_mapping(config_path)
    configured_run_dir = config.get("run_dir")
    if not isinstance(configured_run_dir, str) or not configured_run_dir:
        raise ValueError(f"{config_path} must define a nonempty string run_dir")
    trainer_run_dir = Path(configured_run_dir)
    if not trainer_run_dir.is_absolute():
        trainer_run_dir = template_root / trainer_run_dir

    with contextlib.ExitStack() as stack:
        if args.mlflow:
            import mlflow

            from phasesweep.tracking import bind_mlflow_run

            run_id = os.environ.get("MLFLOW_RUN_ID")
            run = stack.enter_context(mlflow.start_run(run_id=run_id))
            if run_id is None:
                bind_mlflow_run(run.info.run_id)
            mlflow.log_params(config)

        trainer = _load_trainer(train_py)
        _train(trainer, template_root, config_path)
        metric_record = _evaluate_final_checkpoint(trainer, template_root, trainer_run_dir)
        evaluation = _validate_final_evaluation(config_sha256, metric_record)
        if args.mlflow:
            mlflow.log_metrics(
                {
                    "val_loss": evaluation.val_loss,
                    "runtime/cuda": float(evaluation.device_type == "cuda"),
                },
                step=evaluation.step,
            )
            mlflow.set_tags(
                {
                    "runtime.device_type": evaluation.device_type,
                    "evaluation.policy": metric_record["policy"],
                    "evaluation.checkpoint": metric_record["checkpoint"],
                    "evaluation.split": "validation",
                }
            )
        else:
            _write_result(evaluation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
