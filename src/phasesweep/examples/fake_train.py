"""Toy training script behind the ``phasesweep-fake-train`` console script that the packaged templates and examples run.

The loss is a deterministic formula of the hyperparameters. An optional integer ``seed`` (top-level ``seed`` in the config YAML, or a ``seed=N`` / ``--seed=N`` token) adds Gaussian noise of scale ``SEED_NOISE_SCALE``, drawn from that seed and the trial's hyperparameters.
One seed gives different configurations different noise, so neighboring learning rates scatter around the trend as in a noisy objective; without a seed there is none.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import yaml

from phasesweep import report_objective
from phasesweep.runtime.json import JsonValue

#: Standard deviation of the loss noise a ``seed`` adds, comparable to the loss gap between
#: neighboring learning rates.
SEED_NOISE_SCALE = 0.02


def _parse_kv(tokens: list[str]) -> dict[str, int | float]:
    """Parse the toy trainer's supported argparse/Hydra override tokens.

    :param list[str] tokens: Remaining ``key=value`` or ``--key=value`` tokens.
    :raises ValueError: A token or key is unsupported by this trainer.
    :return dict[str, int | float]: Parsed numeric values keyed by trainer config path.
    """
    integer_keys = {"n_layers", "model.n_layers", "seed"}
    float_keys = {
        "lr",
        "optimizer.lr",
        "weight_decay",
        "optimizer.weight_decay",
        "dropout",
        "model.dropout",
    }
    overrides: dict[str, int | float] = {}
    for raw_token in tokens:
        token = raw_token[2:] if raw_token.startswith("--") else raw_token
        if "=" not in token:
            raise ValueError(f"Unsupported trainer argument {raw_token!r}; expected key=value.")
        key, raw_value = token.split("=", 1)
        if key not in integer_keys | float_keys:
            raise ValueError(f"Unsupported fake-trainer override {key!r}.")
        try:
            value = int(raw_value) if key in integer_keys else float(raw_value)
        except ValueError as exc:
            raise ValueError(
                f"Fake-trainer override {key!r} must be numeric, got {raw_value!r}."
            ) from exc
        overrides[key] = value
    return overrides


def _lookup(
    config: JsonValue, overrides: dict[str, int | float], key: str
) -> int | float | str | None:
    """Find one setting: a dotted or short override, then the config file.

    :param JsonValue config: Parsed trainer config YAML, empty without ``--config``.
    :param dict[str, int | float] overrides: Parsed command-line overrides.
    :param str key: Dotted config path, such as ``optimizer.lr``; its last segment is the short name.
    :raises ValueError: The config holds a non-numeric value at ``key``.
    :return int | float | str | None: The value as written, or None when neither sets it.
    """
    for name in (key, key.rsplit(".", 1)[-1]):
        if name in overrides:
            return overrides[name]
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"Trainer config value {key}={value!r} must be a number.")
    return value


def _setting(
    config: JsonValue, overrides: dict[str, int | float], key: str, default: float
) -> float:
    """Read one setting as a float.

    :param JsonValue config: Parsed trainer config YAML, empty without ``--config``.
    :param dict[str, int | float] overrides: Parsed command-line overrides.
    :param str key: Dotted config path, such as ``optimizer.lr``.
    :param float default: Value when neither an override nor the config sets it.
    :raises ValueError: The config holds a non-numeric value at ``key``.
    :return float: The setting.
    """
    value = _lookup(config, overrides, key)
    return default if value is None else float(value)


def _integer_setting(
    config: JsonValue, overrides: dict[str, int | float], key: str, default: int
) -> int:
    """Read one setting as an exact integer, which a float cannot hold beyond ``2**53``.

    :param JsonValue config: Parsed trainer config YAML, empty without ``--config``.
    :param dict[str, int | float] overrides: Parsed command-line overrides.
    :param str key: Dotted config path, such as ``model.n_layers``.
    :param int default: Value when neither an override nor the config sets it.
    :raises ValueError: The config holds a non-numeric value at ``key``.
    :return int: The setting.
    """
    value = _lookup(config, overrides, key)
    return default if value is None else int(value)


def main() -> None:
    """Run the toy trainer end-to-end: parse args, compute metrics, write result.json."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        dest="config_path",
        help="Complete trainer YAML generated by PhaseSweep (primary interface).",
    )
    p.add_argument("--n_layers", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight_decay", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument(
        "--sleep",
        type=float,
        default=None,
        help="seconds to sleep before writing result (simulates a long trial; used by tests)",
    )
    args, remaining = p.parse_known_args()

    config: JsonValue = {}
    if args.config_path is not None:
        loaded: object = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Trainer config {args.config_path} must hold a mapping.")
        config = loaded

    overrides: dict[str, int | float] = {
        "n_layers": args.n_layers,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    overrides.update(_parse_kv(remaining))
    if args.sleep is not None:
        overrides["runtime.sleep"] = args.sleep
    sleep_seconds = _setting(config, overrides, "runtime.sleep", 0.0)
    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    n_layers = _integer_setting(config, overrides, "model.n_layers", 8)
    lr = _setting(config, overrides, "optimizer.lr", 3e-4)
    weight_decay = _setting(config, overrides, "optimizer.weight_decay", 0.05)
    dropout = _setting(config, overrides, "model.dropout", 0.1)

    loss = (
        0.05 * (n_layers - 8) ** 2
        + 0.5 * (math.log10(max(lr, 1e-12)) - math.log10(3e-4)) ** 2
        + 2.0 * (weight_decay - 0.05) ** 2
        + 1.5 * (dropout - 0.10) ** 2
        + 0.30
    )
    if "seed" in overrides or (isinstance(config, dict) and config.get("seed") is not None):
        seed = _integer_setting(config, overrides, "seed", 0)
        noise = random.Random(f"{seed}/{n_layers}/{lr!r}/{weight_decay!r}/{dropout!r}")
        loss += noise.gauss(0.0, SEED_NOISE_SCALE)

    param_bytes = n_layers * 1_100_000

    report_objective(
        loss,
        name="eval_loss",
        split="validation",
        policy="synthetic",
        checkpoint="toy_formula",
        step=100,
        extra={
            "param_bytes": param_bytes,
            "config": {
                "n_layers": n_layers,
                "lr": lr,
                "weight_decay": weight_decay,
                "dropout": dropout,
            },
        },
    )

    print(f"step=100 eval_loss={loss:.6f}")
    print(f"final param_bytes={param_bytes}")


if __name__ == "__main__":
    main()
