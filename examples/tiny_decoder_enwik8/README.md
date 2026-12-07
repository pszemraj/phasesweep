# Tiny Decoder Enwik8 example

This example tunes learning rate, weight decay, then gradient clipping for a fixed-size Enwik8 decoder. [`run_trial.py`](run_trial.py) trains the [pinned upstream model](upstream/) with each trial's configuration, reloads `final.pt`, and reports its validation loss.

## Setup

From the PhaseSweep repo root, [install PhaseSweep](../../README.md#install-and-try-it), then prepare the pinned trainer:

```bash
git submodule update --init examples/tiny_decoder_enwik8/upstream
pip install -e examples/tiny_decoder_enwik8/upstream
```

The submodule includes [the dataset](https://github.com/pszemraj/decoder-pytorch-template/blob/9c90a551ae79061f0ed797e035462539c8a08403/data/README.md) at `upstream/data/enwik8.gz`. Install the trainer from that checkout so the imported `decoder_pytorch` package matches its `train.py`. The trainer runs from `upstream/`, where its relative `data_path` resolves.

For MCP runs, install the [MCP extra](../../docs/mcp_setup.md#1-install-the-mcp-extra) as well.

See the pinned trainer's [requirements](https://github.com/pszemraj/decoder-pytorch-template/blob/9c90a551ae79061f0ed797e035462539c8a08403/README.md#requirements) and [device and precision support](https://github.com/pszemraj/decoder-pytorch-template/blob/9c90a551ae79061f0ed797e035462539c8a08403/README.md#device-selection--precision) before extending this example. Make trainer changes upstream, then update the submodule pointer here.

Run the commands below from the PhaseSweep repo root. If you copy a config elsewhere, set [`execution.cwd`](../../docs/config.md#trainer-contract) to the repo root so the command can find `run_trial.py`. For [GPU validation, dry runs and training](../../docs/runtime.md#gpu-isolation) on Linux, use a shell that can see the host GPUs.

## CLI smoke sweep

[`gpu_smoke.yaml`](gpu_smoke.yaml) runs two learning rates for ten batches each on one discovered GPU. Each trial writes its checkpoint under `{trial_dir}/trainer`. The smoke uses in-memory storage, so each invocation runs both trials. Artifacts remain under `/tmp/phasesweep-tiny-decoder-enwik8-gpu-smoke`.

```bash
phasesweep validate examples/tiny_decoder_enwik8/gpu_smoke.yaml
phasesweep run examples/tiny_decoder_enwik8/gpu_smoke.yaml
phasesweep show-winners examples/tiny_decoder_enwik8/gpu_smoke.yaml
```

The smoke requires final evaluation on CUDA or MPS. The recorded device type in `result.json` distinguishes them.

Use the full three-phase example only when you want the longer experiment:

```bash
phasesweep validate examples/tiny_decoder_enwik8/experiment.yaml
phasesweep run examples/tiny_decoder_enwik8/experiment.yaml --dry-run
phasesweep run examples/tiny_decoder_enwik8/experiment.yaml
phasesweep show-winners examples/tiny_decoder_enwik8/experiment.yaml
```

The full [`experiment.yaml`](experiment.yaml) runs three trials per phase, 1,000 batches each, and also accepts CPU results. Its journal is `examples/tiny_decoder_enwik8/runs/phases.journal`. Trial directories and [attempt logs](../../docs/runtime.md#output-layout) are under `runs/trials/tiny_decoder_enwik8_hparams/` beside the journal.

The example sweeps only supported trainer controls. The upstream template does not expose warmup ratio or grouped-query attention, and its SwiGLU feedforward rounds hidden width to a multiple of 256. At `dim: 128`, `ffn_dim_multiplier` values up to 2.0 therefore build the same 256-wide feedforward layer.

In the full sweep, training logs validation after updates labelled 0, 100, ..., 900. The [objective](../../docs/config.md#reporting-an-objective) comes from a separate evaluation of the step-1000 checkpoint with the same validation settings.

## Learning rates over seeds

The runnable [`repeats.yaml`](repeats.yaml) compares three learning rates over seeds 7, 17, and 27. See [when to use repeats](../../docs/config.md#noisy-objectives-and-small-budgets) for the trade-off between trying more values and repeating a few finalists.

```bash
phasesweep validate examples/tiny_decoder_enwik8/repeats.yaml
phasesweep run examples/tiny_decoder_enwik8/repeats.yaml --dry-run
phasesweep run examples/tiny_decoder_enwik8/repeats.yaml
phasesweep status examples/tiny_decoder_enwik8/repeats.yaml --trials
phasesweep show-winners examples/tiny_decoder_enwik8/repeats.yaml
phasesweep run examples/tiny_decoder_enwik8/repeats.yaml
```

The nine trials run sequentially on CUDA device `0`, with 80 optimizer updates, batch size 4, and sequence length 128 each. Each learning rate is ranked by its mean step-80 loss over three seeds, using eight validation batches per checkpoint. Read the per-seed scores, means, and sample standard deviations with [`status --trials`](../../docs/runtime.md#repeat-groups).

The last command replays a completed study without training again. Artifacts and the journal stay under `/tmp/phasesweep-tiny-decoder-enwik8-repeats`. See [continuation](../../docs/runtime.md#timeouts-cleanup-and-continuation) for interruption recovery, failure aborts and retry budgets.

## Continue one checkpoint

Replaying a finished sweep does not train its winner further. To continue one model, choose a member from `show-winners` and pass `trainer/final.pt` under that member's `trial_dir` to the upstream trainer's `--resume` option. The sweep's `run_trial.py` starts training from the supplied config on each attempt.

Run this from the PhaseSweep repository root, replacing the checkpoint path with the chosen member's file. The recipe reads the checkpoint's own trainer config and requests five additional optimizer updates. A step-80 checkpoint therefore finishes at step 85. The pinned trainer interprets `num_batches` as additional updates when resuming; setting it to 85 would instead finish at 165.

```bash
python - /absolute/path/to/selected-member/trainer/final.pt /tmp/phasesweep-decoder-continued <<'PY'
import subprocess
import sys
from pathlib import Path

import torch
import yaml

checkpoint = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
output.mkdir(parents=True, exist_ok=True)
config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"].copy()
config.update(num_batches=5, run_dir=str(output / "trainer"))
config_path = output / "trainer.yaml"
config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
upstream = Path("examples/tiny_decoder_enwik8/upstream").resolve()
subprocess.run(
    [sys.executable, str(upstream / "train.py"), "--config", str(config_path), "--resume", str(checkpoint)],
    cwd=upstream,
    check=True,
)
PY
```

The subprocess runs from the upstream checkout so the saved relative `data_path` still resolves. The continued checkpoint is `/tmp/phasesweep-decoder-continued/trainer/final.pt`. This standalone continuation restores model and optimizer state; the pinned trainer does not restore RNG or data-loader state, so it does not reproduce an uninterrupted stochastic trajectory. It leaves the sweep's saved validation scores intact.

## Native MLflow GPU smoke

The [MLflow smoke configuration](mlflow_gpu_smoke.yaml) uses the same two learning rates, model, and ten-batch budget as the [CLI smoke](#cli-smoke-sweep). It runs one trial at a time on CUDA device `0`. Complete the trainer setup above, then [install MLflow and start the local tracking server](../../docs/mlflow.md#run-the-cpu-example-locally). In another terminal at the PhaseSweep repo root, provision the GPU smoke's experiment and run the sweep:

```bash
python -c 'from mlflow import MlflowClient; c = MlflowClient(tracking_uri="http://127.0.0.1:5000"); c.get_experiment_by_name("phasesweep-tiny-decoder") or c.create_experiment("phasesweep-tiny-decoder")'
phasesweep validate examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
phasesweep run examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
phasesweep show-winners examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
phasesweep status examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
```

`run_trial.py --mlflow` logs the checkpoint loss as `val_loss` at step 10, along with trainer parameters and evaluation tags. The sweep reads the objective from MLflow and requires `runtime/cuda=1` for a trial to win.

The smoke uses [managed run ownership](../../docs/mlflow.md#choose-run-ownership). To exercise trainer ownership, copy the config, set `mlflow.run_mode: trainer`, and choose a fresh local `experiment` and `workdir`. You can keep the existing remote `mlflow.experiment_name`. Open `http://127.0.0.1:5000` to inspect the native metrics and `phasesweep.*` results.

The MLflow smoke uses persistent storage. Rerunning the same configuration reuses completed trials. To use another server, [configure its existing source experiment](../../docs/mlflow.md#configure-the-source-experiment).

## MCP smoke

To run the two-trial smoke through MCP, give it [persistent storage](../../docs/mcp.md#the-catalog) and a scratch directory. From the repo root:

```bash
mkdir -p /tmp/phasesweep-tiny-decoder-mcp-smoke
cp examples/tiny_decoder_enwik8/gpu_smoke.yaml /tmp/phasesweep-tiny-decoder-mcp-smoke/experiment.yaml
```

In that copy, replace or add these root keys, using your actual absolute repo path for `execution.cwd`. Keep its trainer configuration, metric, and two-trial phase unchanged:

```yaml
experiment: tiny_decoder_enwik8_mcp_smoke
storage: auto
workdir: /tmp/phasesweep-tiny-decoder-mcp-smoke/runs
provenance:
  trainer: "run-trial-v2+decoder-template@9c90a551"
  data: "enwik8-template-download"
execution:
  cwd: /absolute/path/to/phasesweep
```

```bash
phasesweep validate /tmp/phasesweep-tiny-decoder-mcp-smoke/experiment.yaml
phasesweep mcp init-catalog --from /tmp/phasesweep-tiny-decoder-mcp-smoke/experiment.yaml -o /tmp/phasesweep-tiny-decoder-mcp-smoke/catalog.yaml
```

Review the generated catalog, enable `allow.launch`, and set `visible_params: all` if the agent should report the winning learning rate. Follow the [MCP client setup](../../docs/mcp_setup.md), authorize the two-trial smoke, then use the [status response workflow](../../docs/mcp.md#reading-status-responses). A completed persistent smoke is reused on a later launch; choose a new experiment name and scratch directory when you want two fresh trials.

## MCP full sweep

Run the full sweep through [`catalog.yaml`](catalog.yaml), which registers [`mcp_experiment.yaml`](mcp_experiment.yaml) with the PhaseSweep repo root as its runner `cwd`:

```bash
phasesweep mcp check --catalog examples/tiny_decoder_enwik8/catalog.yaml
```

[Configure your MCP client](../../docs/mcp_setup.md#3-configure-your-client) with this catalog's absolute path and [verify the connection](../../docs/mcp_setup.md#4-verify-the-connection).

The full MCP example keeps its artifacts, journal, and server state under `/tmp/phasesweep-mcp-tiny-decoder-enwik8`. Reuse that directory to resume. If the server refuses an existing state directory, follow the [state-format instructions](../../docs/mcp.md#fresh-mcp-state).
