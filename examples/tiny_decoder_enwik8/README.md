# Tiny Decoder Enwik8 example

This example tunes learning rate, weight decay, then gradient clipping for a fixed-size Enwik8 decoder. [`run_trial.py`](run_trial.py) trains the [pinned upstream model](upstream/) with each trial's configuration, reloads `final.pt`, and reports its validation loss.

## Setup

Run the commands below from the PhaseSweep repository root. [Install PhaseSweep](../../README.md#install-and-try-it), then prepare the pinned trainer.

```bash
git submodule update --init examples/tiny_decoder_enwik8/upstream
pip install -e examples/tiny_decoder_enwik8/upstream
```

The editable install pairs `decoder_pytorch` with the pinned `train.py`. The trainer runs from `upstream/`, where `data_path` resolves to the bundled [dataset](https://github.com/pszemraj/decoder-pytorch-template/blob/9c90a551ae79061f0ed797e035462539c8a08403/data/README.md) at `data/enwik8.gz`.

For MCP runs, install the [MCP extra](../../docs/mcp_setup.md#1-install-the-mcp-extra) as well.

See the pinned trainer's [requirements](https://github.com/pszemraj/decoder-pytorch-template/blob/9c90a551ae79061f0ed797e035462539c8a08403/README.md#requirements) and [device and precision support](https://github.com/pszemraj/decoder-pytorch-template/blob/9c90a551ae79061f0ed797e035462539c8a08403/README.md#device-selection--precision) before extending this example. Make trainer changes upstream, then update the submodule pointer here.

If you copy a config elsewhere, set [`execution.cwd`](../../docs/config.md#trainer-contract) to the repository root so the command can find `run_trial.py`. See [GPU isolation](../../docs/runtime.md#gpu-isolation) for device discovery.

## CLI smoke sweep

[`gpu_smoke.yaml`](gpu_smoke.yaml) runs two learning rates for ten batches each on one discovered GPU. Each trial writes its checkpoint under `{trial_dir}/trainer`. The smoke uses in-memory storage, so each invocation runs both trials. Artifacts remain under `/tmp/phasesweep-tiny-decoder-enwik8-gpu-smoke`.

```bash
phasesweep validate examples/tiny_decoder_enwik8/gpu_smoke.yaml
phasesweep run examples/tiny_decoder_enwik8/gpu_smoke.yaml
phasesweep show-winners examples/tiny_decoder_enwik8/gpu_smoke.yaml
```

The smoke requires final evaluation on CUDA or MPS. The recorded device type in `result.json` distinguishes them.

## Full CLI sweep

On a fresh study, the dry run for [`experiment.yaml`](experiment.yaml) should say `would launch 7 trials across 3 phases`. Each phase has a target of three results. The learning-rate phase launches all three trials. Weight decay and gradient clipping each include the value their parent ran at, `weight_decay: 0.0` and `grad_clip_norm: 1.0` respectively, so each [reuses its parent's result](../../docs/runtime.md#reuse-the-parents-result) and launches two more. Each launch trains for 1,000 batches. The full sweep accepts CPU results.

```bash
phasesweep validate examples/tiny_decoder_enwik8/experiment.yaml
phasesweep run examples/tiny_decoder_enwik8/experiment.yaml --dry-run
phasesweep run examples/tiny_decoder_enwik8/experiment.yaml
phasesweep show-winners examples/tiny_decoder_enwik8/experiment.yaml
```

The journal is `examples/tiny_decoder_enwik8/runs/phases.journal`. Trial directories and [attempt logs](../../docs/runtime.md#output-layout) are under `examples/tiny_decoder_enwik8/runs/trials/tiny_decoder_enwik8_hparams/` beside the journal.

The example sweeps only supported trainer controls. The upstream template does not expose warmup ratio or grouped-query attention, and its SwiGLU feedforward rounds hidden width to a multiple of 256. At `dim: 128`, `ffn_dim_multiplier` values up to 2.0 therefore build the same 256-wide feedforward layer.

In the full sweep, training logs validation after updates labelled 0, 100, ..., 900. The [objective](../../docs/config.md#reporting-an-objective) comes from a separate evaluation of the step-1000 checkpoint with the same validation settings.

## Learning rates over seeds

[`repeats.yaml`](repeats.yaml) compares three learning rates over seeds 7, 17 and 27. See [when to use repeats](../../docs/config.md#noisy-objectives-and-small-budgets).

```bash
phasesweep validate examples/tiny_decoder_enwik8/repeats.yaml
phasesweep run examples/tiny_decoder_enwik8/repeats.yaml --dry-run
phasesweep run examples/tiny_decoder_enwik8/repeats.yaml
phasesweep status examples/tiny_decoder_enwik8/repeats.yaml --trials
phasesweep show-winners examples/tiny_decoder_enwik8/repeats.yaml
phasesweep run examples/tiny_decoder_enwik8/repeats.yaml
```

The nine trials run sequentially on CUDA device `0`, with 80 optimizer updates, batch size 4, and sequence length 128 each. Each learning rate is ranked by its mean step-80 loss over three seeds, using eight validation batches per checkpoint. Read the per-seed scores, means, and sample standard deviations with [`status --trials`](../../docs/runtime.md#repeat-groups).

The last command replays the finished study under `/tmp/phasesweep-tiny-decoder-enwik8-repeats` without further training. See [continuation](../../docs/runtime.md#timeouts-cleanup-and-continuation) for interruption recovery, failure aborts and retry budgets.

## Continue one checkpoint

> [!NOTE]
> PhaseSweep can [reuse the trial directory on a rerun](../../docs/runtime.md#interrupted-trials-rerun). This example's `run_trial.py` starts training from scratch each time. Use the command below to continue a saved checkpoint.

Choose a seed from `repeats.members` in [`show-winners`](../../docs/runtime.md#read-winners). Use the path to `trainer/final.pt` inside that member's `trial_dir` below. The upstream trainer's `--resume` counts `num_batches` as additional optimizer updates. Starting from step 80, set it to 5 to finish at step 85. Setting it to 85 would finish at step 165.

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

The continued checkpoint is `/tmp/phasesweep-decoder-continued/trainer/final.pt`. This standalone continuation restores model and optimizer state. The pinned trainer does not restore RNG or data-loader state, so it does not reproduce an uninterrupted stochastic trajectory. It leaves the sweep's saved validation scores intact.

## Native MLflow GPU smoke

The [MLflow smoke configuration](mlflow_gpu_smoke.yaml) uses the same two learning rates, model, and ten-batch budget as the [CLI smoke](#cli-smoke-sweep). It runs one trial at a time on CUDA device `0`. [Install MLflow and start the local tracking server](../../docs/mlflow.md#run-the-cpu-example-locally). In another terminal at the PhaseSweep repo root, provision the GPU smoke's experiment and run the sweep:

```bash
python -c 'from mlflow import MlflowClient; c = MlflowClient(tracking_uri="http://127.0.0.1:5000"); c.get_experiment_by_name("phasesweep-tiny-decoder") or c.create_experiment("phasesweep-tiny-decoder")'
phasesweep validate examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
phasesweep run examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
phasesweep show-winners examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
phasesweep status examples/tiny_decoder_enwik8/mlflow_gpu_smoke.yaml
```

`run_trial.py --mlflow` logs the checkpoint loss as `val_loss` at step 10, along with trainer parameters and evaluation tags. The sweep reads the objective from MLflow and requires `runtime/cuda=1` for a trial to win.

The smoke uses [managed run ownership](../../docs/mlflow.md#choose-run-ownership). To exercise trainer ownership, copy the config, set `mlflow.run_mode: trainer`, and choose a fresh local `experiment` and `workdir`. You can keep the existing remote `mlflow.experiment_name`. Open `http://127.0.0.1:5000` to inspect the native metrics and `phasesweep.*` results.

With `storage: auto`, running this smoke again [reuses completed trials](../../docs/runtime.md#timeouts-cleanup-and-continuation). To change servers, [configure the source experiment](../../docs/mlflow.md#configure-the-source-experiment).

## MCP smoke

To run the two-trial smoke through MCP, give it [persistent storage](../../docs/mcp.md#the-catalog) and a scratch directory.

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

Enable `allow.launch` on the generated catalog entry. Set `visible_params: all` if the agent should report the winning learning rate. [Check the catalog](../../docs/mcp_setup.md#2-create-and-review-the-catalog), [connect your client](../../docs/mcp_setup.md#3-configure-your-client), authorize the smoke and [check its status](../../docs/mcp.md#reading-status-responses). For two fresh trials, choose a new experiment name and scratch directory.

## MCP full sweep

Run the full sweep through [`catalog.yaml`](catalog.yaml), which registers [`mcp_experiment.yaml`](mcp_experiment.yaml) with the PhaseSweep repo root as its runner `cwd`:

```bash
phasesweep mcp check --catalog examples/tiny_decoder_enwik8/catalog.yaml
```

[Connect and verify your client](../../docs/mcp_setup.md#3-configure-your-client) with the catalog's absolute path.

The full MCP example keeps its artifacts, journal, and server state under `/tmp/phasesweep-mcp-tiny-decoder-enwik8`. Reuse that directory to resume. If the server refuses an existing state directory, follow the [state-format instructions](../../docs/mcp.md#fresh-mcp-state).
