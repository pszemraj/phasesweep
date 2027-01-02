# Native MLflow tracking

PhaseSweep reads metrics that your trainer logs natively to MLflow, selects winners locally, and mirrors results to the same MLflow experiment. A sweep uses one tracking backend.

## Run the CPU example locally

Install the PhaseSweep client extra and MLflow for the local server.

```bash
pip install "phasesweep[mlflow]" "mlflow>=3.17,<4"
mkdir -p /tmp/phasesweep-mlflow-demo/artifacts
mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:////tmp/phasesweep-mlflow-demo/mlflow.db \
  --serve-artifacts \
  --artifacts-destination /tmp/phasesweep-mlflow-demo/artifacts
```

In another terminal, generate the packaged MLflow template, provision its experiment and run it. Its trainer ships with PhaseSweep, so no repository checkout is needed. If the server already has the experiment, reuse it.

```bash
phasesweep init --template mlflow
python -c 'from mlflow import MlflowClient; c = MlflowClient(tracking_uri="http://127.0.0.1:5000"); c.get_experiment_by_name("phasesweep-native") or c.create_experiment("phasesweep-native")'
phasesweep validate mlflow.yaml
phasesweep run mlflow.yaml
phasesweep show-winners mlflow.yaml
phasesweep status mlflow.yaml
```

To adapt the template, replace the command, `trainer_config`, and objective key. Replace or remove the demo `cost` constraint and `mlflow_required` gates. Remove both `gpu_policy: none` entries for [GPU leasing](runtime.md#gpu-isolation).

The packaged [trainer](../src/phasesweep/examples/mlflow_train.py) logs through the native MLflow API. Its three CPU trainer launches select `model.depth=2` with loss 9, then `optimizer.rate=3` with loss 0 at that depth. The two phases [share one of those runs](#shared-runs-and-winner-tags).

For real training on a GPU, see the [Tiny Decoder MLflow smoke](../examples/tiny_decoder_enwik8/README.md#native-mlflow-gpu-smoke).

## Configure the source experiment

```yaml
mlflow:
  tracking_uri: http://127.0.0.1:5000
  experiment_name: phasesweep-native  # or experiment_id: "1", exactly one
  run_mode: managed                  # managed | trainer
  poll_seconds: 2
  timeout_seconds: 120
metric:
  name: eval_loss
  goal: minimize
  extractor: {type: mlflow, metric_key: eval/loss, select: last}
```

The `mlflow` block requires an MLflow objective and one existing active experiment. Use an HTTP(S) tracking server or a [Databricks target](#databricks-status). Local constraints, gates and [report-only observations](config.md#report-only-observations) can accompany MLflow evidence. W&B readers and gates are incompatible with this block. Use `phasesweep explain mlflow` for the [connection and polling settings](../src/phasesweep/config_reference.yaml).

The controller needs permission to create and end runs, log metrics, parameters and tags, and upload artifacts. The trainer needs the native MLflow API and needs PhaseSweep only if it calls `bind_mlflow_run`. Pass credentials through the [trainer environment](config.md#trainer-contract).

`validate` and `run --dry-run` check the configuration locally. A live run resolves the experiment and binds a summary run for the generation before allocating the first trial. It checks the target before every phase that needs to launch a trainer and before each trial launch. A new publication based entirely on retained results creates its summary during delivery. A replay of an unchanged publication keeps that publication's summary.

If the first phase that needs training fails its target check or cannot create its summary, PhaseSweep leaves the current generation unchanged. If a trial's target check fails or MLflow does not answer its run creation request, a persistent sweep stops and keeps the allocated values available for retry. Run again to try the same values. An explicit rejection of the attempt run, such as an invalid name, fails that trial. With `storage: null`, an unanswered attempt creation also fails the trial.

PhaseSweep records the tracking address and experiment ID in `<workdir>/<experiment>/tracking/source.json`. You can switch between `experiment_name` and its matching `experiment_id`. If the selector resolves to a different experiment, use the ID in the diagnostic.

After PhaseSweep binds a summary run, the tracking store must contain the most recently bound summary. A server restarted at the same address can open a different database, even one with a matching experiment name. If the summary is missing, PhaseSweep stops before the next launch and keeps finished training pending during recovery or re-reading. Serve the original store and try again. Its address can change.

A new `run_mode` applies to new attempts. Existing runs keep their original ownership. Retries use the current polling settings. If the config no longer uses MLflow, recovery of finished training still uses the launching config's address and polling settings.

Set the tracking URI and experiment selector in the `mlflow` block. If you also set them in `env`, keep both declarations in sync. PhaseSweep lowercases the scheme and host of HTTP(S) URLs and removes trailing slashes from the path.

To opt out of telemetry in the trainer with `inherit_env: none`, set `MLFLOW_DISABLE_TELEMETRY` or `DO_NOT_TRACK` in `env` or `execution.passthrough_env` before the first run. See [worker inheritance](runtime.md#trial-execution-and-evidence) and [tracked environment values](config.md#trainer-contract).

Controller workers run outside GPU leases. Before the phase checks the tracking target, the terminal reports the check and its per-request timeout. `mlflow.timeout_seconds` covers one SDK operation, including retries. An unconfirmed creation and its immediate lookup share that budget. See [phase and run deadlines](runtime.md#timeouts-cleanup-and-continuation) for the outer limits. Closeout uploads can follow the deadline. For a timeout, check the server, `tracking_uri` and `mlflow.timeout_seconds`. See [worker preparation](runtime.md#trial-execution-and-evidence) for a failure before the request or [pending uploads](#pending-uploads) to reconcile an unanswered creation.

### Replace a lost tracking store

> [!CAUTION]
> Use `--new-store` only if the original store is permanently lost. Verify that the configured address serves the intended replacement. PhaseSweep cannot distinguish a lost database from a server pointing at the wrong one. Reconnecting cannot restore discarded uploads.

1. Create the experiment on the replacement server or choose an existing one. Set `mlflow.experiment_name` or the ID the new store assigned.
2. Run `phasesweep sync-tracking CONFIG --new-store` once with the same overrides as the sweep. This applies to the whole experiment and cannot be combined with `--generation`.
3. Resume the sweep. Scored trials keep their results. A trial interrupted during training restarts from step zero in a fresh directory. So does a trial that finished but lost its only unscored result with the store.

PhaseSweep records the missing summary run and replacement experiment in `source.json`. Delivery drops uploads addressed to missing runs and retires unconfirmed creations in the old store after their request window. A changed reader that needs missing runs fails those trials. Restoring the original reading settings recovers their scores without training.

If the server still holds the latest summary, `--new-store` changes nothing. If you chose the wrong store, reconnect to the original before another summary binds. Once the replacement holds the newest summary, PhaseSweep refuses the original.

## Choose run ownership

In **managed** mode, PhaseSweep creates and binds the run before acquiring a GPU. It sets `MLFLOW_RUN_ID` and names the run from `PHASESWEEP_RUN_NAME`. Keep training and final evaluation in the supplied run. To reopen it, save the active run ID and pass it to `mlflow.start_run(run_id=...)` because the first open consumes the environment value. In distributed training, [log from one rank](config.md#multi-process-and-multi-gpu-trainers).

```python
import mlflow

with mlflow.start_run():
    mlflow.log_metric("eval/loss", 0.42, step=100)
```

Lightning's `MLFlowLogger` needs the supplied run ID passed as its `run_id`; read `MLFLOW_RUN_ID` before any MLflow call, or use `mlflow.active_run().info.run_id` while the run is active.

Transformers' MLflow callback ends its run at the end of training, so call `mlflow.start_run()` before constructing the Trainer to keep its final evaluation in the same active run.

Each [checkpoint retry](runtime.md#interrupted-trials-rerun) gets a new managed run and retains the display name when it reuses the training directory. PhaseSweep finishes a run the trainer left open before reading it. A run the trainer ended `FAILED` or `KILLED` fails capture. A corrected reader can recover a run PhaseSweep ended after a read failure. Publishing that reading finishes the run and drops `phasesweep.outcome` and `phasesweep.status_before_delivery`.

In **trainer** mode, your logger creates and finishes the run. PhaseSweep supplies `MLFLOW_TRACKING_URI` and the resolved `MLFLOW_EXPERIMENT_ID` in both modes. Bind a new run in that experiment for each attempt, including when the trainer restores a checkpoint. The run ID identifies the attempt that produced its metrics.

```python
import mlflow
from phasesweep.tracking import bind_mlflow_run

with mlflow.start_run() as run:
    bind_mlflow_run(run.info.run_id)
    mlflow.log_metric("eval/loss", 0.42, step=100)
```

`bind_mlflow_run` checks the experiment and the run's `RUNNING` status, attaches identity tags, and saves the binding. PhaseSweep reads only bound runs. The trainer closes its own run, and PhaseSweep preserves its status and parent. A missing first binding, conflicting identity, deleted run, or wrong experiment fails the trial. Framework loggers must expose their actual run ID. In either mode, disable logging that opens extra runs. Each [repeat](config.md#repeats) needs its own trial and bound run.

## Select metrics and require evidence

Set `select` explicitly on each extractor. It chooses a point within a trial, independently of how `metric.goal` ranks trials.

| Selector | Selection from native metric history |
| --- | --- |
| `last` | Greatest step, then latest timestamp at that step |
| `min` | Lowest value; ties use earliest step then earliest timestamp |
| `max` | Highest value; ties use earliest step then earliest timestamp |
| `step` | Latest timestamp at the required exact `step` |

`metric_key` is the trainer's native name. Use `step` only with `select: step`, which requires a target such as `step: 100` and reports available steps if the metric history lacks it. The [evaluation-position check](runtime.md#confound-verdicts) uses the selected step for `last` and `step` and reports `n/a` for `min` and `max`. For a worked example using relative progress, see [training-length comparison](config.md#training-length-comparison).

At the same step and timestamp, identical observations count once, including repeated NaNs. The trial fails if those values conflict or MLflow scopes the metric to a model or dataset. `last` and `step` require a finite selected value, so an earlier NaN can coexist with a valid final score. `min` and `max` reject any non-finite value in the history.

The controller shares one capture across the objective, MLflow constraints, and the phase's MLflow gates. Each distinct metric's complete history serves every selector requesting that key. An `mlflow_required` gate checks metrics, parameters and tags separately. Each required metric must have a finite value at the point selected by `last`.

```yaml
gates:
  - type: mlflow_required
    metrics: [eval/loss]
    params: [learning_rate]
    tags: [dataset_revision]
```

Set at least one nonempty namespace. PhaseSweep polls an unfinished run every `poll_seconds` and names its last state on timeout. The budget includes worker startup and reserves the final `min(5, timeout_seconds / 2)` seconds to report the result. A finished first attempt missing required evidence fails immediately and names the missing and available keys. Accepted evidence preserves the selected value, step, timestamp, run identity, and required metadata locally.

Log the training step with each metric. A checkpoint retry's first step for each metric replaces earlier history at and above that step. If both attempts log everything at step zero, even `min` and `max` see only the retry's points. With sparse evaluations, the kept prefix can extend beyond the checkpoint. MLflow can still serve a soft-deleted attempt's history, which PhaseSweep reads after verifying its identity. Uploads to that run wait until you restore it. A gate reads the merged metric history, and an omitted param or tag can come from the newest earlier run that logged it. A constraint can also use an earlier metric the retry omits.

- A bound retry with no trainer metrics can use the objective's selected point from earlier runs. Evidence names the run holding that point, and the retry's own run receives the outcome projection.
- A bound retry that logged other metrics, MLflow's `system/` ones aside, but omitted the objective has nothing to score. An empty retry also has nothing to score if the earlier history lacks the selected point.
- A trainer-owned retry that exits successfully without binding uses its earlier runs. The newest one with trainer metrics must have the objective, regardless of its native status. No new run receives that retry's outcome.

See [when an empty retry starts fresh](runtime.md#interrupted-trials-rerun) and [why a run that trained must report its own objective](invariants.md#39-a-run-that-trained-without-reporting-the-objective-is-never-scored-from-an-older-run).

## Result delivery and recovery

Trainers must leave `phasesweep.*` to PhaseSweep. Config load rejects that prefix in any MLflow reader or presence gate. Published keys for constraints, observations, and overrides must be normalized relative paths of at most 250 characters, using alphanumerics, underscores, periods, dashes, slashes, colons, or spaces. The `phasesweep.override.` prefix leaves 230 characters for an override key. Run display names keep the last 250 characters, including their identity suffix. A generation ID can have at most 221 characters so its winner tag fits.

The attempt run receives objective, constraint, observation, feasibility, duration, and override records under that prefix, plus phase and inheritance references. Metrics use step 0. MLflow truncates parameter values past 6000 characters, so `phasesweep/attempt-<attempt-id>.json` retains full overrides. The generation-summary run holds `phasesweep/generation.json` and groups managed attempts. Winning runs receive `phasesweep/winner-<phase>.json`. For [repeat groups](runtime.md#repeat-groups), the run for the winner's `trial_number` receives the reduction, ordered `member_run_ids` and reduced metric. Every member keeps its individual objective.

### Shared runs and winner tags

A [reused trial](runtime.md#reuse-the-parents-result) keeps its original run. The `phasesweep.phase` tag identifies the phase that trained it, and `phasesweep.inherits.<parent>` tags name that launch's parent winners even after a phase rename or a launch-free re-read. In the [CPU example](#run-the-cpu-example-locally), the only run tagged with phase `rate` has the MLflow parameter `rate=3`. The winning `depth` run supplies the score for `rate=0`.

The run shows the values read by the phase that trained it. If only another phase still holds the result, for example after a rename or a gate change, the run shows that phase's values and `phasesweep.winner` reflects its selection. If the same run represents both winners, it keeps both artifacts and its `phasesweep.winner_generation.<generation>` tag lists both phases in config order, separated by a comma. A child that lists repeat values in a different order can select a different member's run even when it reuses the whole group.

Each publication sends its own reading, including a launch-free re-read. The newest reading owns shared tags and artifacts. If a search edit, a different parent winner or `storage: null` starts a new study, `phasesweep.winner` moves to the run it selects. The old run loses the tag once no published phase selects it, even if the phase that selected it was renamed or removed. An older distinct reading delivered later still appears in metric history and keeps its `phasesweep.winner_generation.<generation>` tag.

A failed reading leaves the last delivered `phasesweep.objective` in place. Read `phasesweep.outcome` with it. A `phasesweep.winner` tag next to `phasesweep.outcome=KILLED` can mean a later retry selected an earlier interrupted attempt's score.

After confirmed cleanup, a failed invocation queues a `FAILED` summary, or `KILLED` for shutdown. Accepted trials keep their measured projections. Interrupted managed attempts become `KILLED`, an attempt that failed on its own keeps the `FAILED` it got when it ended, and other terminal unaccepted managed attempts take the invocation's status, even if a trainer had already marked its run `FINISHED`.

Persistent `RUNNING` trials stay open until recovery settles them. With `storage: null`, confirmed cleanup lets closeout finish unresolved managed runs. If MLflow creates a run after its in-memory generation published, later reconciliation binds and ends it `FAILED` because its trainer never launched. After an abrupt controller exit, `sync-tracking` can close the summary run while trainer cleanup still needs [recovery](mcp.md#run-state-and-recovery).

### Pending uploads

A bound attempt gets an immediate upload after its terminal outcome and confirmed cleanup. Separately, a run reconciles pending work in two batch passes with one tally, before its first trial and at closeout. A replay only runs the closeout pass. Batch delivery stages records locally and orders generations by the timestamp of their oldest pending record, with each generation's summary last. Confirmed [`mcp recover-run`](mcp.md#run-state-and-recovery) retries delivery when it settles trial evidence. For recovery that only finalizes a published snapshot, use `sync-tracking`.

An unanswered search or upload stops the batch pass. Individual attempt uploads have their own operation timeout and can still run. Uncertain worker cleanup blocks new launches. Interruptions and failed uploads keep records pending without changing accepted scores or winners, so MLflow can show a run as `RUNNING` until delivery succeeds.

When a run ends with results pending, the console counts them and names `phasesweep sync-tracking`. CLI `status` counts `tracking_delivery` across generations. [MCP status](mcp.md#reading-status-responses) counts pending work for one detached run. The count includes saved uploads, unconfirmed creations and missing summary bindings or records. Equivalent uploads for one attempt reading count once, and one still owed by an earlier generation can satisfy the current reading as well. If publication preceded a crash, the next pass can rebuild missing records even after later publications. A rebuilt generation with no terminal record ends its runs `KILLED`.

```bash
phasesweep sync-tracking mlflow.yaml
```

Use the sweep config and include any `--set` overrides needed to locate its artifacts and journal. `sync-tracking` checks the [experiment lock and formats](runtime.md#storage-and-locks), confirms tracking-worker cleanup across generations, and sends each record by run ID at the configured address.

- To deliver one generation, add `--generation GENERATION_ID`. For a detached MCP run that wrote a generation, use its run ID. For a replay that wrote none, use `represented_generation_id` from [MCP status](mcp.md#reading-status-responses) to sync the original publication. A scope with recorded tracking activity and nothing pending succeeds. A scope with no tracking activity or no `mlflow` block is refused. See [exit statuses](runtime.md#following-a-run).
- Before creating a run or reconciling an unconfirmed creation, PhaseSweep [checks the target](#configure-the-source-experiment). It also checks once after MLflow refuses a record or a send fails for a run recorded at a different address.

Retry after the server answers or the [worker cache is writable](runtime.md#trial-execution-and-evidence). For a refusal, use the diagnostic to distinguish these cases.

| What the check found | What happens next |
| --- | --- |
| A deleted run still exists in MLflow | Restore the run and sync again. Its record stays pending while other valid records can be delivered. |
| The correct store confirms a run no longer exists | PhaseSweep drops the undeliverable record. It counts as neither pending nor delivered. |
| The experiment is missing, deleted or different, or the store lacks the latest summary | Delivery stops with the records pending. Restore the original target or [replace a permanently lost store](#replace-a-lost-tracking-store). |

Creation searches generation and attempt identity tags before sending a request. With an unconfirmed creation, wait for worker cleanup and keep the original `mlflow.timeout_seconds` when syncing. A matching run is bound. A miss retires the intent only when the lookup began after the creation window. Until then, retry at the time in the diagnostic. If a published generation still needs a summary run after an expired miss, the same sync creates it and sends the records. An unreadable intent stays pending with its path reported. Databricks' SDK retries can leave an extra unbound run after a lost reply.

A [rebuilt delivery](invariants.md#30-managed-run-status-follows-the-retained-attempt-outcome) retains the generation's original timestamp.

Restore a malformed delivery record before retrying its outcome. It stops a run's batch before the first request. Training and individual attempt uploads can continue. `sync-tracking --generation` reads the attempt records in scope, and a malformed one there stops it before the first request. See the [tracking output layout](runtime.md#output-layout) for records and cleanup receipts.

## Databricks status

Databricks targets preserve URI spelling, including profile case, and delegate authentication to the MLflow/Databricks SDK, which reads `DATABRICKS_HOST` and `DATABRICKS_TOKEN`, OAuth client variables, or a `~/.databrickscfg` profile. Exported `DATABRICKS_*` variables take precedence over the profile named in `databricks://profile`, and some MLflow artifact uploads authenticate without that profile. Prefer `tracking_uri: databricks` with `env: {DATABRICKS_CONFIG_PROFILE: <profile>}`, or with host and token variables. Experiment names are workspace paths such as `/Users/you@example.com/sweep`.

In every `execution.inherit_env` mode, list rotating authentication and transport variables, such as `DATABRICKS_TOKEN`, `DATABRICKS_CLIENT_SECRET`, or `HTTPS_PROXY`, in `execution.passthrough_env`; see the [trainer environment contract](config.md#trainer-contract) and [Databricks authentication](https://docs.databricks.com/en/dev-tools/auth/index.html).

PhaseSweep is not tested against a live Databricks workspace or with framework integrations running on Databricks.
