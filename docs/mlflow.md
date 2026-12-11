# Native MLflow tracking

PhaseSweep reads metrics that your trainer logs natively to MLflow, selects winners locally, and mirrors results to the same MLflow experiment. A sweep uses one tracking backend.

## Run the CPU example locally

Install the optional client and full MLflow for the local server. PhaseSweep supports MLflow 3.17 through the 3.x series.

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

The packaged [trainer](../src/phasesweep/examples/mlflow_train.py) logs through the native MLflow API. Its four CPU trials select `model.depth=2` with loss 9, then `optimizer.rate=3` with loss 0 at that depth.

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

The `mlflow` block requires `metric.extractor.type: mlflow`. Install `phasesweep[mlflow]` where the controller runs. The trainer needs the native MLflow API and needs PhaseSweep only if it calls `bind_mlflow_run`.

Select exactly one active experiment by name or quoted string ID. `tracking_uri` accepts HTTP(S), `databricks`, and `databricks://profile`. Use the SDK's authentication environment with access to create and end runs, log metrics, params and tags, and upload artifacts. `validate` and `run --dry-run` check neither authentication nor experiment access.

The controller resolves the experiment and binds its generation-summary run before allocating the first trial. It checks the target before each launch phase and records the resolved ID in `<workdir>/<experiment>/tracking/source.json`. A changed ID refuses continuation. A failed target check spends no trial slots and, before the first trial, leaves the current generation unchanged. A launch-free publication creates its summary run during delivery.

Changing `tracking_uri`, `experiment_id`, `experiment_name`, or `run_mode` requires a fresh study, such as a new top-level `experiment` with `storage: auto`. Retries use the current `poll_seconds` and `timeout_seconds` when reading the original attempt.

Give the `mlflow` block precedence by leaving `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_ID`, and `MLFLOW_EXPERIMENT_NAME` out of `env`. If present, they must match the block, including its choice of experiment selector. HTTP(S) comparison ignores scheme and host case and trailing slashes. Leave `MLFLOW_RUN_ID` to PhaseSweep.

The controller copies `MLFLOW_DISABLE_TELEMETRY` and `DO_NOT_TRACK` to its workers when `phasesweep` runs with them set. Under `inherit_env: none`, opt the trainer out separately with `env` or `execution.passthrough_env`. Choose before the first run because the configured names affect study identity. See [tracked environment values](config.md#trainer-contract).

Controller workers run outside GPU leases. `timeout_seconds` bounds SDK operations including retries. An unconfirmed creation and its immediate lookup share that budget. Phase and run deadlines also cap target resolution, run creation, evidence capture, and the prior-generation delivery pass before the first trial. The phase clock starts before that pass and before re-reading kept evidence. Closeout uploads can follow the deadline. See [phase budgets and cleanup](runtime.md#timeouts-cleanup-and-continuation).

An unanswered target check names the configured target and, on timeout, `timeout_seconds`. Start the server or correct `tracking_uri` and retry. An answered refusal, such as a missing experiment, needs a configuration or server fix. If local worker preparation fails, the request was not sent: the error names the worker cache directory and OS error, with the step to make that directory writable or point `XDG_CACHE_HOME` at a writable directory, then run again. A creation that was not sent leaves no pending creation intent; an unreadable response after launch still leaves its outcome unconfirmed. After allocation, preparation errors normally spend a trial; a local worker-cache preparation failure stops the phase and leaves the draw interrupted for a rerun. An expired phase or run deadline also interrupts the draw, and uncertain worker cleanup blocks further launches. See [tracker evidence recovery](runtime.md#trial-execution-and-evidence).

## Choose run ownership

In **managed** mode, PhaseSweep creates and binds the run before acquiring a GPU. Its name comes from `PHASESWEEP_RUN_NAME`. The trainer receives `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_ID`, and `MLFLOW_RUN_ID`. The first `start_run()` or `log_*` call resumes the supplied run. Write the entire attempt, including final evaluation, to that run. MLflow consumes the environment ID when it resumes. To reopen the run, save `mlflow.active_run().info.run_id` before closing it and pass that ID to `start_run(run_id=...)`. Keep the configured experiment, and [log from one rank](config.md#multi-process-and-multi-gpu-trainers) in distributed training.

```python
import mlflow

with mlflow.start_run():
    mlflow.log_metric("eval/loss", 0.42, step=100)
```

Lightning's `MLFlowLogger` needs the supplied run ID passed as its `run_id`; read `MLFLOW_RUN_ID` before any MLflow call, or use `mlflow.active_run().info.run_id` while the run is active.

Transformers' MLflow callback ends its run at the end of training, so call `mlflow.start_run()` before constructing the Trainer to keep its final evaluation in the same active run.

Each [checkpoint retry](runtime.md#interrupted-trials-rerun) gets a new managed run and retains the display name when it reuses the training directory. PhaseSweep finishes a managed run the trainer left open, then reads it. A run the trainer itself ended `FAILED` or `KILLED` fails its own capture. A corrected reader can recover a run PhaseSweep ended after a read failure. Publishing that reading finishes the run and drops `phasesweep.outcome` and `phasesweep.status_before_delivery`.

In **trainer** mode, your existing logger creates and finishes the run. The trainer receives `MLFLOW_TRACKING_URI` and the resolved `MLFLOW_EXPERIMENT_ID`, so a plain `mlflow.start_run()` opens it in the configured experiment. Bind that exact run once it exists:

```python
import mlflow
from phasesweep.tracking import bind_mlflow_run

with mlflow.start_run() as run:
    bind_mlflow_run(run.info.run_id)
    mlflow.log_metric("eval/loss", 0.42, step=100)
```

`bind_mlflow_run` checks the experiment and the run's `RUNNING` status, attaches identity tags, and saves the binding. PhaseSweep reads only bound runs. The trainer closes its own run, and PhaseSweep preserves its status and parent. A missing first binding, conflicting identity, deleted run, or wrong experiment fails the trial. Framework loggers must expose their actual run ID. In either mode, disable logging that opens extra runs.

## Select metrics and require evidence

Every MLflow extractor declares its selector explicitly. Selection is independent of `metric.goal`, which ranks the selected scalars across trials.

With [repeats](config.md#repeats), each member has its own trial and bound MLflow run. Several native runs created inside one trial cannot supply a repeat group.

| Selector | Selection from native metric history |
| --- | --- |
| `last` | Greatest step, then latest timestamp at that step |
| `min` | Lowest value; ties use earliest step then earliest timestamp |
| `max` | Highest value; ties use earliest step then earliest timestamp |
| `step` | Latest timestamp at the required exact `step` |

`metric_key` is the trainer's native name. `select: step` requires a target such as `step: 100` and reports available steps when it is missing. Other selectors reject `step`. Conflicting values at the same step and timestamp or metric history scoped to a model or dataset fail the trial. The selected value must be finite, and `min` and `max` reject any non-finite history. The [evaluation-position check](runtime.md#confound-verdicts) uses the selected step for `last` and `step`. For `min` and `max`, the step marks the best value rather than how far training ran.

The controller shares one capture across the objective, MLflow constraints, and the phase's MLflow gates. Each distinct metric's complete history serves every selector requesting that key. A presence gate separates namespaces:

```yaml
gates:
  - type: mlflow_required
    metrics: [eval/loss]
    params: [learning_rate]
    tags: [dataset_revision]
```

Set at least one nonempty namespace. PhaseSweep polls an unfinished run every `poll_seconds` and names its last state on timeout. The budget includes worker startup and reserves the final `min(5, timeout_seconds / 2)` seconds to report the result. A finished first attempt missing required evidence fails immediately and names the missing and available keys. The first managed attempt in a phase missing the objective also logs a hint to use the supplied run. Accepted evidence preserves the selected value, step, timestamp, run identity, and required metadata locally.

A checkpoint retry's first step for each metric replaces earlier history at and above that step. With sparse evaluations, the kept prefix can extend beyond the checkpoint. A gate reads the merged metric history, and an omitted param or tag can come from the newest earlier run that logged it. A constraint can also use an earlier metric the retry omits.

- A bound retry with no trainer metrics can use the objective's selected point from earlier runs. Evidence names the run holding that point, and the retry's own run receives the outcome projection.
- A bound retry that logged other metrics but omitted the objective has nothing to score. An empty retry also has nothing to score if the earlier history lacks the selected point.
- A trainer-owned retry that exits successfully without binding uses its earlier runs. The newest one with trainer metrics must have the objective, regardless of its native status. No new run receives that retry's outcome.

Without a score, PhaseSweep retries once from step 0 in a fresh directory. See [rerun evidence](invariants.md#33-a-trials-rerun-continues-in-its-directory-alone-and-the-files-there-are-the-trials-result) and [the rule against borrowing a missing objective](invariants.md#39-a-run-that-trained-without-reporting-the-objective-is-never-scored-from-an-older-run).

## Result delivery and recovery

Trainers must leave `phasesweep.*` to PhaseSweep. Config load rejects that prefix in any MLflow reader or presence gate. Published keys for constraints, observations, and overrides must be normalized relative paths of at most 250 characters, using alphanumerics, underscores, periods, dashes, slashes, colons, or spaces. The `phasesweep.override.` prefix leaves 230 characters for an override key. Run display names keep the last 250 characters, including their identity suffix. A generation ID can have at most 221 characters so its winner tag fits.

The attempt run receives objective, constraint, observation, feasibility, duration, and override records under that prefix, plus phase and inheritance references. Metrics use step 0. MLflow truncates parameter values past 6000 characters, so `phasesweep/attempt-<attempt-id>.json` retains full overrides. The generation-summary run holds `phasesweep/generation.json` and groups managed attempts. Winning runs receive `phasesweep/winner-<phase>.json`. In a repeats phase the reference goes on the last member's run, names the reduction and ordered `member_run_ids`, and carries the reduced metric. Every member keeps its individual objective.

Each publication sends its own reading, including a launch-free re-read. The newest reading owns shared tags and artifacts. An older distinct reading delivered later still appears in metric history and keeps its `phasesweep.winner_generation.<generation>` tag. A failed reading leaves the last delivered `phasesweep.objective` in place. Read `phasesweep.outcome` with it. On a trainer-owned run, the native status stays as the trainer left it. A `phasesweep.winner` tag next to `phasesweep.outcome=KILLED` can mean a later retry selected an earlier interrupted attempt's score.

After confirmed cleanup, a failed invocation queues a `FAILED` summary, or `KILLED` for shutdown. Accepted trials keep their measured projections. Interrupted managed attempts become `KILLED`, and other terminal unaccepted managed attempts take the invocation's status, even if a trainer had already marked its run `FINISHED`.

Persistent `RUNNING` trials stay open until recovery settles them. With `storage: null`, confirmed cleanup lets closeout finish unresolved managed runs. If MLflow creates a run after its in-memory generation published, later reconciliation binds and ends it `FAILED` because its trainer never launched. After an abrupt controller exit, `sync-tracking` can close the summary run while trainer cleanup still needs [recovery](mcp.md#run-state-and-recovery).

A bound attempt gets an immediate upload after its terminal outcome and confirmed cleanup. Separately, a run reconciles pending work in two batch passes with one tally, before its first trial and at closeout. A replay only runs the closeout pass. Batch delivery stages records locally and sends pending generations oldest first, with each generation's summary last. Confirmed [`mcp recover-run`](mcp.md#run-state-and-recovery) retries delivery when it settles trial evidence. For recovery that only finalizes a published snapshot, use `sync-tracking`.

An unanswered search or upload stops the batch pass. Individual attempt uploads have their own operation timeout and can still run. Uncertain worker cleanup blocks new launches. Interruptions and failed uploads keep records pending without changing accepted scores or winners, so MLflow can show a run as `RUNNING` until delivery succeeds.

The console summarizes delivery and prints the retry command. CLI `status` counts `tracking_delivery` across generations and [MCP status](mcp.md#reading-status-responses) scopes it to one run. The count includes saved uploads, unconfirmed creations, and missing summary bindings or records. If publication preceded a crash, the next pass can rebuild missing records even after later publications.

```bash
phasesweep sync-tracking mlflow.yaml
```

Run with the original config and `--set` overrides. `sync-tracking` delivers only to the target in `source.json`, checks the [experiment lock and stored formats](runtime.md#storage-and-locks), and confirms tracking-worker cleanup across generations. Add `--generation GENERATION_ID` to scope delivery to one generation, using the MCP run ID for a detached run. An equivalent pending upload from an older generation can satisfy a shared attempt reading and is counted once. A known generation with no work succeeds. A scope with no tracking activity or no `mlflow` block is refused. See [exit statuses](runtime.md#following-a-run).

Retry the printed command once the reported blocker is resolved: repair the named worker cache directory for a local preparation failure, or wait for the server to answer for an unanswered request. If MLflow refuses a record, fix the named cause, such as a deleted run or experiment. Other valid records can still be delivered after an answered refusal. Keep any `--set` and `--generation` arguments.

Creation searches generation and attempt identity tags before sending a request. With an unconfirmed creation, wait for worker cleanup and keep the original `mlflow.timeout_seconds` when syncing. A matching run is bound. A miss retires the intent only when the lookup began after the creation window. Until then, retry at the time in the diagnostic. An unreadable intent stays pending with its path reported. Databricks' SDK retries can leave an extra unbound run after a lost reply.

Delivery rebuilds records from the generation that owns them. A publication uses its frozen config bounds, outcomes through selection, and committed winner artifacts. An unpublished generation uses its own launched attempts and terminal record. A missing terminal record means `KILLED`. Rebuilt records keep their generation's timestamp and cannot replace a newer reading's shared state. See the [MLflow durability invariant](invariants.md#30-managed-run-status-follows-the-retained-attempt-outcome) for the staging, precedence, and recovery rules.

Restore a malformed delivery record before retrying its outcome. It stops a run's batch before the first request. Training and individual attempt uploads can continue. `sync-tracking --generation` reads the attempt records in scope and sends valid ones before reporting a refusal. See the [tracking output layout](runtime.md#output-layout) for records and cleanup receipts.

## Databricks status

Databricks targets preserve URI spelling, including profile case, and delegate authentication to the MLflow/Databricks SDK, which reads `DATABRICKS_HOST` and `DATABRICKS_TOKEN`, OAuth client variables, or a `~/.databrickscfg` profile. Exported `DATABRICKS_*` variables take precedence over the profile named in `databricks://profile`, and some MLflow artifact uploads authenticate without that profile. Prefer `tracking_uri: databricks` with `env: {DATABRICKS_CONFIG_PROFILE: <profile>}`, or with host and token variables. Experiment names are workspace paths such as `/Users/you@example.com/sweep`.

In every `execution.inherit_env` mode, list rotating authentication and transport variables, such as `DATABRICKS_TOKEN`, `DATABRICKS_CLIENT_SECRET`, or `HTTPS_PROXY`, in `execution.passthrough_env`; see the [trainer environment contract](config.md#trainer-contract) and [Databricks authentication](https://docs.databricks.com/en/dev-tools/auth/index.html).

PhaseSweep is not tested against a live Databricks workspace or with framework integrations running on Databricks.
