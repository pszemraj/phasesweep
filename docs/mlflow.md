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

The packaged [trainer](../src/phasesweep/examples/mlflow_train.py) logs through the native MLflow API. Its three CPU trials select `model.depth=2` with loss 9, then `optimizer.rate=3` with loss 0 at that depth; the `rate` phase [takes `depth`'s winner](runtime.md#reuse-the-parents-result) for the cell that would train it again.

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

Use `phasesweep explain mlflow` for field types, accepted server addresses and polling limits. The trainer needs the native MLflow API and needs PhaseSweep only if it calls `bind_mlflow_run`.

Select an existing active experiment by name or quoted string ID. The controller needs permission to create and end runs, log metrics, parameters and tags, and upload artifacts. `validate` and `run --dry-run` do not contact the server.

Before allocating the first trial, PhaseSweep resolves the experiment and binds the generation-summary run. It checks the target before each phase and trial launch. A failed check, or a run creation MLflow gives no answer to, stops the run and spends no trial slots, so the next run measures the same values; before the first trial it also leaves the current generation unchanged. A creation MLflow refuses for the run itself, such as a rejected name, fails that trial, as an unanswered one does with `storage: null`, which has no next run. A publication without launches creates its summary during delivery.

PhaseSweep records the address and resolved experiment ID in `<workdir>/<experiment>/tracking/source.json`. To continue the study after a change, keep the same experiment and its recorded runs.

- Switching between `experiment_name` and the matching `experiment_id` keeps the study. If the selector resolves to another experiment, use the recorded ID in the diagnostic.
- Once a generation has a bound summary run, every target check requires the store the config reaches to hold the most recently bound summary run, at any address. This applies even at an unchanged `tracking_uri`, because restarting the server in another directory can open an empty database, and another project's store can hold an experiment of the same name. A new address works if it serves the same store. A store without that run is refused and launches nothing, also during a run, before its next launch; serve the original store and retry. Recovery and re-reads keep finished training pending until the server can find it.
- If the store that held the runs is gone for good, create the experiment in the store the config reaches now (with `experiment_id`, which MLflow assigns, point it at an experiment there or select one by `experiment_name`) and run `phasesweep sync-tracking CONFIG --new-store` once. It records the new experiment ID and the missing summary run in `source.json`, and new runs go to that store while scored trials keep their recorded results. Delivery then drops the records addressed to runs of the old store, which no longer exist, retires a run creation left unconfirmed there once its request window has ended, and a trial interrupted while it trained there reruns from step 0 in a fresh directory. A trial that finished training there but was never scored lost its result with the store: the next run records it as interrupted and trains its configuration again, also in a fresh directory. A later reading change that needs the old runs fails the trials it cannot read, and changing it back restores their results without training. PhaseSweep never creates the experiment. The step gives nothing up while the configured store holds the runs, and serving that store again withdraws an earlier give-up, so one made against a wrong store by mistake ends when the right store is back, but only until a run binds a summary run in the wrong store: from then on the wrong store holds the newest summary run, and the right one is refused. No run switches stores by itself, since a store served by mistake looks the same as a recreated one.
- A new `run_mode` applies to new attempts. Each existing run keeps its original ownership. Retries use the current polling settings. If the config no longer uses MLflow, recovery of finished training still uses the launching config's address and polling settings.

Give the `mlflow` block precedence by leaving `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_ID`, and `MLFLOW_EXPERIMENT_NAME` out of `env`. If present, they must match the block, including its choice of experiment selector. When you change the selector or address, update or remove those duplicate values too. They do not bind the study to the old name or address. HTTP(S) comparison ignores scheme and host case and trailing slashes. Leave `MLFLOW_RUN_ID` to PhaseSweep.

To opt out of telemetry in the trainer with `inherit_env: none`, set `MLFLOW_DISABLE_TELEMETRY` or `DO_NOT_TRACK` in `env` or `execution.passthrough_env` before the first run. See [worker inheritance](runtime.md#trial-execution-and-evidence) and [tracked environment values](config.md#trainer-contract).

Controller workers run outside GPU leases. `mlflow.timeout_seconds` covers one SDK operation, including retries. An unconfirmed creation and its immediate lookup share that budget. [Phase and run deadlines](runtime.md#timeouts-cleanup-and-continuation) also cap target resolution, creation, evidence capture and delivery before the first trial. Closeout uploads can follow the deadline.

For a target timeout, check the server, `tracking_uri` and `mlflow.timeout_seconds`. A missing experiment requires a configuration or server fix. A [local worker preparation failure](runtime.md#trial-execution-and-evidence) sends no request and leaves no new creation intent. If a worker started a run creation but returned no readable response, [reconcile the unconfirmed creation](#result-delivery-and-recovery).

## Choose run ownership

In **managed** mode, PhaseSweep creates and binds the run before acquiring a GPU. Its name comes from `PHASESWEEP_RUN_NAME`. The trainer receives `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_ID`, and `MLFLOW_RUN_ID`. The first `start_run()` or `log_*` call resumes the supplied run. Write the entire attempt, including final evaluation, to that run. MLflow consumes the environment ID when it resumes. To reopen the run, save `mlflow.active_run().info.run_id` before closing it and pass that ID to `start_run(run_id=...)`. Keep the configured experiment, and [log from one rank](config.md#multi-process-and-multi-gpu-trainers) in distributed training.

```python
import mlflow

with mlflow.start_run():
    mlflow.log_metric("eval/loss", 0.42, step=100)
```

Lightning's `MLFlowLogger` needs the supplied run ID passed as its `run_id`; read `MLFLOW_RUN_ID` before any MLflow call, or use `mlflow.active_run().info.run_id` while the run is active.

Transformers' MLflow callback ends its run at the end of training, so call `mlflow.start_run()` before constructing the Trainer to keep its final evaluation in the same active run.

Each [checkpoint retry](runtime.md#interrupted-trials-rerun) gets a new managed run and retains the display name when it reuses the training directory. PhaseSweep finishes a run the trainer left open before reading it. A run the trainer ended `FAILED` or `KILLED` fails capture. A corrected reader can recover a run PhaseSweep ended after a read failure. Publishing that reading finishes the run and drops `phasesweep.outcome` and `phasesweep.status_before_delivery`.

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

`metric_key` is the trainer's native name. `select: step` requires a target such as `step: 100` and reports available steps when it is missing. Other selectors reject `step`. See [training-length comparison](config.md#training-length-comparison) for how the selector affects the evaluation-position check.

At the same step and timestamp, identical observations count once, including repeated NaNs. The trial fails if those values conflict or MLflow scopes the metric to a model or dataset. `last` and `step` require a finite selected value, so an earlier NaN can coexist with a valid final score. `min` and `max` reject any non-finite value in the history.

The controller shares one capture across the objective, MLflow constraints, and the phase's MLflow gates. Each distinct metric's complete history serves every selector requesting that key. A presence gate separates namespaces:

```yaml
gates:
  - type: mlflow_required
    metrics: [eval/loss]
    params: [learning_rate]
    tags: [dataset_revision]
```

Set at least one nonempty namespace. PhaseSweep polls an unfinished run every `poll_seconds` and names its last state on timeout. The budget includes worker startup and reserves the final `min(5, timeout_seconds / 2)` seconds to report the result. A finished first attempt missing required evidence fails immediately and names the missing and available keys. Accepted evidence preserves the selected value, step, timestamp, run identity, and required metadata locally.

A checkpoint retry's first step for each metric replaces earlier history at and above that step. With sparse evaluations, the kept prefix can extend beyond the checkpoint. `min` and `max` select over the newest run that logged the metric and those whose attempts [ran the same code](runtime.md#trainer-code-state). A gate reads the merged metric history, and an omitted param or tag can come from the newest earlier run that logged it. A constraint can also use an earlier metric the retry omits.

- A bound retry with no trainer metrics can use the objective's selected point from earlier runs. Evidence names the run holding that point, and the retry's own run receives the outcome projection.
- A bound retry that logged other metrics, MLflow's `system/` ones aside, but omitted the objective has nothing to score. An empty retry also has nothing to score if the earlier history lacks the selected point.
- A trainer-owned retry that exits successfully without binding uses its earlier runs. The newest one with trainer metrics must have the objective, regardless of its native status. No new run receives that retry's outcome.

See [when an empty retry starts fresh](runtime.md#interrupted-trials-rerun) and [why a run that trained must report its own objective](invariants.md#39-a-run-that-trained-without-reporting-the-objective-is-never-scored-from-an-older-run).

## Result delivery and recovery

Trainers must leave `phasesweep.*` to PhaseSweep. Config load rejects that prefix in any MLflow reader or presence gate. Published keys for constraints, observations, and overrides must be normalized relative paths of at most 250 characters, using alphanumerics, underscores, periods, dashes, slashes, colons, or spaces. The `phasesweep.override.` prefix leaves 230 characters for an override key. Run display names keep the last 250 characters, including their identity suffix. A generation ID can have at most 221 characters so its winner tag fits.

The attempt run receives objective, constraint, observation, feasibility, duration, and override records under that prefix, plus phase and inheritance references. Metrics use step 0. MLflow truncates parameter values past 6000 characters, so `phasesweep/attempt-<attempt-id>.json` retains full overrides. The generation-summary run holds `phasesweep/generation.json` and groups managed attempts. Winning runs receive `phasesweep/winner-<phase>.json`. In a phase with `repeats`, the member with the highest trial number receives the winner reference with the reduction, ordered `member_run_ids` and reduced metric. Every member keeps its individual objective.

A [trial taken from another phase](runtime.md#reuse-the-parents-result) creates no run and adds no `phasesweep.inherits.<parent>` tag to the original run. The run shows the values read by the phase that trained it. If only another phase still holds the result, as after you rename the phase that trained it or give that phase a gate that rejects the result, the run shows the values the other phase read, and its `phasesweep.winner` tag says whether that phase selects it. If the same run represents both winners, it keeps both artifacts and its `phasesweep.winner_generation.<generation>` tag lists both phases in config order, separated by a comma. A child that lists the repeat values in a different order can select a different member's run even when it reuses the whole group. Filtering MLflow by the child's phase shows only the cells the child trained. Find the original training trial for each reused cell in the child's `trials.csv` or, with persistent storage, in `status --trials`.

Each publication sends its own reading, including a launch-free re-read. The newest reading owns shared tags and artifacts. When a phase gets another study, because its search or its parent's winner changed or `storage: null` starts it over, `phasesweep.winner` moves to the run that study selects. An older distinct reading delivered later still appears in metric history and keeps its `phasesweep.winner_generation.<generation>` tag. A failed reading leaves the last delivered `phasesweep.objective` in place. Read `phasesweep.outcome` with it. On a trainer-owned run, the native status stays as the trainer left it. A `phasesweep.winner` tag next to `phasesweep.outcome=KILLED` can mean a later retry selected an earlier interrupted attempt's score.

After confirmed cleanup, a failed invocation queues a `FAILED` summary, or `KILLED` for shutdown. Accepted trials keep their measured projections. Interrupted managed attempts become `KILLED`, an attempt that failed on its own keeps the `FAILED` it got when it ended, and other terminal unaccepted managed attempts take the invocation's status, even if a trainer had already marked its run `FINISHED`.

Persistent `RUNNING` trials stay open until recovery settles them. With `storage: null`, confirmed cleanup lets closeout finish unresolved managed runs. If MLflow creates a run after its in-memory generation published, later reconciliation binds and ends it `FAILED` because its trainer never launched. After an abrupt controller exit, `sync-tracking` can close the summary run while trainer cleanup still needs [recovery](mcp.md#run-state-and-recovery).

A bound attempt gets an immediate upload after its terminal outcome and confirmed cleanup. Separately, a run reconciles pending work in two batch passes with one tally, before its first trial and at closeout. A replay only runs the closeout pass. Batch delivery stages records locally and sends pending generations oldest first, with each generation's summary last. Confirmed [`mcp recover-run`](mcp.md#run-state-and-recovery) retries delivery when it settles trial evidence. For recovery that only finalizes a published snapshot, use `sync-tracking`.

An unanswered search or upload stops the batch pass. Individual attempt uploads have their own operation timeout and can still run. Uncertain worker cleanup blocks new launches. Interruptions and failed uploads keep records pending without changing accepted scores or winners, so MLflow can show a run as `RUNNING` until delivery succeeds.

When a run ends with results pending, the console counts them and names `phasesweep sync-tracking`. CLI `status` counts `tracking_delivery` across generations and [MCP status](mcp.md#reading-status-responses) scopes it to one run. The count includes saved uploads, unconfirmed creations, and missing summary bindings or records. If publication preceded a crash, the next pass can rebuild missing records even after later publications. A rebuilt generation with no terminal record ends its runs `KILLED`.

```bash
phasesweep sync-tracking mlflow.yaml
```

Run with the original config and `--set` overrides. `sync-tracking` sends each record to its recorded run by ID at the configured address. Before it creates a run or settles an unconfirmed creation, and once after MLflow refuses a record or a send for a run recorded at another address fails, it runs the launch's target check. A record whose run no longer exists in the study's own store is dropped, since nothing could deliver it, and counts as neither pending nor delivered. A store without the study's runs, such as another store at a changed address, is refused with both addresses named, and its records stay pending. It checks the [experiment lock and stored formats](runtime.md#storage-and-locks), and confirms tracking-worker cleanup across generations. Add `--generation GENERATION_ID` to scope delivery to one generation, using the MCP run ID for a detached run. Add `--new-store` to give up a store that is gone for good before delivering, as [the target check](#configure-the-source-experiment) describes; it applies to the whole experiment, so it takes no `--generation`. An equivalent pending upload from an older generation can satisfy a shared attempt reading and is counted once. A known generation with no work succeeds. A scope with no tracking activity or no `mlflow` block is refused. See [exit statuses](runtime.md#following-a-run).

Once the server answers or the [worker cache is writable](runtime.md#trial-execution-and-evidence), run `sync-tracking` again. If MLflow refuses an individual record, fix the named cause, such as a deleted run, which stays pending until it is restored. Other valid records can still be delivered. Delivery stops if a target check finds a store without the study's runs, a different experiment or a missing or deleted experiment. Restore the target before retrying.

Creation searches generation and attempt identity tags before sending a request. With an unconfirmed creation, wait for worker cleanup and keep the original `mlflow.timeout_seconds` when syncing. A matching run is bound. A miss retires the intent only when the lookup began after the creation window. Until then, retry at the time in the diagnostic. If a published generation still needs a summary run after an expired miss, the same sync creates it and sends the records. An unreadable intent stays pending with its path reported. Databricks' SDK retries can leave an extra unbound run after a lost reply.

A rebuilt delivery retains the generation's original timestamp and cannot replace a newer reading's shared state. See [how PhaseSweep reconstructs published and interrupted runs](invariants.md#30-managed-run-status-follows-the-retained-attempt-outcome).

Restore a malformed delivery record before retrying its outcome. It stops a run's batch before the first request. Training and individual attempt uploads can continue. `sync-tracking --generation` reads the attempt records in scope, and a malformed one there stops it before the first request. See the [tracking output layout](runtime.md#output-layout) for records and cleanup receipts.

## Databricks status

Databricks targets preserve URI spelling, including profile case, and delegate authentication to the MLflow/Databricks SDK, which reads `DATABRICKS_HOST` and `DATABRICKS_TOKEN`, OAuth client variables, or a `~/.databrickscfg` profile. Exported `DATABRICKS_*` variables take precedence over the profile named in `databricks://profile`, and some MLflow artifact uploads authenticate without that profile. Prefer `tracking_uri: databricks` with `env: {DATABRICKS_CONFIG_PROFILE: <profile>}`, or with host and token variables. Experiment names are workspace paths such as `/Users/you@example.com/sweep`.

In every `execution.inherit_env` mode, list rotating authentication and transport variables, such as `DATABRICKS_TOKEN`, `DATABRICKS_CLIENT_SECRET`, or `HTTPS_PROXY`, in `execution.passthrough_env`; see the [trainer environment contract](config.md#trainer-contract) and [Databricks authentication](https://docs.databricks.com/en/dev-tools/auth/index.html).

PhaseSweep is not tested against a live Databricks workspace or with framework integrations running on Databricks.
