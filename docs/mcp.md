# MCP operator guide

PhaseSweep serves operator-approved experiments over local stdio on Linux and macOS. An authorized launch starts a detached process and returns a durable run ID. See [MCP setup](mcp_setup.md) for installation and client configuration, including [SSH](mcp_setup.md#over-ssh).

## The catalog

The catalog maps opaque agent-visible IDs to operator-owned experiment YAML paths.

```yaml
state_dir: /absolute/path/to/phasesweep-mcp-state
experiments:
  - id: tiny_lm
    config: /absolute/path/to/mcp_experiment.yaml
    cwd: /absolute/path/to/trainer-checkout
    description: Approved small local language-model sweep.
    allow:
      launch: false
      cancel: false
      from_phase: false
    visible_params: none
```

Catalog and experiment YAML reject unknown schema fields and duplicate keys. Startup exits 2 for an invalid catalog document, including any entry with a malformed `id`, `description` or `visible_params`, or for an unusable `state_dir`. An entry whose config file cannot be read or validated leaves other valid entries available, including for launch. For a repeated ID, the second entry fails and neither is served. Affected tools name the ID and direct the operator to `mcp check`. Saved-run reads and lookup still work, and cancellation follows the table below.

Catalog-backed tools check for edits on every call, including changes to resolved config, working-directory, artifact-root and journal paths. A broken entry fails on its own. An invalid catalog, changed `state_dir`, or two entries sharing an output or study cause a catalog-wide refusal. The alias rule prevents reordering entries from moving a failure onto a live run.

A refused reload keeps the previous catalog for reads and cancellation, blocks inspection of changed configs and blocks every launch. An entry whose root or journal changed stays unavailable. Run [the catalog check](mcp_setup.md#2-create-and-review-the-catalog) and read the server's stderr for the diagnostic. Restart the server if `state_dir` changed.

After a move, [update the catalog](#run-state-and-recovery). Reads apply the entry's `visible_params` once the catalog points to the tree that holds the run. [Sweeps started outside MCP](#sweeps-started-outside-mcp) have separate rules for a moved explicit journal.

While the original stands, a [copy](runtime.md#copies-and-backups) cannot claim its run, even if both catalogs share `state_dir`. `launch_run` names an active original run that blocks it. Recovery refuses the copy because its records can name the original's trainers. See the rules for [experiment-ID reads](#sweeps-started-outside-mcp) and [visibility](#security-boundary).

Catalog-backed reads expose `catalog_status.stale` and `reload_refusal` (`invalid` or `state_dir_changed`). A refused reload sets `stale: true` and disables launch in every entry's capabilities. Correct or undo the edit to clear the refusal. For an isolated failure, `stale` stays false. `list_experiments` omits failed entries, and both it and `get_latest_run` for a failed ID give path-free `catalog_status.remediation`. The server logs failed entries and accepted or refused reloads on stderr.

These are all accepted catalog fields. Entry paths expand `~`; relative `state_dir`, `experiments[].config` and `experiments[].cwd` paths resolve against the directory containing the catalog, independently of the server's launch directory.

| Key | Type and default | Behavior |
|---|---|---|
| `state_dir` | Path; required | Private durable handles, logs and frozen snapshots. Startup and `mcp check` provision and probe the directory; see the fresh-state rules below. |
| `experiments` | Nonempty list of objects; required | Use one catalog entry per engine output and study namespace. Aliases are rejected. |
| `experiments[].id` | String; required | Unique case-sensitive agent-visible identifier matching `[A-Za-z0-9_-]+`, such as `tiny_lm`, of at most 199 characters so the run IDs minted from it fit in a filename. It may not end in `-` and 32 lowercase hex digits, the ending of every minted run ID, because a run ID equal to an experiment ID names that experiment's [sweep on disk](#sweeps-started-outside-mcp). For an MLflow-backed experiment, the limit is 188 so the run ID fits in its MLflow winner tag. It need not equal the experiment YAML's `experiment` name. |
| `experiments[].config` | Path; required | Existing experiment YAML file, kept operator-only. Its configuration must satisfy the detached-run storage/path rules below. |
| `experiments[].cwd` | Path or `null`; `null` | Detached-run working directory. Unset/null uses the resolved experiment file's parent directory. When set, `execution.cwd` takes precedence for the trainer under the [trainer contract](config.md#trainer-contract). A missing detached-run directory fails entry validation at startup or on reload. Its disappearance alone does not trigger a reload. A startup failure leaves historical results readable by run ID with sampled parameters redacted. An entry can still load and serve saved results after its separate `execution.cwd` disappears. |
| `experiments[].description` | String, at most 500 characters; `""` | Purpose shown to the agent during catalog discovery; paths and secrets do not belong here. |
| `experiments[].allow` | Object; `{}` | Permission block with all child permissions false by default; omitting it leaves the entry read-only. |
| `experiments[].allow.launch` | Boolean; `false` | Permit detached launches for this entry; the sweep guard and experiment-busy checks still apply. |
| `experiments[].allow.cancel` | Boolean; `false` | Permit cancellation of this entry's active runs. The entry's value at cancellation decides, so a grant or a revocation covers runs already launched once the edited catalog loads. For an ID that failed to load, the run needs permission at launch and every catalog entry with that ID must grant cancellation. If the entry leaves the catalog or its ID is pointed at another experiment's output, the launch-time permission applies; an entry naming a copy of the run's still-standing project never cancels it. To stop a run the server may not cancel, send its [runner](#pid-namespaces) SIGTERM from a host shell; if the runner has exited, use [`recover-run`](#run-state-and-recovery). |
| `experiments[].allow.from_phase` | Boolean; `false` | Permit a launch with `from_phase` when `allow.launch` is also true. The [continuation checks for starting from a later phase](runtime.md#start-from-a-later-phase) apply. |
| `experiments[].visible_params` | `none`, `all`, or list of strings; `none` | Control sampled winner parameter values returned to agents. An allowlist uses exact parameter names; surrounding whitespace is stripped, duplicate names removed and blank names rejected. Keep `none` unless exposing values is intended. Run-ID reads show a value only when both that run's launch policy and the current catalog policy allow it, and none once its entry leaves the catalog. An experiment ID reads its [newest activity](#sweeps-started-outside-mcp). When that is the sweep on disk, the read takes the represented generation's launch policy from its `reproducibility.json`, so replacing MCP `state_dir` cannot loosen it. When that is an MCP run, it reads as that run's ID does: a no-write replay's run ID uses its own launch policy, and the experiment ID then follows it. Plain CLI generations follow the current catalog policy. Both read paths check the latest loaded policy after reading results. The run handle records the resolved artifact root at launch. Reassigning an ID, editing its config's `workdir` or repointing a symlink to another root gives it no access to the old root's sampled values, so earlier runs then read with values hidden. If a run's saved config is unavailable, its frozen results remain readable with values hidden. |

MCP requires [persistent storage](runtime.md#storage-and-locks). Use `storage: auto` or a file-backed journal. Each run resolves its config snapshot against the experiment file's directory at launch.

Tightening `visible_params` applies to existing results as soon as the edited catalog loads. To show more values than an earlier MCP launch allowed, authorize a new launch after editing the policy. If the publication still matches and the trial targets are met, the launch replays it without training. Read the new run ID for the widened view.

The detached runner uses the server or shell caller's Python interpreter, ignoring Python environment settings when that interpreter starts. It [records its identity](invariants.md#9-nothing-runs-before-its-process-identity-is-durable) before entering the project directory. The trainer inherits ambient `PYTHONPATH` under [the execution environment contract](config.md#trainer-contract). You can set it directly with `env.PYTHONPATH`. The runner strips ambient `PYTHONHOME`, `PYTHONSTARTUP` and `PYTHONEXECUTABLE`. Set server `PATH` in [client setup](mcp_setup.md#3-configure-your-client).

## Fresh MCP state

`state_dir` is created owner-only (mode `0700`). A new path or an empty directory can be initialized with the current format marker. Existing run data with no marker or a marker declaring another format requires a fresh path. The PhaseSweep version that wrote an intact older directory can still read it. If the marker is unreadable or malformed, restore the marker from a backup and restore the server account's access to it.

## Tool workflow

The server instructs agents to use these tools only when the user asks for PhaseSweep in the conversation. Call `get_guide` first. It returns the [agent instructions](../src/phasesweep/mcp/agent_prompt.md) as plain text. The `phasesweep_run_and_monitor` prompt returns the same text.

1. Discover approved experiments with `list_experiments`. It returns the entries that loaded. Check `catalog_status.remediation` for failures. Clients that support resources can read the same list from `phasesweep://catalog`.
2. Read the chosen experiment's configured phases, trial targets, metric and permissions with `inspect_experiment(experiment_id)`. Its `warnings` list starts with each phase that would [train its parent's result again](runtime.md#reuse-the-parents-result) because a searched key is left to the trainer's default, then each phase's sampler and trial-budget warnings. If the server can compose the first phase's trainer environment, it also reports missing names from `execution.inherit_env` and `execution.passthrough_env`, with the [usual exemptions](config.md#trainer-contract). A name the [runner strips](#the-catalog) counts as missing. A listed name supplied by the config's `env` or by a tracker counts as present. Missing-variable warnings list names only. No warning blocks a launch. Relay them before asking for authorization. For projected launches and reuse from the ledger, use the [CLI dry run](runtime.md#validate-and-preview).
3. Get explicit authorization, then call `launch_run(experiment_id, from_phase?)` and keep its top-level `run_id`. Relay any [sandbox PID namespace](#pid-namespaces) warning.
4. Follow that ID with `await_run`. Use `get_run_status(run_id)` for a single status check and `get_run_results(run_id)` for terminal results. Call `cancel_run(run_id)` only at the user's request and when permitted.

When reconnecting without a run ID, call `get_latest_run(experiment_id)` and monitor with the returned `run.run_id`. This is either a saved MCP run ID or the [experiment ID for a sweep on disk](#sweeps-started-outside-mcp). Save exact IDs to read older MCP runs. No tool lists the full history. A response with `found: false` has no run to monitor. Relay any `catalog_status.remediation`.

```json
{
  "experiment_id": "tiny_lm",
  "catalog_status": {"stale": false, "reload_refusal": null, "remediation": null},
  "found": true,
  "run": {
    "run_id": "tiny_lm-0123456789abcdef0123456789abcdef",
    "state": "running",
    "started_at": "2026-01-01T00:00:00+00:00",
    "recovery_required": false,
    "failure": null
  }
}
```

`await_run(run_id, timeout_seconds?)` defaults to 20 seconds and accepts 5 to 600. It returns the status payload and a `reason` of `recovery_required`, `terminal`, `phase_completed` (a phase gained a winner during the wait), or `timeout`. Trial progress alone does not end the wait. The `changed` flag compares `run` and `phases` with the first read of that wait. Leave room between `timeout_seconds` and the client's tool deadline because a status read in progress can finish after the wait deadline. Repeat while `run.state` is `running` and `run.recovery_required` is false, including after `phase_completed`. The terminal states are `succeeded`, `failed` and `cancelled`. When recovery is required, stop polling and relay any `run.failure.remediation` before reading the available results.

Use `explain_config(key?)` for [configuration reference lookups](config.md#reference-lookups). Omit the key for top-level entries and notes. An unknown key returns `found: false` and the `closest` keys. The tool exposes no experiment config values.

`cancel_run` sends SIGTERM to the runner's process group and allows up to 40 seconds for [trial cleanup](runtime.md#timeouts-cleanup-and-continuation) before escalating to SIGKILL. A successful response includes `state`, `cleanup_confirmed` (null when the run already ended) and `recovery_required`. Confirmed process cleanup can still leave a result snapshot to finish. When `recovery_required` is true, follow the response's `failure.remediation`. If cleanup cannot be confirmed, the call fails with the operator's recovery step. This includes a dead runner whose own sweep lock is still held by surviving processes. If the runner is still alive, check the reported PID where it started and wait for it to exit before recovery. Cancellation needs a saved runner identity in the server's own PID namespace to signal it; a runner started in another namespace, a different sandbox or the host seen from a sandboxed server, is [refused](#pid-namespaces) without signalling.

### Calling a tool from a shell

`phasesweep mcp call` runs one tool in the calling process. Its `--help` lists the tools and JSON arguments without loading a catalog. See [connection verification](mcp_setup.md#4-verify-the-connection) for the list command.

```bash
phasesweep mcp call inspect_experiment --catalog /absolute/path/to/catalog.yaml '{"experiment_id": "tiny_lm"}'
```

The optional last argument is a JSON object and defaults to `{}`. Server dispatch applies the same input schema and [permissions and redaction](#security-boundary) as a connected client. Exit 0 prints the result as JSON, or text for `get_guide`, to stdout. Exit 1 prints the same tool error a client receives in its `isError` result to stderr. Exit 2 means an unknown tool, invalid JSON object, missing MCP extra or unloadable catalog. Each invocation loads the catalog anew. If two entries share an output or study, the tool's first catalog check refuses the reload and reports [stale status](#the-catalog) where the tool returns it.

This loop requires `jq` and waits on the same `run_id`. If a call fails, the error is on stderr and `$out` is empty.

```bash
catalog=/absolute/path/to/catalog.yaml
run_id=tiny_lm-0123456789abcdef0123456789abcdef
while out=$(phasesweep mcp call await_run --catalog "$catalog" "{\"run_id\": \"$run_id\", \"timeout_seconds\": 600}"); do
  echo "$out" | jq -e '.run.state == "running" and (.run.recovery_required | not)' > /dev/null || break
done
echo "$out" | jq '.run'
```

## Reading status responses

`get_run_status` and `await_run` report process state, phase progress and winner presence. They report failures under `run.failure`. `get_run_results` reports completeness, a top-level `failure` and winner details under the [visibility policy](#security-boundary). The tool output schemas give each field's type and describe most of them.

- `target_finished_trials` is the effective target. It is below the configured `n_trials` when no failure needs the extra [retries](runtime.md#retry-fixed-configurations-and-grids), and above it when the retries already spent leave `n_trials` too few trials for every value of a search it covers, or for every repeat of a started group. When `trial_data_available` is false, trial counts, `remaining_trials` and `target_already_satisfied` are null. A confirmed empty study reports zero counts.
- The [finished trial states](runtime.md#read-status) count toward the target. `remaining_trials` counts the shortfall, including scheduled reruns. It can stay positive when a [partial winner](runtime.md#timeouts-cleanup-and-continuation) is accepted and a replay launches nothing. `attempts_this_run` includes attempts stopped before their trainer launched. `taken_trials` counts finished trials [reused from another phase or an earlier name](runtime.md#reuse-the-parents-result). `finished_trials_before_run`, `finished_trials_this_run` and `taken_trials` add up to `finished_trials_total`. `target_already_satisfied` means that `finished_trials_before_run` and `taken_trials` met the target.
- Counts describe the study addressed by the [reading settings](runtime.md#correct-a-reading-setting) and inherited values. `reread_pending.statement` names changed reading settings or says the phase has yet to run under the current config, as after a rename or search edit. `reread_pending.finished_trials` is an upper bound on the trials the next run can carry forward or read again. If a parent must select again, the estimate assumes it keeps its last winner.

A live `get_run_results` can show winners recorded before final publication. Check completion with `get_run_status` or `await_run`. A terminal MCP read uses that run's frozen snapshot when available. A killed runner that left no snapshot can still report winners from phases its generation completed while that generation is current. If confirmed recovery settles a trial in a frozen snapshot, the verdict comes from the study that launched the attempt. `catalog_status` and the config-match check reflect the current catalog.

A refused, failed or cancelled run can report missing phases while an earlier publication still stands. If `published_generation_id` differs from `represented_generation_id` and the catalog entry still points to the same experiment tree, pass `published_generation_id` to `get_run_results` with the run ID or experiment ID to read the standing publication. Label those winners as belonging to the earlier publication. The response uses that generation's configuration and visibility policy. If it has been superseded, read status by experiment ID for the current published ID.

| Field | Interpretation |
| --- | --- |
| `result_source` | `current_shared_study` for a live read of the shared study, `frozen_run_snapshot` for a terminal run's own snapshot, or `terminal_snapshot_unavailable` for a stopped run without a readable snapshot. In the last case trial counts are null. If the journal becomes unreachable before snapshot capture, such as when a drive goes away mid-run, the run has no snapshot. Live reads refuse an unreachable journal. |
| `current_generation_id`, `published_generation_id` | The current pointer in status and the last-success pointer in status and results, at the live read or at snapshot capture. Either can name another run's generation. |
| `represented_generation_id` | Generation whose winners and completeness the response describes; null when no generation can be represented. |
| `run_wrote_generation` | For an MCP run, whether it wrote its own generation. Without one, the `*_this_run` counters are zero. For a [sweep on disk](#sweeps-started-outside-mcp), whether a current generation exists. Null when the terminal snapshot is unavailable. |
| `winner_generation` | Per-winner enum comparing the source trial's generation: `represented_generation` belongs to the represented generation; `prior_generation` belongs to an earlier one; `unknown` means no represented generation is available for comparison. It is not a generation ID. |
| `winner_source` | The source kind and the winning row's phase and trial number. A phase can select a row taken from another phase. If the config still addresses that study, `phasesweep status CONFIG --trials` shows which trial trained it. |
| `result_context` | `represented_generation` uses that generation's recorded metric name, goal, and phase plan; `current_config` uses the loaded configuration when no recorded semantics are available. |
| `published_config_matches_current` | The same [configuration comparison](runtime.md#read-winners) as `show-winners`. For a frozen result, the represented generation's config snapshot supplies the recorded trainer directory. If that snapshot is unavailable, an exact fingerprint still gives `true`. A mismatch then gives null because the trainer may have moved. `false` marks historical labels. |

When an MCP run writes a generation, both use the same ID. A replay of a matching publication writes no generation, reports that publication's winners and sets the status fields `is_published` and `summary_present` to true. A [replay that publishes](runtime.md#timeouts-cleanup-and-continuation) can write a generation without training. A preflight refusal writes and represents no generation. In `get_run_results`, `missing_phases` lists phases in the result's phase plan with no winner in the response, including winners withheld by publication validation. `all_phases_have_winners` is true when that list is empty. Use `inspect_experiment` for the current catalog plan.

`failure.stage` is `preflight` before the generation is claimed and `execution` afterwards. Unconfirmed process cleanup reports `cleanup` and preserves the original failure and stage under `failure.cause`.

`tracking_unavailable` means PhaseSweep could not use the experiment tracker. For `launch_environment_invalid`, check `failure.remediation` for a problem with the [trainer command or environment](config.md#trainer-contract), [GPU configuration](runtime.md#gpu-isolation) or worker cache. See [tracker outages and worker cache failures](runtime.md#tracker-outages-and-worker-cache-failures) for recovery steps.

A runner stopped by a shutdown signal reads `state: cancelled` with code `cancelled`. Its remediation names the signal. A SIGTERM can come from `cancel_run`, a logout, a host shutdown or a kill, and none of them leaves a record of its own.

If a phase cannot select a [winner from its own or reused trials](runtime.md#reuse-the-parents-result), check the failure code.

- `trials_failed` means a failed trial contributed to the refusal or the streak that stopped the phase. Causes include a trainer crash, a missing or non-finite metric and a failed gate.
- `trials_infeasible` means bound violations alone prevented selection or tripped the failure limit.
- `replay_without_feasible_trial` means recorded trials already met the target and replay found no winner.
- `phase_stopped` means the failure limit or a fatal error stopped the phase in an earlier run, and the config still does not let it continue.

A deadline that leaves no eligible result reports `timeout`. For individual trial reasons, read the launching run's log or use `phasesweep status CONFIG --trials` on the host.

The path-free `remediation` says what happened. A config mismatch names changed keys when available. It gives a step to relay when the failure has a single remedy and often names the run's log. `retryable` is true only when launching again with the same arguments can succeed, including a [timeout](runtime.md#timeouts-cleanup-and-continuation) after a trial finished or saved training that a rerun may resume. For the affected trainer program, tracked environment values or file paths, read the runner log as the operator. A refusal ends it with the CLI's message and any `fix:` line. The [failure types](../src/phasesweep/mcp/failures.py) also define the complete set of codes in the tool output schemas.

`publication_integrity` reports the publication validation recorded in the response; `failed`, `permission_denied` and `unknown` withhold every winner. Terminal responses preserve snapshot-time validation and do not revalidate the current publication tree:

| Value | Meaning |
| --- | --- |
| `ok` | The publication passed validation for this view. |
| `absent` | No publication was recorded in this view. |
| `failed` | Validation failed. For `publication_corrupt`, inspect and restore the publication. |
| `permission_denied` | The server could not read the publishing tree. For `publication_unreadable`, read it as the publishing user or restore read permission. |
| `unknown` | The available snapshot cannot establish validation. Follow the run's `failure.remediation` for cleanup or an unfinished or missing snapshot. |

A stopped run with no failure of its own reports the corresponding publication failure. An active run does not. Either problem blocks a new run before its first trial.

Each winner includes [confound verdicts](runtime.md#confound-verdicts) with counts. `confound.tie` carries `tied_trials` and `within_noise` as counts, plus `pooled_sd` and `df`. Each group in [`tie_groups`](runtime.md#read-winners) identifies its representative trial and filters parameters through `visible_params`. `confound.code_revision` counts distinct code states and those with uncommitted changes. The [recorded commits and patches](runtime.md#trainer-code-state) stay on the host. `incomplete: true` marks a [partial selection after a timeout](runtime.md#timeouts-cleanup-and-continuation).

`observed` contains [report-only measurements](config.md#report-only-observations). For a [repeat-group winner](runtime.md#repeat-groups), MCP returns the reducer, spread and `member_trials`. The repeat key and values stay in the full record.

`cost_advisory` reports a [qualifying cheaper repeat group](runtime.md#confound-verdicts), and `edge_advisory` reports a [search edge](runtime.md#a-winner-at-the-edge-of-the-search). Their status fields distinguish lack of an advisory from unavailable evidence. Only an effective `visible_params: all` policy includes parameter details in these two advisories. `inherited_advisory` reports that the phase's winner did not beat a parent's measurement of its [inherited configuration](runtime.md#reuse-the-parents-result). It omits values under every policy. Use `show-winners` for the full comparison. The advisory and confound calculations use the run's config. Result redaction uses the same effective visibility policy as winner parameters.

Status counts `interrupted_reruns`, the finished reruns of interrupted trials whose trainers launched, and `interrupted_reruns_earlier_attempt`, the subset that scored an earlier attempt's result. Confirmed recovery updates those counts in the frozen snapshot. Results include both counts for each phase with a returned winner. Its `winner_interrupted_rerun` says whether that winner draws on one of those reruns.

Frozen results need no tracking SDK, credentials or remote access.

For MLflow, `get_run_status` and `await_run` report live [`tracking_delivery` counts](mlflow.md#pending-uploads) for the run ID, even after the results snapshot is frozen. For a terminal run with pending delivery, `tracking_delivery.remedy` names the sync command. `tracking_delivery` is null when the launch config has no `mlflow` block or can no longer be read. Delivery counts are available only in status.

## Run state and recovery

A run's handle lives in `state_dir/runs/`. Its saved config, status, lease, recovery files and runner log live in `state_dir/logs/`, separate from the [trainer and engine logs](runtime.md#following-a-run).

[CLI inspection](runtime.md#inspection-commands) shows the current study. For the attempts of an earlier run, open a [copy of the ledger](runtime.md#inspect-the-ledger-with-optuna) in `optuna-dashboard` and filter its trials on the `phasesweep_generation_id` user attribute, which holds the run ID. Both can expose catalog-hidden values and require separate authorization for agent access.

A run's reported `state` and `recovery_required` follow that durable evidence. A run can need recovery while reporting `running` or a terminal state.

![launch_run starts a detached runner. The usual path is running, then succeeded, failed or cancelled. A runner killed in the same PID namespace can leave training for the next launch. A running or terminal state can carry recovery_required. An operator uses recover-run to settle the run.](images/mcp-run-states.svg)

MCP blocks another launch of the same experiment while `state` is `running`. After a reboot, a terminal run can still have `recovery_required: true` without blocking a new launch. Use `recover-run` to settle that record. By default, a live runner or a surviving trainer holding its sweep marker also blocks a different experiment. The other experiment can opt into [concurrent sweeps](runtime.md#journal-access-and-host-locks) with `allow_concurrent_sweeps: true`.

Status, results and cancellation errors give the operator's cleanup remedy and retain the underlying failure. Once recovery settles the run, reads keep its failure diagnosis and identify any missing results. A successful run with uncertain MLflow worker cleanup can still expose its published winners, and its remedy is `recover-run`.

An operator can inspect or remove an abandoned launch with `recover-run`. A later launch can remove it automatically if the launch lease proves no runner can still start. Removal saves any runner log as `state_dir/logs/<run-id>.log.recovered`. If the runner exits before its startup receipt, the launch fails and reports the exit code when available. Read `state_dir/logs/<run-id>.log`.

Nothing restarts a detached run. It survives client disconnects and server restarts while its host session remains alive. When the server can see that a runner died before recording an outcome and there is no cleanup uncertainty, the run reports `failed`. The next authorized launch of that experiment, through MCP or the CLI, [waits for surviving supervised trainers whose results it can use](runtime.md#interrupted-trials-rerun) and keeps their results. Recorded cleanup uncertainty or the loss of a runner in [another PID namespace](#pid-namespaces) can require `recover-run` first. Confirming cleanup stops any surviving trainers it finds. After a reboot a pending result snapshot can still need finalizing. Check `run.recovery_required` before launching again.

For automatic restart use a [service-managed CLI run](runtime.md#leaving-a-sweep-unattended) with the entry's config and working directory. Match the [tracked environment](config.md#trainer-contract) before switching launch methods. An authorized MCP launch can replay a matching CLI publication.

`launch_run` checks [copies](runtime.md#copies-and-backups) and [locks and writable directories](runtime.md#journal-access-and-host-locks) before starting a runner. A busy refusal names the running experiment, its MCP run ID if it has one and the recovery step if needed. If another sweep acquires the lock or starts between the probe and the launch, the runner reports `experiment_busy`.

`another launch or recovery is in progress on this server` means a launch, catalog check or recovery holds the launch lock for this `state_dir`. Retry after it finishes. For lock-directory access failures, see [journal access and host locks](runtime.md#journal-access-and-host-locks).

If `mcp check` or `launch_run` reports unreadable or orphaned records, the server cannot tell which runs are live and refuses every launch. Run the following on the server host as the server user, substituting the affected run ID.

```bash
run_id=tiny_lm-0123456789abcdef0123456789abcdef
pgrep -af "$run_id"
ps axeww | awk -v id="$run_id" '$0 ~ ("[P]HASESWEEP_GENERATION_ID=" id "([[:space:]]|$)") {print $1}'
```

Wait for any listed runner or trial to exit, or stop it after verifying its identity. Move `runs/<run-id>.json` and every `logs/<run-id>.*` file out of `state_dir` only after both commands return nothing.

Run recovery in an operator shell on the machine that holds the catalog. Confirmation prints the trial line of each result or failure it recorded, then `Recovered run <run-id>.` It counts the finished trials whose results could not be read because their tracker did not answer. Once recovery has settled a run, repeating it, with or without `--confirm`, says nothing is left to recover and exits 0; for a run that never stored a terminal snapshot it says instead that the run ended before it recorded its results, which are never rebuilt from the shared study. If Ctrl-C, SIGTERM or SIGHUP interrupts a confirmed recovery, the command stops its workers, prints the command to resume, and exits with 128 plus the signal number. The run keeps blocking launches until recovery finishes. If you redirected a workdir or experiment symlink, restore the link to the launch root named in the diagnostic before recovery. See [interrupted trials](runtime.md#interrupted-trials-rerun).

MLflow recovery checks registered tracking workers before it settles the run. Unconfirmed cleanup requires another pass even when the runner wrote a status. After a reboot, the next launch checks workers during preflight. See [pending MLflow uploads](mlflow.md#pending-uploads).

Use the `run_id` from the recovery message. Pass the catalog whose entry points to the project as it stands now. If you [moved the project or its runs](runtime.md#moving-a-project-or-its-runs), update the entry's `config` path, the config's `workdir` and any explicit `storage` path that changed. Preview, confirmation and live reads by run ID check that the journal belongs to this tree.

- **Missing tree.** Recovery creates nothing at the missing path. Restore the tree or correct the paths first. Create the empty directory named in the refusal only if the run never created its tree or you deleted it.
- **No catalog.** Recovery can use the recorded launch config if it still exists and the original tree holds the run's generation or the generation current at launch. A saved terminal status explicitly reporting that the run claimed no generation also suffices.
- **Runner killed before claiming a generation.** Without a terminal status or an earlier generation, the first run needs `--catalog`. If you renamed the project, move it back to its launch location first. A backup taken before the launch can hold the same prior generation, so that generation alone cannot identify a moved run.

```bash
run_id=tiny_lm-0123456789abcdef0123456789abcdef
phasesweep mcp recover-run --state-dir /absolute/path/to/phasesweep-mcp-state --run-id "$run_id" --catalog /absolute/path/to/catalog.yaml
phasesweep mcp recover-run --state-dir /absolute/path/to/phasesweep-mcp-state --run-id "$run_id" --catalog /absolute/path/to/catalog.yaml --confirm
```

Run the preview first. Without `--confirm`, the command changes nothing. It prints one line for each trial or tracker worker the run left behind: its processes are gone, are still running in the process group it names, or cannot be checked. For a trainer whose guardian still lives to record its exit, the line adds that its result is kept if it finishes first. Confirmation rechecks [process identity](invariants.md#22-a-pid-alone-is-never-authority). A run whose runner is still alive has nothing to recover yet, and both forms refuse it with exit status 75; to end it, use `cancel_run` when permitted. Both forms also exit 75 while another PhaseSweep process uses the experiment, whose trials are then that process's. A process stuck in uninterruptible I/O can ignore SIGKILL until the I/O ends.

> [!WARNING]
> Do not delete run-handle files individually: a run history consists of its handle and every `logs/` sidecar named after its run ID, such as its log, status, config, and lease. Archive that complete set only between campaigns after the run is terminal and no recovery is required.

### Sweeps started outside MCP

A sweep started outside MCP, such as with `phasesweep run`, creates no MCP handle. A `run_id` equal to a catalog experiment ID names the experiment's newest activity, chosen by the rule `get_latest_run` uses: its newest MCP run, which is then read and cancelled exactly as under its own run ID, or the experiment's sweep on disk when that is newer.

`get_latest_run` checks MCP handles for the same ID and resolved artifact root. It reports an active MCP launch or runner first. If the server stopped before spawning its runner, a free launch lease lets a later CLI sweep take precedence. Otherwise it reports the sweep on disk if its lock is held or its current generation has changed since the last MCP run ended, including a CLI replay that restores an earlier publication. Without a final snapshot it compares with the generation seen at launch. The MCP run stays latest when its own generation is still current. An older run's ID keeps its frozen results and any recovery requirement.

Experiment-ID reads check the artifact-root format before reading the pointer. On a mismatch they refuse and name `phasesweep status CONFIG`, which says why. Start with a new `experiment` name and a new explicit ledger.

`get_run_status`, `await_run` and `get_run_results` accept an experiment ID as their `run_id` argument. A response about a sweep on disk takes its outcome, status and winners from a single read of the generation pointers. If the experiment lock is held just before or after that read, status reports `running`. Once the lock is free, a validated publication of the current generation gives `succeeded` even if the final status write failed. Otherwise the recorded outcome gives `succeeded` for a publication, `cancelled` for Ctrl-C, SIGTERM or SIGHUP, and `failed` for any other error or for a sweep killed before it recorded an outcome. `failure` says whether the same launch continues the sweep, as after a signal, a kill or a time limit in which a trial finished. After any other error it names `phasesweep status CONFIG` and the tree's `run.log`, which say why. The next run waits for a trainer that a killed sweep left running and reads its result. `await_run` returns the first terminal state it observes.

Results are a live read (`current_shared_study`) of the generation the pointer names. A sweep started with `--set` overrides or from another directory than the entry's `cwd` reports counts and winners under its recorded config. `published_config_matches_current` reports how that configuration compares with the catalog entry. `recovery_required` is always false, and `cancel_run` refuses the ID. To stop the sweep, press Ctrl-C in the shell that runs it or send SIGTERM to its `phasesweep run` process. If the experiment has never run, `get_latest_run` reports `found: false` and reads and cancellation are refused. If nothing ran at the entry's current artifact root but the ID has MCP runs under another, as after an edited `workdir` or a repointed symlink, all five refuse instead, name the newest of those runs and say that they stay readable by run ID.

An experiment-ID read has the following limits.

- Nothing records when such a sweep started, so `started_at` and `elapsed_seconds` are null, and there is no elapsed time to base a finish estimate on. Use `phasesweep status CONFIG` for unsent MLflow records because `tracking_delivery` is null.
- `sync-tracking` and confirmed `prune` also hold the experiment lock, so status can report `running` during maintenance.
- Overrides that move the output root, such as `--set workdir=...`, put the sweep where the catalog entry cannot see it. A shared journal lock still blocks conflicting launches. If the generation's recorded workdir points elsewhere, restore it to the published root before reading results.
- A server that cannot read the artifact root's lock file refuses these reads until its access is restored.
- Result and status reads of a sweep on disk refuse an [unreachable journal](runtime.md#journal-access-and-host-locks). `get_latest_run` can still report the sweep's state without reading trial rows. `show-winners` can read the publication, and an MCP run that owns the current generation can still answer by experiment ID from its frozen snapshot. `launch_run` refuses before spawning until the operator restores access.
- When a project and its explicit journal move, the sweep's recorded config still names the old journal. MCP refuses to read the sweep on disk until a run writes a generation with the updated journal path. In the meantime, use `phasesweep status CONFIG` on the host. A replay that leaves the existing publication in place keeps its recorded path. See [the declined journal-rebasing request](development.md#declined-requests).

### PID namespaces

Runners and trials belong to the PID namespace that launched them; when a sandbox's namespace ends, so do its processes. A reader in another namespace never probes or signals the recorded PIDs, which name unrelated processes there. It asks the kernel instead: the runner holds a lock on its lease file, `state_dir/logs/<run-id>.launch.lock`, from its spawn until it exits, and the kernel releases it however the runner dies. A held lease reads as a live run like any other, `running` with `recovery_required: false`. A free lease, or a lease file removed by hand, reads as a runner that exited: `recovery_required: true` at once, still blocking launches, until recovery settles the run. The lease file stays until a final status or recovery settles the run.

Cancelling a live runner started in another namespace is refused before anything is marked. The refusal says that it was started in another sandbox or on the host, since a server cannot tell which. To stop it, find the PID of `runner.py --run-id <run-id>` in the host process list and send it SIGTERM.

Run `recover-run` from a host shell outside any sandbox. A free lease proves only the runner process gone, so recovery also proves the runner's group and stale trials gone from the host's initial namespace, without signalling across namespaces; from inside another sandbox it refuses and names the host shell. A recorded process is told apart from an unrelated one by its start time, so a browser's sandboxed processes with colliding PIDs do not block the proof; a process in a recorded process group has no recorded start time and still blocks. If a host process blocks the proof, recovery names its PID: retry after it exits. See [process identity](invariants.md#22-a-pid-alone-is-never-authority) and [dead runners](invariants.md#23-a-killed-runner-can-leave-training-for-the-next-launch) for the matching rules.

## Security boundary

Tools accept experiment IDs, run IDs and documented control arguments. Anyone with direct tool access can exercise the [catalog permissions](#the-catalog), including via `phasesweep mcp call`. The request for user authorization is an instruction to the agent.

`visible_params` filters sampled parameter values. A withheld value in a winner's `params` appears as `<redacted>` under its parameter name, with `params_redacted: true` on that winner. `inspect_experiment` exposes search-space key names. When a winner is returned, its metric and `observed` measurements stay visible under every parameter policy.

No tool returns raw trainer logs, a failed trial's reason (which can quote its `stderr.log`), result files, trainer commands, storage locations, or unredacted fixed or inherited values. Keep secrets, private paths, and data identifiers out of searchable choices unless the catalog is meant to expose them.

> [!NOTE]
> Training still runs with the authority of the operator-authored command; MCP restricts agent inputs and outputs, not the trainer process itself.
