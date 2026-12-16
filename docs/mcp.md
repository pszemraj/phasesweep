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

The server validates the catalog and experiment files at startup. Both reject unknown fields and duplicate keys. An invalid catalog, including one entry with an invalid `id`, `description` or `visible_params`, or an unusable `state_dir` prevents startup and exits 2. If an entry fails on its own, the server reports its ID and remedy on stderr and serves the valid entries in full, launches included; an `id` two entries share fails the second, and neither is served. Only tools called for the failed ID refuse, naming the entry and directing the operator to `mcp check`; `list_experiments` leaves it out and names it in `catalog_status.remediation`. Saved-run reads and lookup still work, and cancellation by a saved run ID follows the permissions below.

Catalog-backed tools check for edits and changes to resolved paths on every call, including symlink targets for configs, working directories, artifact roots and journals. A change takes effect on that call, and an entry an edit breaks fails alone, as at startup. The server refuses the whole reload only when the catalog file does not validate, when two entries resolve to one experiment's output or study (catalog order decides which of the two fails, so an edit could move the failure onto an entry with a live run), or when `state_dir` changed. A refused reload keeps the previous catalog for reads and cancellation, blocks inspection of entries whose config changed, and blocks all launches; an entry whose root or journal changed stays unavailable. Run `phasesweep mcp check --catalog CATALOG` for the diagnostic. Its lock-directory notice wraps to the terminal width and stays on one line when redirected. A changed `state_dir` also requires a server restart. After a project [moves](runtime.md#storage-and-locks), point its entry's `config` at the new place: a run belongs to the tree it launched in while a tree holding the run's generation still stands there, and to the entry's tree holding it once none does, so `get_latest_run`, reads by run ID and reads of a CLI-started sweep answer as before and keep the entry's `visible_params`, except a CLI-started sweep whose explicit journal moved with the project ([sweeps started outside MCP](#sweeps-started-outside-mcp)). An entry pointed at a tree that does not hold the run is told, for its experiment ID, that it has no run at the output location its entry names now, and reads by run ID redact the winners. A copy of the project is not the run's tree while the original stands, even when the copy's catalog shares the original's `state_dir`, as a copied `init-catalog` catalog does: its `get_latest_run` reports the copy's own sweep on disk, reads by run ID redact the winners, `cancel_run` refuses the original's run and signals nothing, and `launch_run` is refused, naming that run, until it ends. `mcp recover-run` reads a run's config where it was at launch, and only while the tree there holds the run's generation or the one current at its launch, or the run claimed none; after its project or its `workdir` moved, that config is gone, names a new project at the old path or names a tree that is no longer there, so it refuses before touching the old place and names the step: rerun it with `--catalog CATALOG`, a catalog whose entry names the project, tree and journal where they are now. A catalog whose entry names a copy of the run's still-standing tree is refused, since the copy's records name the original's trainers.

Catalog-backed reads expose `catalog_status.stale`, `reload_refusal` (`invalid` or `state_dir_changed`) and a path-free `remediation` naming affected IDs. `stale` is true only for a refused reload; while stale, `list_experiments` reports `capabilities.launch: false` for every entry. A failed entry alone leaves `stale` false and sets `remediation` in `list_experiments` and in `get_latest_run` for that ID. A successful reload clears the flag. The server logs accepted and refused reloads on stderr.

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
| `experiments[].allow.cancel` | Boolean; `false` | Permit cancellation of this entry's active runs. The entry's value at cancellation decides, so a grant or a revocation covers runs already launched once the edited catalog loads. For an ID that failed to load, the run needs permission at launch and every catalog entry with that ID must grant cancellation. If the entry leaves the catalog or its ID is pointed at another experiment's output, the launch-time permission applies; an entry naming a copy of the run's still-standing project never cancels it. A refusal tells the operator how to stop a [verified runner](#pid-namespaces) with SIGTERM from a host shell, or gives the [`recover-run` step](#run-state-and-recovery) if the runner has exited. |
| `experiments[].allow.from_phase` | Boolean; `false` | Permit a launch with `from_phase`; also requires `allow.launch` and compatible published winners for the earlier phases the remaining phases inherit. It does not waive resume checks. A launch refused over an earlier phase's missing winner names the `from_phase` to launch with instead: that phase, or none when it is the first. |
| `experiments[].visible_params` | `none`, `all`, or list of strings; `none` | Control sampled winner parameter values returned to agents. An allowlist uses exact parameter names; surrounding whitespace is stripped, duplicate names removed and blank names rejected. Keep `none` unless exposing values is intended. Run-ID reads show a value only when both that run's launch policy and the current catalog policy allow it, and none once its entry leaves the catalog. An experiment ID reads its [newest activity](#sweeps-started-outside-mcp). When that is the sweep on disk, the read takes the represented generation's launch policy from its `reproducibility.json`, so replacing MCP `state_dir` cannot loosen it. When that is an MCP run, it reads as that run's ID does: a no-write replay's run ID uses its own launch policy, and the experiment ID then follows it. Plain CLI generations follow the current catalog policy. Both read paths check the latest loaded policy after reading results. The run handle records the resolved artifact root at launch. Reassigning an ID, editing its config's `workdir` or repointing a symlink to another root gives it no access to the old root's sampled values, so earlier runs then read with values hidden. If a run's saved config is unavailable, its frozen results remain readable with values hidden. |

MCP experiments need [persistent storage](runtime.md#storage-and-locks). The catalog rejects `storage: null` because an in-memory study cannot be monitored or resumed across processes. Each run records the experiment file's directory at launch and resolves its config snapshot against it. To share the study with the CLI, start from the entry's `cwd` or set [`execution.cwd`](config.md#trainer-contract).

Install PhaseSweep for the interpreter that runs the server or `phasesweep mcp call`. The detached runner uses that interpreter and strips `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP` and `PYTHONEXECUTABLE` from the calling process's environment. It records its identity before entering the project directory. See the [launch invariant](invariants.md#9-nothing-runs-before-its-process-identity-is-durable) for interpreter isolation. Use `env.PYTHONPATH` when the trainer needs it, following the [trainer contract](config.md#trainer-contract). Choose the server's `PATH` in [client setup](mcp_setup.md#3-configure-your-client).

## Fresh MCP state

`state_dir` is created owner-only (mode `0700`). A new path or an empty directory can be initialized with the current format marker. Existing run data with no marker or a marker declaring another format requires a fresh path. The PhaseSweep version that wrote an intact older directory can still read it. If the marker is unreadable or malformed, restore the marker from a backup and restore the server account's access to it.

## Tool workflow

The server instructs agents to use these tools only when the user asks for PhaseSweep in the conversation. Call `get_guide` first. It returns the [agent instructions](../src/phasesweep/mcp/agent_prompt.md) as plain text. The `phasesweep_run_and_monitor` prompt returns the same text.

1. Discover approved experiments with `list_experiments`, which returns the whole catalog. Clients that support resources can read the same list from `phasesweep://catalog`.
2. Read the chosen experiment's phase plan, metric and permissions with `inspect_experiment(experiment_id)`.
3. Get explicit authorization to launch the chosen experiment. Then call `launch_run(experiment_id, from_phase?)` and keep its top-level `run_id`. Relay its `warning` when present. It means the server or the shell running `phasesweep mcp call` is outside the host's initial PID namespace, and the runner ends when that namespace does. Use a host shell or host server for runs that must outlast a sandbox. See [PID namespaces](#pid-namespaces).
4. Follow that ID with `await_run`. Use `get_run_status(run_id)` for a single status check and `get_run_results(run_id)` for terminal results. Call `cancel_run(run_id)` only at the user's request and when permitted.

Use `get_latest_run(experiment_id)` when reconnecting without the run ID, or to find a sweep the operator started with `phasesweep run`, whose `run.run_id` is then the experiment ID (see [sweeps started outside MCP](#sweeps-started-outside-mcp)). Resume monitoring with `run.run_id` if found. It returns only the newest run; no tool lists older ones, which stay readable by the IDs a client kept. If it returns `found: false` and `run: null`, stop. A missing handle gives no permission to launch a replacement.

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

`await_run(run_id, timeout_seconds?)` defaults to 20 seconds and accepts 5 to 600. It returns the status payload and a `reason` of `recovery_required`, `terminal`, `phase_completed` (a phase gained a winner), or `timeout`. The `changed` flag tracks changes in state, recovery, trial counts and winner presence. Repeat while `run.state` is `running` and `run.recovery_required` is false, including after `phase_completed`. The terminal states are `succeeded`, `failed` and `cancelled`. If recovery is required, stop monitoring and report `run.failure.remediation`.

Use `explain_config(key?)` for [configuration help](config.md#reference-lookups) without an experiment ID. It gives the key and its descendants with their section rules, including the full `phases` tree. Omit the key for top-level entries and general notes. An unknown key returns `found: false` and the `closest` keys. The tool describes the schema and exposes no experiment config values.

`cancel_run` sends SIGTERM to the runner's process group and allows up to 40 seconds for [trial cleanup](runtime.md#timeouts-cleanup-and-continuation) before escalating to SIGKILL. A successful response includes `state`, `cleanup_confirmed` (null when the run already ended) and `recovery_required`. A refusal or unconfirmed cleanup gives the operator's next step. Cancellation needs a saved runner identity in the server's own PID namespace to signal it; a runner started in another namespace, a different sandbox or the host seen from a sandboxed server, is [refused](#pid-namespaces) without signalling.

### Calling a tool from a shell

`phasesweep mcp call` runs one catalog tool in the calling process for scripting or debugging. `phasesweep mcp call --help` shows the JSON arguments for each tool without a catalog or a running server. See [connection verification](mcp_setup.md#4-verify-the-connection) for a shell call that lists the catalog. To inspect a specific experiment, pass its ID as a tool argument.

```bash
phasesweep mcp call inspect_experiment --catalog /absolute/path/to/catalog.yaml '{"experiment_id": "tiny_lm"}'
```

The optional last argument is a JSON object of tool arguments and defaults to `{}`. The call goes through the server's own dispatch, so the strict input schema and redaction apply as for a connected client, and the catalog's permissions are the only authority: `launch_run` here starts a real detached run. Exit code 0 prints the result on stdout: the structured result as JSON, or the text for `get_guide`. Exit code 1 prints the tool error on stderr, the same text a client receives in its `isError` result. Exit code 2 means a tool name `phasesweep mcp call --help` does not list, an argument that is not a JSON object, a missing MCP extra, or a catalog that cannot be loaded as a whole. If entries fail independently, the command reports them on stderr and serves the entries that load. `catalog_status.stale` stays false. Two entries sharing an output or study cause a [catalog-wide refusal](#the-catalog) and set `stale` to true.

To wait longer than one `await_run` call allows, repeat with the same `run_id` until the run reaches a terminal state or needs recovery:

```bash
catalog=/absolute/path/to/catalog.yaml
run_id=tiny_lm-0123456789abcdef0123456789abcdef
while out=$(phasesweep mcp call await_run --catalog "$catalog" "{\"run_id\": \"$run_id\", \"timeout_seconds\": 600}"); do
  echo "$out" | jq -e '.run.state == "running" and (.run.recovery_required | not)' > /dev/null || break
done
echo "$out" | jq '.run'
```

The loop ends when the run reaches a terminal state, requires recovery, or a call fails; in the last case the error is already on stderr and `$out` is empty.

## Reading status responses

`get_run_status` and `await_run` report process state, phase progress and winner presence. They report failures under `run.failure`. `get_run_results` reports completeness, a top-level `failure` and winner details under the [visibility policy](#security-boundary). The tool output schemas describe each field.

- `target_finished_trials` is the effective target. It can be below configured `n_trials` when seeded random repeats leave extra [retry budget](runtime.md#retry-fixed-configurations-and-grids) unused. When `trial_data_available` is false, trial counts, `remaining_trials` and `target_already_satisfied` are null. A confirmed empty study reports zero counts.
- Finished counts include `COMPLETE`, `INFEASIBLE` and `FAIL`. Remaining work includes scheduled reruns. `attempts_this_run` includes attempts stopped before their trainer launched. See the [trial states](runtime.md#inspection-commands) for details.
- Counts describe the study addressed by the [reading settings](runtime.md#correct-a-reading-setting) and inherited values. When a re-read is pending, `reread_pending.statement` names the changes and any dependency on a parent's winner. `reread_pending.finished_trials` counts finished trials the next run can reuse by carrying their outcome or reading their evidence again.

A live `get_run_results` can show winners already recorded for the represented generation before a final publication. `get_run_results` is pinned to the requested run. Use `get_run_status` or `await_run` to check whether the run has finished. A terminal MCP read uses the run's frozen snapshot when available. An absent or unreadable snapshot stays unavailable. If confirmed recovery settles a trial in a snapshot, the verdict comes from the study that launched the attempt. `catalog_status` and the config-match check reflect the current catalog.

| Field | Interpretation |
| --- | --- |
| `result_source` | `current_shared_study` for a live read of the shared study, `frozen_run_snapshot` for a terminal run's own snapshot, `terminal_snapshot_unavailable` for a stopped run without a readable snapshot, whose counts are then null. A run whose journal could not be reached when it stopped, as when its drive went away mid-run, has no snapshot, and a live read of a journal that cannot be reached is refused, rather than either reporting no trials. |
| `current_generation_id`, `published_generation_id` | The current and last-success pointers at the live read or at snapshot capture; either can name another run's generation. |
| `represented_generation_id` | Generation whose winners and completeness the response describes; null when no generation can be represented. |
| `run_wrote_generation` | For a run ID, whether the run has written its own generation. If it has not, the `*_this_run` counters are zero. For an [experiment ID](#sweeps-started-outside-mcp), whether a current generation exists. Null when the terminal snapshot is unavailable. |
| `winner_generation` | Per-winner enum comparing the source trial's generation: `represented_generation` belongs to the represented generation; `prior_generation` belongs to an earlier one; `unknown` means no represented generation is available for comparison. It is not a generation ID. |
| `winner_source` | The source kind, phase and trial number that supplied this winner. A carried winner does not establish that the requested run measured it again. |
| `result_context` | `represented_generation` uses that generation's recorded metric name, goal, and phase plan; `current_config` uses the loaded configuration when no recorded semantics are available. |
| `published_config_matches_current` | The same [configuration comparison](runtime.md#read-winners) as `show-winners`. For a frozen result, the represented generation's config snapshot supplies the recorded trainer directory. If that snapshot is unavailable, an exact fingerprint still gives `true`. A mismatch then gives null because the trainer may have moved. `false` marks historical labels. |

A [generation](runtime.md#timeouts-cleanup-and-continuation) an MCP run writes takes its run ID. A successful replay of a matching publication writes no generation and reports that publication's winners. Its status has `is_published` and `summary_present` set to true. A preflight refusal writes and represents no generation. In `get_run_results`, `missing_phases` lists phases in the result's phase plan with no winner in the response. A phase also counts as missing if publication validation withheld its winner. `all_phases_have_winners` is true when that list is empty. Use `inspect_experiment` for the current catalog plan.

`failure.stage` is `preflight` before the generation is claimed and `execution` afterwards. A tracker outage during evidence collection reports `tracking_unavailable` at execution. Later runs that cannot yet read the retained evidence report it at preflight. A worker-cache preparation failure reports `launch_environment_invalid`, `retryable: false` and the operator's cache-repair step. Unconfirmed process cleanup reports `cleanup` and preserves the original failure and stage under `failure.cause`.

A runner stopped by a shutdown signal reads `state: cancelled` with code `cancelled`. Its remediation names the signal and what can send it, for SIGTERM `cancel_run`, a logout, a host shutdown or a kill, because none of them leaves a record of its own.

A phase that ends without a trial inside every metric bound and constraint fails with one of three codes, read from its recorded trials. `trials_failed` means a trial counted `FAIL`, because its trainer exited nonzero, its objective could not be extracted, its metric was not finite or it failed a gate, or a failure streak that included one aborted the phase. `trials_infeasible` means the trainer ran but only `INFEASIBLE` trials kept the phase from a winner, either at the end of the phase or in the streak that aborted it. `replay_without_feasible_trial` means the phase's recorded trials already met `n_trials`, so the run launched no trial, and those trials hold no feasible one. A deadline that leaves no feasible trial reports `timeout` instead.

Use `failure.actor` to decide who acts, then follow the path-free `remediation`: `agent` means the way out is the agent's own next call, and `operator` means the agent relays the operator's step and launches again only after it is done. `retryable` is true only when launching again with the same arguments can succeed; an agent failure that is not retryable, such as `resume_refused`, names the `from_phase` to launch with instead. For details such as the affected trainer program, tracked environment values or file paths, read the runner log as the operator; a refusal ends it with the message and `fix:` line the CLI prints for the same error. The [failure types](../src/phasesweep/mcp/failures.py) also define the complete set of codes in the tool output schemas.

`publication_integrity` reports the publication validation recorded in the response; `failed`, `permission_denied` and `unknown` withhold every winner. Terminal responses preserve snapshot-time validation and do not revalidate the current publication tree:

| Value | Meaning |
| --- | --- |
| `ok` | The publication passed validation for this view. |
| `absent` | No publication was recorded in this view. |
| `failed` | Validation failed. For `publication_corrupt`, inspect and restore the publication. |
| `permission_denied` | The server could not read the publishing tree. For `publication_unreadable`, read it as the publishing user or restore read permission. |
| `unknown` | The available snapshot cannot establish validation. Follow the run's `failure.remediation` for cleanup or an unfinished or missing snapshot. |

A stopped run with no failure of its own reports the corresponding publication failure. An active run does not. Either problem blocks a new run before its first trial.

Each winner includes [confound verdicts](runtime.md#confound-verdicts) with counts and remedies. Each group in [`tie_groups`](runtime.md#read-winners) identifies its representative trial and filters parameters through `visible_params`. `incomplete: true` marks a [partial selection after a timeout](runtime.md#timeouts-cleanup-and-continuation).

`observed` contains [report-only measurements](config.md#report-only-observations). For a [repeat-group winner](runtime.md#repeat-groups), MCP returns the reducer, spread and `member_trials`. The repeat key and values stay in the full record.

`cost_advisory` reports a [qualifying cheaper repeat group](runtime.md#confound-verdicts), and `edge_advisory` reports a [search edge](runtime.md#retry-fixed-configurations-and-grids). Their status fields distinguish lack of an advisory from unavailable evidence. Only an effective `visible_params: all` policy includes parameter details in these two advisories. `inherited_advisory` reports that the phase's winner did not beat a parent's measurement of its [inherited configuration](runtime.md#retry-fixed-configurations-and-grids). It omits values under every policy. Use `show-winners` for the full comparison and remedies. The advisory and confound calculations use the run's config. Result redaction uses the same effective visibility policy as winner parameters.

Both status and results count `interrupted_reruns`, the finished reruns of interrupted trials whose trainers launched, and `interrupted_reruns_earlier_attempt`, the subset that scored an earlier attempt's result. Confirmed recovery updates those counts in the frozen snapshot. `winner_interrupted_rerun` says whether the winner draws on one of those reruns.

`recovery_required: true` means the operator needs to act. Follow the step in `failure` and see [run state and recovery](#run-state-and-recovery).

Frozen scientific reads need no tracking SDK, credentials, or remote access.

For MLflow, `get_run_status` and `await_run` report live `tracking_delivery` counts, including after the scientific results freeze. The `pending` total covers uploads and run creations in the scope of [delivery for this run ID](mlflow.md#result-delivery-and-recovery). That scope can include an equivalent older upload the run shares and a bound summary run whose delivery record is still owed after closeout. Pending delivery leaves scores and winners available. `get_run_results` omits delivery counts.

For a terminal run with work pending, `tracking_delivery.remedy` lists pending records and unconfirmed run creations separately. It gives the operator `phasesweep sync-tracking CONFIG --generation RUN_ID` for the run's original config. The command needs the experiment lock. `tracking_delivery` is null when the launch config has no `mlflow` block or can no longer be read.

## Run state and recovery

Each run has a UUID-bearing handle in `state_dir/runs/` and its runner log, saved config, status, lease and recovery files in `state_dir/logs/`. The runner log is separate from the experiment's [trainer and engine logs](runtime.md#following-a-run).

[CLI inspection](runtime.md#inspection-commands) shows the current study. For historical attempts, follow the [agent prompt's ledger instructions](../src/phasesweep/mcp/agent_prompt.md). Both can expose catalog-hidden values and require separate authorization for agent access.

A run's reported `state` and `recovery_required` follow that durable evidence. Within one host boot, a run moves like this:

```mermaid
flowchart TD
    launch["launch_run"] --> saved["handle saved before the runner starts"]
    saved -->|"runner saves its process identity and the server acknowledges it"| running["state: running"]
    running -->|"runner records its final status and result snapshot after confirmed cleanup"| terminal["state: succeeded, failed, or cancelled"]
    running -->|"runner gone without a final status, cleanup unconfirmed, or snapshot unfinished"| reserved["state: running<br/>recovery_required: true"]
    saved -->|"server stops before the runner saves its identity"| unsettled["state: running<br/>recovery_required: true"]
    reserved -->|"operator runs recover-run and confirms"| terminal
    unsettled -->|"operator runs recover-run and confirms, or the next launch_run finds that no runner can still start"| removed["abandoned launch removed"]
```

A run awaiting recovery may still have trials running, so it blocks another launch of that experiment, and of any experiment whose config does not set `allow_concurrent_sweeps: true`. Status, results and cancellation errors give the operator's cleanup remedy and retain the underlying failure. Once recovery settles the run, reads keep its failure diagnosis and identify any missing results. A successful run with uncertain MLflow worker cleanup can still expose its published winners. Follow its remedy to sync tracking and confirm recovery.

An operator can inspect or remove an abandoned launch with `recover-run`. A later launch can remove it automatically if the launch lease proves no runner can still start. Removal saves any runner log as `state_dir/logs/<run-id>.log.recovered`. If the runner exits before its startup receipt, the launch fails and reports the exit code when available. Read `state_dir/logs/<run-id>.log`.

Nothing restarts a detached run. It survives a client disconnect and server restart while its host session remains alive. If the runner dies without a status within one boot, it keeps blocking launches until recovery. After a reboot, a run with no status reads `failed` because the boot ID proves the processes are gone. A pending result snapshot or unconfirmed cleanup can still require recovery. Check `run.recovery_required` before launching again. The next launch reruns interrupted trials first.

For automatic restart use a [service-managed CLI run](runtime.md#leaving-a-sweep-unattended) with the entry's config and working directory. A CLI run and an MCP run cannot hold the same experiment lock. `launch_run` probes that lock before it starts a runner: it refuses an entry whose tree is a copy of a project that still stands, while a sweep or a trainer it started runs there or for good when the copy shares that project's journal or MLflow runs, before it reports that project's lock or sweep ([copies](runtime.md#storage-and-locks)); it refuses while another process, such as a CLI run, holds the lock, refuses a lock file it cannot read, refuses a lock directory the runner could not use with the operator's `PHASESWEEP_LOCK_DIR` step, and refuses a `workdir` or journal directory the runner could not write. If a file occupies a required directory path, the refusal names that file as a config error. It also refuses while another sweep runs on the machine, CLI or MCP, or another of this state's runs is live or awaits recovery, unless the experiment's config sets `allow_concurrent_sweeps: true` ([one sweep at a time](runtime.md#storage-and-locks)); the refusal names the running experiments, this state's runs by `run_id` for `await_run`, and the recovery step for a run that needs it. A runner that still meets a held lock or another sweep, after that probe, reports `experiment_busy`, and the CLI exits 75 for either. Before switching launch methods, match any variable the config lists in `execution.inherit_env` ([tracked trainer environment](runtime.md#resolve-a-changed-study-or-trainer-environment)). After a CLI run publishes, an authorized MCP launch can replay the publication and report its winners if the same config still matches.

The error `another launch is in progress` means the launch lock for this `state_dir` is held. A launch, catalog check or recovery can hold it. Retry once that operation finishes. For a lock-directory access failure, point `PHASESWEEP_LOCK_DIR` at a directory the server can write. See [storage and locks](runtime.md#storage-and-locks).

If `mcp check` or `launch_run` reports unreadable or orphaned records, the server cannot tell which runs are live and refuses every launch. Run the following on the server host as the server user, substituting the affected run ID.

```bash
run_id=tiny_lm-0123456789abcdef0123456789abcdef
pgrep -af "$run_id"
ps axeww | awk -v id="$run_id" '$0 ~ ("[P]HASESWEEP_GENERATION_ID=" id "([[:space:]]|$)") {print $1}'
```

Wait for any listed runner or trial to exit, or stop it after verifying its identity. Move `runs/<run-id>.json` and every `logs/<run-id>.*` file out of `state_dir` only after both commands return nothing.

Run recovery in an operator shell on the machine that holds the catalog. Confirmation reports process cleanup, settled trials and retained results by phase, trial and value. It counts results still pending because their tracker could not answer. Once recovery has settled a run, repeating it, with or without `--confirm`, says nothing is left to clean up and exits 0; for a run that never stored a terminal snapshot it also says the run's results are unavailable, since they are never rebuilt from the shared study. If Ctrl-C, SIGTERM or SIGHUP interrupts a confirmed recovery, the command stops its workers, prints the command to resume, and exits with 128 plus the signal number. The run keeps blocking launches until recovery finishes. If you redirected a workdir or experiment symlink, restore the link to the launch root named in the diagnostic before recovery. See [interrupted trials](runtime.md#interrupted-trials-rerun).

With MLflow, recovery checks registered tracking workers before finalizing the snapshot and settling the run. If it cannot confirm worker cleanup while reading evidence, looking up a run or sending results, the command fails and leaves the run awaiting another pass, even when the runner wrote a status. After a reboot, the next launch checks the worker during preflight. Confirmation reports delivered and pending MLflow records. See [result delivery and recovery](mlflow.md#result-delivery-and-recovery) for how to send the remainder.

Set `run_id` to the durable ID named in the recovery remedy, and pass the catalog whose entry names the run's project, and in its `workdir` the run's artifact tree, where they are now, as the remedy does: recovery opens the run's tree there, whether the project moved, the `workdir` moved alone, or neither. Set `workdir` in the entry's config to its current location. If an explicit journal moved or its relative path changed, update `storage` there too. Preview, confirmation and live reads by run ID use that journal and check that it belongs to the tree. A tree still missing where the entry names it is refused with that step, and recovery creates nothing there: a killed runner leaves nothing that tells a tree that moved from one it never created. For a run that never created its tree, or whose tree was deleted, the refusal names the empty directory to create before recovering. Without `--catalog` it uses the config recorded at launch only while that tree holds the run's generation or the one current at its launch, so the first run of an experiment killed before it claimed a generation needs the catalog. A run killed before its claim leaves no generation of its own, and every copy of the project taken before the run holds the one current at its launch, so once its project is renamed nothing in it proves it the run's: move it back to where the run launched it and recover it there.

```bash
run_id=tiny_lm-0123456789abcdef0123456789abcdef
phasesweep mcp recover-run --state-dir /absolute/path/to/phasesweep-mcp-state --run-id "$run_id" --catalog /absolute/path/to/catalog.yaml
phasesweep mcp recover-run --state-dir /absolute/path/to/phasesweep-mcp-state --run-id "$run_id" --catalog /absolute/path/to/catalog.yaml --confirm
```

Run the preview first: without `--confirm` the command only reports the actions, leaving out any with a count of zero, and ends with the `--confirm` command that performs them. The preview identifies each trial group by attempt, phase, trial, PID and PGID, then says whether confirmation would terminate, reconcile or refuse it. The preview counts finished trainers whose results it will read; confirmation counts only the results it recorded. Waiting for a trainer to exit successfully can keep its result. Confirmation rechecks [process identity](invariants.md#22-a-pid-alone-is-never-authority). If the runner is still alive, stop it with `cancel_run` when permitted or follow the host instruction. A process stuck in uninterruptible I/O can ignore SIGKILL until the I/O ends.

> [!WARNING]
> Do not delete run-handle files individually: a run history consists of its handle and every `logs/` sidecar named after its run ID, such as its log, status, config, and lease. Archive that complete set only between campaigns after the run is terminal and no recovery is required.

### Sweeps started outside MCP

A sweep started outside MCP, such as with `phasesweep run`, creates no MCP handle. A `run_id` equal to a catalog experiment ID names the experiment's newest activity, chosen by the rule `get_latest_run` uses: its newest MCP run, which is then read and cancelled exactly as under its own run ID, or the experiment's sweep on disk when that is newer. The rest of this section covers the sweep on disk.

`get_latest_run` checks MCP handles for the same ID and resolved artifact root. It reports an active MCP launch or runner first. If the server stopped before spawning its runner, a free launch lease lets a later CLI sweep take precedence. Otherwise it reports the sweep on disk if its lock is held or its current generation has changed since the last MCP run ended, including a CLI replay that restores an earlier publication. Without a final snapshot it compares with the generation seen at launch. The MCP run stays latest when its own generation is still current. An older run's ID keeps its frozen results and any recovery requirement.

Experiment-ID reads check the artifact-root format before reading the pointer. A mismatch gives the CLI's refusal without exposing paths. Start with a new `experiment` name and a new explicit ledger.

`get_run_status`, `await_run` and `get_run_results` accept an experiment ID as their `run_id` argument. A response about a sweep on disk takes its outcome, status and winners from a single read of the generation pointers. If the experiment lock is held just before or after that read, status reports `running`. Once the lock is free, a validated publication of the current generation gives `succeeded` even if the final status write failed. Otherwise the recorded outcome gives `succeeded` for a publication, `cancelled` for Ctrl-C, SIGTERM or SIGHUP, and `failed` for any other error or for a sweep killed before it recorded an outcome. After cancellation or failure, the operator can rerun the same `phasesweep run` command. Failure also names `phasesweep status CONFIG`. `await_run` returns the first terminal state it observes.

Results are a live read (`current_shared_study`) of the generation the pointer names. A sweep started with `--set` overrides or from another directory than the entry's `cwd` reports counts and winners under its recorded config. `published_config_matches_current` reports how that configuration compares with the catalog entry. `recovery_required` is always false, and `cancel_run` refuses the ID. To stop the sweep, press Ctrl-C in the shell that runs it or send SIGTERM to its `phasesweep run` process. If the experiment has never run, `get_latest_run` reports `found: false` and reads and cancellation are refused. If nothing ran at the entry's current artifact root but the ID has MCP runs under another, as after an edited `workdir` or a repointed symlink, all five refuse instead, name the newest of those runs and say that they stay readable by run ID.

An experiment-ID read has the following limits.

- Nothing records when such a sweep started, so `started_at` and `elapsed_seconds` are null, and there is no elapsed time to base a finish estimate on. `tracking_delivery` is null too; `phasesweep status CONFIG` reports its unsent MLflow records.
- `sync-tracking` and confirmed `prune` also hold the experiment lock, so status can report `running` during maintenance.
- Overrides that move the output root, such as `--set workdir=...`, put the sweep where the catalog entry cannot see it. A shared journal lock still blocks conflicting launches. If the generation's recorded workdir points elsewhere, restore it to the published root before reading results.
- A server that cannot read the artifact root's lock file refuses these reads and asks the operator to restore access.
- A sweep whose journal cannot be reached, behind a dangling link or missing, as on a drive that is not mounted, is refused by these reads, which ask the operator to restore the ledger, rather than reported as holding no trials, as CLI `status` refuses it. `get_latest_run` reads only the lock and the generation pointer, so it still reports the sweep's state, as `show-winners` still reads the publication, and an MCP run that owns the current generation still answers by experiment ID from its frozen snapshot. `launch_run` refuses the sweep before spawning and asks the operator to mount or restore what it cannot reach.
- A sweep whose project moved with its explicit journal after the sweep ran is refused with that reason: its generation recorded the journal at the old place. The operator reads it with `phasesweep status CONFIG`, and these reads work again after a run with trials left to train, which records a new generation ([declined](development.md#declined-requests)).

### PID namespaces

Runners and trials belong to the PID namespace that launched them; when a sandbox's namespace ends, so do its processes. A reader in another namespace never probes or signals the recorded PIDs, which name unrelated processes there. It asks the kernel instead: the runner holds a lock on its lease file, `state_dir/logs/<run-id>.launch.lock`, from its spawn until it exits, and the kernel releases it however the runner dies. A held lease reads as a live run like any other, `running` with `recovery_required: false`. A free lease, or a lease file removed by hand, reads as a runner that exited: `recovery_required: true` at once, still blocking launches, until recovery settles the run. The lease file stays until a final status or recovery settles the run.

Cancelling a live runner started in another namespace is refused before anything is marked, with one sentence that says it was started in a different sandbox or on the host, since a server cannot tell which, and names the operator's way to stop it: find the PID of `runner.py --run-id <run-id>` in the host process list and send it SIGTERM. A step that names the runner gives its recorded PID and process group only when the server runs in the host's initial namespace, where a host shell reads the same numbers.

Run `recover-run` from a host shell outside any sandbox. A free lease proves only the runner process gone, so recovery also proves the runner's group and stale trials gone from the host's initial namespace, without signalling across namespaces; from inside another sandbox it refuses and names the host shell. A recorded process is told apart from an unrelated one by its start time, so a browser's sandboxed processes with colliding PIDs do not block the proof; a process in a recorded process group has no recorded start time and still blocks. If a host process blocks the proof, recovery names it: inspect it with the supplied `ps` command and retry after it exits. See [process identity](invariants.md#22-a-pid-alone-is-never-authority) and [dead runners](invariants.md#23-a-dead-runner-stays-live-until-recovery-decides) for the matching rules.

## Security boundary

Tools take catalog experiment IDs, run IDs and their documented control arguments. The operator-authored catalog maps experiments to configs. The server enforces the catalog's launch and cancellation permissions. The request for user authorization is an instruction to the agent. A caller with direct tool access, including through `phasesweep mcp call`, can exercise the permissions the catalog grants.

`visible_params` filters sampled parameter values. A withheld value in a winner's `params` appears as `<redacted>` under its parameter name, with `params_redacted: true` on that winner. `inspect_experiment` exposes search-space key names. When a winner is returned, its metric and `observed` measurements stay visible under every parameter policy.

No tool returns raw trainer logs, a failed trial's reason (which can quote its `stderr.log`), result files, trainer commands, storage locations, or unredacted fixed or inherited values, except that a launch refusal names a file that blocks a required directory. Keep secrets, private paths, and data identifiers out of searchable choices unless the catalog is meant to expose them.

> [!NOTE]
> Training still runs with the authority of the operator-authored command; MCP restricts agent inputs and outputs, not the trainer process itself.
