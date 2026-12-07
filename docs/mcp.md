# MCP operator guide

The optional PhaseSweep MCP server exposes only experiments an operator has listed in a reviewed catalog. It launches detached local processes and stores durable run IDs, so a client disconnect or server restart does not end an approved run. See [MCP setup](mcp_setup.md) for installation and client-owned configuration, including [reaching the server over SSH](mcp_setup.md#over-ssh).

The server runs over local stdio on Linux and macOS. Cancellation and recovery use [native process identity](invariants.md#22-a-pid-alone-is-never-authority) to distinguish groups that are gone, safe to signal, or require operator inspection.

## The catalog

The catalog maps opaque agent-visible IDs to operator-owned experiment YAML paths.

```yaml
state_dir: /absolute/path/to/phasesweep-mcp-state
max_concurrent_runs: 1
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

The catalog and experiment YAML each reject unknown fields and duplicate keys. At startup the server validates both. If the catalog itself cannot be parsed or its `state_dir` is unusable, startup exits with code 2. If an individual experiment fails to load, the server prints its ID and remedy on stderr and serves the entries it could load. The failed ID still supports run reads, lookup and cancellation according to its catalog permissions. Inspection of that experiment and launches across the whole catalog are refused.

Each catalog-backed tool checks the catalog and experiment files for edits when called. A valid edit takes effect on that call. A detached run keeps its launch snapshot, subject to the cancellation and visibility rules below. A refused reload keeps the held catalog's cancellation and visibility policies, blocks inspection of any entry whose config changed, and blocks all launches until the files validate. Run `phasesweep mcp check --catalog <catalog>` for the diagnostic. Changing `state_dir` requires a restart. Until then the server keeps the previous catalog and refuses launches.

Catalog-backed reads expose `catalog_status.stale`, `reload_refusal` (`invalid` or `state_dir_changed`) and a path-free `remediation` naming affected IDs. While stale, `list_experiments` reports `capabilities.launch: false` for every entry. A successful reload clears the flag. The server logs accepted and refused reloads on stderr.

These are all accepted catalog fields. Entry paths expand `~`; relative `state_dir`, `experiments[].config` and `experiments[].cwd` paths resolve against the directory containing the catalog, independently of the server's launch directory.

| Key | Type and default | Behavior |
|---|---|---|
| `state_dir` | Path; required | Private durable handles, logs, audit entries and frozen snapshots. Startup and a successful `mcp check` provision and probe the directory; see the fresh-state rules below. |
| `max_concurrent_runs` | Integer, at least 1; `1` | Maximum live sweeps across the shared `state_dir`, including other servers using that state. This does not set a phase's trial parallelism or assign GPUs. |
| `experiments` | Nonempty list of objects; required | Use one catalog entry per engine output and study namespace. Aliases are rejected. |
| `experiments[].id` | String; required | Unique case-sensitive agent-visible identifier matching `[A-Za-z0-9_-]+`, such as `tiny_lm`, of at most 199 characters so the run IDs minted from it fit in a filename. For an MLflow-backed experiment, the limit is 188 so the run ID fits in its MLflow winner tag. It need not equal the experiment YAML's `experiment` name. |
| `experiments[].config` | Path; required | Existing experiment YAML file, kept operator-only. Its configuration must satisfy the detached-run storage/path rules below. |
| `experiments[].cwd` | Path or `null`; `null` | Detached-run working directory. Unset/null uses the resolved experiment file's parent directory. See the [trainer contract](config.md#trainer-contract) for precedence with `execution.cwd`. A missing detached-run directory fails entry validation at startup or on reload. Its disappearance alone does not trigger a reload. A startup failure leaves historical results readable by run ID with sampled parameters redacted. An entry can still load and serve saved results after its separate `execution.cwd` disappears. |
| `experiments[].description` | String, at most 500 characters; `""` | Purpose shown to the agent during catalog discovery; paths and secrets do not belong here. |
| `experiments[].allow` | Object; `{}` | Permission block with all child permissions false by default; omitting it leaves the entry read-only. |
| `experiments[].allow.launch` | Boolean; `false` | Permit detached launches for this entry; concurrency and experiment-busy checks still apply. |
| `experiments[].allow.cancel` | Boolean; `false` | Permit cancellation of this entry's active runs. A run needs permission at launch and at cancellation. A later grant does not cover runs already launched, and a later revocation applies once the edited catalog loads. For an ID that failed to load at startup, every catalog entry with that ID must grant cancellation. If the entry leaves the catalog, the launch-time permission applies. A refusal tells the operator how to stop a [verified runner](#pid-namespaces) with SIGTERM from a host shell, or gives the [`recover-run` step](#run-state-and-recovery) if the runner has exited. |
| `experiments[].allow.from_phase` | Boolean; `false` | Permit a launch with `from_phase`; also requires `allow.launch` and compatible published winners for the earlier phases the remaining phases inherit. It does not waive resume checks. A launch refused over an earlier phase's missing winner names the `from_phase` to launch with instead: that phase, or none when it is the first. |
| `experiments[].visible_params` | `none`, `all`, or list of strings; `none` | Control sampled winner parameter values returned to agents. An allowlist uses exact parameter names; surrounding whitespace is stripped, duplicate names removed and blank names rejected. Keep `none` unless exposing values is intended. A run's results show a value only when both the policy at its launch and the current one allow it, and none once its entry leaves the catalog. |

MCP experiments need persistent storage, `auto` or a `journal:///` URL; the catalog rejects `storage: null`, whose in-memory study cannot be monitored or resumed across processes. Relative `workdir`, journal and `execution.cwd` paths resolve against the experiment file's directory, as they do for the CLI, so the server, the detached runner and a CLI operator address the same artifact tree. Each run records that directory at launch and resolves its configuration snapshot against it. The trainer's working directory is part of the study fingerprint, so a CLI run shares the MCP runs' study only when started from the entry's `cwd`, unless the experiment sets `execution.cwd`.

The detached runner runs PhaseSweep's runner script under the server's own interpreter with `-P` in the private state directory, so no project-local code runs before it records its process identity. It inherits the environment of the server or `phasesweep mcp call` process with `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP` and `PYTHONEXECUTABLE` removed. It adds `-s` if the server has disabled the user site. The [trainer contract](config.md#trainer-contract) uses that environment as its starting point, so a trainer that needs `PYTHONPATH` gets it from `env.PYTHONPATH`. Choose the server's `PATH` in [client setup](mcp_setup.md#3-configure-your-client).

## Fresh MCP state

`state_dir` is private and owner-only. A new path or an empty private directory can be initialized with the current format marker. Existing run data with no marker or a marker declaring another format requires a fresh path. The PhaseSweep version that wrote an intact older directory can still read it. If the marker is unreadable or malformed, restore the marker from a backup and restore the server account's access to it.

## Tool workflow

When a user asks for PhaseSweep, call `get_guide` first. It returns the [agent instructions](../src/phasesweep/mcp/agent_prompt.md) as plain text. The packaged `phasesweep_run_and_monitor` prompt returns the same text.

Catalog operations use an experiment ID, except `explain_config`:

1. `list_experiments(limit?, cursor?)` discovers the reviewed catalog, 50 entries per page by default and at most 100; pass the returned `next_cursor` as `cursor` until it is null.
2. `inspect_experiment(experiment_id)` returns an approved experiment's phase shape, metric descriptor, and permissions. It never launches work.
3. After explicit user authorization, `launch_run(experiment_id, from_phase?)` starts the detached run and returns its durable `run_id`.
4. `get_latest_run(experiment_id)` is the reconnection lookup when a client lost a run ID. It returns the newest handle for that catalog experiment, or `found: false` with a null `run` when no matching run exists. Stop there if reconnecting. A missing handle does not authorize a replacement launch.
5. `explain_config(key?)` is for config-authoring help and needs no catalog entry. It returns the configuration reference for a key and every key below it, the same entries as `phasesweep explain` with the section rules and shared-block descriptions that govern them in `rules`, except that `phases` returns every entry below it where the CLI prints a compact index, or the top-level keys when `key` is omitted, together with the general notes of `phasesweep explain --notes` in `notes` (empty when a key was given). When `found` is false it lists the `closest` documented keys. It describes the schema, never an approved experiment's config, and returns no paths or values.

Use the run ID for each lifecycle tool:

```text
get_run_status(run_id)
await_run(run_id, timeout_seconds)
get_run_results(run_id)
cancel_run(run_id)
```

Launch returns a top-level `run_id`; `get_latest_run` nests it under `run`, and that `run.run_id` serves status and results after a reconnect:

```json
{
  "experiment_id": "tiny_lm",
  "catalog_status": {"stale": false, "reload_refusal": null, "remediation": null},
  "found": true,
  "run": {
    "run_id": "tiny_lm-0123456789abcdef0123456789abcdef",
    "state": "running",
    "started_at": "2026-01-01T00:00:00Z",
    "recovery_required": false,
    "runner_observable": true,
    "failure": null
  }
}
```

`await_run` defaults to a client-safe 20 seconds and accepts 5 to 600. Its response is the `get_run_status` payload plus `reason`, why the wait returned (`recovery_required`, `terminal`, `phase_completed` when a phase gained a winner, or `timeout`), and `changed`, true when the run state, recovery flag, trial counts or winner presence moved during the wait. Repeat with the same `run_id` while `run.state` is `running` and `run.recovery_required` is false, including after `reason: phase_completed`. If `run.recovery_required` is true, stop monitoring and report the step in `run.failure.remediation`. Call `get_run_results` when the run is terminal.

`cancel_run` sends SIGTERM to the runner's process group, waits up to 40 seconds, then sends SIGKILL. The wait covers [cleanup of the trial's helpers](runtime.md#timeouts-cleanup-and-continuation). A successful call returns `state`, `cleanup_confirmed` (null for an already terminal run) and `recovery_required`, with a `failure` naming the operator's step when recovery is required. Unconfirmed cleanup returns a tool error with the same [recovery instruction](#run-state-and-recovery) as `get_run_status`. If cancellation cannot stop the runner, the saved remedy [names it](#pid-namespaces). Clear the cause on the host first. A process in uninterruptible I/O ignores SIGKILL until the I/O ends. A runner with no saved process identity, or one that is unobservable with no recorded cleanup failure, is refused without signalling. See [PID namespaces](#pid-namespaces).

`get_run_results` is pinned to the requested run. A plain `phasesweep run` can publish winners without creating an MCP run record. Use the [CLI inspection commands](runtime.md#inspection-commands) for those results.

### Calling a tool from a shell

`phasesweep mcp call` runs one tool of a catalog in the calling process, without an MCP client, for scripting or debugging a tool call:

```bash
phasesweep mcp call list_experiments --catalog /absolute/path/to/catalog.yaml
phasesweep mcp call inspect_experiment --catalog /absolute/path/to/catalog.yaml '{"experiment_id": "tiny_lm"}'
```

The optional last argument is a JSON object of tool arguments and defaults to `{}`. The call goes through the server's own dispatch, so the strict input schema, redaction and [audit log](#audit-log) apply as for a connected client, except that its audit records read `transport: "cli"`, and the catalog's permissions are the only authority: `launch_run` here starts a real detached run. Exit code 0 prints the result on stdout: the structured result as JSON, or the text for `get_guide`. Exit code 1 prints the tool error on stderr, the same text a client receives in its `isError` result. Exit code 2 means a tool name `phasesweep mcp call --help` does not list, an argument that is not a JSON object, a missing MCP extra, or a catalog that cannot be loaded as a whole; an entry that fails alone is reported on stderr and the call runs against the entries that load, with `catalog_status.stale` true.

A `launch_run` call from a shell outside the host's initial PID namespace, such as a sandboxed agent shell, prints a warning: the runner belongs to that namespace and ends when it does, so launch a run that must last from a shell outside any sandbox (see [PID namespaces](#pid-namespaces)).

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

`get_run_status` and `await_run` report the process state, phase progress and whether each phase has a winner. `get_run_results` reports completeness and winner details, including metric semantics and sampled parameters allowed by the [visibility policy](#security-boundary). When `trial_data_available` is false, `trials`, trial counters, `remaining_trials`, and `target_already_satisfied` are `null`. `target_finished_trials` remains known. It is the target the engine completes the phase at: the configured `n_trials`, except that a seeded `random` phase with `repeats` drops its [retry headroom](runtime.md#retry-fixed-configurations-and-grids) once no failed member owes a retry, so 3 repeat values with `n_trials: 4` complete at 3. A confirmed empty study reports zero counts. `trials` uses the [CLI's trial states](runtime.md#inspection-commands). `finished_trials_total`, `finished_trials_before_run` and `finished_trials_this_run` count `COMPLETE`, `INFEASIBLE` and `FAIL`. `remaining_trials` includes the scheduled reruns counted under `WAITING`. `attempts_this_run` counts all attempts the queried generation started, including those stopped before their trainer launched. `interrupted_reruns` counts the finished trials that rerun an interrupted trial, and `interrupted_reruns_earlier_attempt` those of them scored from a result an earlier attempt wrote; both are zero when no interruption touched the phase, and a trial `recover-run` settles in a frozen result adds to them as a live read counts it. Counts reflect the study addressed by the [reading settings](runtime.md#correct-a-reading-setting) and inherited values. Returning to an earlier reading shows the rows that study already holds. For a pending re-read in an empty study, `reread_pending.statement` names the changed settings and any condition on the parent's winner. `reread_pending.finished_trials` counts finished trials the next run can reuse, either by carrying a recorded outcome or by reading its evidence again. `reread_pending` is null without a pending re-read.

For a terminal run, results come from the terminal snapshot captured for that run, not from a later mutable study. This keeps a run's observed outcome stable after another launch, a catalog edit, or a new publication. If a frozen trial still needs an evidence verdict, confirmed recovery takes it from the study that launched the attempt, even after a later re-read changes how the same training scores. `catalog_status` describes the current catalog reload state separately from those frozen scientific facts. A terminal snapshot that is absent or unreadable remains unavailable; it is not reconstructed from the current ledger. Availability fields may be unknown when an observation was not possible and must not be treated as available.

Read provenance and labels together; the tool's output schema also describes every field:

| Field | Interpretation |
| --- | --- |
| `result_source` | `current_shared_study` for a live read of the shared study, `frozen_run_snapshot` for a terminal run's own snapshot, `terminal_snapshot_unavailable` for a stopped run without a readable snapshot, whose counts are then untrusted. |
| `current_generation_id`, `published_generation_id` | The current and last-success pointers at the live read or at snapshot capture; either can name another run's generation. |
| `represented_generation_id` | Generation whose winners and completeness the response describes; null when no generation can be represented. |
| `run_wrote_generation` | In status and results: whether the queried run wrote its own generation; the `*_this_run` counts describe that generation and are zero when it wrote none, and the winners of a run that wrote none are an earlier generation's. Null when the terminal snapshot is unavailable. |
| `winner_generation` | Per-winner enum comparing the source trial's generation: `represented_generation` belongs to the represented generation; `prior_generation` belongs to an earlier one; `unknown` means no represented generation is available for comparison. It is not a generation ID. |
| `winner_source` | The source kind, phase and trial number that supplied this winner. A carried winner does not establish that the requested run measured it again. |
| `result_context` | `represented_generation` uses that generation's recorded metric name, goal, and phase plan; `current_config` uses the loaded configuration when no recorded semantics are available. |
| `published_config_matches_current` | Whether the producing configuration matches the corresponding prefix of the current phase plan. Appended phases preserve agreement; changed producing phases or metric semantics do not. `false` marks historical labels; null does not establish a match. |

A run [writes a generation](runtime.md#timeouts-cleanup-and-continuation), named by its run ID, only when it launches a trial or publishes, and then represents that generation. A run that launches nothing because the publication holds its winners under the same config writes no generation and succeeds: it represents the published generation that holds those winners, so `is_published` and `summary_present` are true, `run_wrote_generation` is false and its `*_this_run` counts are zero. A run refused before its first trial also writes no generation and represents none: `represented_generation_id` is null, and `is_published`, `summary_present` and `run_wrote_generation` are false.

A failed run's `failure.stage` follows the same claim. It is `preflight` while the run has not claimed its generation, so it launched no trial and wrote no generation, and `execution` once it has. A refusal such as a fingerprint mismatch, a lowered `n_trials`, a recorded abort, an unavailable tracking target, a busy experiment or an artifact-root conflict therefore reports `preflight`, in whichever phase it arises, unless an earlier phase of the same run already launched a trial. A finished trial whose tracker gave no answer about its evidence reports `tracking_unavailable`: at `execution` from the run that met the outage, and at `preflight` from each later run until the tracker answers; its training is kept either way. When process cleanup could not be confirmed, the failure's stage is `cleanup` and the original failure sits under `failure.cause` with its own stage.

A phase that ends without a trial inside every metric bound and constraint fails with one of three codes, read from its recorded trials. `trials_failed` means a trial counted `FAIL`, because its trainer exited nonzero, its objective could not be extracted, its metric was not finite or it failed a gate, or a failure streak that included one aborted the phase. `trials_infeasible` means the trainer ran but only `INFEASIBLE` trials kept the phase from a winner, either at the end of the phase or in the streak that aborted it. `replay_without_feasible_trial` means the phase's recorded trials already met `n_trials`, so the run launched no trial, and those trials hold no feasible one. A deadline that leaves no feasible trial reports `timeout` instead.

Besides `code`, `stage` and any `cause`, a `failure` carries `retryable`, the `actor` who must act (`agent` or `operator`) and a path-free `remediation`: in one or two sentences, the few ways out, each either the agent's (launch again, with or without `from_phase`, or wait) or the operator's (the config key, file or `recover-run` step to change), with the phase name and any bound the engine records, such as the lowest `n_trials` a study accepts. It is written from the failure's code, type, action and those recorded values, never from an engine exception's own text, which can name host paths or sampled values; the run's log keeps that detail (the same advice the CLI prints) for the operator. The codes are `fingerprint_mismatch`, `artifact_root_conflict`, `study_schema_mismatch`, `storage_unavailable`, `tracking_unavailable`, `published_study_missing`, `trial_target_refused`, `launch_environment_invalid` (no trial could start: `execution.cwd` is not a directory, the trial command's program is not found, the trainer environment cannot be composed, or the configured GPU isolation cannot be honored; the run's log names the fix), `resume_refused` (a phase the launch skips has no usable winner), `winner_unusable` (a saved winner or generation record cannot be read or reused), `trial_evidence_missing` (a recorded trial's files, provenance or trainer input is missing or changed), `experiment_busy`, `trials_failed`, `trials_infeasible`, `replay_without_feasible_trial`, `timeout`, `cleanup_uncertain`, `cancelled`, `result_snapshot_unavailable` (set at read time for a stopped run without a readable snapshot), `publication_not_committed`, `publication_corrupt` and `publication_unreadable` (recorded when the run itself fails on a publication that does not validate or cannot be read, and set at read time for a stopped run with no failure of its own when `publication_integrity` is `failed` or `permission_denied`), `run_stopped` (an operational failure no narrower code names, such as several different preflight refusals at once; the run's log lists them) and `internal_error` (an unexpected exception).

`get_run_results` measures `missing_phases` and `all_phases_have_winners` against the represented generation's plan. The config-match comparison is refreshed on terminal reads; the scientific facts stay frozen.

`publication_integrity` reports the publication validation recorded in the response; `failed`, `permission_denied` and `unknown` withhold every winner. Terminal responses preserve snapshot-time validation and do not revalidate the current publication tree:

| Value | Meaning |
| --- | --- |
| `ok` | The publication passed validation for this view. |
| `absent` | No publication was recorded in this view. |
| `failed` | A recorded publication failed validation. A stopped run with no failure of its own reports `publication_corrupt`, which asks the operator to inspect and restore it; until then a new run of the experiment fails before its first trial. A run still running reports no failure for it. |
| `permission_denied` | The server process could not read the publishing tree for validation. A stopped run with no failure of its own reports `publication_unreadable`, which asks the operator to read it as the publishing user or restore read permission; until then a new run of the experiment fails before its first trial. A run still running reports no failure for it. |
| `unknown` | The run's terminal snapshot cannot establish an answer. The run reports `cleanup_uncertain` while its process cleanup requires recovery, and `result_snapshot_unavailable` otherwise, including for an unfinished snapshot that recovery completes. |

Every winner carries frozen [confound verdicts](runtime.md#confound-verdicts) with counts and remedies. `evaluation_point` includes `axis`, `distinct_values` and `winner_value`. `survivorship` includes `ranked`, `infeasible` and `failed` counts and `failed_trials`. `tie` reports `tied_trials` and `within_noise` counts, with `pooled_sd` and `df` when the check used a noise band. `code_revision` counts `generations`, distinct `trees` (a commit's files without the sweep config), `dirty` and `unknown` revisions. `tie_groups` gives each [overlapping repeat group](runtime.md#inspection-commands)'s representative trial, params, gap, `combined_se` and `threshold`. Params follow `visible_params`. A null `tie_groups` means the retained trial details were unavailable at capture. The remaining trial evidence stays in the full winner record. `incomplete: true` marks a [partial population left by a timeout](runtime.md#timeouts-cleanup-and-continuation).

`observed` contains [report-only measurements](config.md#report-only-observations). For a [repeat-group winner](runtime.md#repeat-groups), MCP returns the reducer, spread and `member_trials`. The repeat key and values stay in the full record.

`cost_advisory` reports a [cheaper repeat group](runtime.md#confound-verdicts) when `cost_key` is set and the comparison finds one. Parameter details appear only under `visible_params: all`. Other policies return a generic advisory for the operator to inspect with `show-winners`. `cost_advisory_status` distinguishes an unset key (`not_configured`), missing or mismatched evidence (`unavailable`), a checked comparison with no cheaper qualifying group (`no_cheaper_configuration`), and an advisory (`available`). Terminal snapshots retain the advisory, status and overlapping group details captured for that run.

A non-null `edge_advisory` gives the [search-edge warning](runtime.md#retry-fixed-configurations-and-grids) under the same `visible_params` rule as `cost_advisory`. `edge_advisory_status` is `available` with an advisory, `not_at_edge` when no parameter qualifies, and `unavailable` when the trials or the producing config could not be read at capture. A non-null `inherited_advisory` says that no trial beat [the configuration the phase inherited](runtime.md#retry-fixed-configurations-and-grids) as a parent's winner measured it. It is one value-free sentence under every `visible_params` policy, because that configuration's values are fixed or inherited ones, which no tool returns ([security boundary](#security-boundary)); the operator's `show-winners` gives the values and the ways on. It is null when the winner is better, no parent measured that configuration, or the producing config could not be read. Live and frozen reads compute these advisories and the confound remedies under the run's own config, so editing the catalog entry after launch changes `published_config_matches_current`, not the advice or remedies.

Each result phase repeats the status counts `interrupted_reruns` and `interrupted_reruns_earlier_attempt`, and `winner_interrupted_rerun` says whether a trial the winner stands on is one of those reruns. They are zero and false when no interruption touched the phase or its trials could not be read.

`recovery_required: true` means the operator needs to act. Follow the step in `failure` and see [run state and recovery](#run-state-and-recovery). `runner_observable: false` concerns a `running` run in another [PID namespace](#pid-namespaces).

Frozen scientific reads need no tracking SDK, credentials, or remote access.

For MLflow, `get_run_status` and `await_run` count delivery records and run creations owned by the queried run, plus an older pending attempt upload the run shares and, for a run whose runner died before saving its outcomes, its summary run's record, as the scoped `sync-tracking` they name counts and sends it. `get_run_results` omits delivery counts. Once a run with pending records has ended, `tracking_delivery.remedy` counts pending records and unconfirmed run creations separately and names `phasesweep sync-tracking CONFIG --generation RUN_ID` with the run's original config. The active run holds the experiment lock that command needs. `tracking_delivery` is null when the launch config has no `mlflow` block or can no longer be read. See [result delivery and recovery](mlflow.md#result-delivery-and-recovery) for what counts as pending, how a later run sends it, and what to do when MLflow refuses a record.

## Run state and recovery

Each run has a UUID-bearing handle under `state_dir/runs/`, plus private log, saved-config, terminal-status, heartbeat, and recovery sidecars under `state_dir/logs/`. This control-process log is separate from trainer logs and the engine's `run.log` in the experiment workdir. Operators can [follow progress](runtime.md#following-a-run) or run `phasesweep status CONFIG --trials` from the entry's `cwd`, with its `config` as CONFIG, since the trainer's directory is part of the study fingerprint; this table describes the current study. For historical winners read `get_run_results(run_id)`. Plain `phasesweep status CONFIG` reports the workdir and ledger path. Host-side trial tables and the ledger include values hidden by the catalog and require separate authorization for agent access. The per-phase `trials.csv` reflects the study that last refreshed it. To inspect the trials a historical run launched, open its producing studies in a copy of the Optuna ledger and filter their trials by the `phasesweep_generation_id` user attribute equal to the run ID.

The server records a process identity and coordinates launch across servers sharing one state directory. It retains an uncertain-cleanup reservation when it cannot prove a detached process group has stopped. Cancellation uses the saved identity and can require confirmation of cleanup; a stale PID alone is never considered authority to signal another process.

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

A run requiring recovery holds its concurrency slot and blocks another launch of the same experiment. Status and results return the operator's remedy in `failure`, with any underlying failure in `failure.cause`. A refused cancellation returns the same cleanup remedy and preserves the diagnosis for readers in other PID namespaces. Once cleanup is confirmed, reads retain the recorded failure and identify any missing results. For a runner-recorded `cleanup_uncertain` failure, reads report the settled cleanup with `recovery_required: false` once any snapshot recovery is finished. A successful run whose MLflow tracking worker has uncertain cleanup still exposes its published winners. Follow its remedy to sync tracking and confirm recovery.

If a runner never saved its identity, status points to `recover-run`, with which an operator can inspect or remove the abandoned preparation. The next permitted launch also removes it if the launch lease proves the runner can no longer start. Removing it preserves any runner log as `state_dir/logs/<run-id>.log.recovered`. If the runner exits while the server awaits its startup receipt, the launch call reports its exit code and records the run as failed. Read `state_dir/logs/<run-id>.log` for the runner's error. If the server imported PhaseSweep only through `PYTHONPATH`, install PhaseSweep for the server's interpreter so the runner can import it from its sanitized environment. Busy or capacity refusals name the blocking runs and their remedies. See [PID namespaces](#pid-namespaces) for an unobservable runner.

Nothing restarts a detached run. It outlives the client and the server, but a runner killed within one host boot, by the OOM killer or `kill -9` for example, leaves the run `running` with `recovery_required: true` until `recover-run --confirm` settles it. After a host reboot, the change in boot ID proves the earlier runner and its trial processes are gone. A run from the earlier boot with no status record reads `failed` with `recovery_required: false`. A pending result snapshot or recorded unconfirmed cleanup can still require recovery. Check `run.recovery_required` and follow the reported remedy before launching again. The next `launch_run` reruns the interrupted trials first.

For a sweep that restarts by itself, run `phasesweep run` under a service manager as in [leaving a sweep unattended](runtime.md#leaving-a-sweep-unattended), with the entry's `config` and its `cwd` as the working directory. That run and MCP launches of the experiment refuse each other through its lock: the service's run exits 75 and retries while an MCP run holds it, and an MCP run fails `experiment_busy` while the service's run holds it. Their trainer environments can differ too, the unit's `Environment=` lines against the server's own `PATH` and `LANG`, and then whichever runs second is refused as a [changed trainer environment](runtime.md#resolve-a-changed-study-or-trainer-environment), an exit 1 that leaves the unit stopped, so pin `PATH` and `LANG` under the experiment's `env` before its first trial. MCP reads cannot follow the service's run, which leaves no run record; once its sweep is complete, `launch_run` launches no trial and `get_run_results` reports the winners it published.

Run recovery from an operator shell on the machine that holds the catalog. Confirmation reports the process groups terminated, trials settled, and each completed result kept by phase, trial and value. It reports how many trials remain pending if their tracker cannot answer. The next launch checks their evidence before training. If recovery already settled cleanup and the run has no immutable result snapshot, another `recover-run` reports that no further cleanup or result repair is available. Ctrl-C, SIGTERM or the SIGHUP of a dropped SSH session during a confirmed recovery stops the workers it started, prints `phasesweep: stopped. Rerun the same command to finish the recovery:` with the command on a line of its own, and exits 128 plus the signal number; the run stays reserved until that command finishes. See [interrupted trials](runtime.md#interrupted-trials-rerun).

With MLflow, recovery checks registered tracking workers before finalizing the snapshot and releasing the slot. If it cannot confirm worker cleanup while reading evidence, looking up a run or sending results, the command fails and leaves the run reserved for another pass, even when the runner wrote a status. After a reboot, the next launch checks the worker during preflight. Confirmation reports delivered and pending MLflow records. See [result delivery and recovery](mlflow.md#result-delivery-and-recovery) for how to send the remainder.

Set `run_id` to the durable ID named in the recovery remedy.

```bash
run_id=tiny_lm-0123456789abcdef0123456789abcdef
phasesweep mcp recover-run --state-dir /absolute/path/to/phasesweep-mcp-state --run-id "$run_id"
```

Without `--confirm`, the command only inspects the run and reports the actions it would take. Each inspected trial process group is reported once, identified by its attempt, phase, trial, PID and PGID. The report says whether confirmation would terminate it if still alive, reconcile without signalling, or refuse cleanup. With persistent storage, waiting for an orphaned trainer to exit successfully lets recovery keep its result. The preview says so when confirmation would otherwise terminate it. It names a stored-PGID fallback when the original leader has exited or its PID was reused, and explicitly spares a group whose PGID has been reused by an unrelated leader. An earlier boot or host proof that foreign-namespace processes are absent requires no signal. Confirmation checks the process evidence again before acting. If the runner is still alive, the command refuses and names its PID and process group. Stop it with `cancel_run` if the run should end, or clear the cause on the host when cancellation could not stop it, then repeat the command.

> [!WARNING]
> Do not delete run-handle files individually: a run history consists of its handle and every `logs/` sidecar named after its run ID, such as its log, status, config, and heartbeat. Archive that complete set only between campaigns after the run is terminal and no recovery is required.

### PID namespaces

Runners and trials belong to the PID namespace that launched them; when a sandbox's namespace ends, so do its processes. A reader in another namespace cannot use the recorded PIDs to establish liveness or signal them. The run stays `running`, holds its slot, and reports `runner_observable: false`; cancellation and recovery refuse when they cannot establish cleanup. While the launching sandbox runs, an operator can cancel or recover from inside it. A step that names the runner to the operator gives its recorded PID and process group only when it is written in the host's initial namespace, where a host shell reads the same numbers; written in a container or sandbox it names the run id. Find the `runner.py --run-id <run-id>` command line in the host process list to identify the runner's PID.

The runner refreshes a heartbeat file under `state_dir/logs/` every 15 seconds, from before its process identity is saved until its final status is written. A reader that cannot observe the runner, finds no final status, and sees that heartbeat missing or more than 120 seconds old reports `recovery_required: true`: the runner has probably stopped, so the agent stops monitoring and the operator should check it and recover from a host shell. The run still reads `running` and keeps its slot, because a stale heartbeat is not proof of death; no read writes, signals, or recovers anything on the strength of it, and a reader that can check the recorded process, from the runner's own namespace or by a host shell's proof that it is gone, relies on that check instead. A host suspend pauses refreshes, so after resuming from one longer than two minutes the flag can read true for up to 15 seconds while the runner is alive; a later read clears it.

After that sandbox ends, run `recover-run` from a host shell outside any sandbox. The host's initial namespace can prove the recorded runner and stale trials gone without signalling across namespaces. A read proving only the runner gone reports `recovery_required: true`; only recovery checks trial cleanup and settles the run. If a host process blocks that proof, recovery names it: inspect it with the supplied `ps` command and retry after it exits. See [process identity](invariants.md#22-a-pid-alone-is-never-authority) and [dead-runner reservations](invariants.md#23-a-dead-runner-stays-live-until-recovery-decides) for the matching rules.

## Security boundary

Tools take catalog experiment IDs, run IDs and their documented control arguments; the operator-authored catalog maps experiments to configs.

No tool returns raw trainer logs, a failed trial's reason (which quotes the last line of its `stderr.log`), result files, commands, storage locations, or unredacted fixed/inherited values. Keep secrets, private paths, and data identifiers out of searchable categorical choices unless exposing them is an intentional catalog decision.

> [!NOTE]
> Training still runs with the authority of the operator-authored command; MCP restricts agent inputs and outputs, not the trainer process itself.

Clients that support resources can read `phasesweep://catalog` for the first catalog page.

### Audit log

Every `launch_run` and `cancel_run` call that passes the input schema, refused or not, appends one JSON line to `audit.jsonl` in `state_dir`. A record holds a timestamp, the tool, its outcome (`success` or `error`), the safe arguments and resolved identifiers, small state summaries before and after (live-run count, run state), and for an error its type and redacted message. It holds no paths, commands, environment values, logs or sampled parameters. `session_id` is one random ID per server or `phasesweep mcp call` process. `transport` records how the call arrived, with a matching `actor`: `stdio` and `local-stdio` for a connected client served by `phasesweep mcp serve` or `phasesweep-mcp`, `cli` and `local-cli` for `phasesweep mcp call`. Filter on `transport` to tell an operator's shell call from a client session.
