# Runtime behavior

PhaseSweep runs an ordered experiment on one Linux or macOS host. CPU-only runs are supported. On Linux, `/proc` must belong to the controller's own PID namespace and its PID 1 must be readable. On hosts using `hidepid`, exempt the operator through its `gid=` option. See [storage and locks](#storage-and-locks) for host coordination and [process identity](invariants.md#22-a-pid-alone-is-never-authority) for how recovery verifies which processes it can signal.

## Output layout

For `workdir: ./runs` and `experiment: demo`, PhaseSweep writes under `runs/demo/` beside the config file:

```text
demo/
  .gitignore
  .ignore
  .phasesweep.lock                # experiment lock
  .phasesweep-demo-<digest>.lock  # with storage: auto; otherwise beside the explicit journal
  artifact_root_binding.json
  run.log
  study.journal                   # storage: auto
  generation.yaml
  last_successful_generation.yaml
  attempts/
  tracking/<generation-id>/       # tracker records, when present
    attempts/<attempt-id>/        # native MLflow binding and creation intent
    delivery/                    # MLflow delivery records
    cleanup-receipts/            # MLflow cleanup receipts
    operations/<operation-id>/   # diagnostics for a re-read or an operation outside a trial
  code/
    <diff-sha256>.patch           # each distinct uncommitted diff of the trainer's work tree, owner-only
  generations/
    <generation-id>/
      generation.yaml
      config.snapshot.yaml
      reproducibility.json
      summary.yaml
      phases/<phase>/winner.yaml
  <phase>/
    trials.csv
    trial_00000__<attempt-id>/  # {trial_dir} and PHASESWEEP_TRIAL_DIR, named by the attempt that opened it
      trainer_config.yaml       # yaml_file only
      overrides.json            # json_file only; nested trainer_config with overrides applied
      overrides_resolved.json
      result.json               # when produced by the trainer
    attempts/<attempt-id>/      # one per attempt: PhaseSweep's own records, never the trainer's
      attempt_lifecycle.json
      process_identity.json
      evidence_baseline.json    # evidence paths and stamps, launch time, and W&B destination
      command.txt
      environment.json          # with execution.record_env
      stdout.log
      stderr.log
      wandb-worker.stderr.log   # or mlflow-worker.stderr.log: a failed tracker worker's stderr
      retained-evidence-v2/     # measured local files and additional files saved by prune
```

PhaseSweep keeps the attempt records separately so a trainer can clear its output directory, including `overrides_resolved.json`. **Before replaying `command.txt` by hand, redirect the trainer's outputs to a fresh directory.** The command can contain absolute paths, so changing your working directory alone may still overwrite the winner's files. PhaseSweep saves the local files used to score each attempt, so a [different reading](#correct-a-reading-setting) still sees the original measurements. Replaying the command can still destroy a checkpoint or other output. In `trials.csv`, `user_attr:phasesweep_trial_dir` identifies the trainer's directory and `attempt_dir` identifies PhaseSweep's records for that attempt.

`last_successful_generation.yaml` points to the immutable generation that represents the latest successful result. Use its `generation_id` to find the generation's `summary.yaml` and per-phase `winner.yaml` in the tree above. The summary lists each winner's `name`, `metric` and `effective_overrides`, plus the top-level `trainer_config` for argparse. Each `winner.yaml` adds the full record, including `observed`, `repeats` and `confound`. Its `trial_dir`, and each repeat member's, names the trial directory as `<phase>/trial_00000__<attempt-id>`, relative to the experiment directory. Use the [inspection commands](#inspection-commands) to read published or unfinished results.

The root `generation.yaml` names the current [generation](#timeouts-cleanup-and-continuation) and its `state`: `running`, `published`, `failed` or `publication_failed`. A failed invocation does not replace the last-success pointer. Each generation embeds its carried winners, so reading those records does not require the older generations they cite. Selection and resume verify retained trial evidence.

`trials.csv` contains the rows of the phase study that last refreshed it, with sampled parameters, [`observe`](config.md#report-only-observations) readings in `user_attr:observed:<name>` and in `user_attr:phasesweep_rerun_of` the trial whose slot each row took, including one stopped before launch. See [trial states](#read-status), [repeat groups](#repeat-groups) and [taken trials](#inspect-reused-results) for other columns. A run rewrites it whenever a trial starts or finishes, so a running trial shows as `RUNNING`, and again at phase exit and after reconciling interrupted work, including during continuation or confirmed [MCP recovery](mcp.md#run-state-and-recovery). Recovery writes the study the current config addresses for each configured phase. If it settles a trial under a removed name, it writes that study's table under the old name.

A winner's `completion` block counts `COMPLETE`, `INFEASIBLE` and `FAIL` in `finished_trials`. Its `measured_trials` counts `COMPLETE` and `INFEASIBLE`, so editing a bound leaves that count unchanged.

`config.snapshot.yaml` holds the executed configuration, including defaults and the resolved invocation context. The shareable `reproducibility.json` records the generation's identity, config fingerprints and `provenance`; the trainer code is recorded per trial ([trainer code state](#trainer-code-state)), since one generation can launch trials under several. Its `visible_params_at_launch` records an MCP generation's parameter-visibility policy, independently of MCP state, and is `null` for an invocation without an MCP policy. See [Read winners](#read-winners) for how `show-winners` displays these records.

`overrides_resolved.json` records the overrides alone for [file-based trainer inputs](config.md#trainer-inputs) and the merged, flattened trainer input for argparse and Hydra. Winner observations are empty when none were recorded. `repeats` is `null` outside a repeats phase.

See the [MLflow guide](mlflow.md#result-delivery-and-recovery) for delivery and recovery records.

W&B readers and MLflow workers remove their temporary directories after each operation. See [environment variables](#environment-variables) for the worker scratch location. A worker that fails before its deadline keeps its stderr in the attempt or operation directory shown above.

### Trainer code state

After acquiring any required GPU lease, each trial records the code state of the git work tree that contains the trainer's working directory just before launch. It records the commit, a SHA-256 digest of that commit's file listing, and a SHA-256 digest of `git diff` against the commit, which covers uncommitted changes to tracked files, staged or not (`null` for a clean tree). Untracked files are not seen. Both digests leave out the sweep config identified by the CLI, the catalog or the Python API's `config_file` argument, so a commit or an edit that only touches that config is the same code.

The state is stored on the trial in the study ledger, so `trials.csv` shows it as `user_attr:phasesweep_code_state`. Each distinct diff is saved once, owner-only, as `code/<digest>.patch`. A patch holds whatever the edited files hold; it stays on this machine, is never sent to a tracker or an MCP client, and can be deleted without affecting any result.

PhaseSweep uses the controller's `PATH` to run `git rev-parse` and `git diff` in that work tree at every launch. Parallel launches compute their diffs independently and share one `git ls-tree` digest per commit within a run. Outside a work tree, in one without a commit yet, when git fails, or when that `PATH` has no `git`, nothing is recorded or compared; a run that can record no state after an earlier trial of the study recorded one warns once on stderr with the cause. `validate` and `run --dry-run` name the work tree and the patch directory, or say why nothing is recorded.

A trial that launches under a different code state from the latest earlier trial of its study warns on stderr, naming the two commits or patches. Identical code is silent, a dirty tree included, and changed code permits [continuation](#timeouts-cleanup-and-continuation). The [`code_revision` check](#confound-verdicts) identifies the ranked trials by state. `show-winners` gives the number of states and how many include uncommitted changes. When a phase's trials ran under more than one state, `status` lists them above its YAML.

### Pruning trial directories

A run keeps every trial directory and its attempt records. Budget disk space for both and set the trainer's own checkpoint retention, for example to keep the last or best checkpoint. See [in-place reruns](#interrupted-trials-rerun) for protecting checkpoints you want to keep.

With persistent storage, run `phasesweep prune CONFIG` with the run's `--set` overrides to preview directory sizes and retention reasons. Add `--confirm` to delete only the rows marked `delete`. Stop a [service unit](#leaving-a-sweep-unattended) before pruning and restart it afterwards. Keep the rest of the experiment directory intact for result reads and reruns.

![In this prune example, the winner's folder and a stopped trial's checkpoint are kept. Two unneeded folders are deleted and their recorded scores, logs and retained evidence stay.](images/prune-directories.svg)

Each row names a directory by its `trial_NNNNN` prefix. If a rerun scored in another trial's directory, the delete row gives the rerun's trial number and state from `status --trials`. The report prints full paths on delete rows and on keep rows with ambiguous prefixes or a former phase name. Retained copies and hard links can reduce the space reclaimed.

Confirmation takes the experiment lock and exits 75 if a run holds it. Preview applies the same [copy restrictions](#copies-and-backups).

Prune keeps a directory while any study still needs it:

- **Winners,** saved and current, and the members of incomplete repeat groups.
- **Trials outside the bounds, in every phase, while the bounds may be withholding a phase's winner,** at its target or stopped by its failure limit. The bounds are the experiment's, so a corrected one judges the trials of its parents again too. Once every phase has a winner they are deleted like other losers, except in a repeat group that still lacks a result.
- **Work that could resume,** including unfinished attempts under earlier environments while the draw still needs a retry.
- **A trial that another phase [reuses](#reuse-the-parents-result),** while that phase can still take it, also after a raise of its `n_trials`, or selects it as a winner. For a possible match in a seeded continuous search, a stored result permits pruning unless the taking phase still needs to read an artifact gate. The keep row gives the reason of the phase that trained it when it has one, such as `current winner`, and otherwise starts with `for phase <name>:`.
- **Another finished attempt at a kept trial's [input](#reuse-the-parents-result),** whatever keeps that trial, a link or symlink included. A retry can win without a file that the attempt it replaced saved, and a phase whose gate requires that file takes the earlier attempt.
- **Trials of an omitted phase,** including directories it took from another phase before an interruption. After a rename, run the new config first. Prune lists the directories the renamed phase took over under its current name and keeps their original paths. It protects the winners of other readings under the former name, including readings interrupted before publication.
- **What kept links and artifact gates reach.** [Links and artifact gates](invariants.md#37-a-finished-trials-value-outlives-its-directory) can protect more directories even if the reading never published. Prune also checks the links inside a trial directory that moved behind a symlink. If removing a directory would replace a gate's current verdict with a different recorded verdict, prune keeps it and names the gate.

Symlinks and directories missing from the ledger stay in place. An unreadable directory or winner record blocks pruning. If an interruption leaves directories under `<phase>/.pruning/`, run `prune --confirm` again to finish removing them.

Prune ranks the requested reading under the current bounds and `repeats.reduce` and protects the [selections of other readings](invariants.md#37-a-finished-trials-value-outlives-its-directory). If only the goal differs, it also ranks those scores under the current config. If an interrupted re-read has no snapshot covering its accepted target, prune keeps its candidates until you finish that reading or prune with its config.

**When to run before pruning.** Both preview and confirmation can refuse until a run settles which directories it needs.

- An edit moves finished trials to a new study, such as a [changed reading](#correct-a-reading-setting), a [search edit](#resolve-a-changed-study-or-trainer-environment) or an [inserted, removed or replaced ancestor](#run-in-stages). Prune waits from every shell for the run to place those trials.
- A trainer in a configured phase finished with an [unread result](#interrupted-trials-rerun). For other `RUNNING` trials, prune uses the dry run's recovery prediction.
- A parent's next winner determines a child's study, and another of the child's studies holds finished trials.

Run the config and retry pruning. If that run would mix [tracked environments](#resolve-a-changed-study-or-trainer-environment), the run refuses and names the conflict to resolve first. A preview waiting for an active run to settle the results exits 75. Retry it once the run has recorded the pending result or ended.

**If you are short of disk space,** you don't have to finish that run before pruning. It normally places the finished trials before it starts a new one, so press Ctrl-C when the first new trial starts, prune, and run the config again to continue. Prune still refuses if that trial belongs to a phase whose winner decides a later phase's study. Leave the later phase out of the config for the prune, which then keeps every directory of that phase, and put it back afterwards.

A pruned trial keeps its recorded score, rank and attempt records. A [re-read](#correct-a-reading-setting) can use the following evidence.

- Captured `stdout.log` and `stderr.log` remain available to readers and gates.
- PhaseSweep keeps the files that supplied recorded metrics and constraints, including those measured only by another phase. Prune also saves files used by observations and JSON gates in the current config or saved readings, and files checked by completed JSON gates. An existing copy takes precedence over a replacement in the trial directory. Presence, size and digest gates on those paths check the retained bytes, even for new or changed gates. A metric or constraint moved to a file no earlier reading read has no copy, so it fails each pruned trial with that reason; a constraint read from a JSON envelope at its own path counts too, while the objective's envelope is always kept. An observation never fails a trial: a re-read that cannot find its file records no value for it. Both the dry run and the re-read report how many trials that is and name the file.
- For a directory or a file without a retained copy, the original gate verdict takes precedence, even if another gate failed the trial. If that verdict is missing, a pass from another reading of the same attempt counts. A passing file size or digest check also proves `required_file` at that path. File presence alone proves a minimum size of zero. Separate passing checks can prove the lower and upper size bounds together, even across readings of the same attempt. The source, path and JSON key must match. The dry run and the re-read count missing gate evidence for trials a phase trained itself. Results taken from another phase appear in the take count instead, even when the borrowing phase has already spent a trial on that input. A new borrower with no evidence to check must train the input if it draws it.

A trial the phase already counted still spends a slot if its re-read fails for missing evidence. A phase that has yet to take the result leaves the slot open when a required file or gate verdict is missing.

A pruned trial can still win, for example after you correct `metric.goal` or a bound. The run publishes its recorded score without training it again. The run, `winner.yaml`, `show-winners` and `status --trials` say that its checkpoint is gone. The same applies to a trial directory you moved or deleted yourself.

### Trust boundary

PhaseSweep trusts the files of one user on one machine. State paths can follow symlinks to other disks. PhaseSweep reads existing records regardless of their mode or link count, including backups restored with hard links.

`run.log`, `command.txt`, captured trainer streams, winners, resolved overrides and process identities use ordinary permissions. New files follow umask and ordinary replacements preserve existing modes. Process identity and lifecycle records use atomic replacement.

PhaseSweep restricts access to these records when it creates them.

| Path | Mode when created |
| --- | --- |
| `generations/<generation-id>/config.snapshot.yaml` | `0600` |
| `environment.json` in an attempt directory, written only when `execution.record_env` is set | `0600` |
| `attempts/`, the attempt registry | `0700` directory of `0600` entries |
| Lifecycle records and saved tracker-worker diagnostics | `0600` |
| MCP `state_dir`, `PHASESWEEP_HOME` and the default lock directory | `0700` directories of `0600` files |

The parent directories of `config.snapshot.yaml` and `environment.json` keep ordinary permissions. A reader who cannot open the private snapshot gets a permission error. Run the check as the publishing user or restore read permission. PhaseSweep leaves existing modes alone.

> [!WARNING]
> `command.txt` and `run.log` expose the trainer command even when the config snapshot is private. Keep outputs, ledgers and MCP state out of commits. When PhaseSweep creates or claims an experiment directory, it writes a `.gitignore` containing `*` and a `.ignore` that permits ripgrep searches into the directory. It keeps existing ignore files. If a directory's unrelated contents cause launch to refuse, those files stay visible to Git.

## Following a run

`phasesweep run` reports on stderr and leaves stdout empty. The banner identifies the config, phases, storage, tracker, workdir and log. Progress and warnings carry timestamps and phase names. A phase warning kept in `run.log` also carries that name, as in `[lr] ...`. The closing summary lists trial counts, winners, the output paths on unbroken lines and the next inspection command. When `run.log` exists, the report ends with its path even after a failure or interruption.

`run.log` holds every progress line, warning, error and diagnostic message with its timestamp and logger name, including what the console leaves out, such as the trainer command of each trial and GPU and storage notes. Optuna logs only errors, and only on the console. `run --verbose` records PhaseSweep's debug messages and the traceback of a failure in `run.log` and leaves the console as it is.

`run --dry-run` and `validate` put the [plan report](#validate-and-preview) on stdout and diagnostics on stderr. The live run's timestamps and closing summary apply only to `run`.

A shutdown report names the signal and any trials or tracker workers it stops. It can say no trial of this run is running when the controller is [waiting for an earlier run's trainer](#interrupted-trials-rerun). Confirmed cleanup appears in `run.log`. Unconfirmed cleanup prints an error on the console.

A phase that hits [its failure limit](#timeouts-cleanup-and-continuation) reports the stop after the trial line that triggered it. A failure already shown in a trial's `reason:`, such as a missing objective file, appears as an INFO diagnostic in the log.

On a 100-column terminal the starter prints:

```text
phasesweep run  phasesweep_starter

  config    starter.yaml
  phases    depth          2 trials  grid  1 at a time  gpu none
            learning_rate  2 trials  grid  1 at a time  gpu none
  storage   runs/phasesweep_starter/study.journal
  tracker   none
  workdir   runs/phasesweep_starter
  log       /home/you/project/runs/phasesweep_starter/run.log

13:14:45  depth          2 trials to run, 1 at a time
13:14:45  depth          trial 0  RUNNING  model.n_layers=8
13:14:46  depth          trial 0  COMPLETE  eval_loss 0.413822  0.7s  1/2  model.n_layers=8
13:14:46  depth          trial 1  RUNNING  model.n_layers=6
13:14:47  depth          trial 1  COMPLETE  eval_loss 0.613822  0.7s  2/2  model.n_layers=6
13:14:47  depth          winner: trial 0  eval_loss 0.413822  model.n_layers=8
13:14:47  learning_rate  1 trial to run, 1 at a time, 1 taken from depth
13:14:47  learning_rate  trial 0  COMPLETE  eval_loss 0.413822  1/2
                         optimizer.lr=0.0001  taken from depth trial 0
13:14:47  learning_rate  trial 1  RUNNING  optimizer.lr=0.0003
13:14:48  learning_rate  trial 1  COMPLETE  eval_loss 0.3  0.7s  2/2  optimizer.lr=0.0003
13:14:48  learning_rate  winner: trial 1  eval_loss 0.3  optimizer.lr=0.0003

Finished in 3.0s: 2 phases, 4 trials (1 taken from depth), 0 from a previous run

  depth          2 complete
                 winner  trial 0  eval_loss 0.413822  model.n_layers=8
                 runs/phasesweep_starter/depth/trial_00000__427a82a35fa741e9b821d63c678fb30e
  learning_rate  2 complete, 1 of them taken from depth
                 winner  trial 1  eval_loss 0.3  optimizer.lr=0.0003
                 runs/phasesweep_starter/learning_rate/trial_00001__1a74729fd30f4851ae3ac2cc9ab4ae74

Written
  runs/phasesweep_starter/generations/43ddc73d84534e679d13d41e93834d02/summary.yaml
  runs/phasesweep_starter/depth/trials.csv
  runs/phasesweep_starter/learning_rate/trials.csv

Next: phasesweep status starter.yaml --trials
log: /home/you/project/runs/phasesweep_starter/run.log
```

The summary counts finished trials and lists interruptions awaiting reruns separately. The total includes [taken trials](#reuse-the-parents-result), which have their own counts, such as `2 complete, 1 failed, 1 of the 3 taken from depth`. The count from previous runs excludes takes. Each winner line is followed by its trial directory or, for a repeat group, every member's directory. Skipped phases omit those paths.

The summary lists fresh or replayed [advisories](#confound-verdicts) under `note:`. When no trial or publication is needed, a short completion line names the existing publication.

Use `tail -f <workdir>/<experiment>/run.log` to follow progress from any shell without an MCP server or another PhaseSweep process. Successive runs append to the same file. `Run started` names the experiment and PID, and includes the start phase when you used `--from-phase`. `Run finished` uses the same PID and gives the summary counts and elapsed time. After the process ends, a start without a matching finish marks a failure or interruption. These two records appear only in the log and omit the command line and `--set` values. Each progress line is one record on the `phasesweep.report` logger. The excerpt omits two trial results before the winner line.

```text
2026-01-01 12:00:01 I phasesweep.engine.run Run started: experiment phasesweep_starter, pid 48213
2026-01-01 12:00:02 I phasesweep.report lr  4 trials to run, 1 of them a rerun, 1 at a time, 2 already finished
2026-01-01 12:00:02 I phasesweep.report lr  trial 3  RERUN of trial 2  reason: stopped by SIGINT
2026-01-01 12:00:02 I phasesweep.report lr  trial 3  RUNNING  gpu 0  lr=0.0003  in trial 2's directory
2026-01-01 12:00:03 I phasesweep.report lr  trial 3  COMPLETE  eval_loss 0.3  0.4s  3/6  lr=0.0003  rerun of 2
2026-01-01 12:00:03 I phasesweep.report lr  trial 4  RUNNING  gpu 0  lr=0.001
2026-01-01 12:00:04 I phasesweep.report lr  trial 4  FAIL  0.5s  4/6  lr=0.001  reason: non-zero exit code 1; stderr: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB
2026-01-01 12:00:09 I phasesweep.report lr  winner: trial 3  eval_loss 0.3  lr=0.0003
2026-01-01 12:00:09 I phasesweep.engine.run Run finished: experiment phasesweep_starter, pid 48213, 1 phase, 6 trials, 2 from a previous run, 8.1s
```

The phase start line counts the trials still to run, the parallelism, the trials already finished and the reruns it schedules, the last two only when nonzero. Its trial count includes [reruns](#interrupted-trials-rerun). Takes have their own count after the parallelism. A phase with nothing left says `nothing to run, 1 trial already finished, 1 taken from depth`, leaving out the part that counts nothing. Each rerun the run schedules gets a `RERUN` line naming the trial it reruns and the first line of that trial's cause, and the rerun's trial line ends with `rerun of N`; a rerun an earlier run queued but never started counts in the phase start line without a new `RERUN` line. See [interrupted trials](#interrupted-trials-rerun) for replacements stopped before launch.

A trial prints a `RUNNING` line as it launches its trainer, once it holds its GPU lease, so a trial still queued for a device prints nothing yet. The trainer process exists an instant after the line: a signal that lands in between reports `no trial is running`, the trial reads `never launched`, and the next run replaces it. The line names the devices the trainer sees as `gpu <ids>`, left out when the phase leases none, and the sampled configuration. A rerun in an existing directory adds `in trial N's directory`, with the number in the directory's name. See [checkpoint resume](#interrupted-trials-rerun).

A trial line gives the trial number, state, objective when available, elapsed time, progress as `N/M` and the sampled parameters. Elapsed time uses the recorded trainer duration, which excludes the GPU queue, helper cleanup and post-trainer evidence extraction. If a live trial has no recorded trainer duration, its line can use the ledger's elapsed trial time instead. Both numbers come from the study at the time of reporting. The numerator `N` counts finished trials, including takes and excluding interrupted attempts. Parallel trials can print out of completion order. The denominator `M` is the [effective target](#retry-fixed-configurations-and-grids), which can change for seeded random repeats. A repeat value appears separately as `repeat <key>=<value>`. The winner line identifies a repeat group's reducer and spread and identifies an [accepted partial result](#timeouts-cleanup-and-continuation) by its counts and timeout scope. A trial [taken from another phase](#reuse-the-parents-result) gets a trial line and no `RUNNING` line. The line omits the duration and ends with the trial that trained it, for example `taken from depth trial 0`.

The trial's `reason:` line shows the first line of its failure reason or outcome cause. Nonzero exits can include the last nonempty stderr line, with control characters removed and text capped at 200 characters. A timeout or leftover helpers can supply the supervisor's own reason instead. Look in `stderr.log` for the trainer output and `user_attr:phasesweep_failure_reason` in `trials.csv` for the recorded diagnosis. [MCP results](mcp.md#reading-status-responses) omit this text.

A signal that killed the trainer can appear directly as `killed by signal 9 (SIGKILL)` or through the shell as exit 137. Exit 137 alone cannot distinguish a kill from a trainer returning that code itself. When PhaseSweep did not send the signal, the trial records `FAIL` and uses a slot. The exception is a SIGTERM, SIGINT or SIGHUP that reaches the trainer in the same stop that reaches its guardian, as `systemctl stop`, a reboot or a logout sends to every process: that trial is interrupted and reruns. This includes shell exits 143, 130 and 129 when the guardian receives a cancellation request before recording its verdict. Without that request those codes remain trainer failures. Check the host's memory and logs for a possible OOM kill. Use the [retry rules](#retry-fixed-configurations-and-grids) to retry failed draws. A trainer that exited 0 but left helpers the guardian terminated records return code 1 and stays failed after a reading change.

A fatal objective error skips the trial's line and ends the run with the error. A trainer interrupted by a shutdown signal under `n_jobs: 1` also skips that line; its next `RERUN` line names the cause.

| Exit status | Meaning |
| --- | --- |
| 0 | Success, including an accepted incomplete winner or a publication with pending MLflow uploads. |
| 1 | Failure or refusal that needs action, including local tracker-worker cache preparation failures. A `fix:` line follows the message when one step is right in every case. |
| 2 | Invalid config or command arguments, including an unknown `--from-phase` or refused `init` overwrite. |
| 70 | Internal error with traceback. |
| 75 | Retryable refusal, such as a held experiment lock, a tracker that gave no answer before a launch or about finished training, or `sync-tracking` with uploads pending because MLflow gave no answer or a run creation is still inside its `mlflow.timeout_seconds` window. See [MLflow delivery](mlflow.md#result-delivery-and-recovery) for `sync-tracking` retries. |
| 128 + signal | The controller handled a shutdown signal. See [interrupted trials](#interrupted-trials-rerun). |

If a pipe reader exits or a terminal stops accepting output, PhaseSweep discards the unwritable output. A [hangup signal](#interrupted-trials-rerun) still stops a live run. Other output write errors, such as a full disk when redirecting a dry run, report the OS error and exit 1. For automatic restarts, see [leaving a sweep unattended](#leaving-a-sweep-unattended). [`mcp call`](mcp.md#calling-a-tool-from-a-shell) uses its own exit statuses.

## Repeat groups

A phase with [`repeats`](config.md#repeats) ranks complete, feasible groups. Exact ties go to the group with the lowest member [draw position](#interrupted-trials-rerun). The highest member trial number names the group and becomes the winner's `trial_number`. See [invariant 27](invariants.md#27-a-repeat-group-is-fixed-once-complete-and-its-last-member-names-it) for group identity across interruptions and top-ups.

The winner's scalar fields (`trial_number`, `generation_id`, `attempt_id`, `objective_provenance`, `trainer_input`, `constraints`) describe the last member and `metric` is the reduced value. Choose a checkpoint from the member directories listed by [`show-winners`](#read-winners).

In the full record, `params` and `effective_overrides` omit the repeat key. `repeats` gives the key, reducer, spread and evidence for every member. The CSV's `repeat_group` and the trial table's `group` use the highest member trial number so far, which can change as members arrive. `status --trials` follows the member table with each group's params, measured/expected count, reducer, eligible aggregate, mean, sample `sd`, range, eligibility and winner mark. Statistics include infeasible measurements and exclude failed, missing, interrupted and replaced attempts. A partial or ineligible group has no ranked aggregate, and fewer than two measurements have no `sd`. Eligibility uses the current config's bounds. The winner mark identifies the generation in the header.

The group table also reports each observation's mean as `observed:<name>` and its contributor count as `observed_n:<name>`. Each name counts only completed current members that recorded a finite value for it. For example, two held-out readings in a three-member group have `observed_n:heldout = 2`; the group's objective count remains three. Missing observations do not become zero-valued measurements.

A [retry](#retry-fixed-configurations-and-grids) or [rerun](#interrupted-trials-rerun) takes the place of its failed or interrupted member. An `INFEASIBLE` member closes that draw and excludes the group under the current bounds. An error for a phase without a complete group says how many trials inside the bounds each group needs.

## Confound verdicts

![Four checks on a winner. evaluation_point flags a spread over 1% of the highest recorded progress position. survivorship flags configurations with only failed attempts and no rerun pending. tie flags exact ties and, for mean repeats, differences within the noise band. code_revision flags ranked trials that ran under different code.](images/confound-checks.svg)

Each phase's `winner.yaml` freezes its `confound` verdicts at selection. They are advisory and have no YAML switches or threshold settings. In a repeats phase, checks compare groups and `ranked_groups` lists their member trial numbers. See [invariant 26](invariants.md#26-a-confound-verdict-never-joins-a-fingerprint-or-gets-read-as-clean) for publication, top-ups and inheritance.

The block runs four checks, each `ok` (checked, nothing found), `heterogeneous` (checked, found a potential confound, with evidence), or `n/a` (could not be checked - never treat this as clean):

- `evaluation_point` checks whether the ranked objectives share a training-progress position. Positions within 1% of the highest count as the same point. The record keeps the exact positions. See [training-length comparison](config.md#training-length-comparison) for axes and MLflow selectors and [W&B evidence](config.md#wb-evidence) for aggregate positions. The verdict is `n/a` with only one ranked trial, different axes, an absent position or unreadable provenance. Extractors without a progress position include `json`, `log_regex` and MLflow's `min` and `max`.
- `survivorship` checks whether any tried configuration has no result. It counts each configuration or repeat group once as `ranked`, `infeasible` or `failed`. Measurements outside constraints or metric bounds count as `infeasible`. A configuration with no ranked or infeasible result counts as `failed`, and flags the check, once one of its draws ended only in failed attempts, including gate and extraction failures, with no rerun pending; in a repeats phase one such member is enough. A retried configuration counts by its latest result, and an interrupted trial through its rerun. `failed_trials` lists the latest failed attempt of each failed configuration. The warning names up to five configurations by trial number and params and counts the rest. Fix the cause and follow the [retry rules](#retry-fixed-configurations-and-grids). The `incomplete` winner reports work left by an [accepted timeout](#timeouts-cleanup-and-continuation). This check always runs.
- `tie` checks whether draw order or run-to-run noise could have decided the winner. It flags an exact tie between different configurations. The lowest [draw position](#interrupted-trials-rerun) wins. Without reruns, this is the lowest trial number. With `repeats.reduce: mean` it also flags a lead within the noise, as described after this list. With no repeats, `ok` means no other configuration scored exactly the same. The verdict is `n/a` with only one ranked configuration or group.
- `code_revision`: whether the ranked trials ran under different trainer code. At launch each trial tries to record its [code state](#trainer-code-state). For an `ok` or `heterogeneous` verdict, `states` in `winner.yaml` lists each distinct state by commit and digests alongside the ranked trials that ran under it. Two states are the same code when their file and diff digests match, so commits that differ only in the sweep config, and identical uncommitted changes across reruns, are one state. Earlier launches in a ranked rerun's directory contribute their states, including launches in sibling reading studies. They identify possible checkpoint ancestry. PhaseSweep cannot confirm whether the trainer loaded any particular checkpoint. In a repeats phase the comparison covers every member of every ranked group. With only one ranked trial or no recorded states, the check is `n/a`. More than one distinct recorded state gives `heterogeneous` even if some launches lack a record. With one state, if any ranked trial recorded no state at its own launch, the verdict is `n/a` and the reason in `winner.yaml` names the trials missing a record. A missing record from an earlier attempt does not affect the verdict. The warning names each state by its short commit and diff digest with its trials. A top-up under changed code stays allowed; whether the difference can move the objective is the reader's call.

**Noise with `repeats`.** `tied_trials` names the groups whose reduced value equals the winner's. `within_noise` (`confound.checks.tie.detail.within_noise` in `winner.yaml`) names those whose mean differs from the winner's by at most `t * pooled_sd * sqrt(1/n_winner + 1/n_other)`, exact ties included. Either list flags the check. Groups are named by their last member, and a group with the winner's params is skipped. Without `repeats`, `within_noise`, `pooled_sd` and `df` are `null`.

- `pooled_sd` is the run-to-run standard deviation pooled over every ranked configuration, each one's sample variance weighted by its `n - 1`, and `df` is the sum of those weights. It assumes about the same noise at each configuration; [Noisy objectives and small budgets](config.md#noisy-objectives-and-small-budgets) says what goes wrong when that fails and what extra seeds cost.
- `t` is the two-sided 5% Student-t value at `df` (4.30 at 2, 2.78 at 4, 2.04 at 30; past 30, `z + (z**3 + z) / (4 * df)` with `z = 1.959964`, within 0.15% of `t` and falling toward `z`), so the threshold can be recomputed from the record.
- With `reduce: median` no band is judged, because a median's spread at a few seeds is unknown. The three noise fields are `null`, an exact tie still flags the check, and the check is otherwise `n/a`.

Fresh selection logs one `WARNING` per phase: a sentence for each flagged check, led by its name, stating what it found. The run's closing summary names the flagged checks under the winner again, with the `show-winners` command, config path and `--set` overrides included, on a `details:` line. For `evaluation_point` the warning gives the winner's position and up to five ranked trials outside the tolerance, and counts the rest. The ordinary causes are a search space that sets training length, a trainer that stops early, and one that reports its best checkpoint.

For repeat groups within noise the warning gives the threshold, the pooled sd behind it with the number of configurations it pooled and `df`, and the gaps of up to five groups, where a gap of 0 is an exact tie; `show-winners` lists the groups' params in `tie_groups`. A separate warning names each searched numeric parameter that [no trial ran beyond the winner on](#a-winner-at-the-edge-of-the-search). Inheriting phases retain confound verdicts without repeating selection warnings, and a phase a run replays logs its winner's warnings again, as a fresh selection does.

With [`cost_key`](config.md#repeats), selection advises the cheapest complete feasible configuration within one standard error of the winner's mean (`pooled_sd / sqrt(n_best)`) if it costs less than the winner. The warning gives the params, cost, gap and standard error. The selected winner stays as it is. `show-winners` can recompute the advisory from the winner's ranked groups when selection semantics still match, including after adding `cost_key` to a finished comparison. See [invariant 26](invariants.md#26-a-confound-verdict-never-joins-a-fingerprint-or-gets-read-as-clean) for the comparison population and cost tiebreak, and [MCP results](mcp.md#reading-status-responses) for its advisory and confound fields.

## Storage and locks

By default, `storage: auto` saves trials to `<workdir>/<experiment>/study.journal`. Rerun the same config to resume or raise `n_trials` to top up. The journal supports parallel trials on one host. Set [`storage: null`](config.md#experiment-yaml) to run in memory. An in-memory run still binds `<workdir>/<experiment>` to in-memory storage. Give that run its own `experiment` or `workdir` before using the same config for persistent work.

A new `experiment` name or, with `storage: auto`, a new `workdir` starts fresh studies. Phases can still [reuse results](#reuse-the-parents-result) from earlier phases in the same run, even with `storage: null`. Changing only `workdir` leaves an explicit journal's studies in place. The old study stays in its ledger, readable under the config that created it.

When PhaseSweep refuses an older artifact or study format, start with a fresh artifact root and journal. With `storage: auto`, changing the artifact root changes the journal path too. With an explicit journal, choose a fresh path because the format check covers every study in that journal. Use the release or source checkout that wrote older records to read them through PhaseSweep. The raw artifacts (`summary.yaml`, `winner.yaml`, trial logs and journal) remain readable as files.

The artifact root names its ledger in `artifact_root_binding.json`, and each phase's study names its artifact root. A run refuses a root that names another ledger, or a ledger whose studies name another root, so it never combines trial counts and results from two sweeps. Both refusals happen before any trial runs, binding or claim; only taking the experiment lock and the partial-record repair described below can write first.

### Moving a project or its runs

Keep the same `experiment` name. Update `workdir` to point to the directory containing the experiment tree. Commands resolve trial directories, attempt records and generation snapshots under the current root, so an interrupted trial can rerun in its moved directory. For detached runs, update the [MCP catalog](mcp.md#run-state-and-recovery) too.

| What moved | How to continue |
| --- | --- |
| The project, including its runs | Use relative trainer paths in `trial_command` so the command stays unchanged. Editing an absolute path changes the [training identity](#resolve-a-changed-study-or-trainer-environment). A journal inside the tree, including `storage: auto`, moves with it. |
| The tree and an explicit journal beside it | Keep the same relative layout. PhaseSweep checks the studies in the journal, even if a new project occupies the old path. |
| Only the tree | Point `storage` at the original journal if it lives outside the tree. If the configured journal is missing or belongs to another project, the refusal names the original journal when it still holds the studies and lay where the config's `storage` puts one relative to the tree; otherwise it says only that `storage` differs. |
| Only the project, with an external `workdir` | Keep pointing at the same runs. Check the trainer directory below. |

If an external journal still names a missing tree, PhaseSweep leaves the old path empty. Restore the tree or correct `workdir`. If you deleted the tree, choose a new experiment name to start over. Renaming the experiment directory and the config's `experiment` together cannot transfer the old binding.

The first `run` or confirmed `prune` updates the binding and reports both paths. When `execution.cwd` is unset and two trainer directories match, `prune` leaves the affected study at its recorded root until a launch can resolve the choice. Reads leave the binding alone and `sync-tracking` writes only tracker state. A case-only rename on a case-insensitive filesystem still identifies the same directories.

**Trainer directory.** PhaseSweep stores [the trainer's working directory](config.md#trainer-contract) relative to the parent of `workdir` when possible. If you move only `workdir` to another disk, keep running from the original checkout. A different checkout beside the new location can change the training code.

- If both locations match the recorded relative name, run from the one you intend to use. A launch from neither is refused, naming the location the study recorded and the directory it started in. With the default layout, moving `runs/` into another checkout and running there counts as moving the project. The [code state check](#trainer-code-state) warns when the recorded code differs.
- If the recorded directory still exists and the current one does not match, restore the original trainer directory. This also applies when the project leaves its `runs/` behind. Moving the runs with the project keeps the relative layout.
- If the recorded directory is gone, the next `run` reports and records the new directory. Confirmed `prune` can record that change only with an explicit `execution.cwd`. See [continuation checks](#resolve-a-changed-study-or-trainer-environment) for how reads choose a directory.

### Copies and backups

A copy with its own experiment lock, an internal journal and no MLflow records can continue independently. Wait for the original sweep and any surviving trainers to stop before the copy's first `run` or confirmed `prune`. Recovery then settles interrupted trials from each tree's own files and journal. Both sweeps still share the host's GPU leases.

| While the original tree exists | Action |
| --- | --- |
| A sweep or one of its trainers is still running there | Wait before writing to the copy. With a separate lock and an internal journal or in-memory storage, a temporary refusal exits 75. |
| A hard-linked backup shares the experiment lock | Continue in the original or make a copy of the idle project without hard links. |
| The journal is outside the tree, even if copied alongside it | Continue in the original. A fresh experiment name starts a separate sweep, which trains every trial again. Stopping the original does not remove this refusal (exit 1). |
| The copy holds MLflow records that identify the original's runs | Continue in the original, or move the original tree away before promoting the backup. Otherwise delivery could change the original runs. |

The check precedes the sweep guard and any wait on a shared journal lock. It applies to `run`, confirmed `prune`, `sync-tracking`, MCP launch and [MCP recovery](mcp.md#run-state-and-recovery), even if the config no longer lists the original phases. `validate`, `run --dry-run` and `status` report the conflict. An external journal also blocks a prune preview. `status` and `show-winners` can still read the copy's results.

A renamed project counts as a copy while another tree of the same experiment stands at its old root. A journal that already records a different root still belongs to that sweep. Continue it from its own project or restore the original `workdir` and `experiment`.

### Journal access and host locks

Runs, `prune --confirm`, `sync-tracking` and confirmed MCP recovery validate the binding and ledger format before mutation. Read-only commands create neither the ledger nor the directory. If a file blocks `workdir` or the journal directory, `validate`, `run --dry-run` and `run` name it in a config error. If access is denied, they name the inaccessible path. Readers skip an incomplete final journal record, and the next `phasesweep run`, `phasesweep prune --confirm` or confirmed `phasesweep mcp recover-run` repairs it. If repair times out waiting for a writer, wait for the writer to finish and retry. Earlier damage is refused as corruption. When the ledger no longer holds a published winner's trial or the trial counts it was published with, `run` and `run --dry-run` refuse, naming the phase whose study no longer holds all the trials it was selected from, and `status` shows `published_study_unavailable: true` for that phase. See [invariant 2](invariants.md#2-validation-writes-nothing) for repair ordering and locking.

A run, `sync-tracking`, confirmed `prune` or confirmed `recover-run` takes the experiment lock and names its path on a busy refusal, after retrying for at most 0.1 seconds so that a `status` probe holding the lock for an instant cannot make it refuse. The lock covers both the artifact root and the journal, regardless of `PHASESWEEP_LOCK_DIR`. `status` probes it briefly to tell a running sweep from a stopped one. A root containing only lock files reads as an experiment that never ran, and `prune` leaves those files alone. See [invariant 1](invariants.md#1-mutations-hold-the-experiment-lock) for lock paths and probe timing and [MCP recovery](mcp.md#run-state-and-recovery) for the launch probe. External Optuna writers bypass the experiment lock. Keep external tools [read-only](#inspect-the-ledger-with-optuna) on the live journal.

One sweep runs on a machine at a time by default. A real CLI run or MCP runner holds a sweep marker in the host lock directory, and [its trainers and their guardians keep that marker held](invariants.md#45-a-sweeps-marker-stays-held-until-its-last-trainer-exits) if the controller dies or stops waiting for cleanup. A sweep can restart past its own marker and recover an active trainer as `status` describes. When another sweep holds its marker, a run with `allow_concurrent_sweeps: false` exits 75 with the running experiment names. Wait for it to finish or set `allow_concurrent_sweeps: true` on the starting sweep and use separate `gpu_ids` pools for isolated Linux GPU sweeps. Changing this setting keeps the study. Two simultaneous starts may both refuse. `validate` and `run --dry-run` report a launch the guard would refuse, and MCP `launch_run` refuses it before spawning. `status`, `prune`, `sync-tracking`, `recover-run`, `show-winners` and MCP reads bypass the sweep guard.

The host lock directory holds [GPU leases](#gpu-isolation) and sweep markers named `sweep-<16 lowercase hex digits>.lock`. The sweep guard removes only unused markers, including its own. Never delete lock files to fix a permission failure.

- By default PhaseSweep creates `.cache/phasesweep/locks` under the effective user's OS account home with mode `0700`, independently of `HOME` and `XDG_CACHE_HOME`.
- If access fails, run on the host or create a writable directory with `mkdir -p -m 700 /absolute/path`. Set `PHASESWEEP_LOCK_DIR` to that absolute path in every shell, server and sandbox that launches work. PhaseSweep leaves this directory's permissions alone. Paths resolving to the same directory share locks. [Separate directories cannot coordinate](development.md#single-node-assumptions).
- With the override set, `validate`, `run --dry-run`, `mcp check` and the run log identify the directory and warn about separate locks. The checks also report unwritable artifact roots and journal directories. A broken symlink on a lock, root or journal path is reported with its target. No command creates the missing target.

**Missing journal.** Mount or restore the drive holding the journal. If `storage` names an absolute path and the journal moved with the project in the [same relative layout](#moving-a-project-or-its-runs), set `storage` to its new path. If you moved just the journal, restore it to its recorded path. If you deleted it, set a new `experiment` name to start a fresh study. When the journal for an existing run is missing, `run`, its dry run, `status`, both prune modes, `sync-tracking`, MCP recovery and MCP reads by experiment ID refuse. `show-winners` can still read an existing publication. If the first run stopped before its first trial, the journal directory can exist without a journal and the next run continues normally.

### Inspect the ledger with Optuna

For a persistent sweep, copy `ledger_path` from `phasesweep status CONFIG` and choose the full study name from `optuna studies`. Returning to an earlier search, reading setting or phase name can add a suffix such as `::2`. These commands read the journal in place while a sweep runs.

```bash
ledger_path='/path/from/status/study.journal'
optuna studies --storage "$ledger_path" --storage-class JournalFileBackend
study_name='<experiment>::<phase>::<digest>'
optuna trials --study-name "$study_name" --storage "$ledger_path" --storage-class JournalFileBackend
optuna best-trial --study-name "$study_name" --storage "$ledger_path" --storage-class JournalFileBackend
```

Copy `ledger_path` exactly because Optuna creates an empty journal at a path that does not exist yet. Optuna lists an `INFEASIBLE` trial as `COMPLETE` and an `INTERRUPTED` one as `FAIL`. Its `best-trial` selects an individual trial. Use [`show-winners`](#read-winners) for PhaseSweep's selection, which applies its bounds and ranks complete repeat groups.

For the web dashboard, serve a copy of the ledger.

```bash
pip install optuna-dashboard
snapshot_dir=$(mktemp -d)
cp "$ledger_path" "$snapshot_dir/study.journal"
optuna-dashboard "$snapshot_dir/study.journal"
```

> [!WARNING]
> Never point `optuna-dashboard` at the ledger itself. The dashboard can rename, delete, and write to studies, and a changed phase study no longer matches the results PhaseSweep published from it. The copy is a snapshot; copy the ledger again to see newer trials.

## Environment variables

No environment variable sets a config key, and the YAML has no `${VAR}` interpolation. See the [trainer contract](config.md#trainer-contract) for which ambient variables reach the trainer. The controller also reads these variables.

- `CUDA_VISIBLE_DEVICES` takes part in [GPU pool discovery](#gpu-isolation), even when `execution.inherit_env` keeps it from the trainer.
- `PATH` is the base of the trainer's `PATH`, and the controller's own `PATH` finds `nvidia-smi` for GPU discovery and `git` for the [trainer code state](#trainer-code-state).
- `HOME` expands a leading `~` in config paths and determines the default W&B and MLflow scratch path, `~/.cache/phasesweep/<backend>/workers/`. The default home comes from `Path.home()`.
- An absolute `XDG_CACHE_HOME` changes the worker scratch root to `XDG_CACHE_HOME/phasesweep`.
- `PHASESWEEP_LOCK_DIR` selects the [host-lock directory](#storage-and-locks).
- `PHASESWEEP_HOME` and `XDG_STATE_HOME` affect only the `state_dir` that `phasesweep mcp init-catalog` writes ([MCP setup](mcp_setup.md#2-create-and-review-the-catalog)).
- Each W&B and MLflow worker gets the controller's `PYTHON*` variables and user-site policy, and the controller's `DO_NOT_TRACK` and `MLFLOW_DISABLE_TELEMETRY` over the trainer environment's ([trial execution](#trial-execution-and-evidence)).
- `COLUMNS` sets the width report prose wraps to, ahead of the terminal size and 80 columns, and a nonempty `NO_COLOR`, `0` included, disables styling ([status output](#read-status)).

## Trial execution and evidence

Each attempt has its own process group and records directory. PhaseSweep verifies [trainer input](config.md#trainer-inputs) using its recorded format. Scoring starts after trainer cleanup and GPU release.

On a reused trial directory, `evidence_baseline.json` records the configured read paths and the stamps of files present before launch. A later read uses these stamps to distinguish fresh files from an earlier attempt's output. See [objective evidence](config.md#objective-evidence-constraints-and-gates) for what counts as a file change and [pruning](#pruning-trial-directories) for what remains readable after the directory is deleted.

W&B polling uses the trainer attempt's process slot so recovery can find its worker after a killed controller, even if the phase was removed. The deadline covers startup, SDK calls, retries and visibility, with separate time for process cleanup. Phase or run deadlines may shorten the polling window. See [deadline recovery](#timeouts-cleanup-and-continuation) for a read that outlasts the outer budget.

W&B can report a run as `finished` before its summary and history agree. A closed run's summary counts once its `_step` matches the last indexed history step and, when the run has several rows, its history holds every row W&B counts. A directly assigned summary may have no history step. Persistent trials stay pending when the summary and history are still inconsistent at the deadline. Run the same config again to read the finished work. A run or key W&B lacks fails the read once `timeout_seconds` have passed since the trainer ended, so re-reading older trials takes the first answer. A run still `running` keeps the full wait, since a session may be adding to it. See [W&B evidence](config.md#wb-evidence) for missing keys, presence gates and which earlier attempts a retry can use.

After the required evidence settles, a second W&B read locates the evaluation position within a fresh `timeout_seconds` and the remaining phase or run budget. It waits only while the history index is behind the summary's `_step`; a history without the axis, or rows that carry no position, settle it at once with none. An empty, failed or timed-out position lookup leaves the accepted objective intact and the position unrecorded, including during a re-read. Uncertain worker cleanup stops the phase.

PhaseSweep keeps accepted captures locally, so selection and replay can verify a score after the remote run changes or disappears without contacting the tracker. The [MLflow guide](mlflow.md#select-metrics-and-require-evidence) describes its captured point and step.

### Tracker outages and worker cache failures

When a tracker gives no answer about finished training, persistent runs keep the trial `RUNNING` with no outcome. This can follow unavailable credentials, a missing SDK at extraction, an unreadable worker response after launch or a poll that timed out without a reply. If saving a worker's diagnostic log fails, PhaseSweep warns and keeps the worker's outcome. The run stops adding work and drains active workers. The CLI exits with code 75 and `TrackingTargetUnavailableError`. MCP reports `tracking_unavailable`. Run the same config again once the tracker is reachable to extract the result before new work. An MLflow store that lacks the sweep's runs leaves the trial pending too, with an exit 1 refusal that names the next step. With `storage: null`, the trial fails and the phase can continue. A definite failure, such as a settled run that lacks a required key, fails the trial under either storage mode. If a reading change needs records the tracker cannot restore, use the original reading. See [replacing a lost MLflow store](mlflow.md#replace-a-lost-tracking-store) when the training must run again.

If PhaseSweep cannot confirm that an evidence worker stopped, the cleanup error halts the sweep. A persistent study keeps the finished training pending until recovery confirms cleanup and can read the result.

If a tracker worker cannot prepare its local cache during MLflow setup or a required evidence read, the run stops before sending the request. The CLI exits with code 1 and `WorkerPreparationError`. MCP reports `launch_environment_invalid`. The diagnostic names the [cache directory](#environment-variables) and OS error. Make it writable or set `XDG_CACHE_HOME` to an absolute writable directory, then rerun with the same config and options. Persistent storage retries an unlaunched draw or keeps finished training for extraction. With `storage: null`, the next invocation starts over. Follow [MLflow delivery recovery](mlflow.md#pending-uploads) for a failure limited to uploads. If only the advisory W&B position lookup could not start, the score is kept and its position stays unrecorded.

PhaseSweep runs W&B reads and all controller MLflow operations in supervised workers so the deadline can end blocked SDK calls. See [environment variables](#environment-variables) for the worker environment and the [trainer contract](config.md#trainer-contract) for credentials and transport settings.

## GPU isolation

By default, `gpu_policy: single_per_trial` leases one device per parallel trial. On Apple silicon macOS, discovery returns one `mps` device without importing a trainer framework. Its `gpu_mps.lock` serializes trials and separate sweeps until the trainer process group exits, without assigning `CUDA_VISIBLE_DEVICES`. The trainer selects its compute device. Intel Macs discover no GPU. A run on macOS refuses explicit `gpu_ids`. On either Mac architecture, `validate` and `run --dry-run` can preview a Linux pool from configured `gpu_ids` or `env.CUDA_VISIBLE_DEVICES`, including an empty string or `-1` to disable CUDA. A `whole_node` CUDA preview requires explicit `gpu_ids` to determine the trainer's world size. The Linux host checks configured indices against its inventory.

On Linux, discovery uses phase `gpu_ids`, then top-level `env.CUDA_VISIBLE_DEVICES`, then the controller's ambient value, then local inventory. Each configured index uses ASCII decimal digits without leading zeros, and every comma-separated field must name a device. Use indices from `nvidia-smi`. Each trainer receives its leased visibility or the empty or `-1` CUDA-disable value; a lease replaces `env.CUDA_VISIBLE_DEVICES` without a message, so with `gpu_ids` set that value has no effect. With either, it also gets `CUDA_DEVICE_ORDER=PCI_BUS_ID` over any configured or inherited value. See [invariant 17](invariants.md#17-a-gpu-lease-holds-the-card-the-trainer-binds-until-everything-it-started-exits) for the matching host locks. The lease controls visibility while the trainer manages GPU memory. A released device goes to the back of the pool. Queued trials have already drawn parameters and created attempt directories, and they take the first device whose lock they can get. If an ambient value cannot be resolved on a GPU host, restore inventory access, unset `CUDA_VISIBLE_DEVICES` or set it to `nvidia-smi` indices. If the NVIDIA driver reports no GPUs, an unresolved value warns and pins visibility to the empty string. Parallel CPU trials still require `allow_no_gpu_isolation: true` in that case.

`validate` checks GPU inventory for every phase; `run --dry-run` checks only phases that would launch trials. These read-only checks may invoke `nvidia-smi`, refuse explicit device IDs absent from the local inventory, and warn when workers exceed available devices. They acquire no GPU leases. A sandbox can hide the GPU inventory even when the host has CUDA devices; run GPU validation, dry runs, and training from a host shell with GPU access in that case. With `n_jobs` above 1 and no GPU detected, the phase needs `allow_no_gpu_isolation: true` unless an empty string or `-1` explicitly disables CUDA for `single_per_trial`. An empty inventory always refuses explicit `gpu_ids`. Launch applies the same inventory checks. During a run, a trial blocked by another process's host lock prints one `Waiting for a GPU` report line on the console and in `run.log`, and a trial queued behind this run's own slots logs one `Waiting for GPU lease` line in `run.log` only; retries repeat neither.

With [`gpu_policy: whole_node`](config.md#multi-process-and-multi-gpu-trainers), Linux leases the listed devices and macOS leases its discovered pool. The device count enters the phase fingerprint as the trainer's world size.

`gpu_policy: none` disables GPU isolation and cannot be combined with `gpu_ids`. Parallel use requires `allow_no_gpu_isolation: true`. For CPU-only work, disable CUDA in the trainer environment. To select a GPU without a lease, set `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` in `env` or inherit them. `allow_no_gpu_isolation: true` alone leaves leasing enabled.

## Timeouts, cleanup, and continuation

Each `run`, `--from-phase` invocation or MCP launch gets a fresh time budget. The first applicable deadline ends the work it covers.

| Limit | When the clock starts | What counts |
| --- | --- | --- |
| `timeout_seconds_per_run` | After the experiment lock and ledger claim | Recovery, continuation checks, evidence reads and all phases |
| `timeout_seconds_per_phase` | At phase entry | Re-reading trials, delivering pending MLflow records, waiting for GPUs, training and reading results |
| `timeout_seconds_per_trial` | At supervised launch after GPU acquisition | Supervisor startup and trainer execution |

Set the trial timeout above the longest trial you expect. See `phasesweep explain 'phases[].timeout_seconds_per_trial'` for the default and the opt-in to unbounded trials.

Cleanup can extend beyond a deadline. After the trainer root exits, its other processes have 10 seconds to exit. Remaining processes receive SIGTERM and have another 10 seconds before SIGKILL.

A trial timeout cancels the trainer and records a failed attempt after cleanup. A phase or run deadline [interrupts](#interrupted-trials-rerun) a running trainer. If that deadline interrupts evidence collection after a successful exit, persistent storage keeps the training pending for the next run to read. This also applies to re-reads between launches. The timeout stops the run before it can accept a partial result. Closeout confirms cleanup and starts no evidence reads. With `storage: null`, the trial is interrupted and the next run starts over.

The error names the expired budget and how many trials finished. If no trial finished, a persistent run can still make progress when the trainer saves a checkpoint and resumes from it. Rerun with the same budget in that case. Otherwise raise the limit. A timeout while validating skipped winners for `--from-phase` counts against the run budget.

The `max_consecutive_failures` threshold stops a broken phase. `FAIL` and `INFEASIBLE` extend the streak, `COMPLETE` resets it, and `INTERRUPTED` leaves it unchanged. The abort is recorded with the outcome that trips it, so a success from another in-flight trial cannot undo it. After an edit, the limit is judged once every kept trial is in, in the order the trials ended, so another metric key does not lift a stop unless it reads a result of the streak. A changed `search_space`, `sampler` or `repeats` starts the failure count anew. Once every draw has been tried and a trial can win, reaching the threshold only ends the retries: the phase completes with its winner. Values added to the search later still train, and a raised `n_trials` retries the failures again. After any required cleanup, raise `n_trials` to the number the text names, which leaves work under the [effective target](#retry-fixed-configurations-and-grids). For a failure-streak abort you can instead raise `max_consecutive_failures` above the recorded streak if trials remain. An allowed recovery starts the streak at zero and keeps the finished trials, and so does raising `n_trials` after a crash or a result outside the bounds. A raise that already launched a trial does not answer the failures that follow it. Finished trials whose result the settings do not read, or a gate refuses, keep counting through a raise until they stop the phase, since the next ones would fail too.

The run, preview, `status` and MCP give the same recovery advice for an aborted phase or a phase without a winner.

- **Trainers failed.** If you [correct a training setting](#resolve-a-changed-study-or-trainer-environment) in the config, check the dry run before raising `n_trials`. If you fix the trainer without changing its settings, follow the suggested budget. For a [finite search or fixed configuration](#retry-fixed-configurations-and-grids), use the suggested target, for example `phases[lr].n_trials=13 runs the 8 missing results.` It covers the results the phase requested. A lower target can leave out values that would change the winner passed to later phases. If every trainer in a continuous search without `repeats` crashes or times out, the suggested `n_trials` makes room for the requested number of results, counting any the phase took. Raising the budget beyond that suggestion sets a larger result goal. For example, a child that took its parent's result and lost all five new trials needs `n_trials: 11` to collect the five missing results. If those attempts fail too, the next suggestion still aims for six results in total. Seeded `random` with `repeats` and groups left names the lowest target that launches work. If a crash streak left the phase without measurements, the message can give two options. After fixing the trainer, raising `max_consecutive_failures` spends the remaining budget. The higher `n_trials` covers the missing results as well. If any trial timed out, raise `timeout_seconds_per_trial` too.
- **Trainers finished, but results failed a read or gate.** [Correct the metric, constraints or gates](#correct-a-reading-setting) to read the results again at the same target. If the trainer wrote unusable results in a grid or a continuous search without `repeats`, fix its output and use the suggested `n_trials` to cover the missing values. Raising the failure limit alone can skip the winning value. For a three-value grid at `n_trials: 3`, that means `n_trials: 6`. When every retry [left nothing to score](#interrupted-trials-rerun), the message names the target for fresh training. A finite search or fixed configuration with a mix of crashes and read failures can also need more slots to retry the crashes.
- **Bounds excluded every candidate.** Correcting a bound rejudges the measurements without retraining, including when a bound leaves every repeat group incomplete. At the target, the message also gives the smallest increase that would draw new configurations, if any remain.

If a trainer defect invalidated recorded results, [start a fresh experiment](#storage-and-locks).

When a phase reaches its target without a winner, the error reports trial failures, infeasible results or incomplete [repeat groups](#repeat-groups). For out-of-bounds results it gives the metric bounds and best value, or the constraint the best trial violated if its metric was in bounds. `status --trials` lists each violated bound and measured value under the trial's `reason:`. Selection, status, the CSV and the failure streak use the [current bounds](config.md#objective-evidence-constraints-and-gates).

If every configuration was measured and none is inside the bounds, correct the bounds, or add values to the search space and raise `n_trials` to cover them. For a measured fixed configuration that is not feasible, change `fixed_overrides`.

A fatal abort, such as an unexpected objective error, a failed attempt-record write or unconfirmed process cleanup, records no streak, so only a raised `n_trials` retires it and the message states its recorded cause. An unconfirmed-cleanup abort needs cleanup recovery first, which the next run's preflight or `phasesweep mcp recover-run` performs; no text names an `n_trials` before then. A trial the abort stops before its trainer launched is [interrupted](#interrupted-trials-rerun), so the recovery reruns it first. Changing `max_consecutive_failures` governs new work only, apart from retiring a streak abort as above: it never aborts a completed phase retroactively, and a resumed phase whose failure streak already meets the new limit launches nothing until `n_trials` or the limit is raised.

**Partial winners.** After a deadline, a later run with a longer budget continues, unless the failure limit had stopped the phase as well: that stop needs its own way out. To accept a partial winner, set `allow_incomplete_on_timeout: true`. At least one trial trained by this phase must rank, or at least two distinct [reused configurations](#reuse-the-parents-result) must rank. With repeats, only complete groups qualify.

An accepted partial result counts as success. The winner line shows `INCOMPLETE`, finished and requested counts, and which deadline expired. The `completion` block in `winner.yaml` and MCP results marks it `incomplete`. Both status formats honor this decision before reporting a failure streak.

- Leave the target, search and opt-in unchanged to replay that result, even with a longer deadline. This skips interrupted trials and unused slots. A run with `--from-phase` past the phase uses the result even if `n_trials` has changed. If a bound or gate edit leaves too little evidence to qualify, the phase resumes. Trials it finishes still count if you undo the edit.
- To finish the phase, raise `n_trials`, change the search or turn off the opt-in. With the same search, the phase keeps finished trials and reruns interrupted ones first. If `--from-phase` would skip a phase that needs to resume, its `fix:` line names where to start.

You can lower a persistent phase's `n_trials` at any time. At or below the trials it already finished, the phase keeps every result and selects from all of them, also after the failure limit stopped it. It then launches only [a value or repeat that no trial tried and that `n_trials` covers](#retry-fixed-configurations-and-grids).

Continuation [checks the binding and ledger](#storage-and-locks), [reconciles stale attempts](#interrupted-trials-rerun) and then verifies the recorded evidence.

A run writes a generation when a phase starts its launch work or when the run needs a new publication. A preflight refusal leaves both pointers unchanged. When the publication already matches the winners and config, replay restores it as current if an intervening run failed.

A run can publish without training. This happens if there is no publication, the winners changed, or the recorded experiment fingerprint changed. For example, editing a bound or `repeats.reduce` can leave the winner unchanged, and editing `metric.name` or a phase `comment` changes its label. The summary prints `No trial launched; generation <id> publishes these winners under the current config.` The new publication becomes current for `status` and `show-winners`.

See [generation claims](invariants.md#11-only-work-claims-a-generation-after-every-check-that-could-refuse-it) and [the publication transaction](invariants.md#18-publication-is-a-transaction) for reconciliation and signal handling.

### Start from a later phase

`--from-phase NAME` skips the phases before `NAME` and uses their published winners, without retraining them even with `storage: null`. Every ancestor of the phases it runs needs a published winner; an unpublished one can be inspected but does not count. Winners of unrelated earlier phases are carried too. Each is checked against its evidence and keeps its original provenance.

If the first run stopped in a later phase before publishing, rerun the original command. A `--from-phase` refusal names the first skipped phase that has to run. With persistent storage, starting there reuses its recorded trials. With `storage: null`, a child can inherit the skipped parent's winning settings, but the new ledger has no trial for that score. If the child draws the same configuration, it trains it unless another phase in this run has already supplied the result.

- **A skipped phase has no published winner.** Start from that phase. If the experiment has earlier results, check the `workdir` first: a mistyped `--set workdir=...` is the usual cause. Nothing is written. See [moving a project or its runs](#moving-a-project-or-its-runs).
- **Bounds or a skipped phase's `repeats.reduce` changed.** Started there, the phase reselects from its recorded trials.
- **Another setting of a skipped phase or its parents changed.** With persistent storage, the refusal names each changed key with its old and new value, as [a run of that phase would](#resolve-a-changed-study-or-trainer-environment). A change the study can continue under, such as an added search value, names the phase to start from instead.
- **Reading settings changed.** Start from that phase. Persistent storage [reuses recorded scores or reads the retained evidence](#correct-a-reading-setting), depending on the edit.

**Continue past an aborted arm.** A run stops when a phase fails. An independent arm can then start with `--from-phase`, without a winner for the aborted one, once its own ancestors have published winners. A first run that stops at the abort publishes none. In that case take the aborted phase out of the config and run without `--from-phase`: the ancestors replay, the other arm trains, and the aborted phase keeps its trials for when you put it back.

### Resolve a changed study or trainer environment

For a completed sweep with `storage: auto`, the effect of an edit depends on whether it changes the trainer's input. Preview the edit with [`run --dry-run`](#validate-and-preview), especially if the phase has [failed trials](#retry-fixed-configurations-and-grids) or an [accepted partial result](#timeouts-cleanup-and-continuation).

![Examples of config edits. Bounds and labels keep measured trials. A higher target can launch or reuse trials. A changed reading uses saved evidence. A changed training setting can block continuation. New inherited values can lead to reuse or new training.](images/edit-and-rerun.svg)

A study's address depends on the phase's [inherited inputs](#run-in-stages), [reading settings](#correct-a-reading-setting), sampler type and seed, `search_space`, repeat key and values, and `fixed_overrides`. An address change uses [matching trials across studies](#reuse-the-parents-result), including after you restore an earlier search. See [retry and top-up budgets](#retry-fixed-configurations-and-grids) for how those trials count.

The following changes keep the same study.

- **Run controls:** `n_trials`, `n_jobs`, `comment`, `cost_key`, `max_consecutive_failures`, the run, phase and trial timeouts, `allow_concurrent_sweeps`, every phase `allow_*` key, `observe`, `execution.record_env`, and `sampler.n_startup_trials`, which only steers later draws. `gpu_ids` can change too, under `gpu_policy: whole_node` only to the same number of devices.
- **Bounds and `repeats.reduce`:** they only rank recorded results, so the next run selects again under the new ones.
- **A `trainer_config` value that reaches no trial of the phase,** because the phase searches, fixes, repeats or inherits that key in every trial. The published result still compares it unless every phase sets the key.
- **`storage` and `workdir`,** which locate the ledger and artifact tree.
- **The `mlflow` block:** the [MLflow target check](mlflow.md#configure-the-source-experiment) judges its address, experiment selector and `run_mode` by where the recorded runs are.

If every trainer in a study exited with an error of its own, correcting `trial_command`, `env`, `trainer_config` or a phase's `fixed_overrides` can start a fresh study under the same phase name. This includes changing `0` to `0.0` for a trainer that requires a float. After at least one such failure, a settled interruption that left no result or work to resume also allows the correction. Check `run --dry-run` at the original `n_trials` first. The failed trials stay in the ledger. The corrected study uses fresh directories and the configured `n_trials` from the start. For example, if all three trials failed because `trial_command` misspelled the script name, fix the spelling and rerun with `n_trials: 3`. The run checks that it can launch the corrected command before stopping a trainer left by an earlier run.

A trainer that exited successfully protects the study even if its metric could not be read. Timeouts, signal deaths and interruptions with work to resume also protect it. PhaseSweep refuses an incompatible change to any such study, including one in an earlier phase. The refusal lists up to ten changed dotted paths with their old and new values, shortens long values and counts the rest. An `env` value whose name looks like a credential reads `<hidden>`. For a new or changed `trainer_config` value, restore the recorded base and set `fixed_overrides` in the phases that need the new value. If only the phase's training settings change, such as the number of GPUs in `whole_node` mode, rename the phase and update `inherits` in its children. Independent phases keep their results. Children can need new trials if the winner changes. Removing a base key or changing a shared training setting can require a new `experiment`, which [trains everything again](#storage-and-locks).

The study records whether `execution.inherit_env` is `all`. The [trainer contract](config.md#trainer-contract) explains which explicit and inherited values the trial environment comparison checks.

If the trainer working directory changed, the refusal gives both directories in full. `status` and `prune` use `execution.cwd` when it is set. Otherwise they use the trainer directory the studies record, or the latest generation's when the studies disagree, if that path is relative or still exists. If the recorded absolute path is gone, they use their starting directory, as `run` and its dry run do.

Each trial stores the [tracked environment](config.md#trainer-contract) in plain text in `phasesweep_trainer_env` and its SHA-256 in `phasesweep_trainer_env_digest`. Comparisons exclude the current pass-through list even for earlier trials.

PhaseSweep checks [which trials bind the environment](invariants.md#12-a-persistent-study-holds-one-environment-cohort) before a launch. Finished training counts even if another phase supplied the result or the original reading failed. An interrupted trainer may have left a [checkpoint](#interrupted-trials-rerun). If a refusal names its directory, inspect the contents. Delete the directory and run again only if it holds nothing worth continuing, such as a copy of the trainer's config.

If the trainer itself failed because a variable in `execution.inherit_env` was missing or wrong, correct it, raise `n_trials` as instructed and run again. The dry run flags a fresh start when the previous trainer used a different environment and no earlier attempt matches. Restoring a tracked value lets the retry continue the latest unfinished attempt with the same environment.

If only some measured trials recorded a variable, adding it back to `inherit_env` cannot make them agree. This includes trials carried from another reading, even when they fill a raised target and nothing would launch. Keep it in `execution.passthrough_env` if it does not affect results. Otherwise start a new `experiment`.

A mismatch shows the recorded and current values. A name containing `TOKEN`, `KEY`, `SECRET`, `PASSWORD` or `CREDENTIAL` appears without either value. For names ending in `PATH`, PhaseSweep keeps the first occurrence of each entry, shows entries unique to each side and prints the full recorded order if shared entries moved. A replayed winner's warning uses the same comparison.

Restore the recorded values and `inherit_env` names to continue the study, or move a variable that cannot change results to `execution.passthrough_env`, which hands it over without comparing it.

### Correct a reading setting

Reading settings determine how a finished trainer's output becomes a result. They include `metric.extractor`, `metric.goal`, the `constraints` list and its extractors, and the phase's `gates`. Changes to extractor settings such as [`evaluation_axis`, `checkpoint` and `expected_step`](config.md#objective-evidence-constraints-and-gates), or W&B's [`merge_attempts`](config.md#wb-evidence), also address a different reading. Optuna keeps each finished trial's value fixed, so PhaseSweep uses a separate study for each reading. Reverting the settings starts another study from everything the phase tried. Metric labels, metric and constraint bounds, and tracker poll intervals and timeouts can change within a study.

**Scoring a new evaluation.** When it records a result, PhaseSweep saves a copy of each local metric and constraint file in that attempt's records. A new key in the same file reads the original bytes. For example, switching from `loss` to `error` in `r.json` reads the error reported alongside the original loss. To score a later evaluation, write a separate file such as `evaluation.json` in each trial directory and change `metric.extractor.path` to that filename. Keep the original training files in place until the score is recorded.

**Re-read kept attempts.** Before and between launch batches, the addressed study looks for work that other studies of the same phase trained with matching trainer inputs. A study from before you inserted, removed or replaced an earlier phase counts only if its trials ran under the same [tracked environment](#resolve-a-changed-study-or-trainer-environment) as the phase's own or, when it has none, as the launch. For ties, the phase keeps its own draw order even if another phase trained the borrowed trials in a different order. A kept result can fill a queued rerun without starting the trainer. A re-read can also recover evidence restored after an earlier read failed. A trainer that crashed, timed out or left processes the guardian had to terminate keeps its failure. A trial [taken from another phase](#reuse-the-parents-result) stays in the study that took it, and the addressed study takes the result again from the phase that trained it. See [the re-read invariant](invariants.md#36-a-changed-reading-setting-re-reads-kept-evidence-and-never-retrains) for how each sampler matches attempts.

Every re-read consumes run budget and keeps the rows it commits before interruption. Missing evidence fails the read. See [what survives pruning](#pruning-trial-directories) for retained files and gate verdicts, and [tracker recovery](#trial-execution-and-evidence) for evidence that stays pending. At the same `n_trials`, a re-read keeps an [accepted partial result](#timeouts-cleanup-and-continuation) if it still meets the partial-winner requirements.

**Continue after re-reading.** The run schedules work still owed. [CMA-ES refits its batches](invariants.md#29-a-seeded-phase-draws-by-position-so-an-interruption-never-repeats-or-skips-a-draw) before drawing again. [Retire a standing abort](#timeouts-cleanup-and-continuation) before attempting new work.

**Check the result.** The run log records each read as it starts, and the run prints one line per phase that reused finished trials, such as `p  reading settings changed (metric.extractor.key: "eval_los" -> "eval_loss"): re-read 3 finished trials (3 changed outcome)`. If the re-read trials were read under several earlier settings, it names the changed keys without values and counts no changed outcomes. It also counts none after a constraint was removed, because the ledger does not record the bound that constraint had.

When a changed extractor, constraint or gate requires another read, the report lists those settings and omits any simultaneous change to `metric.goal`. It also counts pruned trials that [lack evidence for an added or changed gate](#pruning-trial-directories).

If only `metric.goal` changed, PhaseSweep ranks the recorded scores in the new direction. It reads evidence again only for trials whose earlier re-read failed. For example, `re-read 1 finished trial, kept 2` means two scores carried over. The launch count lists planned reruns separately.

The dry run prints the same line with `would re-read` and `keep`, counting every attempt the run may have to read. The [launch range](#validate-and-preview) starts at zero for this phase and later ones if re-read failures could reach the failure limit or leave no winner.

For a new reading, both status formats check that the kept trials share one [tracked environment](#resolve-a-changed-study-or-trainer-environment) before suggesting a re-read, even if the new study is empty. When every kept score is recorded, status also reports evidence missing from a trial directory that still exists.

After an edit that starts a new study, `status` reports an upper bound on reuse. For a child whose parent must select again, the count assumes the last recorded winner. For example, the message might say `the next run reuses up to 3 finished trials if 'p' keeps its winner`. If the parent is refused, status shows that refusal.

### Run in stages

1. With persistent storage, run a config containing just the first stage's phases. Read the winners with `phasesweep show-winners CONFIG`.
2. Append the later phases to the same file and leave the finished phases as they are. Keep the same `experiment`, `workdir`, storage and [trainer working directory](config.md#trainer-contract).
3. Set [`inherits`](config.md#phase-composition) on each new phase that needs earlier winners' values. Preview the extended config with `phasesweep run CONFIG --dry-run`. Finished phases replay their published winners without launching trials.

A run can raise the target or change the search space of a finished phase with dependent studies. That phase keeps its trials and selects its winner before running any dependent phase. A phase's parents' winners pick its study using the inherited values its trainer receives. A dependent keeps its trials when those values match, including when a local override replaces a changed parent value. See [phase composition](config.md#phase-composition) for which overrides count and why reordering parents preserves the result.

When the inherited values change, the dependent starts a new study. If the trainer still receives the same input, the new study reuses the finished trials: inserting or removing a phase whose winner equals the `trainer_config` value, or replacing a phase with its winner's value in `fixed_overrides`, retrains nothing in the phases after it. The exception is trials that ran under other values of the [tracked variables](config.md#trainer-contract), which train again unless you restore the values the run names. Otherwise the run reports the new values, and the old ones if the phase has one earlier study and a published winner.

If a later winner supplies the earlier inputs again, the phase can reuse the corresponding trials. Changes to the metric or constraints affect every phase. Check [which results need another read](#correct-a-reading-setting) before [starting from a later phase](#start-from-a-later-phase).

### Retry fixed configurations and grids

A [finite search](config.md#search-spaces-and-samplers), a [fixed configuration](config.md#phase-composition) or seeded `random` with `repeats` can use spare `n_trials` slots to retry failures. A trainer that failed gets one retry from the spare slots, and another only after you raise `n_trials`. A trainer that finished but failed a reading needs corrected settings or a raised target. Unused slots lapse. The plan warns when the target exceeds the phase's distinct trials, and `status` and MCP `get_run_status` show the effective target.

When `n_trials` covers the whole search, a value you add always gets its first trial, even if retries already used `n_trials` up, so a phase can finish more trials than `n_trials`. New values also use an increase in `n_trials` first, and what is left of it can retry each remaining failure once, including a failed read after a trainer fix. To retry every failure of a search that has drawn all its configurations, raise `n_trials` above its current value, to at least the finished trials plus the results still missing. The trials of a value you remove no longer count. When you also lower a finite search's target, those trials are deducted from the target a later raise must exceed. Lowering the target itself requests no retry. For example, narrowing a six-value grid to three values at `n_trials: 3` lets `n_trials: 4` retry a retained failure, even if you reorder the three values or switch to TPE. Raising to five while adding a new value pays for both that value and one retry. A changed constraint alone retries nothing.

For a finite search or fixed configuration, the [refusal](#timeouts-cleanup-and-continuation) can name a target that covers the missing results. The winner's `survivorship` warning gives a retry target only when `n_trials` covers the whole space. Otherwise a raise can draw different values first. Adding the missing count to the finished count can fall short when new draws use those slots. Preview with `run --dry-run`. For trainer timeouts, raise `timeout_seconds_per_trial` first. See [checkpoint reuse](#interrupted-trials-rerun) for the retry's starting point.

**Example with two failed trials.** Both trainers in a two-cell grid exited with errors at `n_trials: 2`. Fix the cause and run `phasesweep run CONFIG --dry-run` at the original target. A corrected `trial_command` can start a fresh study at two. If the command and inputs stay the same, the two failed trials still count. Raise the target to three for one retry or four for both.

```mermaid
flowchart TD
    accTitle: How many trials will the corrected grid launch?
    preview["Dry run at n_trials = 2"]
    preview -->|"Would launch 2 trials"| fresh["Fresh study<br/>Keep n_trials = 2"]
    preview -->|"All 2 trials failed"| spent["Both slots spent<br/>Choose how many to retry"]
    spent --> one["n_trials = 3<br/>Retry one cell"]
    spent --> both["n_trials = 4<br/>Retry both cells"]
```

A finite search draws every configuration its target has room for first, even after a stop or after values were added. Failures are then retried, the configuration with the fewest trials first and, among equals, one whose trainer did not finish. A [new study](#resolve-a-changed-study-or-trainer-environment) keeps every trial spent on the same training inputs, so a search edit pays for no extra retry. One attempt gives its score: the one already scored under the current reading settings, else the newest that they score. In `status --trials` a finished attempt passed over this way reads `FAIL` with the reason `another attempt with these values counts`. A target up to the number of configurations keeps exploring untried ones, so such a phase lacks as many results as its `n_trials` asked for and does not have, whichever configurations supply them.

Seeded `random` with [repeats](config.md#repeats) works the same way once `n_trials` covers every configuration and repeat value. Below that, or over an endless search space, a higher target can pay for retries or whole new groups, and the remainder beyond whole groups never starts a partial one. Over an endless search space retries run first. Each takes the failed member's parameters, repeat value and draw position. A queued retry spends its slot immediately, even if it is later interrupted or an edit follows. Retries never cost a group its last repeats: after an edit such as an added repeat value, the best groups that already started are completed, as many as `n_trials` holds whole, even when their retries then push the finished trials past `n_trials`. The rest are left out until `n_trials` is raised. After an interruption the run waits for a surviving trainer if its repeat group has room or its score could decide which group fits. If a parent has more trials to run, PhaseSweep checks whether it can still select the values the trainer used and whether the group would fit under those values. This also applies when a removed phase is training the missing repeat. For example, with room for one four-member group, a group with three finished members takes precedence over one with only a single member still running.

With at least two configurations available, three repeat values and one failure at `n_trials: 3`, raising the target to 4 retries that member. Raising it straight to 6 draws a second group and retries nothing. When no work remains, recovery advice names the target for another whole group. An empty `search_space` has just one group and follows the fixed-configuration advice.

In a continuous search without `repeats`, raising `n_trials` gives each timed-out draw one retry, then spends the remaining slots on new draws. Raise `timeout_seconds_per_trial` too so the retry can finish from its checkpoint. A crashed trainer gets no automatic retry on a raise, even if it saved a checkpoint. That keeps a value that always crashes from consuming every increase. [Interrupted trials](#interrupted-trials-rerun) still resume without a raise.

### A winner at the edge of the search

![In the first search, the winning learning rate is the highest one tried and triggers an edge warning. In the second, the search tried values on both sides of the winner and the edge warning stays quiet.](images/winner-at-the-edge.svg)

Fresh selection warns, whatever the sampler, when the winner's value of a searched numeric parameter is the lowest or highest of at least three distinct values the phase's finished trials tried: no trial ran beyond it, so the best value is not located on that side. Int and float ranges, log or linear, count, and so do numeric categorical choices, ordered by value; choices containing booleans or strings and the repeat axis do not. A FAIL or INFEASIBLE trial beyond the winner counts as tried, so a diverged run above the best learning rate silences that side; an interrupted trial tried nothing.

One warning names every such parameter with the range tried and the configured bound, as in `no trial ran below the winner's lr=1e-05 (tried 1e-05..0.01, at the configured lower bound)`. A winner at a configured lower bound of 0, as with weight decay or dropout, gets no warning. At a configured bound, [widen the search space](config.md#search-spaces-and-samplers); the phase keeps its finished trials. With `storage: null`, rerun from scratch over the wider space. If the configured range already extends past the winner, raise `n_trials` to draw more values, keeping finished trials on persistent storage. A continuous range only reaches its bound when a draw equals it. If more trials keep the winner at the sampled edge, widen the range.

In simulated random sweeps over three parameters with an interior optimum and noise a fifth of the objective's rise across half the range, it fired in about a quarter of 8-trial sweeps, a few percent at 16 trials and almost never at 32, so in a sparse sweep it reports coverage rather than a fault. Silence does not show the optimum is inside the range: any worse trial beyond the winner, noise included, silences that side, and with the optimum on the bound, 32-trial simulated sweeps fired roughly one time in five under random sampling and under one in ten under TPE, whose draws cluster near it.

The warning is not stored; a run that replays the phase logs it again, and `show-winners` and MCP results recompute it from the ledger as `edge_advisory` over the finished trials the phase held at selection, with `edge_advisory_status` `available`, `no_warning`, or `unavailable` when those trials or the producing config cannot be read. Cells whose every attempt failed are reported by the [`survivorship` check](#confound-verdicts); it looks only at configurations that have trials.

### Reuse the parent's result

![Phase depth trains n_layers 8 and 6 at lr 0.0001, and n_layers 8 wins. Phase learning_rate keeps n_layers 8 and tries lr 0.0001 and 0.0003. It reuses the depth winner's result for lr 0.0001 and trains only lr 0.0003.](images/reuse-parent-result.svg)

Within one experiment, a [search](config.md#search-spaces-and-samplers) or [fixed configuration](config.md#phase-composition) can reuse a finished trial from another phase, even one you removed. The phase reads the result under its own metric, constraints and gates. The reused trial keeps the original directory and evidence and counts toward `n_trials`. When you raise `n_trials` to retry a failed draw, another phase's result fills that retry only if this phase can score it.

A child draws the inherited configuration first if every starting value matches its range or choices, including the number type except for zero. This includes continuous ranges. The starting value comes from the parent override or, if absent, `trainer_config`. With `repeats`, the whole first group is that configuration. If you change a parent's fixed value for a key the child searches, the child keeps its earlier draws and tries the new starting point at the next free slot if it matches and is untried.

Two trials have the same input when all of these match:

- **Values:** the trainer config with every override applied, whether a value was set, fixed, inherited, searched or a repeat value. Numeric zeros match across types and signs, including when `status` or `--from-phase` compares a saved winner with `0` changed to `-0.0` in `trainer_config`. If every trainer crashed, a new spelling can instead [correct the failed input](#resolve-a-changed-study-or-trainer-environment). All other values match at full precision and retain their types. A trainer's implicit default never matches a value set explicitly. See [phase composition](config.md#phase-composition) for warnings about types and missing defaults.
- **Launch:** `trial_command`, `override_format`, `execution`, `provenance`, the GPU policy and the device count under `whole_node`. The GPU indices can differ.
- **Environment:** the [tracked environment](#resolve-a-changed-study-or-trainer-environment). When only that differs, the configuration trains again, and the plan and the run name the variable with its old and new value.

`{phase}` or `{trial_id}` in `trial_command` or `trainer_config` can decide what a trial trains, so either keeps a result within its phase, as do the variable names `PHASESWEEP_PHASE` and `PHASESWEEP_TRIAL_ID`. Even a bare name counts because shell arithmetic and trainer settings can read a variable by name. This also applies to `env -u` and lists of variables to ignore. PhaseSweep cannot see a script read them, so if yours seeds itself from one, put the placeholder in the command. `{trial_dir}` and `{run_name}` have no such effect. For example, `RUN_GROUP={phase}` in `trial_command` changes the trainer input on a rename. The plan and the run flag the extra training when they can predict it.

A phase keeps matching trials from its own search, including results it already took. Those trials can count toward `n_trials` even on a partial grid. Another phase can also supply a missing result for an input already drawn, including a missing member of a repeat group.

For a new draw, the sampler decides which results from other searches count. When `n_trials` covers the whole space, the phase can take all matching results before launching a trainer. Otherwise a finite search or a seeded continuous search takes a result when it draws that input. A seeded adaptive search checks between batches when new scores can steer it to a saved input, including a combination the phase has never drawn before. Independent continuous draws in a differently named phase use a different seed stream and do not by themselves make workers wait. An unseeded continuous search can still take its inherited starting point.

#### Rename, split or merge a search

PhaseSweep compares successive configs to [identify renamed phases](invariants.md#55-an-edit-says-once-which-phase-each-phase-was). With matching [trainer inputs](#reuse-the-parents-result), a renamed phase continues from its finished results, spent failures, interrupted trials and surviving trainers. If you rename a phase and change a tracked variable, only trials from a matching environment count. A value that crashed on another dataset can win on this one. You can rename `lr` to `rate` while changing the sampler or widening the range. You can also rename it to `lr_coarse` and keep `lr` for a narrower range, or rename it to `lr_adam` and use `lr` for another optimizer.

If you remove `phase1` and renumber `phase2` and `phase3`, each keeps its trials even if you restore `phase1` later. Two overlapping grids can each gain a cell and keep their own trials, even if one widens to the other's old range. You can comment out an optimizer's branch for one run and resume it from its trials and checkpoints when you put it back.

An unchanged phase takes no history from a removed neighbour. Adding a phase alongside an existing one starts a new search, even with overlapping ranges or the same values under another sampler. A new phase can take over a search you removed or the part of a split that no other phase covers.

A phase that switches from searching one key to searching another keeps trials with matching trainer inputs. For example, when `trainer_config` sets both `x` and `y` to 0, the trial at `x=0` counts toward a partial search of `y` that includes 0. If the `y` search trains that input first, its result counts when you switch back to `x`, even if you rename the phase at the same time. If several earlier searches each fixed `y` at a different value, their matching trials count across a rename too. A sibling that continues the `x` grid keeps its baseline whether it spells out `y=0` or leaves it in `trainer_config`. If it takes over only `x=1,2,3` or switches optimizers, it leaves the original `x=0` result available to the `y` search.

If you change both the name and every search key with no [recorded link](invariants.md#55-an-edit-says-once-which-phase-each-phase-was) between the searches, you start a separate phase. Its partial search takes earlier results only at the inputs it draws. To keep the earlier trials in the ranking, rename the phase in one run and change the search keys in the next. On a partial grid, the two edit paths can produce different winners because an earlier trial can occupy a slot.

If you split a range or give each optimizer its own phase, each part keeps the results and checkpoints for the inputs it can draw. You can add the second part later. A merged search continues from all its parts. A crashed trial counts against the budget of every part that draws its input.

Some edits have two plausible explanations. Suppose `phase1` searched 0 to 1 and `phase2` searched the same key from 0 to 0.5. A single remaining `phase1` covering 0 to 0.5 could be a narrower `phase1` or a renumbered `phase2`. Matching trials from both histories count toward `n_trials`, so you may need to raise it to rerun an interrupted trial. If you also shift the range, only the closer match may count.

The first phase to draw an interrupted trial can [rerun it in its original directory](#interrupted-trials-rerun), even if another phase started it. A matching draw can also continue a checkpoint left by a timeout or crash, including when you raise `n_trials` to retry an earlier failure in another phase. If a finished attempt fails your gate, a checkpoint from a separate unfinished attempt at the same input is still available for the retry. The original phase still counts the failure and can take the new result.

See [trainer code state](#trainer-code-state) for reuse after code edits and [when to start a fresh experiment](#timeouts-cleanup-and-continuation) after a trainer defect.

#### Inspect reused results

The [dry run](#validate-and-preview) reports expected reuse. A study with taken rows shows `taken from` in `status --trials` and `taken_from` in `trials.csv`. A label such as `depth trial 0` uses the trial number in the producing phase's current table, which can change after an edit. If that table no longer includes the trial or you removed the phase, the label reads `depth (earlier study)`. For local training, the table shows `-` and the CSV cell is empty. With `storage: null`, read `trials.csv` for reuse within the invocation. See [shared runs and winner tags](mlflow.md#shared-runs-and-winner-tags) for MLflow.

**Did the search improve on the parent?** A child with a nonempty `search_space` can start from a [configuration its parent measured](config.md#phase-composition). Fixed runs and repeat-only audits skip this comparison. If the child fails to beat that score under `metric.goal`, selection names the inherited settings, their score and the parent trial, as in `no trial beat the inherited optimizer.lr=0.0001 (eval_loss 0.413822, depth trial 0)`. A key that neither a parent nor `trainer_config` sets appears as the trainer's default. When the child's winner is the cell it took, the winner's record names the original trial's directory. If every other configuration failed after its trainer finished, such as on a gate or a missing metric, the warning says instead `no new configuration was measured, 2 configurations failed`, and [corrected settings](#correct-a-reading-setting) read them again without retraining.

If a phase that searches several configurations reused only one result of another phase and its trainers crashed at every other value they tried, the phase stops without a winner. A full target can be satisfied entirely by taken results, and a phase that took several configurations can still rank usable results after a local crash. With `repeats`, each configuration needs a measurement at every repeat value to count toward that comparison. If the parent selects a new group between two takes, the child can keep members from both groups.

Every sampler gets this comparison. It needs the same input as above, the same `repeats`, and a parent that has every gate of the phase, so a fixed override or inputs combined from two parents can prevent it.

The warning leaves the winner and inheritance unchanged. If the winner is the starting configuration itself, taken from the parent or measured again, search further: raise `n_trials` or [extend an exhausted search space](config.md#search-spaces-and-samplers); if an accepted timeout cut the phase short, remove `allow_incomplete_on_timeout` and rerun to finish it. Otherwise you can also use the measured parent directly: point later phases' `inherits` at that parent and preview with `run --dry-run`. Changed inherited values can select a [different dependent study](#run-in-stages).

`show-winners` recomputes `inherited_advisory` using the parent records from the child's winning generation, even if a later run selected new parents. It returns `null` when there is no advisory, the producing config is unavailable or the config was edited since that run.

### Interrupted trials rerun

![Trials 0 and 1 finish and Ctrl-C stops trial 2 at step 600. The same command then runs trial 3, which continues trial 2 from step 600 in the same folder, and trial 4. Four trials finish, and the stopped one uses up none of them.](images/interrupted-run.svg)

To continue after Ctrl-C, a killed runner or a reboot, run the same command again.

On SIGINT (Ctrl-C), SIGTERM or SIGHUP, PhaseSweep stops launching trainers and asks each active guardian to cancel its trainer group. Ctrl-C exits 130 and SIGTERM exits 143. A signal that arrives while a run is still starting stops it the same way, before any trainer launches. Closing a terminal or losing SSH can send SIGHUP. Use `nohup`, tmux, screen or a [service manager](#leaving-a-sweep-unattended) to keep a sweep running after disconnecting. Where logind's `KillUserProcesses` applies ([check it](mcp_setup.md#over-ssh)), logout stops even a `nohup`, tmux or screen sweep with the session, which leaves its trial interrupted for a rerun to resume, so use the service manager there.

**Resuming over SSH.** A command run as `ssh HOST 'command'` gets a different `PATH` than a login shell, without the directories a login profile adds such as `~/bin`, so resuming that way can be refused for a trial program that `PATH` lacks, or, when the config lists `PATH` in `inherit_env`, as a [changed trainer environment](#resolve-a-changed-study-or-trainer-environment). With `PATH` listed, the first refusal says when the recorded `PATH` has the program, and the second names the entries that differ.

A stopped run prints a command to paste with the original `--set` and `--from-phase` options when applicable. Persistent storage resumes the same study, keeping finished trials. In-memory storage starts over. A dry run gives no resume command, and a run that already committed its result reports that publication succeeded.

For a detached MCP run, check `run.recovery_required` before launching again. A pending result snapshot can still need finalizing after a reboot. Follow the remedy in [MCP recovery](mcp.md#run-state-and-recovery).

If the trainer root already exited, its guardian finishes checking for helpers and records the trainer's own ending. A successful exit with confirmed cleanup keeps the result in a persistent study, even if the shutdown interrupted extraction. A nonzero exit, an external kill or a helper the guardian had to terminate still counts as a trial failure. Shutdown allows up to 25 seconds for the guardian's verdict before reporting unconfirmed cleanup. An attempt that PhaseSweep stopped, or one still waiting to launch when the signal arrived, is recorded `interrupted`. See [process lifecycle and signaling](invariants.md#10-lifecycle-states-that-skip-signalling-are-written-only-on-proof) for cancellation intent and descendant cleanup, including the limits once a guardian has died.

If SIGKILL or the out-of-memory killer stops only the controller, its trainer can keep running. The next run checks skipped winners and settings before waiting for or stopping trainers. A recorded abort, a phase without a usable result, incompatible `trainer_config`, conflicting tracked environment or missing program needed for new work refuses the run and leaves the trainers alone, even for a removed phase. An abort, a crash or an environment change does not refuse a phase while a left trainer, or an earlier phase within the phase's `n_trials`, can still supply the result it needs. With no such trainer running and no unread result, the phases before the refused one train first, as the dry run shows. `status` and the dry run give the same answer about an abort or a missing result.

- For a trial that still fits, also in a renamed phase, PhaseSweep reports the wait, waits before new launches and reads the result. The producing phase's trial timeout runs from the original launch, even when another phase will take the result. If the producing phase was removed, its saved timeout applies. Reaching it fails the trial. Ctrl-C or the run deadline interrupts the trial for a rerun. The phase budget starts after the wait.
- Before waiting for surviving trainers, PhaseSweep stops any whose input the current phases cannot use. A trainer from a removed phase can supply a matching draw in another search, even at a full target if it can replace a failed attempt from an earlier study. A seeded continuous search can use it when the plan matches the exact input, for example when you add its seed to a repeat group. For a partial grid or a seeded random search whose remaining draws are known, the run waits only when those draws reach the matching input.

When an earlier phase still has work, its next winner may change which of the surviving inputs a later phase can use. The run considers the parent selections that can still win and the remaining draws under each. This includes a trainer from a different phase that searched or fixed a value the later phase now inherits. A settled parent supplies its actual winner. See [recovery of surviving trainers](invariants.md#54-a-run-waits-for-a-killed-runs-trainers-before-recovery) for how this interacts with repeat groups.

After a hard kill, a stale trial stays `RUNNING` until recovery checks its process identity and confirms cleanup. Recovery preserves a recorded rejection or failure, verifies the evidence of a recorded score, or reads an exited trainer's output under its producing config. Restore missing or changed evidence before resuming, or use a [fresh experiment](#storage-and-locks) if it cannot be restored. Recovery does not infer success from a result file alone. When no ending is known, as after some reboots, the trial reruns. Settled measurements and failures appear with `recovered` on their trial lines. [Pending tracker evidence](#trial-execution-and-evidence) is polled once per recovery pass.

The trial's recorded cause distinguishes a run stopped by a signal (`stopped by SIGINT`) from one that died (`the run ended while this trial was running`). Before predicting launches, the dry run and status diagnostics project the recoverable trial states in the addressed study and its siblings. Status continues to display the recorded states. If a trainer in a configured phase finished with an unread result, the dry run refuses until a run reads it (exit 75 if a run is active). If the run would refuse regardless of the result, the dry run gives that refusal instead.

An interrupted trial reads `INTERRUPTED` in `status --trials` and `trials.csv`. It spends no `n_trials` slot and leaves the failure streak unchanged. Its rerun keeps the interrupted trial's parameters and gets a new trial number and attempt ID, linked by `rerun_of`. Interrupted trials rerun before new draws, oldest first, each rerun taking one trial of the remaining target. In a finite search, an interrupted retry of a failure waits until every configuration the target has room for was tried. After `n_trials` is lowered below the reruns owed, the run launches those that fit, and the rest stay queued, with their directories, until a raised `n_trials` reaches them; the dry run, the launch line and the `RERUN` lines count only the reruns that launch. A draw stopped before its trainer started, even after allocating a directory or while waiting for a GPU, gets an ordinary replacement. The reports omit the `RERUN` line and `rerun of` value, exclude it from rerun counts and end the stopped trial's `status --trials` reason with `never launched, replaced by trial N`. See [accepted partial results](#timeouts-cleanup-and-continuation) for when continuation fills unused slots.

Once cleanup is confirmed, a rerun can reuse `{trial_dir}`, `{trial_id}` and `{run_name}` from the most recent unfinished attempt under the same [tracked environment](#resolve-a-changed-study-or-trainer-environment). If no unfinished attempt matches the environment, a launch that can proceed starts in a fresh directory. Save checkpoints under `{trial_dir}` so the trainer can find and load them there. Keep a shared name such as `last.ckpt` for resuming. Save models you want to keep under an attempt-specific name such as `checkpoints/<PHASESWEEP_ATTEMPT_ID>/best.ckpt`, using the environment variable's value.

Captured logs, W&B and MLflow history and the code revision check include earlier launches in that directory across readings.

If the directory is missing, its symlink is unusable, or the MLflow run of an earlier attempt there no longer exists in the study's own store (after [`--new-store`](mlflow.md#replace-a-lost-tracking-store) gave up the store that held it), PhaseSweep warns and starts the same configuration at step 0 in a fresh directory. PhaseSweep leaves the old path and any symlink target alone. Mount a missing checkpoint volume before resuming if you want to continue from its checkpoint.

A failed trial's retry follows the same rules. If any trainer finished in that directory, even one from another phase that continued the checkpoint, the retry starts at step 0 in a fresh directory to preserve the finished result and checkpoint. Otherwise it continues with the logs of every attempt that trained there.

An in-place rerun that exits successfully can be scored from [a result an earlier attempt wrote](config.md#objective-evidence-constraints-and-gates), such as when the trainer detects its final checkpoint and exits. Its `reason:` line identifies the earlier result. See the [MLflow](mlflow.md#select-metrics-and-require-evidence) and [W&B](config.md#wb-evidence) evidence rules for tracker results. If a successful in-place rerun leaves nothing to score after the study has measured another trial, the trial is interrupted and reruns from step 0 in a fresh directory without earlier tracker history. If you stop that rerun and correct the settings instead, for example by removing a gate, the finished attempt is read again. Before the study has measured any, the settings may be what found nothing, so the trial fails, and corrected settings read it again. Once the study measures another trial, that failure no longer spends an `n_trials` slot or contributes to a failure streak. If an empty rerun tripped the failure limit during a parallel batch, the phase resumes when the batch ends if the streak falls below the limit. The trial reruns as an interrupted one would. `status --trials` and `trials.csv` show `INTERRUPTED` once the slot is released. That also holds when the first measurement comes from a [re-read](#correct-a-reading-setting) under corrected settings that still find nothing for this trial. Evidence that a re-read misses for any other trial fails that trial on the spot and trains nothing.

Reruns keep their source's [draw position](invariants.md#29-a-seeded-phase-draws-by-position-so-an-interruption-never-repeats-or-skips-a-draw), the slot a sampler would use in an uninterrupted run. A proposal that matches an earlier draw, including one kept after an edit, triggers another proposal with a different seed. A [finite search](config.md#search-spaces-and-samplers) takes the nearest remaining configuration after ten proposals. Grid and seeded random reproduce an uninterrupted run at any `n_jobs`. Seeded TPE and CMA-ES reproduce it at `n_jobs: 1` given the same trial values. Grid reproduces it with or without an explicit seed.

### Leaving a sweep unattended

A service manager can keep a persistent sweep going through a reboot, a killed runner or a tracker outage by rerunning the same command. For checkpoint setup, see [interrupted trials](#interrupted-trials-rerun).

The unit below restarts on retryable refusals or a signal death, such as SIGKILL from the kernel's out-of-memory killer. See [exit statuses](#following-a-run).

Save the following systemd user unit as `~/.config/systemd/user/phasesweep-sweep.service`.

```ini
[Unit]
Description=PhaseSweep sweep

[Service]
# If checkpoints require a mounted volume, uncomment and use its mount point.
# ExecStartPre=/usr/bin/mountpoint -q /mnt/checkpoints
WorkingDirectory=/path/to/trainer/repo
Environment=PATH=/path/to/env/bin:/usr/bin:/bin
# Add one Environment= line for each variable execution.inherit_env names.
ExecStart=/path/to/env/bin/phasesweep run /path/to/config.yaml
Restart=on-failure
RestartSec=300
RestartPreventExitStatus=1 2 70

[Install]
WantedBy=default.target
```

The unit restarts after status 75, the 143 of an external SIGTERM or a signal death. It stays stopped after exit 0 or `systemctl stop`. After statuses 1, 2 and 70, `systemctl --user status` reports a failure. `RestartSec=300` gives one retry every five minutes. `systemctl stop` sends SIGTERM to the trainer too, so the [interrupted trial](#interrupted-trials-rerun) reruns in its own directory. A user unit starts outside the login shell. Set the unit's `PATH` and each `execution.inherit_env` name to the [values the study recorded](#resolve-a-changed-study-or-trainer-environment).

```bash
loginctl enable-linger "$USER"
systemctl --user enable --now phasesweep-sweep.service
journalctl --user -u phasesweep-sweep.service -f
```

`enable-linger` keeps the user's service manager running without a login, so the unit starts at boot. Without lingering the service manager stops when the user's last session ends and stops the unit with it, so the sweep ends at the last logout; `loginctl show-user "$USER" --property=Linger` prints `Linger=yes` when lingering is on. `enable --now` links the unit, reloads the manager and starts it. The journal holds the console output. See [Following a run](#following-a-run) for the full log.

To wait longer for a tracker without restarting, raise [`mlflow.timeout_seconds`](mlflow.md#configure-the-source-experiment) or W&B's [`metric.extractor.timeout_seconds`](config.md#wb-evidence). Both keep the study. For repeated failures, read the error in the journal and follow the [tracker and worker-cache recovery steps](#trial-execution-and-evidence).

The [sweep guard](#storage-and-locks) returns 75, so two units using the default policy queue. The second restarts every `RestartSec` until the first finishes.

## Inspection commands

Use `validate`, `run --dry-run`, `status` and `show-winners` to inspect an experiment without launching work. Pass the same [`--set` assignments](config.md#run-time-overrides) you used for `run`. `status` and `show-winners` refuse a missing or empty study directory and name the path they checked.

### Validate and preview

`validate` checks the config and reads no recorded study. `run --dry-run` also compares the recorded trainer and search settings. Both reports give the objective and extractor settings, evaluation-point check, observations, environment, working directory, artifact root, storage and tracker. The phase table gives trial targets, samplers and seeds, parallelism, GPU policy and inheritance. Under each phase, a `searches KEY:` line says what every searched key ranges over: up to eight choices are listed and a longer list is counted, with its lowest and highest value when numeric, while an int or float range gives its bounds, `log scale` and step with the number of values, because the sampler picks the values at run time. Notes on repeats and grid order follow. Config warnings follow the table. A run prints the same config warnings once when it starts, after the banner and before the first progress line, and records them in `run.log`. Both use the [launch GPU checks](#gpu-isolation). The `validate` report puts GPU notes and warnings under the phase's table row. The dry run puts them under the phase's `plan` entry. Extractor declarations wrap between fields to preserve pattern whitespace.

A passing `validate` prints a copyable `phasesweep run CONFIG --dry-run` command. Printed commands stay on one line, and wrapping preserves whitespace inside backticked spans verbatim. A config path that starts with `-` gets a `./` prefix, and an argument with a newline or another control character uses the bash and zsh form `$'...'`, as in `$'--note=first\nsecond'`.

The dry run reports finished, remaining and [rerun](#interrupted-trials-rerun) counts from one read-only journal snapshot. When a higher target pays for grid retries, the preview assumes those retries produce results that later phases can use. A failed cell without a retry slot supplies no result. A phase with nothing left to launch or read supplies its winner to children, counting the kept results the run adds first. If re-reading or new trials could change an inherited value that selects a child's recorded study, the total leaves that child's launch count open. The `example commands` section names the unresolved keys and the parent that must publish, as in `(placeholders until 'architecture' selects model.name)`. Keys the child sets itself use their actual values.

A dry run's `plan` section gives each phase's verdict, such as `would launch 4 trials` or `nothing to run, 4 trials already finished`. A phase that would [take trials from another phase](#reuse-the-parents-result) says `would launch 1 trial and take 1 from depth`, `would launch 3 trials, 1 of them a rerun, and take 1 from depth` or, with nothing to launch, `would take 1 trial from depth and launch none`, and an `(N already finished)` clause counts the trials earlier runs finished, their takes included. The packaged starter's second phase reads `would launch 1 trial and take 1 from depth` even before `depth` has run.

When launch counts depend on unresolved parent selections or sampler draws, the plan gives a range such as `would launch 1 to 3 trials, depending on the values earlier phases draw or select`. When the phase's own scores can steer it to a saved input, the range says `depending on the values its sampler draws`. The sampler can revisit an earlier draw, even after a single choice moved into `trainer_config`, or pick a combination that only another phase has tried.

Below the verdict are the study name, notes and warnings. Each preview warning appears once, under its phase or with the plan's warnings. The `total` counts settled launches, reruns and takes, as in `would launch 3 trials across 2 phases and take 1 from depth`. It reports how many phases still have unresolved launch counts separately. Phases marked `skipped` by `--from-phase` stay out of the total. Both previews warn when another process holds the experiment lock, and the dry run adds that its counts can change until that process ends. When the lock probe fails, both warn that a launch would be refused. On refusal, both previews print warnings collected before the error. If the run would launch trials in earlier phases first, the dry run prints the plan of those phases, then the error, and exits with its status. Otherwise it prints no plan.

When `n_trials` leaves room for [retries](#retry-fixed-configurations-and-grids), the phase's plan gives the planned launches and a note says how many retries could follow, at most one per launch. If none were needed, a later plan counts what finished, such as `nothing to run, 3 trials already finished` for three measurements with `n_trials: 4`. When re-reads make the launch count conditional, the upper bound covers re-read outcomes and retries together. A rerun that exits 0 in its trial's directory with nothing to score spends no trial and [starts again in a fresh one](#interrupted-trials-rerun), a launch the plan does not count unless a re-read can cause it.

For readable, settled studies, the dry run applies the run's checks and messages before previewing phases:

- Publication access, integrity and retained phase-history boundaries, on every storage backend.
- Study direction and failure-policy state.
- [Abort recovery](#timeouts-cleanup-and-continuation), accepted partial results and a feasible winner on replay.

Several refused studies produce one combined refusal. Before phase previews, the dry run compares each reached study's config with the recorded one. For phases that would launch, it checks the [trainer's environment cohort, directory and program](config.md#trainer-contract) just as a run does before allocating trials. The cohort includes recorded `RUNNING` trials. An inheriting phase uses the study its known inherited values address. If a phase with recorded studies still has placeholder values, the preview gives a sample command and leaves launch checks to the run. The selected parent can determine which child study applies. If that study refuses the run, the ledger keeps the parent trials. Correct the refusal and run again to reuse them.

The dry run projects [kept attempts in other reading studies](#correct-a-reading-setting) under successful and failed re-reads. When the outcomes can change the launches, the range includes retries that mixed outcomes could leave. For example, if one trial passes a new gate and a borrowed result fails it, a raised target can still launch a retry. If the projections take different trials from other phases, the plan shows the trials it could take if every re-read scores and leaves them out of the total. When both projections refuse, the dry run exits 1. See [the launch-count invariant](invariants.md#53-a-dry-runs-launch-counts-hold-for-every-re-read-outcome) for how the plan combines projections. Both run modes check the trainer before reading when a launch is inevitable. A live run checks whether it can launch remaining work once the readings are known.

An unreadable ledger gives the same error and exit status as a run. See [interrupted trials](#interrupted-trials-rerun) for recovery of stale trials and unread results.

`validate` checks the trainer directory and a trial program written with a `/`. The dry run and launch also check a program found through `PATH`. See [trainer contract](config.md#trainer-contract) for how programs resolve and [continuation](#timeouts-cleanup-and-continuation) for which published ancestor results `--from-phase` requires. Inspection reads only current-format local experiments.

### Read status

`status CONFIG` prints trial counts and publication identity as YAML: `workdir`, [`ledger_path`](#inspect-the-ledger-with-optuna), `current_generation_id` (the generation the root `generation.yaml` names), `published_generation_id` (the validated publication, or `null`), `represented_generation_id` (the current generation, falling back to the publication), `is_published`, and `publication_integrity`, which is `ok`, `absent`, `failed` or `permission_denied`, with `publication_error` beside the last two.

Each phase entry starts with its `name`, then `trials` counts `COMPLETE`, `INFEASIBLE`, `FAIL`, `INTERRUPTED`, `RUNNING` and `WAITING`, listing only states that occur. `COMPLETE` counts feasible measured trials; infeasible measurements spend `n_trials` like failures. A failure that [no longer spends a slot](#interrupted-trials-rerun) counts as `INTERRUPTED`.

`generation_trials` counts attempts allocated in the represented generation, including those stopped before launch. Each counts in the study that allocated it. The cumulative counts describe the addressed study, including values it re-read.

Each phase also gives `n_trials` (its [effective target](#retry-fixed-configurations-and-grids)), `trial_data_available` (whether the ledger supplied its trial data), `published_study_unavailable` (whether its [published study has missing trials](#journal-access-and-host-locks)), `interrupted_reruns` (finished reruns of interrupted trials that launched), `interrupted_reruns_earlier_attempt` (those scored from an earlier attempt's result), `taken_trials` (reused results counted in `trials` only, present when the phase took any) and `winner` (the chosen winner path or `null`).

`winner_generation_id` identifies the generation holding the selected winner record, which can be newer than the measurement, `winner_is_published` says whether it belongs to the validated publication, and `winner_config_matches_current` reports semantic agreement with the loaded config (`null` when unknown). These labels belong to each phase: a later unfinished generation can contribute a new winner for one phase while another retains its published winner. Top-level `is_published` describes the represented generation, rather than every chosen winner's source.

Both status formats use the parent winners the current config can replay to select a child's trial rows and continuation diagnostics. The [continuation checks](#resolve-a-changed-study-or-trainer-environment) use the recorded trainer directory when `execution.cwd` is unset. For each parent still choosing a value the child inherits, status uses its last recorded value and says that the next run selects that parent's winner again, unless the child's notice is about a re-read.

A refusal applies only once those inherited values are known. A phase whose recorded abort or failure streak would refuse a run, or that reached its target without a winner, gets a comment before the YAML, whether or not a run is active: the text `run` prints, with a `# fix:` line where that refusal has one. An abort that follows from a trial still recorded `RUNNING`, because its trainer failed after the run was killed, is shown too, unless a trainer still running or an unread result can undo it. The next run records that trial's failure and stops with the same text.

While another process holds the experiment lock, status prints one `# Another phasesweep process is using experiment` comment instead of any notice about the next run, such as a pending parent winner or re-read. A winner the experiment has not published yet reads `winner_is_published: false`.

Invalid failure-policy state gets its own diagnosis beside other phases' comments. All of these stay comments, so the output remains one YAML document with the trial counts and publication verdict.

Trials recorded RUNNING while no PhaseSweep operation holds the experiment lock were left by a run that stopped before recording them: one killed without cleanup, or one that ended before scoring a finished trial because its tracker gave no answer or a deadline cut the read. Both status formats count unsettled trials across every reading study of each configured phase, its former name included, even when the current metric addresses an empty study. They first print one comment for them, which says that the next run [waits for a supervised trainer](#interrupted-trials-rerun) and reruns only a trial that left no result, or that it stops the trainer because its supervisor died or the config cannot use its result. The dry run says the same under each phase, and names a phase the config no longer has. Both formats omit this comment while a run is active or the lock cannot be probed. The trial data and publication verdict remain readable when the probe fails. Each call probes the lock at most once.

An MLflow experiment adds its pending and delivered [upload counts](mlflow.md#pending-uploads).

`status CONFIG --trials` prints human-readable trial tables, one per phase. For machine-readable rows, use `trials.csv`.

- **Generation.** `published generation ID` or `unpublished generation ID` identifies the generation behind the winner marks. If the producing config has drifted, the line adds `(does not match the current config)`. A marked row can therefore be `INFEASIBLE` under edited bounds. When generations differ by phase, each heading gets a `winner from published generation ID` line. Finished phases can have marked winners while later phases are still running, before the generation publishes.
- **Progress.** The heading, such as `depth: 2 of 2 trials, eval_loss (lower is better)`, gives spent trials, the target the engine completes the phase at (status YAML's `n_trials`), the configured metric label and its ranking direction. When `n_trials` is below the spent trials and does not cover the search, it reads `depth: 5 trials (n_trials=2)`. Waiting and running trials, and interrupted trials no rerun has replaced yet, follow in parentheses, as in `lr: 1 of 6 trials (1 running, 1 interrupted), eval_loss (lower is better)`. A phase that took trials from another phase opens the parentheses with them, as in `learning_rate: 2 of 2 trials (1 taken from depth), eval_loss (lower is better)`. Changing `metric.name` relabels the values. Changing `metric.goal` can require a [re-read](#correct-a-reading-setting), which a notice under the heading announces.
- **Diagnostics.** The table puts the run refusals and failure-policy diagnoses described above under each heading and keeps the rows.
- **Columns and order.** The leading `winner` marks belong to the winner's selecting study and include every member of a winning repeat group. Parameter columns follow config order with the repeat key last and then extra recorded parameters. Rows sort by their values in each column from left to right, using categorical choice order with unlisted values after listed ones. Missing values appear as `-` and sort last. Trial numbers break ties. The [repeat group](#repeat-groups), [observed values](config.md#report-only-observations), [rerun](#interrupted-trials-rerun), [taken from](#reuse-the-parents-result) and [code](#trainer-code-state) columns appear when applicable.
- **Outcomes and directories.** The table displays Optuna trial states, with `INFEASIBLE` for a measurement outside current bounds and `INTERRUPTED` for an interruption. Reasons appear below their rows as `reason:`. The `code` column labels each state `c1`, `c2` and so on, in order of its first trial, with `-` for a trial that recorded none; under the rows, `code c1: commit ID` names each label's short commit, and a state with uncommitted changes gives its patch path on the next line. Under those, each winning member's directory appears as `winner trial N directory:` relative to the working directory, else under `~`, else in full. Long paths get an unwrapped line of their own. A [repeat group summary](#repeat-groups) follows the rows under the same marks, parameters and sort.
- **Time and precision.** `time` uses the recorded trainer duration through root exit or cancellation, excluding helper cleanup. It shows `-` when no duration was recorded. The table uses six significant digits for measurements, four for float params (full notation from 10000), and one decimal place with `s` for time under a minute, then `2m05s` or `1h02m05s`. `trials.csv` and `winner.yaml` keep the exact measurements.

Tables keep their natural width and [prose follows the report width](#environment-variables). On a terminal the winner row is bold with a green `winner` marker. Redirection disables styling. With `storage: null`, each phase heading says there is no ledger and points to its last `trials.csv` once written. Both status formats print the available trial data before reporting a corrupt or unreadable publication and exiting with an error. Check the exit status as well as the output when scripting a status read. For plots and the dashboard, see [Inspect the ledger with Optuna](#inspect-the-ledger-with-optuna).

### Read winners

`show-winners CONFIG` reads each phase's usable winner from the current generation, falling back to its validated published winner when that generation has none. It does not search older unpublished generations. A `# winner generation:` line says which generation holds a winner, and whether it is published, only when that generation or the one that trained the winning trial differs from the generation shown. Both published and unpublished results keep their producing metric, phase plan, annotations and, with `override_format: argparse`, `trainer_config` base; a comment marks a generation or phase that no longer matches the current config. Config-agreement labels compare the producing phase plan with the corresponding prefix of the loaded configuration: appended pending phases preserve agreement, while changes to producing phases or metric semantics do not. With `execution.cwd` unset, the labels from `show-winners` and `status` judge the trainer directory the generation recorded, so a read from another directory still matches; `run` and `run --dry-run` compare the directory they start in, where the trainer would run.

Each phase prints its comment, objective, params, effective overrides, completion flags, observations, repeat spread and confound summary, or `(no winner yet)`. A winner whose trial recorded its code state adds `# winner code:` with the full commit its trial launched under, from the trial's own [code state](#trainer-code-state), so a winner carried from an earlier generation shows the code that produced it. Uncommitted changes add the path of their patch. When the ledger cannot supply the trial, as with `storage: null`, the command uses the winner's `code_revision` check if it identifies exactly one state for that trial. The line is omitted if the check is `n/a` or lists multiple states for the trial, as can happen after an in-place rerun under changed code.

`tie_groups` lists repeat configurations within the [noise band](#confound-verdicts) with their params, gap, pooled standard error of the difference and threshold. For `reduce: median`, it lists exact ties at gap 0 with a null standard error and threshold. A null `tie_groups` means the retained trial details are unavailable. `cost_advisory_status` distinguishes `not_configured`, `unavailable`, `no_cheaper_configuration` and `available`. See [search advisories](#a-winner-at-the-edge-of-the-search) for `edge_advisory`, `edge_advisory_status` and `inherited_advisory`.

`show-winners` and the winner lines of `run` print floats with enough precision to copy them into a YAML config without changing their values or types. Retained records, `trials.csv`, `winner.yaml` and MCP numeric results keep their stored values. See [repeat groups](#repeat-groups) for choosing a member checkpoint. The `# full record:` path contains the retained evidence. A single-trial winner also prints its winning `trial_dir` beside that line; repeat winners list each member's directory. A winner [taken from another phase](#reuse-the-parents-result) names the original training directory there. With persistent storage, `status --trials` also shows winner directories for the study it lists.

A corrupt or inaccessible publication makes the command fail without printing winners. Producing snapshots must match the SHA-256 in their generation's `reproducibility.json`; missing, unreadable, invalid or mismatched evidence refuses inspection and recovery and names the file.

For the packaged starter, the learning-rate winner contains this result (abridged; trial numbers depend on grid order):

```yaml
trial_number: 1
metric:
  eval_loss: 0.3
params:
  optimizer.lr: 0.0003
effective_overrides:
  model.n_layers: 8
  optimizer.lr: 0.0003
```

See [phase composition](config.md#phase-composition) for how inherited and fixed values join the sampled params in `effective_overrides`.

You can run `status` and `show-winners` during a sweep. See [storage and locks](#storage-and-locks) for the brief idle probe used by `status`.

See [MCP results](mcp.md#reading-status-responses) for inspection of detached runs by run ID.
