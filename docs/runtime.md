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
      stdout.log
      stderr.log
      wandb-worker.stderr.log   # or mlflow-worker.stderr.log: a failed tracker worker's stderr
      retained-evidence-v2/     # copies of measured files that prune deletes or a rerun overwrites
```

A trial directory holds what the trainer writes and the trial's input. PhaseSweep keeps its process records beside it, so a trainer that clears its output directory leaves the identity recovery depends on intact. In `trials.csv`, `user_attr:phasesweep_trial_dir` identifies the trainer's directory and `attempt_dir` identifies PhaseSweep's records for that attempt.

`last_successful_generation.yaml` points to the immutable generation that represents the latest successful result. Its `generation_id` locates `generations/<generation-id>/summary.yaml` and `generations/<generation-id>/phases/<phase>/winner.yaml`. The summary lists each phase winner's `name`, `metric` and `effective_overrides`, plus the recorded top-level `trainer_config` under `override_format: argparse` ([trainer inputs](config.md#trainer-inputs)); the full record of each winner, its `observed`, `repeats` and `confound` blocks included, is its `winner.yaml`. Its `trial_dir`, and each repeat member's, names the trial directory as `<phase>/trial_00000__<attempt-id>`, relative to the experiment directory. Use the [inspection commands](#inspection-commands) to read published or unfinished results.

The root `generation.yaml` names the current [generation](#timeouts-cleanup-and-continuation) and its `state`: `running`, `published`, `failed` or `publication_failed`. A failed invocation does not replace the last-success pointer. Each generation embeds its carried winners, so reading those records does not require the older generations they cite. Selection and resume verify retained trial evidence.

`trials.csv` contains the rows of the phase study that last refreshed it, with sampled parameters, [`observe`](config.md#report-only-observations) readings in `user_attr:observed:<name>` and in `user_attr:phasesweep_rerun_of` the trial whose slot each row took, including one stopped before launch. It uses the [trial state labels](#inspection-commands) and adds `repeat_group` for [repeats](#repeat-groups). A phase that [took a parent's measurement](#reuse-the-parents-result) also gets `taken_from`, which names the original training trial, such as `depth trial 0`, and is empty for the rest. A run rewrites it whenever a trial starts or finishes, so a running trial shows as `RUNNING`, and again at phase exit and after reconciling interrupted work, including during continuation or confirmed [MCP recovery](mcp.md#run-state-and-recovery). If recovery settles a study for a removed phase, that study supplies its table.

A winner's `completion` block counts `COMPLETE`, `INFEASIBLE` and `FAIL` in `finished_trials`. Its `measured_trials` counts `COMPLETE` and `INFEASIBLE`, so editing a bound leaves that count unchanged.

`config.snapshot.yaml` holds the executed configuration, including defaults and the resolved invocation context. The shareable `reproducibility.json` records the generation's identity, config fingerprints and `provenance`; the trainer code is recorded per trial ([trainer code state](#trainer-code-state)), since one generation can launch trials under several. Its `visible_params_at_launch` records an MCP generation's parameter-visibility policy, independently of MCP state, and is `null` for an invocation without an MCP policy. See [Read winners](#read-winners) for how `show-winners` displays these records.

The generated `trainer_config.yaml` or `overrides.json` holds the trainer base with the effective overrides applied. For these file formats, `overrides_resolved.json` is an overrides-only audit record. For argparse and Hydra, it is the actual flattened input, merging the trainer base with effective overrides before command placeholders expand. Winner observations are empty when none were recorded; `repeats` is `null` outside a repeats phase.

MLflow stores each native attempt's run binding and creation intent under `tracking/<generation-id>/attempts/<attempt-id>/`. Its [delivery and recovery records](mlflow.md#result-delivery-and-recovery) live under `tracking/<generation-id>/delivery/` and `tracking/<generation-id>/cleanup-receipts/`.

W&B readers and MLflow workers remove their temporary directories after each operation. See [environment variables](#environment-variables) for the worker scratch location. A worker that fails before its deadline keeps its stderr as `wandb-worker.stderr.log` or `mlflow-worker.stderr.log` in the attempt's records directory, or, for a re-read or an MLflow operation outside a trial, in `tracking/<generation-id>/operations/<operation-id>/`; look there after a tracker failure.

### Trainer code state

After acquiring any required GPU lease, each trial records the code state of the git work tree that contains the trainer's working directory just before launch. It records the commit, a SHA-256 digest of that commit's file listing, and a SHA-256 digest of `git diff` against the commit, which covers uncommitted changes to tracked files, staged or not (`null` for a clean tree). Untracked files are not in the state. Both digests leave out the sweep config identified by the CLI, the catalog or the Python API's `config_file` argument, so a commit or an edit that only touches that config is the same code. The state is stored on the trial in the study ledger, so `trials.csv` shows it as `user_attr:phasesweep_code_state`. Each distinct diff is saved once, owner-only, as `code/<digest>.patch`. A patch holds whatever the edited files hold; it stays on this machine, is never sent to a tracker or an MCP client, and can be deleted without affecting any result. PhaseSweep uses the controller's `PATH` to run `git rev-parse`, `git diff` and `git ls-files` in that work tree at every launch. Parallel launches compute their diffs independently and share one `git ls-tree` digest per commit within a run. Outside a work tree, in one without a commit yet, when git fails, or when that `PATH` has no `git`, no state is recorded or compared; a run that can record no state after an earlier trial of the study recorded one warns once on stderr with the cause. `validate` and `run --dry-run` name the work tree and the patch directory, or say why no state is recorded.

A trial's score can join what several attempts of it printed or logged: `min`, `max` and `first` of a `log_regex` on a captured stream, `min` and `max` in MLflow, and W&B's `merge_attempts`. Attempts are joined only when they ran the same code as the newest one that measured the value, so a loss printed before the trainer was corrected never competes with the corrected one's. They ran the same code when their code states agree, or neither has one, and so do their digests of the trainer's files. Every launch records that digest, as `phasesweep_trainer_files`, inside a git work tree or not. It covers the paths, sizes and modification times of the files `trial_command` names and, in a work tree, of the untracked Python files that git does not ignore. An edit to any other file goes unnoticed: outside git that is every module the command does not name, `python -m` included, and in git an installed package.

A trial that launches under a different code state from the latest earlier trial of its study warns on stderr at that moment, naming the two commits or the two patches. Identical code is silent however often a run is repeated, a dirty tree included. A changed state never refuses a run: [continuation](#timeouts-cleanup-and-continuation) allows it. The [`code_revision` check](#confound-verdicts) reports which ranked trials ran under which state in the run summary and `show-winners`. When a phase's trials ran under more than one state, `status` lists them above its YAML and [`status --trials`](#read-status) labels each trial's state in a `code` column. `show-winners` names each winning trial's own state, for a repeat group its last member's, while `status --trials` labels every member.

### Pruning trial directories

A run keeps every trial directory and its attempt records. Budget disk space for both and set the trainer's own checkpoint retention, for example to keep the last or best checkpoint. See [in-place reruns](#interrupted-trials-rerun) for protecting checkpoints you want to keep.

Run `phasesweep prune CONFIG` with the run's `--set` overrides to preview directory sizes and retention reasons. Add `--confirm` to delete only the rows marked `delete`. Stop a [service unit](#leaving-a-sweep-unattended) before pruning and restart it afterwards. Keep the rest of the experiment directory intact for result reads and reruns.

![The winner's folder and that of a stopped trial that still has to finish are kept. Folders of finished trials that did not win are deleted, but their scores, logs and the files their metric and JSON gates read stay.](images/prune-directories.svg)

Each row names a directory by its `trial_NNNNN` prefix. If a rerun scored in another trial's directory, the delete row gives the rerun's trial number and state from `status --trials`. The report prints full paths on delete rows and on keep rows with ambiguous prefixes. Retained copies and hard links can reduce the space reclaimed.

Confirmation takes the experiment lock and exits 75 if a run holds it. Preview applies the same [copy restrictions](#copies-and-backups).

Prune keeps a directory while any study still needs it:

- **Winners,** saved and current, and the members of incomplete repeat groups.
- **Trials outside the bounds, in every phase, while the bounds may be withholding a phase's winner,** at its target or stopped by its failure limit. The bounds are the experiment's, so a corrected one judges the trials of its parents again too. Once every phase has a winner they are deleted like other losers, except in a repeat group that still lacks a result.
- **Work that could resume,** such as an interrupted trial or a failed one that no current score replaces.
- **A parent's trial that a child phase reuses,** while the child selects it. The keep row gives the parent's own reason when it has one, such as `current winner`, and otherwise starts with `for phase <child>:`.
- **Every trial of a phase you omit from the config,** including directories it took from a parent before an interruption. Include the phase when pruning so that PhaseSweep can tell which it can release.
- **What kept links and artifact gates reach.** [Links and artifact gates](invariants.md#37-a-finished-trials-value-outlives-its-directory) can protect more directories even if the reading never published. Prune also checks the links inside a trial directory that moved behind a symlink.

Symlinks and directories missing from the ledger stay in place. An unreadable directory or winner record blocks pruning. If an interruption leaves directories under `<phase>/.pruning/`, run `prune --confirm` again to finish removing them.

For the requested reading, prune ranks trials under the current bounds and `repeats.reduce`. For other readings it checks each saved combination of bounds and reducer under that reading's goal. If only the goal differs, it also ranks those scores under the current config.

If an interrupted re-read has no config snapshot covering its accepted target, prune keeps the candidates until you finish that reading or prune with its config.

**When to run before pruning.** Both preview and confirmation can refuse until a run settles which directories it needs.

- A changed reader, gate or `metric.goal`, or an earlier phase you [inserted, removed or replaced](#run-in-stages) without changing the trainer's input, moves the finished trials to a new study, and which of them wins depends on where the run [places them](#correct-a-reading-setting). The run trains none of them again, unless you start it from a shell where a [tracked variable](#resolve-a-changed-study-or-trainer-environment) differs, so prune waits from every shell.
- A trainer finished but its result still needs to be read. For other `RUNNING` trials left by a stopped run, prune uses the same recovery prediction as the dry run.
- A parent's next winner determines a child's study, and another of the child's studies holds finished trials or the child would reuse some.

Run the config and retry pruning. If that run would mix [tracked environments](#resolve-a-changed-study-or-trainer-environment), the run refuses and names the conflict to resolve first. If a run already holds the lock, the preview exits 75; retry it once the run has recorded the pending result or ended.

**If you are short of disk space,** you don't have to finish that run before pruning. It normally places the finished trials before it starts a new one, so press Ctrl-C when the first new trial starts, prune, and run the config again to continue. Prune still refuses if that trial belongs to a phase whose winner decides a later phase's study. Leave the later phase out of the config for the prune, which then keeps every directory of that phase, and put it back afterwards. If you also added search values, a new trial can come before some of the finished ones, and prune keeps refusing until that trial finishes.

A pruned trial keeps its recorded score, rank and attempt records. A [re-read](#correct-a-reading-setting) can use the following evidence.

- Captured `stdout.log` and `stderr.log` remain available to readers and gates.
- Prune retains the files that the metric, constraints, observations and JSON gates of the current config and of every saved reading read, and the files completed JSON gates checked. This includes files read only by another reading of the same attempt, even if the file changed before pruning. When several attempts trained in one directory, each measured attempt keeps the files that are still its own: those the next launch there left as that launch recorded them. If a later launch rewrote a file and the earlier attempt has no retained copy, a re-read cannot extract a value from that file for the earlier attempt. Presence, size and digest gates on those paths check the retained bytes, even for new or changed gates. A metric or constraint moved to a file no earlier reading read has no copy, so it fails each pruned trial with that reason; a constraint read from a JSON envelope at its own path counts too, while the objective's envelope is always kept. An observation never fails a trial: a re-read that cannot find its file records no value for it. Both the dry run and the re-read report how many trials that is and name the file.
- A directory size gate or a file gate without a retained copy needs a verdict for that exact gate on the same attempt. This includes a JSON gate that passed even when another gate failed the trial. The original verdict takes precedence. If there is none, a pass from another reading counts. For example, a checkpoint verified after training still counts when you prune and then change the metric. The same verdict stands once a later launch reused the directory. A different directory gate needs its own evidence. Both the dry run and the re-read report how many pruned trials lack it.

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
> `command.txt` and `run.log` expose the trainer command even when the config snapshot is private. Keep outputs, ledgers and MCP state out of commits. PhaseSweep writes a `.gitignore` containing `*` and a `.ignore` that permits ripgrep searches into the experiment directory when it creates the directory or a run claims it, leaving existing files in place. A launch refused because an existing directory holds files that are not this experiment's writes neither, so they stay visible to Git.

## Following a run

`phasesweep run` reports on stderr and leaves stdout empty. The banner identifies the config, phases, storage, tracker, workdir and log. Progress and warnings carry timestamps and phase names. A phase warning kept in `run.log` also carries that name, as in `[lr] ...`. The closing summary lists trial counts, winners, the files the run wrote, each as a whole path on its own line, and the next inspection command. When `run.log` exists, the report ends with its path even after a failure or interruption. Long paths print unbroken on their own line.

`run.log` holds every progress line, warning, error and diagnostic message with its timestamp and logger name, including what the console leaves out, such as the trainer command of each trial and GPU and storage notes. Optuna logs only errors, and only on the console. `run --verbose` records PhaseSweep's debug messages and the traceback of a failure in `run.log` and leaves the console as it is.

`run --dry-run` and `validate` each print one [plan report](#validate-and-preview) on stdout, so a pipe or redirect captures it. Refusals and other diagnostics stay on stderr. Neither includes the live run's timestamps or closing summary.

A shutdown signal prints one line naming it and what it stops, before the resume hint: `Interrupted (SIGINT): stopping 1 trial and waiting for it to exit.` while a trainer runs, or `Interrupted (SIGINT): no trial of this run is running.` when it lands between trials or during a [wait for an earlier run's trainer](#interrupted-trials-rerun), with any worker still running named after a semicolon, as in `Interrupted (SIGINT): no trial is running; stopping 1 MLflow request.`; the cleanup that follows is confirmed in `run.log` and prints an error on the console only when it is uncertain.

A phase that stops on `max_consecutive_failures` appears once, as the error that ends the run, after the trial line that triggered it: `phasesweep: Phase 'p' stopped after 3 of 6 trials: 3 consecutive trials failed or were outside the bounds (max_consecutive_failures=3). phases[p].n_trials=9 runs every missing result.` A failure the console already states in a trial's `reason:`, such as a missing objective file, is logged at INFO beside it and so stays out of the console.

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

Finished in 3.0s: 2 phases, 4 trials (1 taken from a parent's winner), 0 from a previous run

  depth          2 complete
                 winner  trial 0  eval_loss 0.413822  model.n_layers=8
                 runs/phasesweep_starter/depth/trial_00000__427a82a35fa741e9b821d63c678fb30e
  learning_rate  2 complete, 1 of them taken from a parent's winner
                 winner  trial 1  eval_loss 0.3  optimizer.lr=0.0003
                 runs/phasesweep_starter/learning_rate/trial_00001__1a74729fd30f4851ae3ac2cc9ab4ae74

Written
  runs/phasesweep_starter/generations/43ddc73d84534e679d13d41e93834d02/summary.yaml
  runs/phasesweep_starter/depth/trials.csv
  runs/phasesweep_starter/learning_rate/trials.csv

Next: phasesweep status starter.yaml --trials
log: /home/you/project/runs/phasesweep_starter/run.log
```

The summary counts finished trials including those from previous runs and shows interruptions awaiting reruns separately. A trial a phase [took from a parent's winner](#reuse-the-parents-result) counts like any other, and the headline and the phase's line say how many, as in `4 trials (1 taken from a parent's winner)` and `2 complete, 1 of them taken from a parent's winner`, or `2 complete, 1 failed, 1 of the 3 taken from a parent's winner` beside other counts; a take is never counted as from a previous run. Each winner line is followed by its trial directory or, for a repeat group, every member's directory. Skipped phases omit those paths.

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

The phase start line counts the trials still to run, the parallelism, the trials already finished and the reruns it schedules, the last two only when nonzero. Its trial count includes [reruns](#interrupted-trials-rerun). A phase that takes trials from a parent's winner adds `N taken from PHASE` after the parallelism, as in `1 trial to run, 1 at a time, 1 taken from depth`; the count of trials to run is launches only, and the finished count leaves the takes out. A phase with nothing left says `nothing to run, 1 trial already finished, 1 taken from depth`, leaving out the part that counts nothing. Each rerun the run schedules gets a `RERUN` line naming the trial it reruns and the first line of that trial's cause, and the rerun's trial line ends with `rerun of N`; a rerun an earlier run queued but never started counts in the phase start line without a new `RERUN` line. The trial taking the slot of one [stopped before launch](#interrupted-trials-rerun) is no rerun and gets neither.

A trial prints a `RUNNING` line as it launches its trainer, once it holds its GPU lease, so a trial still queued for a device prints nothing yet. The trainer process exists an instant after the line: a signal that lands in between reports `no trial is running`, the trial reads `never launched`, and the next run replaces it. The line names the devices the trainer sees as `gpu <ids>`, left out when the phase leases none, and the sampled configuration; a rerun that [continues an interrupted trial in its directory](#interrupted-trials-rerun) adds `in trial N's directory`, where N is the trial that opened the directory and that it is named after, however many reruns came between. Whether training continues from a checkpoint there or starts over is the trainer's doing.

A trial line gives the trial number, state, objective when available, elapsed time, progress as `N/M` and the sampled parameters. Elapsed time uses the recorded trainer duration, which excludes the GPU queue, helper cleanup and post-trainer evidence extraction. If a live trial has no recorded trainer duration, its line can use the ledger's elapsed trial time instead. The numerator `N` counts finished trials at that outcome, including measurements taken from parents and excluding interruptions. Parallel trials can print out of completion order. The denominator `M` is the [effective target](#retry-fixed-configurations-and-grids) at the time of reporting, which can change for seeded random repeats. A repeat value appears separately as `repeat <key>=<value>`. The winner line identifies a repeat group's reducer and spread and identifies an [accepted partial result](#timeouts-cleanup-and-continuation) by its counts and timeout scope. A trial [taken from a parent's winner](#reuse-the-parents-result) gets a trial line and no `RUNNING` line. The line omits the duration and ends with the trial that trained it, for example `taken from depth trial 0`.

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

A closed pipe or terminal discards further output without changing the outcome. Other output write errors, such as a full disk when redirecting a dry run, report the OS error and exit 1. For automatic restarts, see [leaving a sweep unattended](#leaving-a-sweep-unattended). [`mcp call`](mcp.md#calling-a-tool-from-a-shell) uses its own exit statuses.

## Repeat groups

A phase with [`repeats`](config.md#repeats) ranks complete, feasible groups. Exact ties go to the group with the lowest member [draw position](#interrupted-trials-rerun). The highest member trial number names the group and becomes the winner's `trial_number`. See [invariant 27](invariants.md#27-a-repeat-group-is-fixed-once-complete-and-its-last-member-names-it) for group identity across interruptions and top-ups.

The winner's scalar fields (`trial_number`, `generation_id`, `attempt_id`, `objective_provenance`, `trainer_input`, `constraints`) describe that last member. `metric` is the reduced value, so there is no single winning seed or checkpoint. `show-winners` prints the reducer, spread, repeat key and `repeats.members`, including each member's repeat value, trial number and `trial_dir`. Choose a checkpoint explicitly from those members; the linked full record retains their evidence.

In the full record, `params` and `effective_overrides` omit the repeat key. `repeats` contains `key`, `reduce`, `spread` (`n`, `mean`, sample `sd`, `min`, `max`) and `members`: each member's trial number, repeat value, metric, generation and attempt IDs, trial directory, objective provenance, trainer input, constraints and observations. Publication validates these against the members and config snapshot; selection and resume verify every member's trial evidence. In `trials.csv`, `repeat_group` is the highest trial number belonging to that configuration so far and can change as members arrive; the `group` column of the `status --trials` member table shows the same number. `status --trials` follows the member table with each group's params, measured/expected count, reducer, eligible aggregate, mean, sample `sd`, range, eligibility and a `winner` mark for the represented winner. Statistics include infeasible measurements, but exclude failed, missing, interrupted and replaced attempts. A partial or ineligible group has no ranked aggregate, and fewer than two measurements have no `sd`. Eligibility uses the current config's bounds; the winner mark identifies the generation named in the header.

The group table also reports each observation's mean as `observed:<name>` and its contributor count as `observed_n:<name>`. Each name counts only completed current members that recorded a finite value for it. For example, two held-out readings in a three-member group have `observed_n:heldout = 2`; the group's objective count remains three. Missing observations do not become zero-valued measurements.

A failed member spends its draw, and an allowed [retry](#retry-fixed-configurations-and-grids) takes its place in the group. An `INFEASIBLE` member closes that draw and keeps the group out of the ranking under the current bounds. Interrupted members rerun, and an accepted timeout ranks only complete groups. A phase without a complete group has no winner, and its error says how many trials inside the bounds each group needs.

## Confound verdicts

![Four checks on every winner. evaluation_point flags trials scored at a different training step. survivorship flags settings that only crashed or failed a gate. tie flags equal scores or a lead smaller than repeat runs vary. code_revision flags trials that ran under different code.](images/confound-checks.svg)

Each phase's `winner.yaml` freezes its `confound` verdicts at selection. They are advisory and have no YAML switches or threshold settings. In a repeats phase, checks compare groups and `ranked_groups` lists their member trial numbers. See [invariant 26](invariants.md#26-a-confound-verdict-never-joins-a-fingerprint-or-gets-read-as-clean) for publication, top-ups and inheritance.

The block runs four checks, each `ok` (checked, nothing found), `heterogeneous` (checked, found a potential confound, with evidence), or `n/a` (could not be checked - never treat this as clean):

- `evaluation_point` checks whether the ranked objectives share a training-progress position. Positions within 1% of the highest count as the same point. The record keeps the exact positions. See [training-length comparison](config.md#training-length-comparison) for axes and MLflow selectors and [W&B evidence](config.md#wb-evidence) for aggregate positions. The verdict is `n/a` with only one ranked trial, different axes, an absent position or unreadable provenance. Extractors without a progress position include `json`, `log_regex` and MLflow's `min` and `max`.
- `survivorship` checks whether any tried configuration has no result. It counts each configuration or repeat group once as `ranked`, `infeasible` or `failed`. Measurements outside constraints or metric bounds count as `infeasible`. A configuration with no ranked or infeasible result counts as `failed`, and flags the check, once one of its draws ended only in failed attempts, including gate and extraction failures, with no rerun pending; in a repeats phase one such member is enough. A retried configuration counts by its latest result, and an interrupted trial through its rerun. `failed_trials` lists the latest failed attempt of each failed configuration. The warning names up to five configurations by trial number and params and counts the rest. Fix the cause and follow the [retry rules](#retry-fixed-configurations-and-grids). The `incomplete` winner reports work left by an [accepted timeout](#timeouts-cleanup-and-continuation). This check always runs.
- `tie` checks whether draw order or run-to-run noise could have decided the winner. It flags an exact tie between different configurations, which the lowest [draw position](#interrupted-trials-rerun) wins: the lowest trial number, unless the phase holds reruns. With `repeats` it also flags a lead within the noise, as described after this list. Without, `ok` only means that no other configuration scored exactly the same; it says nothing about the margin. The verdict is `n/a` with only one ranked configuration or group.
- `code_revision`: whether the ranked trials ran under different trainer code. At launch each trial tries to record its [code state](#trainer-code-state). For an `ok` or `heterogeneous` verdict, `states` in `winner.yaml` lists each distinct state by commit and digests alongside the ranked trials that ran under it. Two states are the same code when their file and diff digests match, so commits that differ only in the sweep config, and identical uncommitted changes across reruns, are one state. Earlier launches in a ranked rerun's directory contribute their states, including launches in sibling reading studies. They identify possible checkpoint ancestry. PhaseSweep cannot confirm whether the trainer loaded any particular checkpoint. In a repeats phase the comparison covers every member of every ranked group. With only one ranked trial or no recorded states, the check is `n/a`. More than one distinct recorded state gives `heterogeneous` even if some launches lack a record. With one state, if any ranked trial recorded no state at its own launch, the verdict is `n/a` and the reason in `winner.yaml` names the trials missing a record. A missing record from an earlier attempt does not affect the verdict. The warning names each state by its short commit and diff digest with its trials. A top-up under changed code stays allowed; whether the difference can move the objective is the reader's call.

**Noise with `repeats`.** `tied_trials` names the groups whose reduced value equals the winner's. `within_noise` (`confound.checks.tie.detail.within_noise` in `winner.yaml`) names those whose mean differs from the winner's by at most `t * pooled_sd * sqrt(1/n_winner + 1/n_other)`, exact ties included. Either list flags the check. Groups are named by their last member, and a group with the winner's params is skipped. Without `repeats`, `within_noise`, `pooled_sd` and `df` are `null`.

- `pooled_sd` is the run-to-run standard deviation pooled over every ranked configuration, each one's sample variance weighted by its `n - 1`, and `df` is the sum of those weights. It assumes about the same noise at each configuration; [Noisy objectives and small budgets](config.md#noisy-objectives-and-small-budgets) says what goes wrong when that fails and what extra seeds cost.
- `t` is the two-sided 5% Student-t value at `df` (4.30 at 2, 2.78 at 4, 2.04 at 30; past 30, `z + (z**3 + z) / (4 * df)` with `z = 1.959964`, within 0.15% of `t` and falling toward `z`), so the threshold can be recomputed from the record.
- With `reduce: median` no band is judged, because a median's spread at a few seeds is unknown. The three noise fields are `null`, an exact tie still flags the check, and the check is otherwise `n/a`.

Fresh selection logs one `WARNING` per phase: a sentence for each flagged check, led by its name, stating what it found. The run's closing summary names the flagged checks under the winner again, with the `show-winners` command, config path and `--set` overrides included, on a `details:` line. For `evaluation_point` the warning gives the winner's position and up to five ranked trials outside the tolerance, and counts the rest. The ordinary causes are a search space that sets training length, a trainer that stops early, and one that reports its best checkpoint.

For repeat groups within noise the warning gives the threshold, the pooled sd behind it with the number of configurations it pooled and `df`, and the gaps of up to five groups, where a gap of 0 is an exact tie; `show-winners` lists the groups' params in `tie_groups`. A separate warning names each searched numeric parameter that [no trial ran beyond the winner on](#a-winner-at-the-edge-of-the-search). Inheriting phases retain confound verdicts without repeating selection warnings, and a phase a run replays logs its winner's warnings again, as a fresh selection does.

`show-winners` and MCP results carry the verdict and the counts of each check.

With [`cost_key`](config.md#repeats), selection advises the cheapest complete feasible configuration within one standard error of the winner's mean (`pooled_sd / sqrt(n_best)`) if it costs less than the winner. The warning gives the params, cost, gap and standard error, as in `epochs=8 is cheaper than the winner's epochs=16, with a mean within one standard error of the winner's (gap 0.005, standard error 0.02)`. The selected winner stays as it is. `show-winners` can recompute it from the winner's ranked groups when selection semantics still match, including after adding `cost_key` to a finished comparison. See [invariant 26](invariants.md#26-a-confound-verdict-never-joins-a-fingerprint-or-gets-read-as-clean) for the comparison population and cost tiebreak, and [MCP results](mcp.md#reading-status-responses) for its advisory and confound fields.

## Storage and locks

To resume or top up a study across invocations, [configure persistent storage](config.md#experiment-yaml). The journal supports parallel trials on one host. An in-memory run still binds `<workdir>/<experiment>` to in-memory storage. Give that run its own `experiment` or `workdir` before using the same config for persistent work.

When only the refused phase reads the changed input, a new `name` for it trains that phase again. A new `experiment` name or, with `storage: auto`, a new `workdir` trains every phase again. Changing only `workdir` leaves an explicit journal's studies in place. The old study stays in its ledger, readable under the config that created it.

When PhaseSweep refuses an older artifact or study format, start with a fresh artifact root and journal. With `storage: auto`, changing the artifact root changes the journal path too. With an explicit journal, choose a fresh path because the format check covers every study in that journal. Use the release or source checkout that wrote older records to read them through PhaseSweep. The raw artifacts (`summary.yaml`, `winner.yaml`, trial logs and journal) remain readable as files.

The artifact root names its ledger in `artifact_root_binding.json`, and each phase's study names its artifact root. A run refuses a root that names another ledger, or a ledger whose studies name another root, so it never combines trial counts and results from two sweeps. Both refusals happen before any trial runs, binding or claim; only taking the experiment lock and the partial-record repair described below can write first.

### Moving a project or its runs

Keep the same `experiment` name. Update `workdir` to point to the directory containing the experiment tree. Commands resolve trial directories, attempt records and generation snapshots under the current root, so an interrupted trial can rerun in its moved directory. For detached runs, update the [MCP catalog](mcp.md#run-state-and-recovery) too.

| What moved | How to continue |
| --- | --- |
| The project, including its runs | Keep relative paths as they are. A journal inside the tree, including `storage: auto`, moves with it. |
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

**Missing journal.** Mount or restore the drive holding the journal. If the project moved together with a journal that `storage:` names by absolute path, set `storage:` to the journal's new path and the study continues. If you deleted it, set a new `experiment` name to start a fresh study. When the journal for an existing run is missing, `run`, its dry run, `status`, both prune modes, `sync-tracking`, MCP recovery and MCP reads by experiment ID refuse. `show-winners` can still read an existing publication. If the first run stopped before its first trial, the journal directory can exist without a journal and the next run continues normally.

### Inspect the ledger with Optuna

The ledger is an ordinary Optuna journal. It names each study `<experiment>::<phase>::<digest>`, and `optuna studies` lists them all. `phasesweep status <config>` prints its real path, with symlinks resolved, as `ledger_path` (`null` for `storage: null`). Optuna's CLI reads the journal in place without writing to it, so these commands are safe while a sweep runs:

```bash
optuna studies --storage <ledger_path> --storage-class JournalFileBackend
optuna trials --study-name '<experiment>::<phase>::<digest>' --storage <ledger_path> --storage-class JournalFileBackend
optuna best-trial --study-name '<experiment>::<phase>::<digest>' --storage <ledger_path> --storage-class JournalFileBackend
```

Copy `ledger_path` exactly: Optuna creates an empty journal at a path that does not exist yet. Optuna lists an `INFEASIBLE` trial as `COMPLETE` and an `INTERRUPTED` one as `FAIL`.

For the web dashboard, install `optuna-dashboard` and serve a copy of the ledger:

```bash
pip install optuna-dashboard
cp <ledger_path> /tmp/<experiment>.journal
optuna-dashboard /tmp/<experiment>.journal
```

> [!WARNING]
> Never point `optuna-dashboard` at the ledger itself. The dashboard can rename, delete, and write to studies, and a changed phase study no longer matches the results PhaseSweep published from it. The copy is a snapshot; copy the ledger again to see newer trials.

## Environment variables

No environment variable sets a config key, and the YAML has no `${VAR}` interpolation. PhaseSweep reads these from its own environment:

- The ambient environment is the base of the trainer environment, filtered by `execution.inherit_env` and `execution.passthrough_env` ([trainer contract](config.md#trainer-contract)).
- `CUDA_VISIBLE_DEVICES` takes part in [GPU pool discovery](#gpu-isolation), even when `execution.inherit_env` keeps it from the trainer.
- `PATH` is the base of the trainer's `PATH`, and the controller's own `PATH` finds `nvidia-smi` for GPU discovery and `git` for the [trainer code state](#trainer-code-state).
- `HOME` expands a leading `~` in config paths and determines the default W&B and MLflow scratch path, `~/.cache/phasesweep/<backend>/workers/`, and, with neither `PHASESWEEP_HOME` nor an absolute `XDG_STATE_HOME` set, the `~/.local/state` base of the `state_dir` that `phasesweep mcp init-catalog` writes. The default home comes from `Path.home()`.
- An absolute `XDG_CACHE_HOME` changes the worker scratch root to `XDG_CACHE_HOME/phasesweep`.
- `PHASESWEEP_LOCK_DIR` selects the [host-lock directory](#storage-and-locks).
- `PHASESWEEP_HOME` and `XDG_STATE_HOME` affect only the `state_dir` that `phasesweep mcp init-catalog` writes ([MCP setup](mcp_setup.md#2-create-and-review-the-catalog)).
- Each W&B and MLflow worker gets the controller's `PYTHON*` variables and user-site policy, and the controller's `DO_NOT_TRACK` and `MLFLOW_DISABLE_TELEMETRY` over the trainer environment's ([trial execution](#trial-execution-and-evidence)).
- `COLUMNS` sets the width report prose wraps to, ahead of the terminal size and 80 columns, and a nonempty `NO_COLOR`, `0` included, disables styling ([status output](#read-status)).

## Trial execution and evidence

Each attempt has its own process group and records directory. PhaseSweep verifies [trainer input](config.md#trainer-inputs) using its recorded format. Scoring starts after trainer cleanup and GPU release.

W&B polling uses the trainer attempt's process slot so recovery can find its worker after a killed controller, even if the phase was removed. The deadline covers startup, SDK calls, retries and visibility, with separate time for process cleanup. Phase or run deadlines may shorten the polling window. A timeout at that outer deadline leaves completed training in a persistent study for [recovery](#timeouts-cleanup-and-continuation). At the extractor's own deadline, an unanswered request can hold a trial pending, while definite evidence of a failure can settle it.

W&B can report a run as `finished` before its summary and history agree. A closed run's summary counts once its `_step` matches the last indexed history step and, when the run has several rows, its history holds every row W&B counts. A directly assigned summary may have no history step. Persistent trials stay pending when the summary and history are still inconsistent at the deadline. Run the same config again to read the finished work. See [W&B evidence](config.md#wb-evidence) for missing keys, presence gates and which earlier attempts a retry can use.

After the required evidence settles, a second W&B read locates the evaluation position within a fresh `timeout_seconds` and the remaining phase or run budget. It waits only while the history index is behind the summary's `_step`; a history without the axis, or rows that carry no position, settle it at once with none. An empty, failed or timed-out position lookup leaves the accepted objective intact and the position unrecorded, including during a re-read. Uncertain worker cleanup stops the phase.

PhaseSweep keeps accepted captures locally, so selection and replay can verify a score after the remote run changes or disappears, without contacting the tracker. [MLflow metric selection](mlflow.md#select-metrics-and-require-evidence) explains how the captured point and step are chosen. [MLflow delivery](mlflow.md#result-delivery-and-recovery) describes the separate upload pass, which can leave pending records after success.

When a tracker gives no answer about finished training, persistent runs keep the trial `RUNNING` with no outcome. This can follow unavailable credentials, a missing SDK at extraction, an unreadable worker response after launch or a poll that timed out without a reply. If saving a worker's diagnostic log fails, PhaseSweep warns and keeps the worker's outcome. The run stops adding work, drains active workers and exits 75 with `TrackingTargetUnavailableError` (MCP code `tracking_unavailable`). Run the same config again once the tracker is reachable to extract the result before new work. An MLflow store that lacks the sweep's runs leaves the trial pending too, but the refusal exits 1 and names the step. With `storage: null`, the trial fails and the phase can continue. A definite failure, such as a settled run that lacks a required key, fails the trial under either storage mode. If the tracker's records cannot be restored, a reading change that needs them cannot be applied, so run without it. A finished trial whose only result was in an MLflow store given up with [`--new-store`](mlflow.md#configure-the-source-experiment) trains again; otherwise a fresh study gives such training up.

If PhaseSweep cannot confirm that an evidence worker stopped, the cleanup error halts the sweep. A persistent study keeps the finished training pending until recovery confirms cleanup and can read the result.

A local worker-cache preparation failure during MLflow setup or a required evidence read stops the run with exit 1 and `WorkerPreparationError` (MCP code `launch_environment_invalid`). The request was never sent. The diagnostic names the [cache directory](#environment-variables) and OS error. Make it writable or set `XDG_CACHE_HOME` to an absolute writable directory, then rerun with the same config and options. Persistent storage retries an unlaunched draw or keeps finished training for extraction. With `storage: null`, the next invocation starts over. For a cache failure limited to [MLflow result delivery](mlflow.md#result-delivery-and-recovery), repair the cache and run the printed `sync-tracking` command. If only the advisory W&B position lookup could not start, the score is kept and its position stays unrecorded.

PhaseSweep runs W&B reads and all controller MLflow operations in supervised workers so the deadline can end blocked SDK calls. Workers receive the composed trainer environment with the controller's [worker environment variables](#environment-variables). See the [trainer contract](config.md#trainer-contract) for configuring credentials and transport settings.

## GPU isolation

By default, `gpu_policy: single_per_trial` leases one device per parallel trial. On Apple silicon macOS, discovery returns one `mps` device without importing a trainer framework. Its `gpu_mps.lock` serializes trials and separate sweeps until the trainer process group exits, without assigning `CUDA_VISIBLE_DEVICES`. The trainer selects its compute device. Intel Macs discover no GPU. A run on macOS refuses explicit `gpu_ids`. On either Mac architecture, `validate` and `run --dry-run` can preview a Linux pool from configured `gpu_ids` or `env.CUDA_VISIBLE_DEVICES`, including an empty string or `-1` to disable CUDA. A `whole_node` CUDA preview requires explicit `gpu_ids` to determine the trainer's world size. The Linux host checks configured indices against its inventory.

On Linux, discovery uses phase `gpu_ids`, then top-level `env.CUDA_VISIBLE_DEVICES`, then the controller's ambient value even if `inherit_env` excludes it, then local inventory. Each configured index uses ASCII decimal digits without leading zeros, and every comma-separated field must name a device. Use indices from `nvidia-smi`. Each trainer receives its leased visibility or the empty or `-1` CUDA-disable value; a lease replaces `env.CUDA_VISIBLE_DEVICES` without a message, so with `gpu_ids` set that value has no effect. With either, it also gets `CUDA_DEVICE_ORDER=PCI_BUS_ID` over any configured or inherited value. Under `gpu_policy: none` PhaseSweep sets neither variable, so set both when you name a card. See [invariant 17](invariants.md#17-a-gpu-lease-holds-the-card-the-trainer-binds-until-everything-it-started-exits) for the matching host locks. The lease controls visibility while the trainer manages GPU memory. A released device goes to the back of the pool. Queued trials have already drawn parameters and created attempt directories, and they take the first device whose lock they can get. If an ambient value cannot be resolved on a GPU host, restore inventory access, unset `CUDA_VISIBLE_DEVICES` or set it to `nvidia-smi` indices. If the NVIDIA driver reports no GPUs, an unresolved value warns and pins visibility to the empty string. Parallel CPU trials still require `allow_no_gpu_isolation: true` in that case.

`validate` checks GPU inventory for every phase; `run --dry-run` checks only phases that would launch trials. These read-only checks may invoke `nvidia-smi`, refuse explicit device IDs absent from the local inventory, and warn when workers exceed available devices. They acquire no GPU leases. A sandbox can hide the GPU inventory even when the host has CUDA devices; run GPU validation, dry runs, and training from a host shell with GPU access in that case. For CPU-only work set `gpu_policy: none` and disable CUDA in the trainer environment; `allow_no_gpu_isolation: true` does not turn leasing off where `nvidia-smi` lists GPUs. With `n_jobs` above 1 and no GPU detected, the phase needs `allow_no_gpu_isolation: true` unless an empty string or `-1` explicitly disables CUDA for `single_per_trial`. An empty inventory always refuses explicit `gpu_ids`. Launch applies the same inventory checks. During a run, a trial blocked by another process's host lock prints one `Waiting for a GPU` report line on the console and in `run.log`, and a trial queued behind this run's own slots logs one `Waiting for GPU lease` line in `run.log` only; retries repeat neither.

`gpu_policy: whole_node` requires `n_jobs: 1`. Linux requires explicit, distinct `gpu_ids`, while a macOS run leases its discovered pool. The listed device count enters the phase fingerprint as the trainer's world size. See [multi-process and multi-GPU trainers](config.md#multi-process-and-multi-gpu-trainers) for `torchrun` and `accelerate launch` setup and rank behavior.

`gpu_policy: none` disables GPU isolation and cannot be combined with `gpu_ids`. Parallel use requires `allow_no_gpu_isolation: true`. Include ambient visibility in the trainer inheritance contract or set it in `env` if it must be retained.

## Timeouts, cleanup, and continuation

The experiment budget, `timeout_seconds_per_run`, bounds one invocation: its clock starts afresh at every `phasesweep run`, `--from-phase` resume or MCP launch, so it never counts time an earlier invocation spent. It starts once the ledger is claimed, so the experiment lock and ledger setup fall outside it, while stale-attempt recovery and the continuation and evidence checks count against it. A phase's `timeout_seconds_per_phase` starts when the phase does, before it re-reads kept attempts or delivers MLflow records left pending by earlier runs, so that work counts against it; the phase's deadline is the earlier of its own and the run's. Set the per-trial timeout above the longest trial you expect. A phase's `timeout_seconds_per_trial` defaults to 259200 seconds (72 hours), so a hung trial can hold its phase that long unless a phase or run deadline arrives first; an unbounded trial (`null`) needs `allow_unbounded_trials: true`. Its clock covers supervised launch and execution after GPU acquisition, including supervisor startup, but excludes the GPU queue and post-trainer evidence. Phase/run budgets cover those stages too. Cleanup can extend beyond a deadline: once the trainer root exits, everything else it started gets 10 seconds to exit by itself, and anything still running then gets SIGTERM and 10 more seconds before SIGKILL. Like phase/run budgets, the per-trial timeout bounds a run without changing what a trial measures, so changing it continues a populated phase.

On a trial timeout PhaseSweep requests guardian cancellation and records a terminal failed attempt after cleanup. A phase or run deadline that stops a trial in flight records it as [interrupted](#interrupted-trials-rerun) instead. A deadline that arrives while PhaseSweep reads the evidence of a trainer that exited 0 leaves that trial pending with its training kept, as a tracker outage does: the run stops as a timeout before any incomplete result is accepted, and the next run extracts the result without retraining (with `storage: null` the trial is interrupted). The same rule applies when the phase re-reads a finished trial from another study between launches. A run that stops on a phase or run timeout only confirms process cleanup on its way out and starts no evidence read, so it ends within its budget plus cleanup and leaves every pending read to the next run. A phase timeout names `timeout_seconds_per_phase` and the trials that finished. A rerun continues the phase with a fresh budget and keeps its completed trials; `storage: null` starts over. A run timeout names `timeout_seconds_per_run` instead, including a deadline reached while validating skipped winners for `--from-phase`. When the run finished no trial within the budget, the error says so and its step is to raise that key.

The `max_consecutive_failures` threshold stops a broken phase. `FAIL` and `INFEASIBLE` extend the streak, `COMPLETE` resets it, and `INTERRUPTED` leaves it unchanged. The abort is recorded with the outcome that trips it, so a success from another in-flight trial cannot undo it. Once every draw has been tried and a trial can win, reaching the threshold only ends the retries: the phase completes with its winner. Values added to the search later still train, and a raised `n_trials` retries the failures again. After any required cleanup, raise `n_trials` to the number the text names, which leaves work under the [effective target](#retry-fixed-configurations-and-grids). For a failure-streak abort you can instead raise `max_consecutive_failures` above the recorded streak if trials remain. An allowed recovery starts the streak at zero and keeps the finished trials.

The stop, the refusal of a later run, `run --dry-run`, `status` and MCP end with the same text, by what the trials that stopped the phase, or left it without a winner, came to:

- **Their trainers failed.** A [finite search or fixed configuration](#retry-fixed-configurations-and-grids) names the `n_trials` that runs every result it lacks, as in `phases[lr].n_trials=13 runs every missing result.`. A lower target can publish a winner chosen without some values, and later phases train on it. A search over a float range without a `step`, whose draws are replaceable, names the lowest target that launches a trial, and so does seeded `random` with `repeats` while configurations are left to draw. If `timeout_seconds_per_trial` stopped every trial that failed, the text says to raise that first.
- **Their trainers finished,** but the result could not be read, was not finite or did not pass a gate. Another trial would be read the same way, so the text says that corrected metric, constraint or gate settings read the results again without retraining, and [run what is left](#correct-a-reading-setting) at the same `n_trials`. If the settings were right, raise `n_trials` or `max_consecutive_failures` as above. If only some trainers finished, a finite search or fixed configuration also names the `n_trials` that runs the ones whose trainer did not, unless `n_trials` already has room for them.
- **All were outside the bounds** in a failure streak, or at the target, where the bounds alone withhold a winner, also when they leave each repeat group incomplete. The text says that a corrected bound judges them again without retraining. Where a raise would launch more draws, a phase at its target also names the lowest `n_trials` that does.

If a trainer defect invalidated recorded results, change `experiment` to start fresh.

When no feasible trial remains at the target, `NoFeasibleTrialError` counts the trials that failed and those outside the bounds, with the metric bounds and the best value measured, or the constraint that rules that trial out. `status --trials` lists each violated bound and measured value under the trial's `reason:`. Selection, status, the CSV and the failure streak use the [current bounds](config.md#objective-evidence-constraints-and-gates). The [retry rules](#retry-fixed-configurations-and-grids) say whether a raised `n_trials` retries a configuration or draws a new one. If a trial timed out, raise `timeout_seconds_per_trial` as well. If the trainer wrote the wrong output, fix it and retry with a raised `n_trials`, following the [changed study refusal](#resolve-a-changed-study-or-trainer-environment) if the fix changes what the trainer ran. If the extractor's path, key or objective name is wrong, [correct the reading](#correct-a-reading-setting) to re-read the kept evidence. With `storage: null`, both fixes start over.

If a failure streak stopped a finite search or fixed configuration while `n_trials` still leaves room for the retries, a raised `max_consecutive_failures` continues it too. If every configuration was measured and none is inside the bounds, correct the bounds, or add values to the search space and raise `n_trials` to cover them: a grown full grid is refused below that target. A measured fixed configuration that is not feasible tries another only under a new phase `name`, since changed `fixed_overrides` under its own name are refused. With `storage: null`, a rerun starts over.

A fatal abort, such as an unexpected objective error, a failed attempt-record write or unconfirmed process cleanup, records no streak, so only a raised `n_trials` retires it and the message states its recorded cause. An unconfirmed-cleanup abort needs cleanup recovery first, which the next run's preflight or `phasesweep mcp recover-run` performs; no text names an `n_trials` before then. A trial the abort stops before its trainer launched is [interrupted](#interrupted-trials-rerun), so the recovery reruns it first. Changing `max_consecutive_failures` governs new work only, apart from retiring a streak abort as above: it never aborts a completed phase retroactively, and a resumed phase whose failure streak already meets the new limit launches nothing until `n_trials` or the limit is raised.

When a timeout and the threshold both stop the same phase short of its target, the timeout decides the outcome: with `allow_incomplete_on_timeout` the phase publishes the winner its completed trials earned, or stops as a timeout that a rerun continues when they earned none (a result [taken from a parent's winner](#reuse-the-parents-result) alone is none), and without it the run stops as a timeout, so a retry with a larger budget does not replay the failure abort. An accepted partial result is a successful run; its winner line says `INCOMPLETE`, gives the finished/requested trial counts and names the timeout scope, and the `completion` block of its `winner.yaml` and MCP results mark it `incomplete`. A later run or `--from-phase` replays an accepted partial target without filling unused slots or rerunning the trials the deadline interrupted, only while the config still sets `allow_incomplete_on_timeout` and its finite search space has gained no value; its winner line retains that marker. If a changed bound or gate leaves no trial the phase trained that can win, there is no result to replay, and the next run trains the rest of the target. Those trials also count if you go back to the earlier settings. Without it, a `--from-phase` run that would skip the phase is refused, and its `fix:` line names running from that phase. To finish the phase instead, raise `n_trials`, add values to its finite search space, or run at the same `n_trials` without `allow_incomplete_on_timeout`: the run reruns the interrupted trials first, each in its own trial directory, keeps every finished trial, and the accepted partial result no longer applies. While the target stays the same and the config still accepts incomplete results, both status formats honor the accepted partial decision ahead of any failure-streak refusal. `n_trials` counts finished attempts: failed attempts consume the configured target, and interrupted ones do not.

A persistent phase's `n_trials` can be lowered, after an interruption for example, to any value at or above what its study records: the trials already finished, the target a standing abort stopped at, and the target the phase had when it continued past an abort, whether `n_trials` or `max_consecutive_failures` was raised to do so. A target a launch accepted but never reached records nothing a later run depends on. A lower value is refused with the record that holds it, such as `Phase 'depth' already has 6 finished trials; the config requests n_trials=4.`

Before it continues a study, PhaseSweep checks the artifact-root and ledger binding, reconciles stale attempts and then verifies the recorded evidence. [Sampler rules](config.md#search-spaces-and-samplers) govern new draws and the retries of a finite search when `n_trials` rises, and [fixed-configuration rules](config.md#phase-composition) govern retries without a search space.

A run writes a generation when it launches a trial or publishes winners the current publication does not hold under the current config. A refusal before the first trial leaves both pointers unchanged. A replay whose winners and config match the publication makes it current again if an intervening run failed. A replay with changed winners, no publication, or a config edit that changes the experiment fingerprint the publication records, such as a bound or `repeats.reduce` that selects the same trials, or a label the published summary and winner files carry, `metric.name` or a phase `comment`, publishes a new generation without launching a trial, which the summary headline names (`No trial launched; generation <id> publishes these winners under the current config.`), so `status` and `show-winners` then call its winners current and the next run replays it.

Before a claim, failure performs no post-failure study reconciliation and MCP reports stage `preflight` ([status responses](mcp.md#reading-status-responses)). After trials launch, an interrupted or failed generation retains its inspection record without advancing the last-success pointer. Signals are absorbed across the final publication commit.

### Start from a later phase

`--from-phase NAME` skips the phases before `NAME` and uses their published winners, without retraining them even with `storage: null`. Every ancestor of the phases it runs needs a published winner; an unpublished one can be inspected but does not count. Winners of unrelated earlier phases are carried too. Each is checked against its evidence and keeps its original provenance.

A refusal names the first skipped phase that has to run. With persistent storage, starting there reuses its recorded trials; with `storage: null`, that phase and those after it train again.

- **A skipped phase has no published winner.** Start from that phase. If the experiment has earlier results, check the `workdir` first: a mistyped `--set workdir=...` is the usual cause. Nothing is written. If only the `workdir` moved, set `workdir` to its new location and keep the same trainer directory.
- **Bounds or a skipped phase's `repeats.reduce` changed.** Started there, the phase reselects from its recorded trials.
- **Another setting of a skipped phase or its parents changed.** With persistent storage, the refusal names each changed key with its old and new value, as [a run of that phase would](#resolve-a-changed-study-or-trainer-environment). A change the study can continue under, such as an added search value, names the phase to start from instead.
- **Reading settings changed.** Started there, the phase re-reads its finished trials.

**Continue past an aborted arm.** A run stops when a phase fails. An independent arm can then start with `--from-phase`, without a winner for the aborted one, once its own ancestors have published winners. A first run that stops at the abort publishes none. In that case take the aborted phase out of the config and run without `--from-phase`: the ancestors replay, the other arm trains, and the aborted phase keeps its trials for when you put it back.

### Resolve a changed study or trainer environment

![What a rerun does with finished trials after five kinds of change: changed limits, labels or bounds keep them all; more trials, more grid numbers or a wider range train only the new ones; a changed way of reading results reads their saved files again; a changed trainer command or setting stops the run and shows the old and new values; a parent's new winner trains with the new values and keeps the old trials.](images/edit-and-rerun.svg)

A phase's study records the inputs its trials ran with and every search space it ran under. Its address includes the phase's effective inherited values and its [reading settings](#correct-a-reading-setting). You can change the following and continue the same study:

- **Run controls:** `n_trials`, `n_jobs`, `comment`, `cost_key`, `max_consecutive_failures`, the run, phase and trial timeouts, `allow_concurrent_sweeps`, every phase `allow_*` key, `observe`, `execution.record_env`, and `sampler.n_startup_trials`, which only steers later draws. `gpu_ids` can change too, under `gpu_policy: whole_node` only to the same number of devices.
- **Bounds and `repeats.reduce`:** they only rank recorded results, so the next run selects again under the new ones.
- **Added search values:** a [`search_space`](config.md#search-spaces-and-samplers) that only gains values continues the study and logs what it gains.
- **A `trainer_config` value that reaches no trial of the phase,** because the phase searches, fixes, repeats or inherits that key in every trial. The published result still compares it unless every phase sets the key.
- **`storage` and `workdir`,** which locate the ledger and artifact tree.
- **The `mlflow` block:** the [MLflow target check](mlflow.md#configure-the-source-experiment) judges its address, experiment selector and `run_mode` by where the recorded runs are.

Any other change is refused. The refusal lists up to ten changed dotted paths with their old and new values, shortens long values and counts the rest. An `env` value whose name looks like a credential reads `<hidden>`. The `fix:` line gives the edit that continues the study and where the change can go instead: a copy of the phase under a new `name` or, for a key that several phases read, a new `experiment`, which [trains everything again](#storage-and-locks). To use another `trainer_config` value only from a new phase on, set it in that phase's `fixed_overrides`. [Search spaces and samplers](config.md#search-spaces-and-samplers) says how to try added choices, or a wider range under CMA-ES, without training the recorded ones again.

Explicit `env` values are part of the comparison, except pass-through names and the MLflow target variables that `mlflow` manages. For `execution.inherit_env` the study records only whether the mode is `all`; the environment comparison below checks the values of the names it lists.

If the trainer working directory changed, the refusal gives both directories in full. `status` and `prune` use `execution.cwd` when it is set. Otherwise they use the trainer directory the studies record, or the latest generation's when the studies disagree, if that path is relative or still exists. If the recorded absolute path is gone, they use their starting directory, as `run` and its dry run do.

Each trial stores the [tracked environment](config.md#trainer-contract) in plain text in `phasesweep_trainer_env` and its SHA-256 in `phasesweep_trainer_env_digest`. Comparisons exclude the current pass-through list even for earlier trials. A trial whose trainer finished, one taken from a parent's winner included, is compared by every tracked name, even if its result was refused, because a corrected reading can score it. So is one that was stopped while training, by a timeout, an interruption or a kill such as the kernel's when memory runs out, because its retry [continues its checkpoint](#interrupted-trials-rerun). A trial whose trainer failed by itself is not compared: when trials failed because a variable was missing or wrong, correct it, raise `n_trials` as the refusal says and run again. The retry then starts at step 0 in a fresh directory, because the failed trial's checkpoint trained under the old values. If only some measured trials recorded a variable, adding it back to `inherit_env` cannot make them agree. This includes trials carried from another reading, even when they fill a raised target and nothing would launch. Keep it in `execution.passthrough_env` if it does not affect results. Otherwise give the phase a new `name`.

A mismatch shows the recorded and current values. A name containing `TOKEN`, `KEY`, `SECRET`, `PASSWORD` or `CREDENTIAL` appears without either value. For names ending in `PATH`, PhaseSweep keeps the first occurrence of each entry, shows entries unique to each side and prints the full recorded order if shared entries moved. A replayed winner's warning uses the same comparison.

Restore the recorded values and `inherit_env` names to continue the study, or move a variable that cannot change results to `execution.passthrough_env`, which hands it over without comparing it. Renaming the refused phase, and the `inherits` entries that name it, trains it again. A phase that inherits it trains again only if the new winner gives it other values, and the other phases keep their results.

### Correct a reading setting

Reading settings determine how a finished trainer's output becomes a result. They include `metric.extractor`, `metric.goal`, the `constraints` list and its extractors, and the phase's `gates`. Changes to extractor settings such as [`evaluation_axis`, `checkpoint` and `expected_step`](config.md#objective-evidence-constraints-and-gates), or W&B's [`merge_attempts`](config.md#wb-evidence), also address a different reading. Optuna keeps each finished trial's value fixed, so PhaseSweep uses a separate study for each reading. Reverting the settings returns to the existing study. Metric labels, metric and constraint bounds, and tracker poll intervals and timeouts can change within a study.

**Re-read kept attempts.** Before and between launch batches, the addressed study looks for work that other studies of the same phase trained with matching trainer inputs. A study from before you inserted, removed or replaced an earlier phase counts only if its trials ran under the same [tracked environment](#resolve-a-changed-study-or-trainer-environment) as the phase's own or, when it has none, as the launch. It works through its next trial slots in launch order, with reruns first. A kept result can fill a queued rerun without starting the trainer. A goal-only change can reuse the recorded score directly. A re-read can also recover evidence restored after an earlier read failed. A trainer that crashed, timed out or left processes the guardian had to terminate keeps its failure. A trial [taken from a parent's winner](#reuse-the-parents-result) stays in the study that took it: the addressed study takes the parent's current winner instead, or trains that configuration when the parent cannot lend it. See [the re-read invariant](invariants.md#36-a-changed-reading-setting-re-reads-kept-evidence-and-never-retrains) for how each sampler matches attempts.

Every re-read consumes run budget and keeps the rows it commits before interruption. Missing evidence fails the read. See [what survives pruning](#pruning-trial-directories) for retained files and gate verdicts, and [tracker recovery](#trial-execution-and-evidence) for evidence that stays pending. With `allow_incomplete_on_timeout`, a re-read can carry another study's partial result for the requested target without launching a trial, even if it previously accepted a smaller target, as long as one of its trials can still win.

**Evidence in a reused directory.** A re-read uses the producing attempt's captured streams or tracker evidence. Shared files and artifact directories must still match the baseline from before the next launch there, including a launch under another reading study, unless the attempt's records hold a copy saved before that launch, during a re-read or by prune. A successful re-read keeps the observation files it read, even if a key or pattern did not match. If a later launch already reused the directory, PhaseSweep also saves the objective, constraint and JSON gate files before recording the measurement. This keeps the result readable after a copy or a move to another filesystem, where file timestamps can change. [Retained gate verdicts](#pruning-trial-directories) also survive later launches and copies. A changed or unverifiable path fails the read, which reports the path. See [evidence attribution](invariants.md#36-a-changed-reading-setting-re-reads-kept-evidence-and-never-retrains) for what must match.

**Continue after re-reading.** The run schedules work still owed. [CMA-ES refits its batches](invariants.md#29-a-seeded-phase-draws-by-position-so-an-interruption-never-repeats-or-skips-a-draw) before drawing again. [Retire a standing abort](#timeouts-cleanup-and-continuation) before attempting new work.

**Prune after the run.** After such a change, `phasesweep prune` refuses until a run has placed the finished trials. [When to run before pruning](#pruning-trial-directories) says what to do if you are short of disk space.

**Check the result.** The run log records each read as it starts, and the run prints one line per phase that reused finished trials, such as `p  reading settings changed (metric.extractor.key: "eval_los" -> "eval_loss"): re-read 3 finished trials (3 changed outcome)`. If the re-read trials were read under several earlier settings, it names the changed keys without values and counts no changed outcomes. It also counts none after a constraint was removed, because the ledger does not record the bound that constraint had. When a changed extractor, constraint or gate makes it re-read trials, it lists those settings and not a changed goal. A change of goal alone reorders recorded scores and reads again only the trials an earlier re-read failed. The parentheses also count re-read trials that an added or changed artifact gate fails because their directories are gone, such as `3 could not pass required_file model.bin: their trial directories are gone`. The line counts the finished trials a goal-only change keeps as recorded, and the launch count names planned reruns separately. The dry run prints the same line with `would re-read` and `keep` and writes nothing. When the results decide how many trials follow, it gives a range, such as `would launch 0 to 2 trials, depending on the re-read results`. The range starts at 0 when a re-read can stop the run before the launch: its failures reach `max_consecutive_failures` or no trial is left to win. The range also starts lower when a retry an earlier run made can take the place of a launch. The ranges of later phases then start at 0 too, and a phase with nothing to launch reads `nothing to run if the re-read leaves a usable winner, 3 trials already finished`. For a new reading, both status formats check that the kept trials share one [tracked environment](#resolve-a-changed-study-or-trainer-environment) before suggesting a re-read, even if the new study is empty. When every kept score is recorded, status also reports evidence missing from a trial directory that still exists. A returning study shows the rows it already holds. The notice gives the finished trials the next run reuses as an upper bound, as in `the next run reuses up to 3 finished trials`, because a parent's next winner can give a child other values. If the parent is refused, status shows that refusal. For a pending re-read, or for trials that an inserted or removed phase moves to a new study, MCP status gives the phase a [`reread_pending`](mcp.md#reading-status-responses) with its count.

### Run in stages

1. With persistent storage, run a config containing just the first stage's phases. Read the winners with `phasesweep show-winners CONFIG`.
2. Append the later phases to the same file and leave the finished phases as they are. Keep the same `experiment`, `workdir`, storage and [trainer working directory](config.md#trainer-contract).
3. Preview the extended config with `phasesweep run CONFIG --dry-run` before running it. The finished phases replay their published winners without launching trials, and the appended phases inherit the recorded values.

A run can raise the target or enlarge the search space of a finished phase with dependent studies. The topped-up phase keeps its trials and selects its winner before running any dependent phase. A phase's parents' winners pick its study using the inherited values its trainer receives. A dependent keeps its trials when those values match, including when a local override replaces a changed parent value. See [phase composition](config.md#phase-composition) for which overrides count and why reordering parents preserves the result. When the inherited values change, the dependent starts a new study. If the trainer still receives the same input, the new study reuses the finished trials: inserting or removing a phase whose winner equals the `trainer_config` value, or replacing a phase with its winner's value in `fixed_overrides`, retrains nothing in the phases after it. The exceptions are a result one of them [took from a parent](#reuse-the-parents-result) it no longer has, which is trained once, and trials that ran under other values of the [tracked variables](config.md#trainer-contract), which train again unless you restore the values the run names. A phase that also ran before the replaced phase existed refuses the new fixed value; keep the replaced phase in the config instead, since it replays without training. Otherwise the run reports the new values, and the old ones if the phase has one earlier study and a published winner. An earlier study stays in the ledger and its trials stay on disk; a later winner that supplies the earlier values again reuses it. To change one phase's own settings and reuse the others, [rename that phase](#resolve-a-changed-study-or-trainer-environment). If you change shared settings such as the trainer command or provenance, [start a fresh study](#storage-and-locks); a changed metric extractor, goal or constraint list is [re-read](#correct-a-reading-setting) for every phase instead. Use `--from-phase NAME` to select where to start.

### Retry fixed configurations and grids

A [finite search space](config.md#search-spaces-and-samplers) under any sampler, a [fixed configuration](config.md#phase-composition) and seeded `random` with `repeats` have a limited number of draws. `n_trials` above them retries each trainer that failed once, which tells a passing cause from a lasting one. The rest lapses: a target set too high launches nothing extra, and the plan warns when it is above the phase's distinct trials. `status` and MCP `get_run_status` report the effective target without the lapsed trials.

A trainer that finished is not run again when its result is refused, such as a NaN or a missed gate: the same input gives it again, and [corrected settings](#correct-a-reading-setting) read it without training.

A raised `n_trials` tries each failure once more, whether or not its trainer finished, as after a fix in the trainer. To retry them all after a run, raise `n_trials` to the finished trials plus the results still missing, the number a finite search without a winner [names](#timeouts-cleanup-and-continuation), and run again. After a timeout, raise `timeout_seconds_per_trial` first. The retry [reuses a compatible checkpoint directory](#interrupted-trials-rerun) when available. Interrupted attempts rerun without spending the target.

For a two-cell grid with two failures, `n_trials: 3` retries one and `n_trials: 4` retries both.

A finite search draws every configuration its target has room for first, even after a stop or after values were added. Failures are then retried, the cell tried least first and, among equals, one whose trainer did not finish. A [changed reading](#correct-a-reading-setting), or an inserted or removed phase that keeps the trials, fills each cell with its oldest attempt that has a score, else its oldest whose trainer finished, and with a crashed one only where there is neither. When that attempt has no score under the reading, the cell takes the first other one that has. In a continued grid earlier attempts still spend slots: a grown full grid's target must cover those attempts, the reruns of interrupted first tries, and all undrawn cells, including cells from the original grid. Failed-cell retries, also ones already queued or interrupted, use only the slots beyond that. A target up to the number of configurations keeps exploring untried ones, so such a phase lacks as many results as its `n_trials` asked for and does not have, whichever configurations supply them.

For seeded `random` with [repeats](config.md#repeats), a higher target can pay for retries or whole new groups. Over an endless search space retries run first. Each takes the failed member's parameters, repeat value, draw position and directory. A queued retry spends its slot immediately, even if it is later interrupted. The remainder of `n_trials` beyond whole groups never starts a partial group.

With three repeat values and one failure at `n_trials: 3`, raising the target to 4 retries that member. Raising it straight to 6 draws a second group and retries nothing. When no work remains, recovery advice names the target for another whole group. An empty `search_space` has just one group and follows the fixed-configuration advice. Without `repeats`, a higher target over an endless search space draws new configurations and retries nothing.

### A winner at the edge of the search

![Left, the best learning rate is the highest one tried, so a better one may lie further along. Right, trials on both sides of the best one did worse, so the best value is near it.](images/winner-at-the-edge.svg)

Fresh selection warns, whatever the sampler, when the winner's value of a searched numeric parameter is the lowest or highest of at least three distinct values the phase's finished trials tried: no trial ran beyond it, so the best value is not located on that side. Int and float ranges, log or linear, count, and so do numeric categorical choices, ordered by value; choices containing booleans or strings and the repeat axis do not. A FAIL or INFEASIBLE trial beyond the winner counts as tried, so a diverged run above the best learning rate silences that side; an interrupted trial tried nothing.

One warning names every such parameter with the range tried and the configured bound, as in `no trial ran below the winner's lr=1e-05 (tried 1e-05..0.01, at the configured lower bound)`. A winner at a configured lower bound of 0, as with weight decay or dropout, gets no warning. At a configured bound, [widen the search space](config.md#search-spaces-and-samplers) in place or in a new independent phase. Compare the winners yourself if you use two phases. With `storage: null`, rerun from scratch over the wider space. If the configured range already extends past the winner, raise `n_trials` to draw more values, keeping finished trials on persistent storage. A continuous range only reaches its bound when a draw equals it. If more trials keep the winner at the sampled edge, widen the range.

In simulated random sweeps over three parameters with an interior optimum and noise a fifth of the objective's rise across half the range, it fired in about a quarter of 8-trial sweeps, a few percent at 16 trials and almost never at 32, so in a sparse sweep it reports coverage rather than a fault. Silence does not show the optimum is inside the range: any worse trial beyond the winner, noise included, silences that side, and with the optimum on the bound, 32-trial simulated sweeps fired roughly one time in five under random sampling and under one in ten under TPE, whose draws cluster near it.

The warning is not stored; a run that replays the phase logs it again, and `show-winners` and MCP results recompute it from the ledger as `edge_advisory` over the finished trials the phase held at selection, with `edge_advisory_status` `available`, `no_warning`, or `unavailable` when those trials or the producing config cannot be read. Cells whose every attempt failed are reported by the [`survivorship` check](#confound-verdicts); it looks only at configurations that have trials.

### Reuse the parent's result

![Phase depth trains n_layers 8 and 6 at lr 0.0001, and n_layers 8 wins. Phase learning_rate keeps n_layers 8 and tries lr 0.0001 and 0.0003. It reuses the depth winner's result for lr 0.0001 and trains only lr 0.0003.](images/reuse-parent-result.svg)

A child with a [finite search space](config.md#search-spaces-and-samplers) draws the configuration it inherits first under any sampler, when the space holds every value its parents ran at: the inherited value, or else the one in `trainer_config`. With `repeats`, the whole first group is that configuration. The order is the same whether or not anything is reused, and when `n_trials` is below the number of configurations. If a parent's winner trained that configuration, the phase uses its result instead of training it. The reused trial carries the original value, directory and evidence and counts toward `n_trials`. It takes the trial the phase would have trained there, before anything launches in a new study. A retry, or a cell the phase can re-read from its own earlier result, keeps that work instead. A phase reuses the result only when all of these hold:

- **Search space:** it is finite and has at least one key. A search over a float range without a `step` may never draw that configuration, so it trains every trial, as does a fixed configuration.
- **Values:** every searched key has a value in `trainer_config` or an inherited phase, and the search space holds that value with the same number type. The plan warns when the parent used `0` and the child draws `0.0`, and when a key that no config layer sets is the [only obstacle](config.md#phase-composition). A stepped float matches within 1e-8 of a step, the tolerance Optuna uses, so `0.1 + 0.2` matches `0.3`. Categorical and repeat values match exactly.
- **Trainer input:** it matches once overrides and `{phase}` are filled in. Neither the input nor the trial command uses `{trial_id}`, and the command does not use `{phase}`. The variables `$PHASESWEEP_TRIAL_ID` and `$PHASESWEEP_PHASE` count as those placeholders. PhaseSweep cannot see a script read them, so if yours seeds itself from one, put the placeholder in the command to train its own trial. `{trial_dir}` and `{run_name}` are allowed.
- **Devices and repeats:** the GPU policy, the device count under `whole_node`, and the `repeats` key, values (in any order) and `reduce` match. The GPU indices can differ. A placeholder in `trainer_config` that the repeat value replaces has no effect.
- **Gates:** every gate of the child is also a gate of the parent, so a gate can sit on the one phase where the gated quantity varies. A gate you add to the child alone makes it train that one configuration; add it to the parent too to keep reusing the result.
- **Environment:** the parent's winner ran under the same [tracked environment](#resolve-a-changed-study-or-trainer-environment) as the phase's own trials or, when it has none, as the launch. Its study is available under the parent's current reading settings. With `storage: null`, only a parent run in the same invocation qualifies.

Trainer code is not one of the conditions. After a code change a phase still reuses its parent's result, as [continuing a study](#timeouts-cleanup-and-continuation) keeps its finished trials, and the [`code_revision` check](#confound-verdicts) flags a ranking that mixes versions. If the change can move the objective, set a new `experiment` name to train every phase under one version.

Only the parent's winner qualifies, and each result fills one trial. Under `repeats`, members match by repeat value. When a condition fails, the cell trains like any other.

The dry run reports how many trials it expects to reuse, and [status](#inspection-commands) how many the phase reused. `status --trials` and the `taken_from` column of the child's `trials.csv` name the trial that trained each one, which can be a grandparent's. With `storage: null`, use `trials.csv`. [Prune](#pruning-trial-directories) keeps the original directory while the child selects it, and reuse creates no new [MLflow run](mlflow.md#result-delivery-and-recovery).

**Did the search improve on the parent?** A child with a nonempty `search_space` can start from a [configuration its parent measured](config.md#phase-composition). Fixed runs and repeat-only audits train their own trials and skip this comparison. If the child fails to beat that score under `metric.goal`, selection names the inherited settings, their score and the parent trial, as in `no trial beat the inherited optimizer.lr=0.0001 (eval_loss 0.413822, depth trial 0)`. A key that neither a parent nor `trainer_config` sets appears as the trainer's default. When the child's winner is the cell it took, the winner's record names the original trial's directory. If every other configuration failed after its trainer finished, such as on a gate or a missing metric, the warning says instead `no new configuration was measured, 2 configurations failed`, and [corrected settings](#correct-a-reading-setting) read them again without retraining. If no trainer the phase launched finished, the phase fails and the run stops, since the taken result cannot show whether the trainer still works. If the parent selects a new group between two takes, the child can keep members from both groups.

Every sampler gets this comparison. It needs the match described above in trainer input, devices, repeats, gates and environment, so a fixed override or inputs combined from two parents can prevent it.

The warning leaves the winner and inheritance unchanged. If the winner is the starting configuration itself, taken from the parent or measured again, search further: raise `n_trials` or [extend an exhausted search space](config.md#search-spaces-and-samplers); if an accepted timeout cut the phase short, remove `allow_incomplete_on_timeout` and rerun to finish it. Otherwise you can also use the measured parent directly: point later phases' `inherits` at that parent and preview with `run --dry-run`. Changed inherited values can select a [different dependent study](#run-in-stages).

`show-winners` recomputes `inherited_advisory` using the parent records from the child's winning generation, even if a later run selected new parents. It returns `null` when there is no advisory, the producing config is unavailable or the config was edited since that run. [MCP results](mcp.md#reading-status-responses) omit the values.

### Interrupted trials rerun

![Trials 0 and 1 finish and Ctrl-C stops trial 2 at step 600. The same command then runs trial 3, which continues trial 2 from step 600 in the same folder, and trial 4. Four trials finish, and the stopped one uses up none of them.](images/interrupted-run.svg)

To continue after Ctrl-C, a killed runner or a reboot, run the same command again.

On SIGINT (Ctrl-C), SIGTERM or SIGHUP, PhaseSweep stops launching trainers and asks each active guardian to cancel its trainer group. The exit status is 128 plus the signal number, so Ctrl-C exits 130 and SIGTERM exits 143. A signal that arrives while a run is still starting stops it the same way, before any trainer launches. Closing a terminal or losing SSH can send SIGHUP. Use `nohup`, tmux, screen or a [service manager](#leaving-a-sweep-unattended) to keep a sweep running after disconnecting. Where logind's `KillUserProcesses` applies ([check it](mcp_setup.md#over-ssh)), logout stops even a `nohup`, tmux or screen sweep with the session, which leaves its trial interrupted for a rerun to resume, so use the service manager there.

**Resuming over SSH.** A command run as `ssh HOST 'command'` gets a different `PATH` than a login shell, without the directories a login profile adds such as `~/bin`, so resuming that way can be refused for a trial program that `PATH` lacks, or, when the config lists `PATH` in `inherit_env`, as a [changed trainer environment](#resolve-a-changed-study-or-trainer-environment). With `PATH` listed, the first refusal says when the recorded `PATH` has the program, and the second names the entries that differ.

A stopped run prints a command to paste with the original `--set` and `--from-phase` options when applicable. Persistent storage resumes the same study, keeping finished trials. In-memory storage starts over. A dry run gives no resume command, and a run that already committed its result reports that publication succeeded.

For a detached MCP run, check `run.recovery_required` before launching again. A pending result snapshot can still need finalizing after a reboot. Follow the remedy in [MCP recovery](mcp.md#run-state-and-recovery).

If the trainer root already exited, its guardian finishes checking for helpers and records the trainer's own ending. A successful exit with confirmed cleanup keeps the result in a persistent study, even if the shutdown interrupted extraction. A nonzero exit, an external kill or a helper the guardian had to terminate still counts as a trial failure. Shutdown allows up to 25 seconds for the guardian's verdict before reporting unconfirmed cleanup. An attempt that PhaseSweep stopped, or one still waiting to launch when the signal arrived, is recorded `interrupted`. See [process lifecycle and signaling](invariants.md#10-lifecycle-states-that-skip-signalling-are-written-only-on-proof) for cancellation intent and descendant cleanup, including the limits once a guardian has died.

When only the run is killed (SIGKILL, the out-of-memory killer), its trainer keeps training. The next run first checks its config against the recorded studies, and a refusal, as for a changed `trainer_config`, leaves the trainer running. It then waits for that trainer before it launches anything, says so on the trial's line, and reads its result. At `timeout_seconds_per_trial` from its launch the trainer is stopped and its trial fails, as in any run. The run's deadline or Ctrl-C also stops it, and its trial then reruns. The phase's own budget starts after the wait. A trainer whose phase was removed or renamed, or whose trial a lowered `n_trials` leaves no room for, is stopped at once.

After a hard kill, a stale trial stays `RUNNING` until recovery checks its process identity and confirms cleanup. Recovery preserves a recorded rejection or failure, verifies the evidence of a recorded score, or reads an exited trainer's output under its producing config. Restore missing or changed evidence before resuming, or use a [fresh experiment](#storage-and-locks) if it cannot be restored. Recovery does not infer success from a result file alone. When no ending is known, as after some reboots, the trial reruns. Settled measurements and failures appear with `recovered` on their trial lines. [Pending tracker evidence](#trial-execution-and-evidence) is polled once per recovery pass.

The trial's recorded cause distinguishes a run stopped by a signal (`stopped by SIGINT`) from one that died (`the run ended while this trial was running`). Before predicting launches, the dry run and status diagnostics project the recoverable trial states in the addressed study and its siblings. Status continues to display the recorded states. A dry run is refused while a completed trainer's result is still unread, since only a run reads it.

An interrupted trial reads `INTERRUPTED` in `status --trials` and `trials.csv`. It spends no `n_trials` slot and leaves the failure streak unchanged. Its rerun keeps the interrupted trial's parameters and gets a new trial number and attempt ID, linked by `rerun_of`. Interrupted trials rerun before new draws, oldest first, each rerun taking one trial of the remaining target. In a finite search, an interrupted retry of a failure waits until every configuration the target has room for was tried. After `n_trials` is lowered below the reruns owed, the run launches those that fit, and the rest stay queued, with their directories, until a raised `n_trials` reaches them; the dry run, the launch line and the `RERUN` lines count only the reruns that launch. A draw stopped before its trainer started, even after allocating a directory or while waiting for a GPU, gets an ordinary replacement. The reports omit the `RERUN` line and `rerun of` value, exclude it from rerun counts and end the stopped trial's `status --trials` reason with `never launched, replaced by trial N`. See [accepted partial results](#timeouts-cleanup-and-continuation) for when continuation fills unused slots.

Once cleanup is confirmed, a rerun reuses `{trial_dir}`, `{trial_id}` and `{run_name}` when the directory is available. Under another [tracked environment](#resolve-a-changed-study-or-trainer-environment) a trial that was stopped refuses the run instead, and one whose trainer failed by itself starts over in a fresh directory. The trainer must find and load its checkpoint there. Keep a shared name such as `last.ckpt` for resuming. Save models you want to keep under an attempt-specific name such as `checkpoints/<PHASESWEEP_ATTEMPT_ID>/best.ckpt`, using the environment variable's value.

The `RUNNING` line names the original trial when a rerun continues in its directory. `run`, `show-winners` and `status --trials` identify a winning attempt whose directory was reused. Its score and gate verdicts still belong to that attempt even if a shared filename holds a later model. The table checks for reuse in the ledger snapshot that supplies its rows.

[Retained evidence](invariants.md#32-a-trial-is-scored-only-from-files-inside-its-trainer-directory-or-its-producing-attempts-records) lets another study verify the original result after a retry overwrites shared files. Captured logs, W&B and MLflow history and the code revision check include earlier launches in that directory across readings.

If the directory is missing, its symlink is unusable, or the MLflow run of an earlier attempt there no longer exists in the study's own store (after [`--new-store`](mlflow.md#configure-the-source-experiment) gave up the store that held it), PhaseSweep warns and starts the same configuration at step 0 in a fresh directory. PhaseSweep leaves the old path and any symlink target alone. Later reruns use the new directory. Mount a missing checkpoint volume before resuming if you want to continue from its checkpoint.

A failed trial's retry follows the same rules.

An in-place rerun that exits successfully can be scored from [a result an earlier attempt wrote](config.md#objective-evidence-constraints-and-gates), such as when the trainer detects its final checkpoint and exits. Its `reason:` line identifies the earlier result. See the [MLflow](mlflow.md#select-metrics-and-require-evidence) and [W&B](config.md#wb-evidence) evidence rules for tracker results. If a successful in-place rerun leaves nothing to score after the study has measured another trial, the trial is interrupted and reruns from step 0 in a fresh directory without earlier tracker history. Before the study has measured any, the settings may be what found nothing, so the trial fails: corrected settings read it again, and a retry starts in a fresh directory. Once the study measures another trial, that failure no longer spends an `n_trials` slot and the trial reruns as an interrupted one would. Missing evidence fails a [re-read](#correct-a-reading-setting) on the spot. Failed draws retried after a budget increase follow the same rerun rules.

Every trial has a draw position. A trial that is not a rerun takes the next one, 0, 1, 2 and so on, and a rerun takes its source's. Samplers draw by position rather than trial number, so an interruption never repeats or skips a draw. Over a [finite search space](config.md#search-spaces-and-samplers), a sampler that proposes a configuration an earlier draw holds proposes again with another seed, and after ten proposals the draw takes the nearest configuration left. Grid and seeded random reproduce an uninterrupted run at any `n_jobs`; seeded TPE and CMA-ES do at `n_jobs: 1`, given the same trial values. [Invariant 29](invariants.md#29-a-seeded-phase-draws-by-position-so-an-interruption-never-repeats-or-skips-a-draw) gives the position contract. Grid shuffles with a fixed seed when none is set, so it reproduces unseeded too. With `storage: null` nothing resumes. To have the command rerun by itself after an interruption, see [leaving a sweep unattended](#leaving-a-sweep-unattended).

### Leaving a sweep unattended

A service manager can keep a persistent sweep going through a reboot, a killed runner or a tracker outage by rerunning the same command. A finished sweep replays its published result and exits 0. For training to resume from a checkpoint, the trainer must save checkpoints in its trial directory and load the latest available one ([interrupted trials](#interrupted-trials-rerun)).

Restart on retryable status 75 or a signal death, such as SIGKILL from the kernel's out-of-memory killer. The next run recovers stale trials. For statuses 1, 2 and 70, read the error or traceback before restarting. See [exit statuses](#following-a-run).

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

The unit restarts after status 75, the 143 of an external SIGTERM or a signal death. It stays stopped after exit 0 or `systemctl stop`. After statuses 1, 2 and 70, `systemctl --user status` reports a failure. `RestartSec=300` gives one retry every five minutes. `systemctl stop` sends SIGTERM to the trainer too, so the [interrupted trial](#interrupted-trials-rerun) reruns in its own directory. Set `PATH` with the Python environment first and one `Environment=` line for each `execution.inherit_env` name, using the values the study recorded. A user unit starts outside the login shell and a changed environment can [block continuation](#resolve-a-changed-study-or-trainer-environment).

```bash
loginctl enable-linger "$USER"
systemctl --user enable --now phasesweep-sweep.service
journalctl --user -u phasesweep-sweep.service -f
```

`enable-linger` keeps the user's service manager running without a login, so the unit starts at boot. Without lingering the service manager stops when the user's last session ends and stops the unit with it, so the sweep ends at the last logout; `loginctl show-user "$USER" --property=Linger` prints `Linger=yes` when lingering is on. `enable --now` links the unit, reloads the manager and starts it. The journal holds the console output. See [Following a run](#following-a-run) for the full log.

To ride out a short tracker outage without restarting, raise [`mlflow.timeout_seconds`](mlflow.md#configure-the-source-experiment) (default 120 seconds) or W&B's [`metric.extractor.timeout_seconds`](config.md#wb-evidence) (default 600 seconds). Both keep the study. If a request for required evidence or an MLflow run creation still has no answer at the tracker deadline, the unit restarts on status 75 and the next run checks the [pending evidence](#trial-execution-and-evidence) and launches the values left. A tracker refusal such as rejected credentials repeats every `RestartSec` with training kept until the cause is resolved. For repeated failures, read the error in the journal. A local worker-cache failure during a required read exits 1. Repair the cache and restart the unit to read the finished training.

The [sweep guard](#storage-and-locks) also returns 75, so two units using the default policy queue. The second restarts every `RestartSec` until the first finishes. A unit and a sandboxed agent see each other's sweeps only if they use the same lock directory.

## Inspection commands

Use `validate`, `run --dry-run`, `status` and `show-winners` to inspect an experiment without launching work. Pass the same [`--set` assignments](config.md#run-time-overrides) you used for `run`. `status` and `show-winners` refuse a missing or empty study directory and name the path they checked.

### Validate and preview

`validate` checks the config and reads no recorded study. `run --dry-run` also compares the recorded trainer and search settings. Both reports give the objective and extractor settings, evaluation-point check, observations, environment, working directory, artifact root, storage and tracker. The phase table gives trial targets, samplers and seeds, parallelism, GPU policy and inheritance. Under each phase, a `searches KEY:` line says what every searched key ranges over: up to eight choices are listed and a longer list is counted, with its lowest and highest value when numeric, while an int or float range gives its bounds, `log scale` and step with the number of values, because the sampler picks the values at run time. Notes on repeats and grid order follow. Config warnings follow the table. A run prints the same config warnings once when it starts, after the banner and before the first progress line, and records them in `run.log`. Both use the [launch GPU checks](#gpu-isolation). The `validate` report puts GPU notes and warnings under the phase's table row. The dry run puts them under the phase's `plan` entry. Extractor declarations wrap between fields to preserve pattern whitespace.

A passing `validate` prints a copyable `phasesweep run CONFIG --dry-run` command. Printed commands stay on one line, and wrapping preserves whitespace inside backticked spans verbatim. A config path that starts with `-` gets a `./` prefix, and an argument with a newline or another control character uses the bash and zsh form `$'...'`, as in `$'--note=first\nsecond'`.

The dry run reports finished, remaining and [rerun](#interrupted-trials-rerun) counts from one read-only journal snapshot. A met or accepted partial target under the same reading settings supplies its recorded winner to children. If re-reading or new trials could change an inherited value that selects a child's recorded study, the total leaves that child's launch count open. The `example commands` section names the unresolved keys and the parent that must publish, as in `(placeholders until 'architecture' selects model.name)`. Keys the child sets itself use their actual values.

A dry run's `plan` section gives each phase's verdict, such as `would launch 4 trials` or `nothing to run, 4 trials already finished`. A phase that would [take trials from a parent's winner](#reuse-the-parents-result) says `would launch 1 trial and take 1 from depth's winner`, `would launch 3 trials, 1 of them a rerun, and take 1 from depth's winner` or, with nothing to launch, `would take 1 trial from depth's winner and launch none`, and an `(N already finished)` clause counts the trials earlier runs finished, their takes included. The packaged starter's second phase reads `would launch 1 trial and take 1 from depth's winner` even before `depth` has run.

When the parent's winner is known from recorded measurements, including a result it takes from its own parent, the dry run checks the child's actual cells. For a parent that has yet to run or to be re-read, it still counts the take unless it depends on the values that parent selects or the environment it ran under. That is so when the phase combines parents, when it fixes a key a parent has yet to choose, and when the parent holds trials that ran under another environment. The plan then counts the trial as a launch, or leaves the count open if the take would leave nothing to launch, and the run launches one trial fewer if it takes the winner.

Below the verdict are the study name, notes and warnings. Each preview warning appears once, under its phase or with the plan's warnings. The `total` counts launches and reruns, as in `would launch 30 trials (2 reruns) across 3 phases`, and names takes last: `would launch 3 trials across 2 phases and take 1 from a parent's winner`. Phases marked `skipped` by `--from-phase` stay out of the total. Both previews warn when another process holds the experiment lock, and the dry run adds that its counts can change until that process ends. When the lock probe fails, both warn that a launch would be refused. If no run has read a finished trial's result yet, the dry run refuses, and the next run reads it. While a run is active the refusal exits 75, because that run reads it. On refusal, both previews print warnings collected before the error, and the dry run omits the total.

When `n_trials` leaves room for [retries](#retry-fixed-configurations-and-grids), the phase's plan gives the planned launches and a note says how many retries could follow, at most one per launch. If none were needed, a later plan counts what finished, such as `nothing to run, 3 trials already finished` for three measurements with `n_trials: 4`. When re-reads make the launch count conditional, the upper bound covers re-read outcomes and retries together. A rerun that exits 0 in its trial's directory with nothing to score spends no trial and [starts again in a fresh one](#interrupted-trials-rerun), a launch the plan does not count.

For readable, settled studies, the dry run applies the run's checks and messages before previewing phases:

- Publication access, integrity and retained phase-history boundaries, on every storage backend.
- Study direction, failure-policy state and the lowest target each study's records allow.
- [Abort recovery](#timeouts-cleanup-and-continuation), accepted partial results and a feasible winner on replay.

Several refused studies produce one combined refusal. Before phase previews, the dry run compares each reached study's config with the recorded one. For phases that would launch, it checks the [trainer's environment cohort, directory and program](config.md#trainer-contract) just as a run does before allocating trials. The cohort includes recorded `RUNNING` trials. An inheriting phase uses the study its known inherited values address. If a phase with recorded studies still has placeholder values, the preview gives a sample command and leaves launch checks to the run.

The dry run accounts for [kept attempts in other reading studies](#correct-a-reading-setting) that would fill the study's next trials, by walking those trials the way a run does, once assuming every re-read measures within the current bounds and once assuming every one fails. For adaptive samplers it counts only attempts inside the target search space. Each projection reads the target after its re-reads, so a draw whose re-read would fail counts the retry the target's remainder owes it. The preview leaves the launch count conditional when the two disagree, and [starts it at 0](#correct-a-reading-setting) when either is refused. When both are refused, the dry run refuses too (exit 1). Both run modes check the trainer before reading when a launch is inevitable. A live run checks whether it can launch any remaining work once the readings are known.

When the ledger cannot be read, the dry run ends with the error and exit status a run gives. For a stale `RUNNING` trial with a recorded outcome or trainer exit, the dry run projects recovery and checks whether kept attempts cover the remaining work, including queued reruns. See [interrupted trials](#interrupted-trials-rerun) for the recovery guidance.

The dry run checks recorded evidence as a run does and leaves attempt recovery to the live run. `validate` checks the trainer directory and a trial program written with a `/`. The dry run and launch also check a program found through `PATH`. See [trainer contract](config.md#trainer-contract) for how programs resolve and [continuation](#timeouts-cleanup-and-continuation) for which published ancestor results `--from-phase` requires. Inspection reads only current-format local experiments.

### Read status

`status CONFIG` prints trial counts and publication identity as YAML: `workdir`, [`ledger_path`](#inspect-the-ledger-with-optuna), `current_generation_id` (the generation the root `generation.yaml` names), `published_generation_id` (the validated publication, or `null`), `represented_generation_id` (the current generation, falling back to the publication), `is_published`, and `publication_integrity`, which is `ok`, `absent`, `failed` or `permission_denied`, with `publication_error` beside the last two.

Each phase entry starts with its `name`, then `trials` counts `COMPLETE`, `INFEASIBLE`, `FAIL`, `INTERRUPTED`, `RUNNING` and `WAITING`, listing only states that occur. `COMPLETE` counts feasible measured trials; infeasible measurements spend `n_trials` like failures. `generation_trials` counts attempts allocated in the represented generation, including those stopped before launch. Each counts in the study that allocated it. The cumulative counts describe the addressed study, including values it re-read. Each phase also gives `n_trials`, the finished trials the engine completes the phase at (the configured `n_trials`, or fewer once no failure needs the extra [retries](#retry-fixed-configurations-and-grids)), `trial_data_available` (whether its trials could be read from the ledger), `published_study_unavailable` (true when the ledger no longer holds its published winner's trial or counts, which [a run refuses](#storage-and-locks)), `interrupted_reruns` (finished trials that rerun an interrupted trial whose trainer launched), `interrupted_reruns_earlier_attempt` (those scored from an earlier attempt's result), `taken_trials` (shown only for a phase that [took trials from a parent's winner](#reuse-the-parents-result); they count in `trials` but not in `generation_trials`) and `winner`, the chosen winner path or `null`. `winner_generation_id` identifies the generation holding the selected winner record, which can be newer than the measurement, `winner_is_published` says whether it belongs to the validated publication, and `winner_config_matches_current` reports semantic agreement with the loaded config (`null` when unknown). These labels belong to each phase: a later unfinished generation can contribute a new winner for one phase while another retains its published winner. Top-level `is_published` describes the represented generation, rather than every chosen winner's source.

Both status formats use the parent winners the current config can replay to select a child's trial rows and continuation diagnostics. The [continuation checks](#resolve-a-changed-study-or-trainer-environment) use the recorded trainer directory when `execution.cwd` is unset. For each parent still choosing a value the child inherits, status uses its last recorded value and says that the next run selects that parent's winner again, unless the child's notice is about a re-read. A refusal applies only once those inherited values are known. A phase whose `n_trials` is below what its study records, or whose recorded abort or failure streak would refuse a run, or that reached its target without a winner, gets a comment before the YAML, whether or not a run is active: the text `run` prints, with a `# fix:` line where that refusal has one. An abort or streak that would follow only from how a trial still recorded `RUNNING` settles is not shown: the next run settles the trial and reports it beside the trial's failure reason. While another process holds the experiment lock, status prints one `# Another phasesweep process is using experiment` comment instead of any notice about the next run, such as a pending parent winner or re-read. A winner the experiment has not published yet reads `winner_is_published: false`. Invalid failure-policy state gets its own diagnosis beside other phases' comments. All of these stay comments, so the output remains one YAML document with the trial counts and publication verdict.

Trials recorded RUNNING while no PhaseSweep operation holds the experiment lock were left by a run that stopped before recording them: one killed without cleanup, or one that ended before scoring a finished trial because its tracker gave no answer or a deadline cut the read. Both status formats count unsettled trials across every reading study of each configured phase, even when the current metric addresses an empty study. They first print one comment for them, which says that the next run [waits for a trainer still running](#interrupted-trials-rerun) and reruns only a trial that left no result. Both formats omit this comment while a run is active or the lock cannot be probed. The trial data and publication verdict remain readable when the probe fails. Each call probes the lock at most once.

An MLflow experiment adds its pending and delivered [upload](mlflow.md#result-delivery-and-recovery) counts.

`status CONFIG --trials` prints human-readable trial tables, one per phase. For machine-readable rows, use `trials.csv`.

- **Generation.** `published generation ID` or `unpublished generation ID` identifies the generation behind the winner marks. If the producing config has drifted, the line adds `(does not match the current config)`. A marked row can therefore be `INFEASIBLE` under edited bounds. When generations differ by phase, each heading gets a `winner from published generation ID` line. Finished phases can have marked winners while later phases are still running, before the generation publishes.
- **Progress.** The heading, such as `depth: 2 of 2 trials, eval_loss (lower is better)`, gives spent trials, the target the engine completes the phase at (status YAML's `n_trials`), the configured metric label and its ranking direction. Waiting and running trials, and interrupted trials no rerun has replaced yet, follow in parentheses, as in `lr: 1 of 6 trials (1 running, 1 interrupted), eval_loss (lower is better)`. A phase that took trials from a parent's winner opens the parentheses with them, as in `learning_rate: 2 of 2 trials (1 taken from depth), eval_loss (lower is better)`. Changing `metric.name` relabels the values. Changing `metric.goal` can require a [re-read](#correct-a-reading-setting), which a notice under the heading announces.
- **Diagnostics.** A phase that would refuse a run for an abort or a failure streak, or that reached its target without a winner, prints what `run` says under its heading. A malformed failure-policy or partial-timeout record adds its diagnosis and keeps the rows.
- **Columns and order.** The leading `winner` marks belong to the winner's selecting study and include every member of a winning repeat group. Then come `trial`, the objective, the parameter columns in config order with the repeat key last, any extra recorded parameters, the [repeat group](#repeat-groups) and [observed values](config.md#report-only-observations) when applicable, `state`, `time`, `rerun of` once a rerun exists, `taken from` once the phase took a trial, which names the original training trial as `depth trial 0` and reads `-` for the rest, and `code` when the phase's trials ran under more than one [trainer code state](#trainer-code-state). Rows sort by categorical choice order (unlisted values follow) or numeric parameter value, from the leftmost parameter column to the right. Missing values come last and appear as `-`. Trial numbers break ties.
- **Outcomes and directories.** The table displays Optuna trial states, with `INFEASIBLE` for a measurement outside current bounds and `INTERRUPTED` for an interruption. Reasons appear below their rows as `reason:`. The `code` column labels each state `c1`, `c2` and so on, in order of its first trial, with `-` for a trial that recorded none; under the rows, `code c1: commit ID` names each label's short commit, and a state with uncommitted changes gives its patch path on the next line. Under those, each winning member's directory appears as `winner trial N directory:` relative to the working directory, else under `~`, else in full. Long paths get an unwrapped line of their own. A [repeat group summary](#repeat-groups) follows the rows under the same marks, parameters and sort.
- **Time and precision.** `time` uses the recorded trainer duration through root exit or cancellation, excluding helper cleanup. It shows `-` when no duration was recorded. The table uses six significant digits for measurements, four for float params (full notation from 10000), and one decimal place with `s` for time under a minute, then `2m05s` or `1h02m05s`. `trials.csv` and `winner.yaml` keep the exact measurements.

Tables keep their natural width. Prose wraps using `COLUMNS`, then the terminal size, then 80 columns. On a terminal the winner row is bold with a green `winner` marker. Redirection or a nonempty `NO_COLOR`, `0` included, disables styling. With `storage: null`, each phase heading says there is no ledger and points to its last `trials.csv` once written. A corrupt or unreadable publication still yields tables, followed by the plain `status` error and exit status. For plots and the dashboard, see [Inspect the ledger with Optuna](#inspect-the-ledger-with-optuna).

### Read winners

`show-winners CONFIG` reads each phase's usable winner from the current generation, falling back to its validated published winner when that generation has none. It does not search older unpublished generations. A `# winner generation:` line says which generation holds a winner, and whether it is published, only when that generation or the one that trained the winning trial differs from the generation shown. Both published and unpublished results keep their producing metric, phase plan, annotations and, with `override_format: argparse`, `trainer_config` base; a comment marks a generation or phase that no longer matches the current config. Config-agreement labels compare the producing phase plan with the corresponding prefix of the loaded configuration: appended pending phases preserve agreement, while changes to producing phases or metric semantics do not. With `execution.cwd` unset, the labels from `show-winners` and `status` judge the trainer directory the generation recorded, so a read from another directory still matches; `run` and `run --dry-run` compare the directory they start in, where the trainer would run.

Each phase prints its comment, objective, params, effective overrides, completion flags, observations, repeat spread and confound summary, or `(no winner yet)`. A winner whose trial recorded its code state adds `# winner code:` with the full commit its trial launched under, from the trial's own [code state](#trainer-code-state), so a winner carried from an earlier generation shows the code that produced it; uncommitted changes add the path of their patch. Under `storage: null` no ledger keeps the trial, so the commit comes from the state the winner's `code_revision` check lists for it, and a winner whose check is `n/a`, as with a single ranked trial, gets no line.

`tie_groups` lists repeat configurations within the [noise band](#confound-verdicts) with their params, gap, pooled standard error of the difference and threshold. For `reduce: median`, it lists exact ties at gap 0 with a null standard error and threshold. A null `tie_groups` means the retained trial details are unavailable. `cost_advisory_status` distinguishes `not_configured`, `unavailable`, `no_cheaper_configuration` and `available`. See [search advisories](#a-winner-at-the-edge-of-the-search) for `edge_advisory`, `edge_advisory_status` and `inherited_advisory`.

`show-winners` prints floats to twelve significant digits. Retained records, `trials.csv`, `winner.yaml` and MCP numeric results keep their stored values. See [repeat groups](#repeat-groups) for choosing a member checkpoint. The `# full record:` path contains the retained evidence. A single-trial winner also prints its winning `trial_dir` beside that line; repeat winners list each member's directory. A winner [taken from a parent](#reuse-the-parents-result) names the original training directory there. With persistent storage, `status --trials` also shows winner directories for the study it lists.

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

`params` contains what this phase sampled. `effective_overrides` also contains inherited and fixed values applied to the trainer's base configuration. See the [output layout](#output-layout) for result files.

> [!TIP]
> You can run `status` and `show-winners` during a sweep. See [storage and locks](#storage-and-locks) for the brief idle probe used by `status`.

See [MCP results](mcp.md#reading-status-responses) for inspection of detached runs by run ID.
