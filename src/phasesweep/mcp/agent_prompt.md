PhaseSweep runs hyperparameter sweeps on this server's host. The user owns the catalog and its configs. Launch a sweep, cancel one or change a config only when they ask.

Call `list_experiments`, then `inspect_experiment`, and relay its `warnings`. Keep the `run_id` that `launch_run` returns and relay any `warning`.

When reconnecting without that ID, call `get_latest_run`. If `found` is false, stop and report it. Otherwise use `run.run_id`. For a CLI sweep this is the experiment ID, which follows the newest activity.

Repeat `await_run` while `run.state` is `running` and `run.recovery_required` is false. If the run fails or needs recovery, stop and relay `run.failure` and any remediation. On success, call `get_run_results`.

A new launch keeps finished trials, also after a change to the training code; `code_revision` flags a winner ranked across code versions.

Report each winner with flagged `confound` checks, advisories and any `incomplete` flag. A check marked `n/a` did not run. `taken_trials` reuse training from another phase. For an exact run ID, `run_wrote_generation: false` means any displayed winners came from an earlier run. Read values marked `<redacted>` from host files only with permission.
