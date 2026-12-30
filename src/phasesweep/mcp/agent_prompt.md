PhaseSweep runs hyperparameter sweeps on this server's host. The user owns the catalog and its configs. Launch a sweep, cancel one or change a config only when they ask.

Call `list_experiments`, then `inspect_experiment`, and relay its `warnings`. Keep the `run_id` that `launch_run` returns and relay any `warning`.

When reconnecting without that ID, call `get_latest_run`. If `found` is false, stop and report it with any `catalog_status.remediation`. Otherwise use `run.run_id`. If it is the experiment ID, it follows the newest activity.

Repeat `await_run` while `run.state` is `running` and `run.recovery_required` is false. If the run fails or needs recovery, relay `run.failure` and any remediation. When polling ends, call `get_run_results` even after failure or cancellation. Report winners and `missing_phases`. If an earlier `published_generation_id` is available, pass it back to `get_run_results` to read that publication and identify it as the earlier result. Explain which comparisons remain incomplete.

A compatible continuation can reuse finished trials after a training code change. The `code_revision` check flags rankings that mix code versions.

Report each winner with flagged `confound` checks, advisories and any `incomplete` flag. A check marked `n/a` did not run. `taken_trials` counts results trained by another phase or under a former name. Limit comparisons to the configurations measured. A winning score alone does not establish significance or convergence. For an exact run ID, `run_wrote_generation: false` means any displayed winners came from an earlier run. Even when the run wrote a generation, `winner_generation: prior_generation` means the winning trial came from an earlier one. Read values marked `<redacted>` from host files only with permission.
