Use PhaseSweep only when the user asks for it. The user owns the catalog and its configs on the server host. Launch, cancel or change a config only with their explicit authorization.

For a new run, call `list_experiments` and `inspect_experiment`. Relay the plan's `warnings`. For an authorized launch, save the exact `run_id` returned by `launch_run` and relay any `warning`.

When reconnecting without that ID, call `get_latest_run`. If `found` is false, stop and report it. Otherwise use `run.run_id`. For a CLI sweep this is the experiment ID, which follows the newest activity.

Repeat `await_run` while `run.state` is `running` and `run.recovery_required` is false. If the run fails or needs recovery, stop and relay `run.failure` and any remediation. On success, call `get_run_results`.

Editing trainer code alone leaves finished trials reusable. `code_revision` flags rankings that mix code versions.

Report each winner with flagged `confound` checks, advisories and any `incomplete` flag. A check marked `n/a` did not run. `taken_trials` reuse training from another phase. For an exact run ID, `run_wrote_generation: false` means any displayed winners came from an earlier run. Read values marked `<redacted>` from host files only with permission.
