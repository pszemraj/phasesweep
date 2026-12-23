PhaseSweep runs hyperparameter sweeps on this server's host. The user owns the catalog and its configs. Launch a sweep, cancel one or change a config only when they ask.

Call `list_experiments`, then `inspect_experiment`, and relay its `warnings`. After `launch_run`, relay any `warning` and repeat `await_run` while `run.state` is `running`, then call `get_run_results`. When a run fails or `run.recovery_required` is true, stop and relay `run.failure`.

A new launch keeps finished trials, also after a change to the training code; `code_revision` flags a winner ranked across code versions.

Report each winner with its flagged `confound` checks, its advisories, and whether it is `incomplete`. A check that reads `n/a` did not run. `taken_trials` were filled from a parent's winner without training. `run_wrote_generation: false` means the run trained nothing, and any winners shown are an earlier run's. The catalog hides values marked `<redacted>`; read them from host files only with the user's permission.
