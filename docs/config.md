# Configuration guide

A configuration is one UTF-8 YAML mapping with the trainer's base inputs, an objective metric, and an ordered list of phases. Duplicate keys and unknown schema keys are refused. Use [`phasesweep validate CONFIG` and `phasesweep run CONFIG --dry-run`](runtime.md#validate-and-preview) to check a config and preview its launches.

Field types, defaults and validation constraints are in [config_reference.yaml](../src/phasesweep/config_reference.yaml) and available through [`phasesweep explain`](#reference-lookups). For runnable YAML, start with a [template](#templates) or [example.yaml](../examples/example.yaml) for one local CPU toy-trainer attempt. Relative `workdir`, journal and `execution.cwd` paths resolve from the YAML file's directory after following any symlinks to the file. An `Experiment` built directly in Python uses the process working directory. See [run-time overrides](#run-time-overrides) for `--set` and the [MCP operator guide](mcp.md#the-catalog) for separate catalog paths.

## Reference lookups

In a checkout, the reference and template links open the matching local guides. `phasesweep explain`, MCP `explain_config` and generated templates link to the installed release tag on GitHub, or to `main` for development and editable installs.

`phasesweep explain` lists the top-level keys. Use `phasesweep explain --notes` for file-wide conventions and `phasesweep explain KEY` for the key's nested fields and applicable shared rules; a field of one variant, such as `phases[].gates[].metrics`, comes after that variant's `type` entry, which states what the variant requires. A configuration error in the value of a documented key ends with that key's lookup command, and `phasesweep explain` with an unknown key suggests the closest documented names. For example, asking about `phases[].observations` points to `observe` at the top level. A config that sets an unknown key is refused with the closest documented one: a top-level `inherit_env` gets `execution.inherit_env`. MCP offers the same reference through [`explain_config`](mcp.md#tool-workflow).

`phasesweep explain phases` lists the immediate phase fields compactly. Narrow it with a path such as `phasesweep explain 'phases[].sampler'`; `phases.sampler` and `phases.0.sampler` are equivalent. Dotted trainer keys also resolve, for example `phasesweep explain 'phases[].search_space.optimizer.lr'`. Quote keys containing brackets so the shell does not expand them.

## Templates

`phasesweep init --template NAME` writes `NAME.yaml`. Use `-o PATH` to choose a file or directory. An existing directory or a path ending in `/` receives `NAME.yaml`; missing directories are created. Existing files are never overwritten. `phasesweep init --list` lists the templates. Most run as written with `phasesweep run NAME.yaml` on the packaged CPU trainer. The `mlflow` template needs a [tracking server and an experiment](mlflow.md#run-the-cpu-example-locally). Replace the command, trainer keys, and extractor for your trainer. Templates set `execution.cwd: .` to anchor the trainer working directory to the YAML file.

| Template | Purpose |
| --- | --- |
| `starter` | Two chained phases, depth then learning rate, on the toy trainer. The default. |
| `argparse` | A trainer that takes `--key=value` flags, with a seeded random learning-rate search. |
| `architectures` | Independent phases that fix each architecture's model keys and run a small learning-rate grid. See [comparing options](#comparing-options-and-handing-the-best-on). |
| `chained` | A seeded random learning-rate search, then a phase that inherits it and searches a key the first phase only fixed. |
| `mlflow` | Native MLflow metrics, managed run ownership and two chained CPU phases. |
| `noisy` | Eight log-spaced learning rates, a viability bound and a report-only observation. See [noisy objectives](#noisy-objectives-and-small-budgets). |

## Experiment YAML

Choose a stable `experiment` name. It identifies the study, artifact tree, and lock.

```yaml
experiment: model_search
storage: auto
workdir: ./runs
provenance:
  data: dataset-2026-09
  torch: "2.9.1"
trial_command: "python train.py --config {config_path}"
trainer_config:
  model: {depth: 8}
  optimizer: {lr: 0.0003}
metric:
  name: validation_loss
  goal: minimize
  extractor:
    type: json_envelope
    objective_name: validation_loss
    split: validation
    policy: final
phases:
  - name: depth
    n_trials: 3
    sampler: {type: grid}
    search_space:
      model.depth: {type: categorical, choices: [6, 8, 10]}
  - name: learning_rate
    inherits: [depth]
    n_trials: 4
    sampler: {type: random, seed: 7}
    search_space:
      optimizer.lr: {type: float, low: 0.00001, high: 0.001, log: true}
```

The default `storage: auto` creates a [resumable local study](runtime.md#storage-and-locks). Set `storage: null` for a disposable run. Use `phasesweep explain storage` for journal path syntax. See [concurrent sweeps](runtime.md#journal-access-and-host-locks) before setting `allow_concurrent_sweeps: true`.

Use `provenance` for inputs the [recorded Git state](runtime.md#trainer-code-state) misses, including dataset and dependency versions, untracked files and code outside the trainer's work tree. Update a value when its input changes. See [which settings the study compares](runtime.md#resolve-a-changed-study-or-trainer-environment) and the [`code_revision` verdict](runtime.md#confound-verdicts).

## Phase composition

Phases run in declaration order. `inherits` names earlier phases whose winning override values become inputs to the child. Without it a phase is independent. The trainer owns initialization and checkpoint loading.

Each exported key has an origin. Two paths can carry a key from the same origin. When parents supply a key from different origins, even with equal fixed values, the child must fix it in `fixed_overrides` or use it as `repeats.key`. Reordering `inherits` preserves the inputs, study and validity of an existing publication.

A local fixed, sampled or repeat value replaces the inherited value and removes it from the study's inherited inputs. A child can search a new key or one it inherits as fixed. It cannot search a key it inherits as sampled, even through several phases. If an intermediate phase fixes that key, it becomes the new origin and its children can search the key again.

To reuse a parent's result, include the value it received for each key the child searches. A new child search tries that configuration first if every value fits. PhaseSweep looks for each value in the parent's overrides, then in `trainer_config`. If the trainer inputs and tracked environment match and the child can score the result, it counts toward `n_trials` without a new launch. See [which trainer inputs match](runtime.md#reuse-the-parents-result).

`validate` and `run --dry-run` warn when a search excludes an inherited value or expects the same nonzero number with a different type. For example, a float search skips the inherited starting point if a parent ran with `weight_decay: 1`. A partial search may never try `1.0`. Before the first run, write `weight_decay: 1.0` in `trainer_config` or the `fixed_overrides` of the phase named in the warning. If that phase has already trained, keep its original input to preserve its results. Numeric zeros match across types.

The plan skips these warnings for keys a parent uses as a repeat axis and values that need runtime substitution. When unknown trainer defaults alone prevent reuse in a finite search, the plan lists the missing keys. Set those defaults explicitly before the first run. For example, nest `lr` under `optimizer` in `trainer_config`. A literal `optimizer.lr` key that a phase also sets is refused.

`phasesweep explain phases` prints the load-time rules on which keys a phase may fix, search or inherit, such as that `optimizer` and `optimizer.lr` cannot coexist, and `phasesweep explain 'phases[].name'` the naming rules.

To run a list of fixed configurations, use one phase per configuration with `fixed_overrides`, an empty `search_space`, no `repeats` and `n_trials: 1`. See [repeats](#repeats) to measure one configuration several times and [retry rules](runtime.md#retry-fixed-configurations-and-grids) to replace a failed attempt.

```yaml
phases:
  - name: architecture
    n_trials: 2
    sampler: {type: grid}
    search_space:
      model.depth: {type: categorical, choices: [6, 8]}
  - name: optimizer_a
    inherits: [architecture]
    n_trials: 2
    sampler: {type: grid}
    fixed_overrides: {optimizer.family: adamw}
    search_space:
      optimizer.lr: {type: categorical, choices: [0.0001, 0.0003]}
  - name: optimizer_b
    inherits: [architecture]
    n_trials: 1
    fixed_overrides: {optimizer.family: sgd}
  - name: resolved_comparison
    inherits: [optimizer_a, optimizer_b]
    n_trials: 1
    fixed_overrides: {optimizer.family: adamw}
```

![Phase architecture searches model.depth and picks 8. Phases optimizer_a and optimizer_b inherit depth 8 and fix optimizer.family to adamw and sgd. Phase resolved_comparison receives model.depth through both parents from one origin. It fixes optimizer.family to resolve two origins and inherits optimizer.lr from optimizer_a.](images/phase-inheritance.svg)

`model.depth` reaches the last phase twice from one origin, so nothing needs settling. `optimizer.family` has two origins, so validation refuses the phase until it fixes that key, and its `adamw` becomes the origin for phases that inherit it.

### Comparing options and handing the best on

To pass the winning option to a child, put the options in one categorical search key, such as `model_name_or_path`. A phase has one set of fixed overrides. Options that require different fixed keys need separate phases, as in the `architectures` template. Compare those winners with `phasesweep show-winners CONFIG` and choose one by hand.

### Stopping between stages

Use the [staged-run workflow](runtime.md#run-in-stages) to review winners before appending later phases without rerunning the finished stages.

### Run-time overrides

Derive a smoke run without copying or editing its YAML:

```bash
phasesweep init --template argparse -o smoke-source.yaml
phasesweep run smoke-source.yaml --dry-run --set workdir=/tmp/phasesweep-smoke \
  --set experiment=smoke --set phases.0.n_trials=1
```

`validate`, `run`, `status`, `show-winners`, `prune` and `sync-tracking` accept repeated `--set KEY=VALUE` assignments. `mcp init-catalog --from` reads the file as written. Values use the same [strict YAML parsing and scalar types](#search-spaces-and-samplers) as the config file. Later assignments win, and replacing a whole block or list still leaves the final config subject to normal validation. The source YAML stays unchanged. A run that writes a generation saves the derived `config.snapshot.yaml`. Keep a raised `n_trials` override in later runs or move it into the file to [continue the study](runtime.md#timeouts-cleanup-and-continuation).

A `KEY` is a path of steps:

| Step | Meaning | Example |
| --- | --- | --- |
| `name`, joined by `.` | A mapping key without dots, brackets or `=` | `env.NOTE`, `execution.cwd` |
| `.N` or `[N]` | The list element at zero-based position `N` | `phases.0.n_trials`, `phases[0].n_trials` |
| `[NAME]` | The only list element with that name when the assignment runs. Use an index if a rename makes the name ambiguous. | `phases[learning_rate].n_trials` |
| `[KEY]` | The mapping key `KEY` taken verbatim, so it may contain dots, brackets or `=` | `phases[learning_rate].search_space[model.n_layers].choices` |

Inside `[...]`, write `\]` for a literal `]` and `\\` for a literal `\`. On a list, digits inside brackets are a position, so a phase whose name is all digits is addressed by position. A malformed bracket, an unknown name, an index past the end, a non-numeric dotted step on a list (`phases.lr`) and a step into a scalar or `null` value are refused when `--set` is read. These path errors quote the argument's key and link to this section. Quote the argument in the shell, because `[` and `]` are glob characters.

A mapping key that the config does not have is created, so an absent optional block can be filled in and `trainer_config` takes any new key. A phase's `fixed_overrides` and `search_space` take whole trainer keys, so there a dotted step that would create a key with more steps after it is refused, and the refusal prints the bracket form: `phases[NAME].fixed_overrides.optimizer.weight_decay` would add a key `optimizer` whose mapping replaces the trainer's whole `optimizer`, while `phases[NAME].fixed_overrides[optimizer.weight_decay]` sets that one value. An assignment changes only the addressed path, even when a YAML anchor shares the same mapping or list with another part of the config. A misspelled schema key is refused as an unknown key, as it is in the file. A block written as `null` is not absent: replace it whole, as in `--set 'phases[NAME].repeats={key: seed, values: [0, 1]}'`.

Paths inside `--set` retain the YAML file's directory as their base, including `--set workdir=...`. To derive an independent run from a config with an explicit journal, use `--set storage=auto` or a fresh journal path with a fresh artifact root. See [inspection commands](runtime.md#inspection-commands) for how to check the resulting paths.

## Search spaces and samplers

`search_space` maps dotted trainer-config paths to `float`, `int`, or `categorical` parameter objects. A key whose last dotted component is `seed`, `data_seed` or `random_state` is refused: a searched seed lets seed noise win as if it were a configuration. Fix it in `fixed_overrides` or `trainer_config`. To compare finalists across seeds, use [repeats](#repeats).

Use a trainer that rejects unknown settings. PhaseSweep passes search keys through to the trainer, and [equal scores](runtime.md#confound-verdicts) alone cannot prove a misspelled key was ignored.

> [!IMPORTANT]
> YAML determines the types of `trainer_config`, `fixed_overrides`, categorical `choices` and `repeats.values`. Bare `1e-3` and `1.0e3` are strings. Write `0.001` or `1.0e-3` for a float. Quote strings such as `"yes"`, `"off"` and `"~"` to keep their types. Numeric schema fields such as `low`, `high` and `step` accept `1e-5`. The [plan warnings](runtime.md#validate-and-preview) flag a string such as `1e-3` and give the spelling YAML reads as a number, `1.0e-3`, even for a deliberately quoted string. Quote text containing a colon followed by a space. Parse errors name the file and line.

A search space is finite if each key is categorical, an integer range or a float range with a `step` or equal bounds. A float range with distinct bounds and no `step` is continuous. For a stepped float range, the sampler records and launches the decimal lattice point, so a step from `0.05` by `0.1` trains at `0.15` under every sampler. For very fine steps, if Optuna accepts only its floating-point sum, PhaseSweep keeps that exact value for training and reuse. An inherited value must match the point the sampler can draw. If Optuna rejects both spellings of a grid point, validation names the key and the point so you can adjust the bounds or use a larger step. For a non-grid range with more than 4,096 points, validation checks whether floating-point rounding stays within Optuna's tolerance across the range. If it cannot establish this, increase the step or narrow the range. In a finite space, the sampler draws each configuration at most once. After exhausting the space, a phase can only [retry failures](runtime.md#retry-fixed-configurations-and-grids).

`grid` shuffles configurations using the sampler seed. Its 4,096-cell limit includes repeats. Every float needs a `step`, even with equal bounds. For logarithmic spacing, supply categorical choices because `grid` rejects `log: true`. Set `allow_partial_grid` to run fewer trials than the grid has cells.

See `phasesweep explain 'phases[].sampler'` for valid settings and [Noisy objectives and small budgets](#noisy-objectives-and-small-budgets) for choosing a sampler.

`sampler.seed` defaults to `0` and controls the search, independently of the trainer seed. Set it to `null` for unseeded `random`, `tpe` or `cmaes` draws only with `storage: null`. See [what a search edit or rename keeps](runtime.md#rename-split-or-merge-a-search) and [how to budget for new values](runtime.md#retry-fixed-configurations-and-grids). Adding a key with one choice that matches every trial's input requires no extra training.

### Repeats

Most phases run one trial per configuration; [Noisy objectives and small budgets](#noisy-objectives-and-small-budgets) explains when `repeats` is worth its cost.

`repeats` assigns one trial per value of a key, often a trainer seed. It ranks complete, feasible groups by their configured mean or median. Set a target of `N * R` to cover `N` configurations with `R` repeat values. An empty `search_space` is one configuration.

- With `grid`, the target must cover every cell and repeat.
- With seeded `random`, the target must be at least `R`. A remainder beyond whole groups can pay for retries.

Only these two samplers support repeats, and both disallow `allow_partial_grid: true` with them. See [how retries and new groups spend extra slots](runtime.md#retry-fixed-configurations-and-grids).

A comparison of three architecture finalists, ranked by their mean over three seeds, then a single-seed learning-rate search on the winner (nine trials for the comparison, then eight):

```yaml
experiment: architecture_finalists
storage: auto
workdir: ./runs
provenance:
  data: dataset-2026-09
trial_command: "python train.py --config {config_path}"
metric:
  name: validation_loss
  goal: minimize
  min: 0.0001
  extractor: {type: json, path: result.json, key: validation_loss}
phases:
  - name: architecture
    n_trials: 9
    sampler: {type: grid}
    search_space:
      model.name: {type: categorical, choices: [small, medium, wide]}
    repeats: {key: seed, values: [0, 1, 2], reduce: mean}
  - name: learning_rate
    inherits: [architecture]
    n_trials: 8
    sampler: {type: random, seed: 7}
    fixed_overrides: {seed: 0}
    search_space:
      optimizer.lr: {type: float, low: 0.00001, high: 0.001, log: true}
```

Both samplers assign each group's repeat values consecutive [draw positions](runtime.md#interrupted-trials-rerun) in listed order. With `n_jobs: 1`, a deadline can cut short at most one group that is still running its initial draws.

When comparing multiple configurations, set `max_consecutive_failures` above the group size so one failed group cannot abort the phase by itself. The plan warns if the limit is too low. A winner exports no repeat key, so its child uses its own repeat, fixed, or default value. See [repeat groups](runtime.md#repeat-groups) for ranking and reporting and [which edits keep the study](runtime.md#resolve-a-changed-study-or-trainer-environment) for `reduce`.

For a mean-repeats comparison, `cost_key` can name a numeric sampled parameter whose smaller values cost less, for example `cost_key: num_train_epochs`. See the [cost advisory](runtime.md#confound-verdicts).

## Noisy objectives and small budgets

When one run's metric moves with the seed, or a trial is expensive enough that a phase affords a handful of them, start with more distinct values, one trial each, and read the trend across them. Try the runnable [`noisy` template](#templates).

Add a value while the promising region, its slope or curvature, or an interaction between parameters is unresolved. Add a seed when run-to-run noise or instability limits a choice between credible candidates. Compare what the same runs would show as new values. Reading a trend across values assumes the objective changes smoothly between neighbors and the noise is similar across them. State these assumptions when a conclusion rests on them. For an independent estimate of the selected configuration's performance, retrain on seeds outside the search.

[Hertel, Baldi and Gillen (2020)](https://arxiv.org/abs/2007.14604) illustrate the trade on small reinforcement-learning tasks. In their 100-run PPO2 Cartpole search, selecting from one run per configuration gave mean reward 139.1 on 20 fresh seeds, compared with 123.0 for three runs per configuration and 105.7 for five. Some other comparisons in the study favored repetition. The results do not cover language-model training.

- **Read the trend across distinct values.** Ten learning rates with one trial each can expose a peak that two rates with five seeds cannot locate. Look for worse values on both sides of the promising region. See the [numeric-edge advisory](runtime.md#a-winner-at-the-edge-of-the-search).

  Use a dense `grid` of log-spaced categorical choices, or seeded `random` over a float range with `log: true`, a positive `low` and no `step`. Inspect [trial results](runtime.md#read-status) to see whether neighboring values support the winner. PhaseSweep ranks the measurements directly, and `trials.csv` keeps them in trial order.

- **Replicate when noise limits the decision.** Use [repeats](#repeats) to compare close discrete finalists or measure a chosen configuration's spread. Repeats spend trials that could go to new values. The standard error of a mean is `sd / sqrt(R)` for `R` independent repeats.

  For the [tie check](runtime.md#confound-verdicts), with pooled standard deviation 0.012 and a gap of 0.005, it takes about 46 seeds per configuration to clear the band. Three seeds resolve gaps near 0.027 with two configurations or 0.022 with five.

  Similar noise levels make pooling informative. A noisier configuration gets too narrow a band, and quieter ones get too wide a band. Near divergence, inspect the individual spreads before treating the tie verdict as decisive. See [how the tie check works without repeats](runtime.md#confound-verdicts).

  When the tie check flags a gap inside the noise band, use cost to choose between options. [Stop between stages](#stopping-between-stages) to decide before a child runs. Choosing by a held-out observation makes it a selection signal.

- **Audit one baseline if its noise affects a decision.** Leave `search_space` empty, set `sampler: {type: grid}`, and set `repeats` with `n_trials` equal to the number of values. Compare the group's score and spread in `phasesweep show-winners CONFIG`. The audit samples no parameters for a child to inherit.
- **Size TPE startup to the budget.** TPE proposes random values until it has `n_startup_trials` measurements, ten by default. COMPLETE and INFEASIBLE trials count, including measured inherited starting points, so failures extend startup. Use seeded `random` or lower `n_startup_trials` if the budget leaves no adaptive draws. TPE and CMA-ES learn from single trials, so pin the trainer seed if its variation would obscure the search.
- **Give TPE a score for a diverged run.** TPE learns nothing from a failed trial, and a NaN score fails the trial, so a search whose best values lie near divergence can spend its remaining trials on values that diverge. Have the trainer write a large finite loss for such a run. `metric.max` below that loss marks it `INFEASIBLE`, which TPE also steers away from. Do not do this for CMA-ES: it ignores failed trials safely, but a flat penalty can hold it in the diverging region.
- **Set a time limit.** Use `timeout_seconds_per_phase` with a trial ceiling you would accept running in full. Use `allow_incomplete_on_timeout: true` only if a [partial winner](runtime.md#timeouts-cleanup-and-continuation) is useful.
- **Set viability bounds from ordinary runs.** A bound inside their spread can create an `INFEASIBLE` streak and abort the phase. See [metric bounds](#objective-evidence-constraints-and-gates).
- **Keep held-out values report-only.** Use [`observe`](#report-only-observations), for example with [`report_objective(..., extra=...)`](#reporting-an-objective).

This time-boxed learning-rate search uses seeded random draws and a fixed trainer seed. Use `phasesweep status CONFIG --trials` to inspect the measured trend, including after a timeout.

```yaml
phases:
  - name: learning_rate
    n_trials: 40
    timeout_seconds_per_phase: 7200
    allow_incomplete_on_timeout: true
    sampler: {type: random, seed: 11}
    fixed_overrides: {seed: 1}
    search_space:
      optimizer.lr: {type: float, low: 0.00001, high: 0.001, log: true}
```

## Trainer inputs

Set `override_format` for the input your trainer accepts.

- `yaml_file` passes a complete YAML configuration through `{config_path}`.
- `argparse` sends flattened arguments through `{overrides}`. Put valueless flags such as `--do_train` directly in the command. The plan warns about boolean, list, and null values that common argparse flags do not parse as intended.
- `hydra` renders native tokens through `{overrides}`.
- `json_file` passes a complete nested JSON configuration through `{overrides_path}`.

PhaseSweep applies inherited, fixed, sampled, and repeat overrides to `trainer_config` in that order. An override replaces the whole value at its key. A YAML alias (`*name`) loads as a copy of its anchor's values, so an override at one position leaves the other at its base value. Put trial-specific values such as `output_dir: "{trial_dir}/out"` in `trainer_config`. Override and choice strings keep placeholders literal, which the plan warns about. See `phasesweep explain override_format` for rendering rules, `phasesweep explain trial_command` for placeholders and [output layout](runtime.md#output-layout) for generated inputs.

### Hugging Face argparse recipe

Use the Transformers v4.57.3 [example script](https://github.com/huggingface/transformers/blob/v4.57.3/examples/pytorch/text-classification/run_glue.py) with the matching library and [dependencies](https://github.com/huggingface/transformers/blob/v4.57.3/examples/pytorch/text-classification/requirements.txt). Follow the [source-checkout preflight](#source-checkout-preflight). The script takes valueless `--do_train` and `--do_eval` flags and scalar `--key=value` settings.

With `inherit_env: none`, set cache paths such as `HF_HOME` and `TORCH_HOME` in top-level `env`, or replace `none` with a list of the cache variables to inherit from your shell. Pass any needed `HF_TOKEN` or `WANDB_API_KEY` as described in the [trainer contract](#trainer-contract).

Save this as `hf_sst2.yaml`. It schedules four fine-tunes at four distinct learning rates with one fixed trainer seed, ranked by validation loss. `n_jobs: 1` runs them sequentially, using the default single-GPU policy when a GPU is available.

```yaml
experiment: hf_sst2
storage: auto
workdir: ./runs
provenance:
  trainer: transformers-v4.57.3-run_glue
execution:
  cwd: /absolute/path/to/transformers
trial_command: >-
  python examples/pytorch/text-classification/run_glue.py
  --do_train --do_eval {overrides}
override_format: argparse
trainer_config:
  model_name_or_path: distilbert/distilbert-base-uncased
  task_name: sst2
  output_dir: "{trial_dir}/hf"
  report_to: none
  max_seq_length: 128
  per_device_train_batch_size: 16
  num_train_epochs: 3
metric:
  name: eval_loss
  goal: minimize
  extractor: {type: json, path: hf/eval_results.json, key: eval_loss}
observe:
  - name: accuracy
    extractor: {type: json, path: hf/eval_results.json, key: eval_accuracy}
  - name: train_runtime
    extractor: {type: json, path: hf/train_results.json, key: train_runtime}
phases:
  - name: learning_rate
    n_trials: 4
    n_jobs: 1
    sampler: {type: grid}
    fixed_overrides: {seed: 11}
    search_space:
      learning_rate: {type: categorical, choices: [0.00001, 0.00002, 0.00005, 0.0001]}
```

The script saves `eval_results.json` and `train_results.json` under its `output_dir`, so these extractor paths read beneath `{trial_dir}/hf`. Accuracy and training runtime are report-only observations; the loss decides the winner. This JSON objective has `evaluation_point: n/a`; use the [`json_envelope` reporting contract](#reporting-an-objective) when the evaluated checkpoint and progress must be recorded.

Review `phasesweep validate hf_sst2.yaml` and `phasesweep run hf_sst2.yaml --dry-run` before launching `phasesweep run hf_sst2.yaml`. Model and dataset downloads and the four training runs belong to that launch.

## Objective evidence, constraints, and gates

The metric is a finite scalar extracted after the trainer exits successfully. Use the reader that matches the trainer's existing reporting:

- `json` reads a finite number at a trial-relative path and dotted key, such as `{type: json, path: result.json, key: eval.loss}`. A missing file on the first attempt or a non-finite objective fails the trial. Trainer JSON and `report_objective` extras can contain `NaN` or infinities in unrelated metrics. For example, an undefined correlation does not discard a finite validation loss.
- `wandb` reads a scalar summary key in a native W&B run. See [W&B setup and selection](#wb-evidence).
- `mlflow` selects one point from native metric history. See [MLflow setup and selectors](mlflow.md#select-metrics-and-require-evidence).
- `json_envelope` reads a [versioned result envelope](#reporting-an-objective) that binds the objective to a trial attempt, evaluation policy, checkpoint, and step.
- `log_regex` selects a number from a named capture in a trial-relative log. Use `stderr.log` for Python's default logging stream. A non-numeric match is reported with its line number and other numeric matches can still score. See `phasesweep explain metric.extractor` for the pattern and selection rules.

`constraints` use the same scalar readers. A measured bound violation makes a trial `INFEASIBLE`. A definite read error or a non-finite value fails it. Phase `gates` check required evidence such as `required_file`, `json_equals`, `json_scalar_bound`, `artifact_size`, `sha256`, `wandb_summary_required`, and [`mlflow_required`](mlflow.md#select-metrics-and-require-evidence). A failed check fails the trial even if a constraint already made it infeasible. See [pending evidence and tracker recovery](runtime.md#trial-execution-and-evidence), [failure reasons](runtime.md#following-a-run) and [how gates work after pruning](runtime.md#pruning-trial-directories).

`metric.min` and `metric.max` are inclusive viability bounds. Use them to exclude implausible scores such as zero loss from leaked evaluation data. TPE prefers feasible trials regardless of objective and keeps each trial's original feasibility for sampling. CMA-ES learns from the measured value even when infeasible, which the plan warns about. Random and grid ignore outcomes when drawing. See [how edits to bounds differ from edits to readers](runtime.md#correct-a-reading-setting).

Use trial-relative evidence paths. PhaseSweep normalizes them, so `./stdout.log` names `stdout.log`. The names `stdout.log` and `stderr.log` always refer to the streams captured in `<phase>/attempts/<attempt-id>/`, those of every attempt that trained in the trial's directory. `log_regex` scans them oldest attempt first and skips an earlier stream's final line if it has no line ending. `artifact_size` compares `min_bytes` with the sizes of all of them added up and `max_bytes` with the last attempt's alone, and a JSON reader takes the newest attempt's that printed anything. A `json` metric at `stdout.log` can read one JSON document the trainer printed. A `json_envelope` needs a path the trainer can write.

Write local result files only when their values are final. PhaseSweep saves the files that supply a recorded metric or constraint. To [score a new evaluation](runtime.md#correct-a-reading-setting), use a different file path. A successful checkpoint retry in a reused directory has no score when its value file is missing, an earlier attempt's value file does not parse, or its log has no `log_regex` match. See [what happens when a retry has no score](runtime.md#interrupted-trials-rerun). A file that parses but lacks the requested key fails the trial. A corrected key can [re-read that file](runtime.md#correct-a-reading-setting).

PhaseSweep uses each launch's [evidence baseline](runtime.md#trial-execution-and-evidence) to attribute shared files and measured directories. A change in size or modification time marks a file as new, as does a change in inode change time (ctime) while its hard-link count is unchanged. Truncate a shared log when starting over because the reader scores every line across attempts.

If you correct how the trainer computes its metric in the middle of a sweep, set a [new `experiment` name](runtime.md#storage-and-locks) to train everything again. Under the old name finished trials keep their scores, and `min`, `max` and `first` can still pick one that a stopped or failed trial logged before the correction.

Local scalar reads and `sha256` inputs must resolve inside their owning directory. A link such as `latest -> checkpoint-500` can point inside the trial directory. Readers and gates name a broken or wrong-kind link and its target. `required_file` and `artifact_size` with `source: file` or `source: directory` follow links outside the trial directory. With `source: json`, the size comes from a value file and the containment rule applies. File and directory gates can test artifacts an earlier attempt left in the trial directory.

For envelope and W&B objectives, `evaluation_axis` names the training-progress axis used by the [`evaluation_point` check](runtime.md#confound-verdicts). Constraint and observation extractors must leave `evaluation_axis` at its default. For `json_envelope`, it defaults to the envelope's `step`. Report any other axis in `evaluation.progress` using `report_objective(..., progress={...})`. See [W&B evidence](#wb-evidence) for the tracker default and how to log another axis.

For a fixed-token batch-size sweep, compare `evaluation_axis: tokens` instead of optimizer steps. For a trainer that scores its best or a reloaded checkpoint, report how far it trained on a declared axis, such as `progress={"trained_steps": total_steps}` with `evaluation_axis: trained_steps`. The [evaluation-position check](runtime.md#confound-verdicts) documents its tolerance and when the position is unavailable.

The trainer owns evaluation cadence, checkpoint selection, early stopping, and any custom aggregation. PhaseSweep ranks one experiment-level objective.

### Report-only observations

`observe` records extra scalars after acceptance. Each entry has a `name` and a local `json`, `json_envelope`, or `log_regex` extractor. A missing or non-finite value gets a warning and stays blank. Observations affect neither feasibility nor selection and do not backfill results on replay. Values appear in `trials.csv`, the winner's `observed` block, MCP, and [the MLflow mirror](mlflow.md#result-delivery-and-recovery).

```yaml
observe:
  - name: peak_memory_gb
    extractor: {type: json, path: result.json, key: peak_memory_gb}
```

### Training-length comparison

A phase that searches epochs or `max_steps` can produce different final steps by design. To compare how close each trial came to its own planned endpoint, use a relative completion axis for the [`evaluation_point` check](runtime.md#confound-verdicts).

```yaml
metric:
  name: eval_loss
  goal: minimize
  extractor:
    type: json_envelope
    path: result.json
    objective_name: eval_loss
    split: validation
    policy: final
    evaluation_axis: schedule_fraction
```

After evaluating the final checkpoint, report the trainer's measured `eval_loss`, checkpoint path, and actual training progress:

```python
from phasesweep import report_objective

report_objective(
    eval_loss,
    name="eval_loss",
    split="validation",
    policy="final",
    checkpoint=checkpoint_path,
    step=actual_steps,
    progress={"schedule_fraction": actual_steps / planned_steps},
)
```

`planned_steps` is the positive optimizer-step target resolved for that trial before training. `actual_steps` is the number of optimizer steps the trial completed, including when early stopping cuts training short. Trials finishing 100/100 and 200/200 both report `1.0`, so the check stays `ok` even though they trained for different lengths. A trial ending at 160/200 reports `0.8` and is flagged against a finished trial. A heterogeneous verdict appears in MCP's `confound.flagged` list.

With the `wandb` reader, keep that reader and set `metric.extractor.evaluation_axis: schedule_fraction`. Log `schedule_fraction: actual_steps / planned_steps` in the same `wandb.log()` call as the objective so the reader can bind both to the same history row.

For [MLflow](mlflow.md#select-metrics-and-require-evidence), log the objective as `objective_schedule_fraction` at `step=int(10000 * actual_steps / planned_steps)`. Set `metric.extractor` to `{type: mlflow, metric_key: objective_schedule_fraction, select: last}`. Keep native-step history under its original key so a native step above 10000 cannot displace the relative-completion observation.

After changing a tracker axis or key, see [how PhaseSweep re-reads finished trials](runtime.md#correct-a-reading-setting).

### W&B evidence

Install the optional SDK with `pip install "phasesweep[wandb]"`.

With [repeats](#repeats), each trial still runs one seed in its own managed W&B run. PhaseSweep aggregates the runs' objectives by configuration.

```yaml
metric:
  name: validation_loss
  goal: minimize
  extractor:
    type: wandb
    entity: YOUR_ENTITY
    project: YOUR_PROJECT
    metric_key: eval/loss
    evaluation_axis: eval/step
    poll_seconds: 2
    timeout_seconds: 600
```

`metric_key` is the exact summary key, including any reduction suffix. For instance, `define_metric("eval/loss", summary="min")` produces `eval/loss.min`. By default an extractor uses the reported summary as written. An aggregate in a checkpoint retry covers that run alone unless `merge_attempts: true` is set. PhaseSweep warns about an unmerged `.min` or `.max` on a retry in a reused directory.

`evaluation_axis` names a W&B history key and defaults to `_step`. Use a step metric such as `eval/step` or a token counter, distinct from the objective series. Log it with the objective in the same `log()` call. W&B can fill a missing step metric with its previous value, so separate calls can report a stale position. A row lacking the axis cannot locate the objective. PhaseSweep uses the last matching value in history. For a summary-only aggregate such as `eval/loss.min`, it uses the end of the underlying series in the run that supplied the value. The [history read](runtime.md#trial-execution-and-evidence) is advisory.

For plain keys, exact history matches take priority. With no exact match, the reader can use the final finite metric row when it differs from the summary by one binary64 step and no other neighboring value occurs. Larger or ambiguous differences leave the position unavailable.

For shared W&B targets and polling, use `phasesweep explain metric.extractor` or see the [W&B target reference](../src/phasesweep/config_reference.yaml). Polling settings can change [within a study](runtime.md#correct-a-reading-setting).

`validate` and `run --dry-run` check the local W&B settings without contacting the server or testing write access. PhaseSweep sets `WANDB_BASE_URL`, `WANDB_ENTITY`, and `WANDB_PROJECT` from the configured destination. Each run uses its attempt ID as `WANDB_RUN_ID` with `WANDB_RESUME=never`. Call `wandb.init()` without project, entity, ID, or resume arguments and call `wandb.finish()` after the last log. Conflicting configured identity settings, explicit `WANDB_RUN_ID` or `WANDB_RESUME`, and offline or disabled modes are refused before training. Each attempt stores its destination. Changing targets affects future attempts, while earlier runs are read at their recorded destinations.

A first attempt uses its own run. An attempt whose own run ends `failed`, `crashed`, `killed` or `preempted` fails the read at once. A checkpoint retry may use runs from earlier launches in the same trial directory. The reader skips attempts that never initialized W&B and records which run supplied the objective.

- **The retry logged its objective.** A settled summary holding every required key can score on its own. Once the [wait for a late summary](runtime.md#trial-execution-and-evidence) is over, a missing constraint can use the newest earlier run with that key. A missing key across every settled run fails the read. Presence gates accept a key from any captured run's summary, without extending polling by themselves.
- **The key uses `merge_attempts: true`.** Use it on a `.min` or `.max` key and agree across extractors sharing that key. With a trainer `evaluation_axis`, the reader reduces the retained base series. Each later attempt replaces positions at and above its lowest logged position in that series, including non-finite measurements at the cutoff. A missing series leaves earlier history intact. Rows use the axis at the same step or the latest prior axis, falling back to the first axis before it appears. A measured series with no axis or no finite retained value fails. With `_step` or a local objective the reader reduces attempt summaries. With only one scoring run it uses that run's summary.
- **The retry logged nothing.** A missing run or settled run without rows or user summary keys can use the newest earlier run with data. That run must be closed (`finished`, `failed`, `killed` or `preempted`) and its settled summary must hold the objective. An inconsistent closed run leaves the read pending. A newest earlier run that is not closed or lacks the objective leaves nothing to score; an invalid value in it fails the read.
- **The retry logged data without the objective.** Its settled run leaves nothing to score, even if an older run has the key. A first attempt missing the objective fails.

See [how a retry with no score recovers](runtime.md#interrupted-trials-rerun) and the [polling and deadline rules](runtime.md#trial-execution-and-evidence).

A trainer axis can reflect a checkpoint rollback because W&B resets `_step` per run. Summary reduction can include values beyond the checkpoint. Even with an axis, a gap before the retry's first evaluation can retain old values. To use a trainer-computed checkpoint-consistent scalar, read its summary key without merging.

Lightning's default `WandbLogger()` honors this environment contract unchanged.

Use the [trainer environment](#trainer-contract) to pass rotating credentials and proxies to the reader. SDK account credentials also work. The worker request contains no credentials, and previews do not authenticate.

## Trainer contract

![PhaseSweep combines the base settings, inherited overrides, fixed overrides, sampled values and any repeat value. It runs the trainer command and reads one score. A score within bounds that passes every gate is COMPLETE and can win. A bound or constraint violation is INFEASIBLE. A trainer crash, per-trial timeout or failed gate is FAIL. Stopping the sweep or reaching a phase or run deadline during training leaves the trial INTERRUPTED. A checkpoint retry that leaves nothing to score after another trial scored is also INTERRUPTED. Interrupted trials spend no slot and rerun with the same sampled values.](images/one-trial.svg)

`execution.cwd` sets the trainer's directory. Relative values are anchored to the config file. When unset, the CLI uses its starting directory and MCP uses the catalog entry's `cwd`. Relative program paths and `PATH` entries resolve in the trainer's directory. See [trainer directory mismatches](runtime.md#resolve-a-changed-study-or-trainer-environment) and [moving a project](runtime.md#moving-a-project-or-its-runs).

PhaseSweep shell-quotes substituted paths and names and each `{overrides}` argument. Write `$VAR` or `${{VAR}}` for a shell variable. `{trial_id}` is the decimal trial number that opened the directory, starting at 0 in each study. `{run_name}` takes the form `<experiment>-<phase>-<trial_id>-<attempt ID>` and includes the ID of the attempt that first used the trial directory. See [how retries reuse these values](runtime.md#interrupted-trials-rerun).

PhaseSweep sets `PHASESWEEP_TRIAL_DIR`, `PHASESWEEP_TRIAL_ID`, `PHASESWEEP_PHASE`, `PHASESWEEP_RUN_NAME`, `PHASESWEEP_GENERATION_ID`, `PHASESWEEP_ATTEMPT_ID`, `PHASESWEEP_OVERRIDES_SHA256`, the managed objective path when applicable, and leased GPU variables. These per-attempt PhaseSweep names cannot be set in `env`. If the trainer environment has no `PYTHONUNBUFFERED` value, PhaseSweep sets it to `1` to keep Python output available after an interruption. A trainer in another language must flush its scores itself. The generation ID is the MCP run ID for a detached run. In-place retries retain the trial directory, its original trial ID and the phase name it was opened under, and receive a new attempt ID. Write evidence and any resumable checkpoint in the trial directory.

Before the trainer exits, follow the [result file rules](#objective-evidence-constraints-and-gates) and wait for every child, including data loaders and helpers. Start services that must outlive the trial outside its command. See [process cleanup](runtime.md#timeouts-cleanup-and-continuation) for the grace period and failure rules.

See [when PhaseSweep checks trainer executables](runtime.md#validate-and-preview).

`inherit_env: none` starts with the base variables listed by `phasesweep explain execution.inherit_env`. Use `inherit_env: [NAME, ...]` to add selected ambient variables or `inherit_env: all` for the whole environment. In every mode, `execution.passthrough_env` adds the listed variables when set, then explicit `env` values take precedence. Quote `env` values so they remain strings. If the trainer cannot import a package or find a program, inspect its [recorded reason and stderr](runtime.md#following-a-run) before widening inheritance.

Before new trials, `run` and `run --dry-run` warn about names listed in either environment list that the composed trainer environment lacks. Base variables, `PYTHONUNBUFFERED`, the names PhaseSweep sets for each trial and `CUDA_VISIBLE_DEVICES` are exempt, and `env` or a tracker can supply a listed name. An unset `CUDA_VISIBLE_DEVICES` under `gpu_policy: none` shows the trainer every GPU. `validate` skips this check.

A persistent study tracks explicit `env` values and names listed in `execution.inherit_env`. Base variables and the other variables passed by `all` reach the trainer untracked. To pin a value such as `PATH`, list its name or set it in `env`. Switching between `none` and `[]` keeps the same study. See [environment comparisons](runtime.md#resolve-a-changed-study-or-trainer-environment) and the [MLflow target check](mlflow.md#configure-the-source-experiment).

`TMPDIR` and names in `execution.passthrough_env` stay out of comparisons even when set in `env`. The ledger stores tracked values in plain text and `config.snapshot.yaml` includes explicit `env` values. Export rotating credentials, list their names in `execution.passthrough_env` and leave `execution.record_env` off. Enabling it writes the entire trainer environment to `environment.json`.

An absolute executable in `trial_command` avoids relying on ambient `PATH`.

See [GPU isolation](runtime.md#gpu-isolation) for discovery precedence and how device visibility interacts with environment inheritance.

When no W&B evidence consumer is configured, trainer-owned `WANDB_*` settings are preserved except for an ambient/inherited `WANDB_RUN_ID`, which is removed. An ID explicitly configured in top-level `env.WANDB_RUN_ID` remains trainer-owned in this case.

### Reporting an objective

A trainer that chooses the optional `json_envelope` extractor reports its objective once, after its final evaluation, with `phasesweep.report_objective`. With `validation_loss` equal to 0.4217, this call:

```python
from phasesweep import report_objective

# Train and evaluate using the YAML received at --config, then:
report_objective(
    validation_loss,
    name="validation_loss",
    split="validation",
    policy="final",
    checkpoint="final.pt",
    step=1000,
    progress={"tokens": 2_048_000},
    extra={"peak_memory_gb": 21.4},
)
```

writes this file and returns its path:

```json
{
  "attempt_id": "0697c579bd1e40b4b03adce95562457e",
  "evaluation": {
    "checkpoint": "final.pt",
    "policy": "final",
    "progress": {
      "tokens": 2048000
    },
    "step": 1000
  },
  "generation_id": "4afce4b915ee48da8e6da730d0928096",
  "objective": {
    "name": "validation_loss",
    "split": "validation",
    "value": 0.4217
  },
  "overrides_sha256": "5d6392dac385a6306df6a16e52a6491bdc86bacab5f79c2f8667bf7d6a09be03",
  "peak_memory_gb": 21.4,
  "schema_version": 1,
  "status": "complete"
}
```

- `value` is required and accepts a finite Python or NumPy real scalar. Convert a scalar tensor or a 0-D array with `.item()` or `float()` first.
- `name`, `split` and `policy` are required keywords. They must equal the extractor's `objective_name`, `split` and `policy`; a mismatch fails the trial.
- `checkpoint` is a required nonempty string naming the evaluated checkpoint. It must equal the extractor's `checkpoint` when that is set.
- `step` is a required non-negative integer, equal to the extractor's `expected_step` when that is set.
- `progress` is optional and maps names such as `tokens` to finite non-negative numbers. The envelope already supplies `step`, so it cannot be a key here. When `evaluation_axis` selects one of these names, omitting its position fails the trial.
- `extra` is optional: more top-level fields for the file, as described below.

The helper writes atomically to `PHASESWEEP_OBJECTIVE_PATH`, set only for a `json_envelope` metric and defaulting to `result.json` within the trial directory. It embeds the managed generation ID, attempt ID, and input digest. The digest covers the exact generated trainer configuration or the resolved CLI input record. A later call replaces the envelope. A path edit changes new attempts' destination, and a re-read uses each producing attempt's original path.

`extra` adds fields beside the envelope fields. It cannot replace `schema_version`, `status`, `generation_id`, `attempt_id`, `overrides_sha256`, `objective`, or `evaluation`. Convert tensors or NumPy scalars with `.item()` where needed. Extra metrics can contain `NaN` or infinities. Use finite values for metrics that `observe`, constraints or gates read. Select them with dotted keys such as `{type: json, path: result.json, key: peak_memory_gb}`.

Outside a trial, or in a trial whose metric extractor is not `json_envelope`, `PHASESWEEP_OBJECTIVE_PATH` is unset. With valid arguments, the call raises `RuntimeError: report_objective() needs PHASESWEEP_OBJECTIVE_PATH, which PhaseSweep sets in a trial whose metric.extractor is json_envelope.` and writes nothing; an unset identity variable raises the same error naming that variable. A trainer that is also run by hand guards the call with `if os.environ.get("PHASESWEEP_OBJECTIVE_PATH"):`.

Trainers that cannot import the Python helper can publish the same envelope from the managed trial environment:

```bash
phasesweep report-objective 0.123 --name validation_loss --split validation \
  --policy final --checkpoint final.pt --step 1000
```

A repeatable `--progress tokens=2048000` reports what `progress=` does from Python. The command has no equivalent of `extra`, and outside a trial it exits 1 with the same message. A negative value is written as it is, as in `phasesweep report-objective -0.123 --name loglik --split validation --policy final --checkpoint final.pt --step 1000`.

### Multi-process and multi-GPU trainers

Point `trial_command` at the launcher. It starts the ranks, while PhaseSweep assigns devices and trial paths. This fragment uses eight GPUs per trial:

```yaml
trial_command: torchrun --standalone --nproc_per_node=8 train.py --config {config_path}
phases:
  - name: learning_rate
    n_trials: 8
    n_jobs: 1
    sampler: {type: random, seed: 7}
    gpu_policy: whole_node
    gpu_ids: [0, 1, 2, 3, 4, 5, 6, 7]
    search_space:
      optimizer.lr: {type: float, low: 1.0e-5, high: 1.0e-3, log: true}
```

- Match `--nproc_per_node` to the number of GPUs. Ranks use local device indices from 0 to N-1. See [GPU isolation](runtime.md#gpu-isolation).
- PhaseSweep sets nothing rank-specific: no `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` or `MASTER_PORT`. The launcher sets them for each rank.
- The launcher is the trial's root process. PhaseSweep waits for it and takes its exit status as the trainer's, so it must wait for its ranks and exit nonzero when one fails; `torchrun` and `accelerate launch` both do.
- Every rank sees the same objective path and tracker run ID. Gather on rank 0 and use only that rank to [write the result envelope](#reporting-an-objective) or log tracker metrics.
- `torchrun` ranks run in their own sessions. On Linux the guardian adopts survivors if the launcher is killed. See [interrupted trials](runtime.md#interrupted-trials-rerun) for cleanup and recorded causes.

### Check the trainer contract with one trial

Before a long sweep, copy your config to `contract_check.yaml` and set `experiment: contract_check`. Keep your trainer command, environment and evidence readers. Replace the storage and phase settings with the following, adding any fixed overrides, device settings and gates you need for the trial.

```yaml
storage: null
phases:
  - name: contract_check
    n_trials: 1
    search_space: {}
```

Run it and inspect the winner:

```bash
phasesweep run contract_check.yaml
phasesweep show-winners contract_check.yaml
# With the default workdir and json_envelope result path:
cat runs/contract_check/contract_check/trial_00000__*/result.json
```

Use the trial's `reason:` to check its expected objective name, split, policy, checkpoint, or step. Compare with the local result or bound tracking run and the [attempt logs](runtime.md#following-a-run). On success, `show-winners` prints the metric and its observations.

To test resume, save a second config as `resume_check.yaml` with `experiment: resume_check` and `storage: auto`. Use a trainer that saves and loads checkpoints under `{trial_dir}`. Run it, interrupt after it saves a checkpoint, then run it again. The next run should identify the retry:

```text
04:23:00  contract_check  trial 1  RERUN of trial 0
                          reason: stopped by SIGINT
04:23:00  contract_check  trial 1  RUNNING  in trial 0's directory
```

Look for the rerun in `phasesweep status resume_check.yaml --trials` and check that the trainer log shows its saved checkpoint loading. See [rerun and checkpoint rules](runtime.md#interrupted-trials-rerun).

### Source-checkout preflight

Verify which library the configured Python imports before running a script from a source checkout. Match the script's release or install its checkout in the trainer's environment:

```bash
pip install -e /absolute/path/to/transformers
```

Then run the trainer from the checkout:

```yaml
execution:
  cwd: /absolute/path/to/transformers
```

Use the trainer's interpreter for a CPU-only preflight. Its printed import path should point into the intended checkout:

```bash
CUDA_VISIBLE_DEVICES='' /absolute/path/to/python -c 'import transformers; print(transformers.__version__); print(transformers.__file__)'
CUDA_VISIBLE_DEVICES='' /absolute/path/to/python /absolute/path/to/transformers/examples/pytorch/text-classification/run_glue.py --help
```

Check the trainer's `--help` for accepted arguments. `validate` does not execute it. Keep required shell settings in the [trainer environment](#trainer-contract) and use the matching [W&B](#wb-evidence) or [MLflow](mlflow.md#choose-run-ownership) run contract for a remote objective.
