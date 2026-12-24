# Configuration guide

A configuration is one YAML file with the trainer's base inputs, an objective metric, and an ordered list of phases. The loader rejects duplicate keys and unknown fields before creating run artifacts. Use [`phasesweep validate CONFIG` and `phasesweep run CONFIG --dry-run`](runtime.md#validate-and-preview) to check a config and preview its launches.

Field types, defaults and validation constraints are in [config_reference.yaml](../src/phasesweep/config_reference.yaml) and available through [`phasesweep explain`](#reference-lookups). For runnable YAML, start with a [template](#templates) or [example.yaml](../examples/example.yaml) for one local CPU toy-trainer attempt. Relative config paths resolve against the YAML file's directory in the CLI and MCP. An `Experiment` built in Python resolves them against the process working directory. See [run-time overrides](#run-time-overrides) for `--set` and the [MCP operator guide](mcp.md#the-catalog) for separate catalog paths.

## Reference lookups

In a checkout, the reference and template links open the matching local guides. `phasesweep explain`, MCP `explain_config` and generated templates link to the installed release tag on GitHub, or to `main` for development and editable installs.

`phasesweep explain` lists the top-level keys. Use `phasesweep explain --notes` for file-wide conventions and `phasesweep explain KEY` for the key's nested fields and applicable shared rules; a field of one variant, such as `phases[].gates[].metrics`, comes after that variant's `type` entry, which states what the variant requires. A configuration error in the value of a documented key ends with that key's lookup command, and `phasesweep explain` with an unknown key suggests the closest documented names. For example, asking about `phases[].observations` points to `observe` at the top level. A config that sets an unknown key is refused with the closest documented one: a top-level `inherit_env` gets `execution.inherit_env`. MCP offers the same reference through [`explain_config`](mcp.md#tool-workflow).

`phasesweep explain phases` lists the immediate phase fields compactly. Narrow it with a path such as `phasesweep explain 'phases[].sampler'`; `phases.sampler` and `phases.0.sampler` are equivalent. Dotted trainer keys also resolve, for example `phasesweep explain 'phases[].search_space.optimizer.lr'`. Quote keys containing brackets so the shell does not expand them.

## Templates

`phasesweep init --template NAME` writes `NAME.yaml`. Use `-o PATH` to choose a file or directory. An existing directory or a path ending in `/` receives `NAME.yaml`; missing directories are created. Existing files are never overwritten. `phasesweep init --list` lists the templates. Most run as written with `phasesweep run NAME.yaml` on the packaged CPU trainer. The `mlflow` template needs a [tracking server and an experiment](mlflow.md#run-the-cpu-example-locally). Replace the command, trainer keys, and extractor for your trainer. Templates set `execution.cwd: .` to anchor the trainer working directory to the YAML file.

| Template | Purpose | Command |
| --- | --- | --- |
| `starter` | Two chained phases, depth then learning rate, on the toy trainer. The default. | `phasesweep init --template starter` |
| `argparse` | A trainer that takes `--key=value` flags: `override_format: argparse`, `trainer_config` as the base, a seeded random learning-rate search. | `phasesweep init --template argparse` |
| `architectures` | Independent phases that fix each architecture's model keys and run a small learning-rate grid. See [comparing options](#comparing-options-and-handing-the-best-on). | `phasesweep init --template architectures` |
| `chained` | A seeded random learning-rate search, then a phase that inherits it and searches a key the first phase only fixed. | `phasesweep init --template chained` |
| `mlflow` | Native MLflow metrics, managed run ownership and two chained CPU phases. | `phasesweep init --template mlflow` |
| `noisy` | A noisy objective: a grid of eight log-spaced learning rates with one trial each, so neighbors show the trend and the scatter around it, a `metric.max` viability bound and an `observe` entry; [Noisy objectives and small budgets](#noisy-objectives-and-small-budgets) explains each. | `phasesweep init --template noisy` |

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

Set `storage: auto` for a persistent local journal. Omitting `storage` or setting it to `null` keeps the study in memory. See the [`storage` reference](../src/phasesweep/config_reference.yaml) for journal paths and [storage and locks](runtime.md#storage-and-locks) for continuation.

The optional `provenance` mapping names inputs outside the YAML and the trainer's git work tree, such as the dataset revision or a dependency version; update a value whenever its input changes. The study compares `provenance` on continuation. When Git is available and the trainer's work tree has a commit, each launch can record the [commit and uncommitted changes to tracked files](runtime.md#trainer-code-state). This excludes untracked files and code outside that work tree. Use `provenance` for inputs the recorded state misses. See [storage and locks](runtime.md#storage-and-locks) for starting a fresh study and the [`code_revision` verdict](runtime.md#confound-verdicts) for comparisons across code states.

Set `allow_concurrent_sweeps: true` to start beside a running sweep. See [storage and locks](runtime.md#storage-and-locks) for the host guard and GPU pool setup.

## Phase composition

Phases run in declaration order. `inherits` names earlier phases whose winning override values become inputs to the child. Without it a phase is independent. The trainer owns initialization and checkpoint loading.

Each exported key has an origin. Two paths can carry a key from the same origin. When parents supply a key from different origins, the child must fix it in `fixed_overrides` or use it as `repeats.key`. Reordering `inherits` preserves the inputs, study and validity of an existing publication. If several parents qualify for a new draw, PhaseSweep uses the first matching winner in `inherits` order.

A local fixed, sampled or repeat value replaces the inherited value and removes it from the study's inherited inputs. A child can search a new key or one it inherits as fixed. It cannot search a key it inherits as sampled, even through several phases. If an intermediate phase fixes that key, it becomes the new origin and its children can search the key again.

When a child searches a key, include the value its parent used from `fixed_overrides` or `trainer_config`, with the same number type: a draw of `0.0` cannot reuse a measurement made with `0`. Stepped floats allow small rounding differences. A child whose [finite search space](#search-spaces-and-samplers) holds every such value draws that configuration first and can [reuse the parent's result](runtime.md#reuse-the-parents-result) for it. One that searches a float range without a `step` trains every trial. The plan warns about values outside the space, and about number types that differ in `choices` or in a finite space. It skips repeat axes, trainer-only defaults and values that need runtime substitution. Selection can [compare the winner with the parent's measurement](runtime.md#reuse-the-parents-result). A child with a finite space also gets a plan warning naming each searched key that neither `trainer_config` nor an inherited phase sets, when those keys alone keep it from taking: the trainer's own default is unknown to PhaseSweep, so a trial at that default trains again what its parent measured. File formats use nested `trainer_config` paths, so a literal `optimizer.lr` key cannot supply a fallback for a nested `optimizer.lr` search.

`phasesweep explain phases` prints the load-time rules on which keys a phase may fix, search or inherit, such as that `optimizer` and `optimizer.lr` cannot coexist, and `phasesweep explain 'phases[].name'` the naming rules.

A list of fixed runs is one phase per configuration with `fixed_overrides`, an empty `search_space`, no `repeats` and `n_trials: 1`. Such a phase draws nothing from its sampler and keeps at most one COMPLETE or INFEASIBLE result. A larger target only [retries failed attempts](runtime.md#retry-fixed-configurations-and-grids); to measure one configuration several times, use [repeats](#repeats).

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

![Phase architecture searches model.depth and picks 8. Phases optimizer_a and optimizer_b inherit depth 8 and fix optimizer.family to adamw and sgd. Phase resolved_comparison inherits depth 8 from both, must fix optimizer.family itself because they disagree, and takes optimizer.lr from optimizer_a.](images/phase-inheritance.svg)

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
| `[NAME]` | The list element whose `name` is `NAME`, such as a phase | `phases[learning_rate].n_trials` |
| `[KEY]` | The mapping key `KEY` taken verbatim, so it may contain dots, brackets or `=` | `phases[learning_rate].search_space[model.n_layers].choices` |

Inside `[...]`, write `\]` for a literal `]` and `\\` for a literal `\`. On a list, digits inside brackets are a position, so a phase whose name is all digits is addressed by position. A malformed bracket, an unknown name, an index past the end, a non-numeric dotted step on a list (`phases.lr`) and a step into a scalar or `null` value are refused when `--set` is read. These path errors quote the argument's key and link to this section. Quote the argument in the shell, because `[` and `]` are glob characters.

A mapping key that the config does not have is created, so an absent optional block can be filled in and `trainer_config` takes any new key. A phase's `fixed_overrides` and `search_space` take whole trainer keys, so there a dotted step that would create a key with more steps after it is refused, and the refusal prints the bracket form: `phases[NAME].fixed_overrides.optimizer.weight_decay` would add a key `optimizer` whose mapping replaces the trainer's whole `optimizer`, while `phases[NAME].fixed_overrides[optimizer.weight_decay]` sets that one value. An assignment changes only the addressed path, even when a YAML anchor shares the same mapping or list with another part of the config. A misspelled schema key is refused as an unknown key, as it is in the file. A block written as `null` is not absent: replace it whole, as in `--set 'phases[NAME].repeats={key: seed, values: [0, 1]}'`.

Paths inside `--set` retain the YAML file's directory as their base, including `--set workdir=...`. To derive an independent run from a config with an explicit journal, use `--set storage=auto` or a fresh journal path with a fresh artifact root. See [inspection commands](runtime.md#inspection-commands) for how to check the resulting paths.

## Search spaces and samplers

`search_space` maps dotted trainer-config paths to `float`, `int`, or `categorical` parameter objects. A key whose last dotted component is `seed`, `data_seed` or `random_state` is refused: a searched seed lets seed noise win as if it were a configuration. Fix it in `fixed_overrides` or `trainer_config`. To compare finalists across seeds, use [repeats](#repeats).

> [!IMPORTANT]
> YAML determines the types of `trainer_config`, `fixed_overrides`, categorical `choices` and `repeats.values`. Bare `1e-3` and `1.0e3` are strings. Write `0.001` or `1.0e-3` for a float. Quote strings such as `"yes"`, `"off"` and `"~"` to keep their types. Numeric schema fields such as `low`, `high` and `step` accept `1e-5`. The [plan warnings](runtime.md#validate-and-preview) flag a string such as `1e-3` and give the spelling YAML reads as a number, `1.0e-3`, even for a deliberately quoted string. Quote text containing a colon followed by a space. Parse errors name the file and line.

A search space is finite when every key is `categorical`, an `int` range or a `float` range with a `step`. No sampler draws a configuration of a finite space twice: once a phase has tried them all, further trials only [retry failures](runtime.md#retry-fixed-configurations-and-grids). A child draws the [configuration it inherits](runtime.md#reuse-the-parents-result) first if the space holds it. With `n_trials` below the number of configurations, the sampler decides which ones are tried. A `float` range without a `step` is endless, and every trial draws from it.

`grid` lists every cell and refuses an `n_trials` that leaves one out, unless `allow_partial_grid` is set. A seeded shuffle orders the cells, so even a partial run spreads across the space.

TPE fits an adaptive model, and CMA-ES accepts numeric spaces only. See `phasesweep explain 'phases[].sampler'` for limits and [Noisy objectives and small budgets](#noisy-objectives-and-small-budgets) for choosing a sampler.

A phase whose `search_space` only gains values keeps its study under the same `name` and retains finished trials. The sampler applies the wider space to future draws.

- A grid axis can grow if it is an int or float range or its choices are all ints or all floats. Keep every value in the previous space, including values never drawn, with its original type (`4` and `4.0` differ). For a full grid, set `n_trials` high enough to cover the enlarged grid and any attempts spent on retries. `run --dry-run` names the minimum when the target is too low. Drawn cells keep their positions. PhaseSweep shuffles the remaining cells, old and new, using the seed and the expansion history. If the added values bring in the configuration a child inherits, it is drawn next.
- A seeded `random` or `tpe` int or float range gains values when it keeps its type and `log`, reaches at least as low and as high, and preserves every value it could draw. A range that held one value may gain a step if that value lies on the new lattice. Raise `n_trials` to draw from the wider range.

Every recorded draw keeps its value, and a failed configuration of a finite space keeps its retry. A refusal shows the old and new settings. An added or removed key, choices that are strings, booleans or mixed types, any choices under `random` or `tpe`, `repeats.values` and any change under `cmaes` cannot change in place: Optuna fixes a categorical's choices for the life of a study, a new repeat count regroups every recorded trial, and CMA-ES samples a changed range at random.

For new choices that require a separate phase, use the [inheritance rules](#phase-composition). Add an independent phase that puts the original phase's other values in `fixed_overrides` and searches only the added choices. For CMA-ES, use seeded `random` or `tpe` over the wider range in the new phase. Compare the two phases' winners by reading both results.

Persistent stochastic searches need `sampler.seed`; [Interrupted trials rerun](runtime.md#interrupted-trials-rerun) explains draw positions and reproducibility. See the [numeric-edge advisory](runtime.md#a-winner-at-the-edge-of-the-search) and [survivorship check](runtime.md#confound-verdicts) for gaps in coverage.

### Repeats

Most phases run one trial per configuration; [Noisy objectives and small budgets](#noisy-objectives-and-small-budgets) explains when `repeats` is worth its cost.

`repeats` runs one trial per value of a key, often a trainer seed. It ranks complete, feasible groups by their configured mean or median. `N` configurations with `R` repeat values need `N * R` initial trials. An empty `search_space` is one configuration.

- With `grid`, the target must cover every cell and repeat. Trials above that retry failed members.
- With seeded `random`, the target must be at least `R`. Count retries already spent against the target first. Each full set of `R` remaining slots covers one group, and spare slots can retry failed members. No two groups of a finite search space share a configuration, so slots above all its groups are for retries. An empty `search_space` is one group.

Only these two samplers support repeats, and both reject `allow_partial_grid` with them. See [retry rules](runtime.md#retry-fixed-configurations-and-grids).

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

Use [viability bounds](#objective-evidence-constraints-and-gates) to disqualify collapsed trials. When comparing multiple configurations, set `max_consecutive_failures` above the group size so one failed group cannot abort the phase by itself. The plan warns if the limit is too low. A winner exports no repeat key, so its child uses its own repeat, fixed, or default value. `reduce` only ranks complete groups, so, like a bound, changing it keeps the study and the next run reselects from the recorded groups. See [repeat groups](runtime.md#repeat-groups) for ranking and reporting.

For a mean-repeats comparison, the optional phase field `cost_key` names a numeric sampled parameter whose smaller values cost less, for example `cost_key: num_train_epochs`. It is excluded from study fingerprints and can be added after publication. The [cost advisory](runtime.md#confound-verdicts) leaves selection and inheritance unchanged.

## Noisy objectives and small budgets

When one run's metric moves with the seed, or a trial is expensive enough that a phase affords a handful of them, start with more distinct values, one trial each, and read the trend across them. `phasesweep init --template noisy` writes a runnable config that does this with eight learning rates on the packaged toy trainer, plus a `metric.max` bound and an `observe` entry.

Add a value while the promising region, its slope or curvature, or an interaction between parameters is unresolved. Add a seed when run-to-run noise or instability limits a choice between credible candidates. Compare what the same runs would show as new values. Reading a trend across values assumes the objective changes smoothly between neighbors and the noise is similar across them. State these assumptions when a conclusion rests on them. For an independent estimate of the selected configuration's performance, retrain on seeds outside the search.

[Hertel, Baldi and Gillen (2020)](https://arxiv.org/abs/2007.14604) illustrate the trade on small reinforcement-learning tasks. In their 100-run PPO2 Cartpole search, selecting from one run per configuration gave mean reward 139.1 on 20 fresh seeds, compared with 123.0 for three runs per configuration and 105.7 for five. Some other comparisons in the study favored repetition. The results do not cover language-model training.

- **Read the trend across distinct values.** Ten learning rates with one trial each can expose a peak that two rates with five seeds cannot locate. Look for worse values on both sides of the promising region. See the [numeric-edge advisory](runtime.md#a-winner-at-the-edge-of-the-search).

  Use a dense log-spaced `grid` or a seeded `random` search over a `log: true` range. `phasesweep status CONFIG --trials` sorts by parameters, and `trials.csv` keeps trial order. PhaseSweep publishes the best measured trial without smoothing. Inspect whether neighboring values support that winner.

- **Replicate when noise limits the decision.** Use [repeats](#repeats) to compare close discrete finalists or measure a chosen configuration's spread. Repeats spend trials that could go to new values. The standard error of a mean is `sd / sqrt(R)` for `R` independent repeats.

  For the [tie check](runtime.md#confound-verdicts), with pooled standard deviation 0.012 and a gap of 0.005, it takes about 46 seeds per configuration to clear the band. Three seeds resolve gaps near 0.027 with two configurations or 0.022 with five.

  Similar noise levels make pooling informative. A noisier configuration gets too narrow a band, and quieter ones get too wide a band. Near divergence, inspect the individual spreads before treating the tie verdict as decisive. Without `repeats`, the [tie check](runtime.md#confound-verdicts) needs at least two distinct ranked configurations. It then flags only an exact tie.

  When the tie check flags a gap inside the noise band, use cost to choose between options. [Stop between stages](#stopping-between-stages) to decide before a child runs. Choosing by a held-out observation makes it a selection signal.

- **Audit one baseline if its noise affects a decision.** Leave `search_space` empty, set `sampler: {type: grid}`, and set `repeats` with `n_trials` equal to the number of values. Compare the group's score and spread in `phasesweep show-winners CONFIG`. The audit samples no parameters for a child to inherit.
- **Use a log range for scale parameters.** Seeded `random` can cover orders of magnitude with `log: true`, a positive `low`, and no custom `step`. Grid needs explicit log-spaced values. See [draw reproducibility](runtime.md#interrupted-trials-rerun).
- **Size TPE startup to the budget.** TPE starts with `n_startup_trials` random measurements, ten by default. COMPLETE and INFEASIBLE trials count, so failures extend startup. Use seeded `random` or lower `n_startup_trials` if the budget leaves no adaptive draws; changing it keeps a study's finished trials, since it only steers later draws. TPE and CMA-ES learn from single trials, so pin the trainer seed if its variation would obscure the search.
- **Give TPE a score for a diverged run.** TPE learns nothing from a failed trial, and a NaN score fails the trial, so a search whose best values lie near divergence can spend its remaining trials on values that diverge. Have the trainer write a large finite loss for such a run. `metric.max` below that loss marks it `INFEASIBLE`, which TPE also steers away from. Do not do this for CMA-ES: it ignores failed trials safely, but a flat penalty can hold it in the diverging region.
- **Set a time limit.** Use `timeout_seconds_per_phase` with a trial ceiling you would accept running in full. Set `allow_incomplete_on_timeout: true` to accept an incomplete phase with a feasible winner it trained itself. A pending evidence read at the deadline can still stop a persistent run before publication. See [continuation rules](runtime.md#timeouts-cleanup-and-continuation).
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

PhaseSweep applies inherited, fixed, sampled, and repeat overrides to `trainer_config` in that order. An override replaces the whole value at its key, so a `trainer_config` value at a key a phase sets in every trial reaches none of its trials and editing it continues the phase's study. A YAML alias (`*name`) loads as a copy of its anchor's values, so an override at one position leaves the other at its base value. Put trial-specific values such as `output_dir: "{trial_dir}/out"` in `trainer_config`. Override and choice strings keep placeholders literal, which the plan warns about. See `phasesweep explain override_format` for rendering rules, `phasesweep explain trial_command` for placeholders and [output layout](runtime.md#output-layout) for generated inputs.

### Hugging Face argparse recipe

Use the Transformers v4.57.3 [example script](https://github.com/huggingface/transformers/blob/v4.57.3/examples/pytorch/text-classification/run_glue.py) with the matching library and [dependencies](https://github.com/huggingface/transformers/blob/v4.57.3/examples/pytorch/text-classification/requirements.txt). Follow the [source-checkout preflight](#source-checkout-preflight). The script takes valueless `--do_train` and `--do_eval` flags and scalar `--key=value` settings.

With `inherit_env: none`, set cache paths such as `HF_HOME` and `TORCH_HOME` in top-level `env`, or replace `none` with a list of the cache variables to inherit from your shell. Export any needed `HF_TOKEN` and `WANDB_API_KEY` in the launching shell and list their names in `execution.passthrough_env` to keep their values out of the study ledger. Leave `execution.record_env` off to keep credentials out of `environment.json`. See the [trainer contract](#trainer-contract).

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

- `json` reads a finite number at a trial-relative path and dotted key, such as `{type: json, path: result.json, key: eval.loss}`. A missing file on the first attempt or a non-finite value fails the trial.
- `wandb` reads a scalar summary key in a native W&B run. See [W&B setup and selection](#wb-evidence).
- `mlflow` selects one point from native metric history. See [MLflow setup and selectors](mlflow.md#select-metrics-and-require-evidence).
- `json_envelope` reads a [versioned result envelope](#reporting-an-objective) that binds the objective to a trial attempt, evaluation policy, checkpoint, and step.
- `log_regex` selects a number from a named capture in a trial-relative log. Use `stderr.log` for Python's default logging stream. A non-numeric match is reported with its line number and other numeric matches can still score. See `phasesweep explain metric.extractor` for the pattern and selection rules.

`constraints` use the same scalar readers. A measured bound violation makes a trial `INFEASIBLE`. A definite read error or a non-finite value fails it. Phase `gates` check required evidence such as `required_file`, `json_equals`, `json_scalar_bound`, `artifact_size`, `sha256`, `wandb_summary_required`, and [`mlflow_required`](mlflow.md#select-metrics-and-require-evidence). A failed check fails the trial even if a constraint already made it infeasible. If a [phase or run deadline](runtime.md#timeouts-cleanup-and-continuation) interrupts a read or a [tracker gives no answer](runtime.md#trial-execution-and-evidence), persistent storage keeps the finished training for the next run to read. See [failure reasons](runtime.md#following-a-run) and [how gates work after pruning](runtime.md#pruning-trial-directories).

`metric.min` and `metric.max` are inclusive viability bounds. Use them to exclude implausible scores such as zero loss from leaked evaluation data. TPE prefers feasible trials regardless of objective and keeps each trial's original feasibility for sampling. CMA-ES learns from the measured value even when infeasible, which the plan warns about. Random and grid ignore outcomes when drawing. Bound edits rejudge recorded values and keep the study. Changes to extractors, gates, or the constraint list [re-read kept evidence](runtime.md#correct-a-reading-setting).

All local evidence paths are relative to the trial directory and stored normalized, so `./stdout.log` is `stdout.log`. An absolute path or one with a `..` part fails config load. The names `stdout.log` and `stderr.log` always refer to the streams captured in `<phase>/attempts/<attempt-id>/`, those of every attempt that trained in the trial's directory. `log_regex` reads the newest attempt with a match and joins the attempts that [ran the same code](runtime.md#trainer-code-state) to it as one log, oldest first. `artifact_size` compares `min_bytes` with the sizes of all of them added up and `max_bytes` with the last attempt's alone, and a JSON reader takes the newest attempt's that printed anything. A `json` metric at `stdout.log` can read one JSON document the trainer printed. A `json_envelope` needs a path the trainer can write.

Write local result files only when their values are final. A successful checkpoint retry in a reused directory has no score when its value file is missing, an earlier attempt's value file does not parse, or its log has no `log_regex` match. See [what happens when a retry has no score](runtime.md#interrupted-trials-rerun). A file that parses but lacks the requested key fails the trial. A corrected key can [re-read that file](runtime.md#correct-a-reading-setting).

PhaseSweep uses each launch's [evidence baseline](runtime.md#correct-a-reading-setting) to attribute shared files and measured directories. A change in size or modification time marks a file as new, as does a change in inode change time (ctime) while its hard-link count is unchanged. Truncate a shared log when starting over because the reader scores every line across attempts.

Value files and `sha256` inputs must resolve inside their owning directory. A link such as `latest -> checkpoint-500` can point inside the trial directory. Readers and gates name a broken or wrong-kind link and its target. `required_file` and `artifact_size` with `source: file` or `source: directory` follow links outside the trial directory. With `source: json`, the size comes from a value file and the containment rule applies. File and directory gates can test artifacts an earlier attempt left in the trial directory.

`metric.goal` ranks the scalar each trial's extractor selected.

For envelope and W&B objectives, `evaluation_axis` names the training-progress axis used by the [`evaluation_point` check](runtime.md#confound-verdicts). Changing it, `checkpoint` or `expected_step` can [re-read kept evidence](runtime.md#correct-a-reading-setting). Constraint and observation extractors must leave `evaluation_axis` at its default. For `json_envelope`, it defaults to the envelope's `step`. Report any other axis in `evaluation.progress` using `report_objective(..., progress={...})`. See [W&B evidence](#wb-evidence) for the tracker default and how to log another axis.

For a fixed-token batch-size sweep, compare `evaluation_axis: tokens` instead of optimizer steps. For a trainer that scores its best or a reloaded checkpoint, report how far it trained on a declared axis, such as `progress={"trained_steps": total_steps}` with `evaluation_axis: trained_steps`. The [evaluation-position check](runtime.md#confound-verdicts) documents its tolerance and when the position is unavailable.

The plan names the reader, path or key, reduction and bounds where applicable, and whether an evaluation-position check is available.

The trainer owns evaluation cadence, checkpoint selection, early stopping, and any custom aggregation. PhaseSweep ranks one experiment-level objective.

### Report-only observations

`observe` records extra scalars after acceptance. Each entry has a `name` and a local `json`, `json_envelope`, or `log_regex` extractor. A missing or non-finite value gets a warning and stays blank. Observations affect neither feasibility nor selection. Changing them keeps the study and does not backfill results on replay. Values appear in `trials.csv`, the winner's `observed` block, MCP, and [the MLflow mirror](mlflow.md#result-delivery-and-recovery).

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

With MLflow's `last` and `step` selectors, the check uses the selected observation's integer `step`. With `min` or `max`, the check reports `n/a` because the step locates a best value in history. To compare relative completion, log the objective under a separate metric key, such as `objective_schedule_fraction`, at `step=int(10000 * actual_steps / planned_steps)`, and set `metric.extractor` to `{type: mlflow, metric_key: objective_schedule_fraction, select: last}`. Keep native-step history under its original metric key so a native step above 10000 cannot displace the relative-completion observation. Retain lower positions for early stops. See [MLflow's history selectors](mlflow.md#select-metrics-and-require-evidence).

After changing a tracker axis or key, PhaseSweep can [re-read eligible finished trials](runtime.md#correct-a-reading-setting) from their recorded runs.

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

A phase's W&B readers and gates share one capture and must agree on endpoint, entity, and project. Their polling settings may differ: the capture polls at the shortest `poll_seconds` and waits the longest `timeout_seconds` among them. Separate gate-only phases with local objectives and constraints may use different targets. Editing `timeout_seconds` or `poll_seconds` keeps the study.

PhaseSweep sets `WANDB_BASE_URL`, `WANDB_ENTITY`, and `WANDB_PROJECT` from the configured destination. Each run uses its attempt ID as `WANDB_RUN_ID` with `WANDB_RESUME=never`. Call `wandb.init()` without project, entity, ID, or resume arguments and call `wandb.finish()` after the last log. Conflicting configured identity settings, explicit `WANDB_RUN_ID` or `WANDB_RESUME`, and offline or disabled modes are refused before training. Each attempt stores its destination. Changing targets affects future attempts, while earlier runs are read at their recorded destinations.

A first attempt uses its own run. An attempt whose own run ends `failed`, `crashed`, `killed` or `preempted` fails the read at once. A checkpoint retry may use runs from earlier launches in the same trial directory. The reader skips attempts that never initialized W&B and records which run supplied the objective.

- **The retry logged its objective.** A settled summary holding every required key can score on its own. At the polling deadline, a missing constraint can use the newest earlier run with that key. A missing key across every settled run fails the read. Presence gates accept a key from any captured run's summary, without extending polling by themselves.
- **The key uses `merge_attempts: true`.** Use it on a `.min` or `.max` key and agree across extractors sharing that key. With a trainer `evaluation_axis`, the reader reduces the retained base series. Each later attempt replaces positions at and above its lowest logged position in that series, including non-finite measurements at the cutoff. A missing series leaves earlier history intact. Rows use the axis at the same step or the latest prior axis, falling back to the first axis before it appears. A measured series with no axis or no finite retained value fails. With `_step` or a local objective the reader reduces attempt summaries. With only one scoring run it uses that run's summary. A run joins the reduction only when its attempt [ran the same code](runtime.md#trainer-code-state) as the newest run holding the key.
- **The retry logged nothing.** A missing run or settled run without rows or user summary keys can use the newest earlier run with data. That run must be closed (`finished`, `failed`, `killed` or `preempted`) and its settled summary must hold the objective. An inconsistent closed run leaves the read pending. A newest earlier run that is not closed or lacks the objective leaves nothing to score; an invalid value in it fails the read.
- **The retry logged data without the objective.** Its settled run leaves nothing to score, even if an older run has the key. A first attempt missing the objective fails.

See [how a retry with no score recovers](runtime.md#interrupted-trials-rerun) and the [polling and deadline rules](runtime.md#trial-execution-and-evidence).

A trainer axis can reflect a checkpoint rollback because W&B resets `_step` per run. Summary reduction can include values beyond the checkpoint. Even with an axis, a gap before the retry's first evaluation can retain old values. To use a trainer-computed checkpoint-consistent scalar, read its summary key without merging.

Lightning's default `WandbLogger()` honors this environment contract unchanged.

Use the [trainer environment](#trainer-contract) to pass rotating credentials and proxies to the reader. SDK account credentials also work. The worker request contains no credentials, and previews do not authenticate.

## Trainer contract

![PhaseSweep writes the trial's settings, runs your command and reads one score back. A score inside your bounds is COMPLETE and can win. One outside a bound or constraint is INFEASIBLE. A crash, trial timeout, missing score or failed gate is FAIL. A trial stopped from outside is INTERRUPTED, uses up no trial and runs again.](images/one-trial.svg)

`execution.cwd` sets the trainer's directory. Relative values are anchored to the config file. When unset, the CLI uses its starting directory and MCP uses the catalog entry's `cwd`. Relative program paths and `PATH` entries resolve in the trainer's directory. The directory is part of persistent study identity. See [moving a project or its runs](runtime.md#moving-a-project-or-its-runs) and [continuation checks](runtime.md#resolve-a-changed-study-or-trainer-environment) for resolving a mismatch.

PhaseSweep shell-quotes substituted paths and names and each `{overrides}` argument. Write `$VAR` or `${{VAR}}` for a shell variable. `{trial_id}` is the decimal trial number that opened the directory. Numbering starts at 0 in each study, and an in-place retry keeps that number even though its new ledger row has a different one. `{run_name}` takes the form `<experiment>-<phase>-<trial_id>-<attempt ID>` and includes the ID of the attempt that first used the trial directory. See [interrupted trials](runtime.md#interrupted-trials-rerun) for how retries reuse these values.

PhaseSweep sets `PHASESWEEP_TRIAL_DIR`, `PHASESWEEP_TRIAL_ID`, `PHASESWEEP_PHASE`, `PHASESWEEP_RUN_NAME`, `PHASESWEEP_GENERATION_ID`, `PHASESWEEP_ATTEMPT_ID`, `PHASESWEEP_OVERRIDES_SHA256`, the managed objective path when applicable, and leased GPU variables. These per-attempt PhaseSweep names cannot be set in `env`. It also sets `PYTHONUNBUFFERED=1` unless the config supplies a value, so a stopped Python trainer's log holds everything it printed. A trainer in another language must flush its scores itself. The generation ID is the MCP run ID for a detached run. In-place retries retain the trial directory and its original trial ID and receive a new attempt ID. Write evidence and any resumable checkpoint in the trial directory.

Before the trainer exits, follow the [result file rules](#objective-evidence-constraints-and-gates) and wait for every child, including data loaders and helpers. Start services that must outlive the trial outside its command. See [process cleanup](runtime.md#timeouts-cleanup-and-continuation) for the grace period and failure rules.

The plan shows the trainer directory and environment contract. [Inspection commands](runtime.md#inspection-commands) describes when PhaseSweep checks trainer executables. A replay that only reads retained results needs no trainer.

`inherit_env: none` starts with the base variables listed by `phasesweep explain execution.inherit_env`. Use `inherit_env: [NAME, ...]` to add selected ambient variables or `inherit_env: all` for the whole environment. In every mode, `execution.passthrough_env` adds the listed variables when set, then explicit `env` values take precedence. Quote `env` values so they remain strings. If the trainer cannot import a package or find a program, inspect its [recorded reason and stderr](runtime.md#following-a-run) before widening inheritance.

Before new trials, `run` and `run --dry-run` warn about names listed in either environment list that the composed trainer environment lacks. Base variables, `TMPDIR`, the names PhaseSweep sets for each trial and `CUDA_VISIBLE_DEVICES` are exempt, and `env` or a tracker can supply a listed name. An unset `CUDA_VISIBLE_DEVICES` under `gpu_policy: none` shows the trainer every GPU. `validate` skips this check.

A persistent study tracks explicit `env` values and names listed in `execution.inherit_env`. Base variables and the other variables passed by `all` reach the trainer untracked. To pin a value such as `PATH`, list its name or set it in `env`. Of the `inherit_env` settings, only the choice of `all` enters the study fingerprint. Switching between `none` and `[]` keeps the same study. Managed W&B destinations stay with their attempts. The [MLflow target check](mlflow.md#configure-the-source-experiment) handles the tracking address and experiment selector.

`TMPDIR` and names in `execution.passthrough_env` stay out of comparisons even when set in `env`. The ledger stores tracked values in plain text and `config.snapshot.yaml` includes explicit `env` values. Export rotating credentials, list their names in `execution.passthrough_env` and leave `execution.record_env` off. Enabling it writes the entire trainer environment to `environment.json`.

An absolute executable in `trial_command` avoids relying on ambient `PATH`. If a launch refuses a changed value or a replay warns about an earlier environment, follow the [environment-mismatch remedy](runtime.md#resolve-a-changed-study-or-trainer-environment).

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

The arguments:

- `value` is required and accepts a finite Python or NumPy real scalar. Convert a scalar tensor or a 0-D array with `.item()` or `float()` first.
- `name`, `split` and `policy` are required keywords. They must equal the extractor's `objective_name`, `split` and `policy`; a mismatch fails the trial.
- `checkpoint` is a required nonempty string naming the evaluated checkpoint. It must equal the extractor's `checkpoint` when that is set.
- `step` is a required non-negative integer, equal to the extractor's `expected_step` when that is set.
- `progress` is optional and maps names such as `tokens` to finite non-negative numbers. The envelope already supplies `step`, so it cannot be a key here. Supply the configured axis when `evaluation_axis` selects one of these names.
- `extra` is optional: more top-level fields for the file, as described below.

The helper writes atomically to `PHASESWEEP_OBJECTIVE_PATH`, set only for a `json_envelope` metric and defaulting to `result.json` within the trial directory. It embeds the managed generation ID, attempt ID, and input digest. The digest covers the exact generated trainer configuration or the resolved CLI input record. A later call replaces the envelope. A path edit changes new attempts' destination, and a re-read uses each producing attempt's original path.

`extra` adds finite JSON fields beside the envelope fields. It cannot replace `schema_version`, `status`, `generation_id`, `attempt_id`, `overrides_sha256`, `objective`, or `evaluation`. Convert tensors or NumPy scalars with `.item()` where needed. `observe`, constraints, and gates read those fields with dotted keys, such as `{type: json, path: result.json, key: peak_memory_gb}`.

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

- `gpu_policy: whole_node` leases the listed GPUs together and exposes them as local devices 0 to N-1. Match `--nproc_per_node` to the list. See [GPU isolation](runtime.md#gpu-isolation) for validation and continuation.
- PhaseSweep sets nothing rank-specific: no `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR` or `MASTER_PORT`. The launcher sets them for each rank.
- The launcher is the trial's root process. PhaseSweep waits for it and takes its exit status as the trainer's, so it must wait for its ranks and exit nonzero when one fails; `torchrun` and `accelerate launch` both do.
- Every rank sees the same objective path and tracker run ID. Gather on rank 0 and use only that rank to [write the result envelope](#reporting-an-objective) or log tracker metrics.
- `torchrun` ranks run in their own sessions. On Linux the guardian adopts survivors if the launcher is killed. See [interrupted trials](runtime.md#interrupted-trials-rerun) for cleanup and recorded causes.

### Check the trainer contract with one trial

Before a long sweep, copy the config to a new experiment such as `contract_check` and use `storage: null` with one fixed trial. Keep the trainer command, environment, evidence readers, and the needed fixed overrides, device settings, and gates.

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

To test resume, repeat the smoke with `experiment: resume_check` and `storage: auto`. Interrupt after a checkpoint is saved, then run again. The next run should identify the retry:

```text
04:23:00  contract_check  trial 1  RERUN of trial 0
                          reason: stopped by SIGINT
04:23:00  contract_check  trial 1  RUNNING  in trial 0's directory
```

The retry's `RUNNING` line names the original trial's directory, and `phasesweep status resume_check.yaml --trials` lists it as a rerun of that trial. The trainer log should show it loading the checkpoint and continuing from its saved step; a log that starts from step 0 means the trainer does not resume, and each rerun trains from the beginning. See [rerun rules](runtime.md#interrupted-trials-rerun).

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
