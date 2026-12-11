# Development

## Source checkout

```bash
git clone https://github.com/pszemraj/phasesweep.git
cd phasesweep
pip install -e ".[dev,wandb,mlflow]"
```

The development extra includes MCP and Hydra for integration checks, pytest-xdist for local parallel tests, and setuptools-scm for the release-version regression; the optional W&B and MLflow extras exercise the installed SDKs. The MLflow server tests in `tests/test_mlflow_integration.py` (marked `integration`) start a local tracking server and need full `mlflow` at the client's version, as in the [MLflow example](mlflow.md#run-the-cpu-example-locally); they skip without it. Run Python-dependent commands in the environment where you installed the project.

To install unreleased `main` without an editable checkout:

```bash
pip install git+https://github.com/pszemraj/phasesweep.git
```

## Quality gates

During iteration, run the mandatory checks and tests for the changed subsystem. Complete qualification uses [both non-live lanes](#test-tiers). Run the repository checks sequentially:

```bash
pytest -m "contract and not live"
ruff check .
ruff format --check .
mypy src
bash scripts/check_module_size.sh
```

> [!IMPORTANT]
> Within this checkout, run one test lane at a time and keep `pytest` separate from lint and type checks: process-supervision and timeout tests are timing-sensitive. Bounded test overlap with other projects is allowed.

### Git hooks

The [hook configuration](../.pre-commit-config.yaml) calls the tools installed in the active environment and builds none of its own, so commit from a shell with that environment active. The development extra provides `pre-commit` and `pathlint`; after installing it, enable the hooks once per clone:

```bash
pre-commit install
```

| Hook | Stage | Runs on |
| --- | --- | --- |
| development environment | pre-commit, pre-push | every commit and push, before the other hooks |
| `ruff check --fix`, `ruff format` | pre-commit | changed Python files |
| `pathlint check` | pre-commit | changed `src/` and `tests/` Python files |
| module size | pre-commit | changed `src/` and `tests/` Python files |
| typing escapes | pre-commit | changed `src/` and `tests/` Python files, each checked whole |
| review-provenance tags | pre-commit | changed `src/` and `tests/` Python files |
| contract tests | pre-commit | every commit, collecting the whole suite and running the tests marked `contract` |
| `mypy src` | pre-push | the whole package |

The development environment hook stops the run when the `python` first on `PATH` has no `phasesweep` installed, which means another environment is active.

Ruff checks public docstrings and function annotations, and mypy checks source typing; both also run in CI. The development extra and [CI](../.github/workflows/ci.yml) pin the same exact versions of `ruff`, `mypy` and the YAML stubs; raise them in both places together. When Ruff rewrites a file, stage the fix and commit again.

The [module-size hook](../scripts/check_module_size.sh) limits each touched source or test module to 2000 lines. The [typing-escapes hook](../scripts/check_typing_escapes.py) rejects `Any`, `typing.cast`, and `# type: ignore` anywhere in a `src/` or `tests/` Python file, including docstring type fields; the word in prose or inside a string is not an escape. Narrow values with `isinstance`, use `TypedDict` for known shapes and `Protocol` for external APIs, or use `phasesweep.runtime.json.JsonValue` / `JsonObject` for open JSON. The review-provenance hook rejects `review vN`, `PR #N`, `reviewer N`, `blocker N`, `gap hunt`, `pre-vN` and `finding X1` in comments and docstrings; state the reason in place and leave provenance to git history.

`pre-commit run --all-files` runs the commit hooks over the whole tree; `pre-commit run --all-files --hook-stage pre-push` runs the push hooks: the environment check, then `mypy src`.

### Source prose review

```bash
python scripts/sample_docstrings.py -n 30 --seed 42
python scripts/sample_docstrings.py --audit > /tmp/phasesweep-prose-review.txt
```

The audit scans every source docstring (including attribute documentation) and comment, reporting narrative wording, repeated paragraphs of at least 20 words, and prose blocks of at least 120 words before API sections. It reports every candidate with its location and reason; it does not edit files or fail because of findings. Review the context before removing text: emphasis and length can describe useful contracts, and stale behavior claims require checking the implementation. Runtime strings such as field descriptions, CLI help and error messages are outside this scan. This is an optional local review tool, not a hook or CI check.

### Test tiers

Complete non-live qualification runs the parallel lane, including integration tests, followed by the serial self-signalling lane. Use a bounded worker count, for example:

```bash
pytest -n 2 --dist worksteal -m "not live and not reference_trainers and not signals_own_pid" \
  --durations=25 --durations-min=1
```

`worksteal` balances tests across a bounded number of workers. `-n auto` can overload process-launch and deadline checks. For fast iteration, add `and not integration` to the parallel marker expression. The non-live lanes isolate their files in temporary directories and make no outbound calls. Test servers, workers and command-line runs inherit `MLFLOW_DISABLE_TELEMETRY` from [`conftest.py`](../tests/conftest.py). Tests that launch a trainer importing MLflow pass it through `execution.passthrough_env`.

For a manual CPU smoke test, use a scratch experiment directory, a fresh mode-0700 `PHASESWEEP_LOCK_DIR`, and scratch `XDG_STATE_HOME` and `XDG_CACHE_HOME` directories. Tracker workers write their request files under the cache.

Run only the complementary self-signalling lane serially, after this checkout's parallel lane exits:

```bash
pytest -m "not live and signals_own_pid"
```

Both lanes run on Linux and macOS. Tests that require real Linux procfs or PID namespaces skip on macOS; native macOS identity tests require a macOS host. Synthetic providers exercise parsing and routing across hosts, while native identity and MPS lease tests cover macOS host paths. Together these lanes cover the same cases as plain `pytest`, so qualification needs no duplicate full serial pass. Only tests that signal their own runner require the serial lane within this checkout.

If tests fail under contention, wait for an idle machine and rerun only the failing node IDs serially. Do not rerun the whole suite. Add the duration-report options shown above to either lane to inspect its runtime.

> [!NOTE]
> A command-line `-m` replaces the `-m 'not live and not reference_trainers'` in `addopts`. Include both exclusions when using a broad marker expression for ordinary testing.

`@pytest.mark.live` tests use real host hardware or a live external service, so the default lanes exclude them. The W&B round trip in `tests/test_wandb_live.py` runs a two-phase W&B-only sweep with a pure-Python trainer. It checks the per-attempt W&B run IDs and captured objectives, publication, inherited parameters, and a replay that reads no W&B state. Its resume test kills a trial's runner after the first attempt's rows reach W&B and checks that each attempt logs its own run, named by its attempt ID, and that the rerun's `eval/loss.min` objective with `merge_attempts: true` is scored from the retained history of both runs. A failure prints the runs' URLs, states, summaries and histories. W&B can serve a finished run's summary minutes late, so each read may wait up to its 600-second budget and a test can take tens of minutes. It needs the W&B SDK installed and credentials that may write to the project you name, and skips when `PHASESWEEP_WANDB_ENTITY` or `PHASESWEEP_WANDB_PROJECT` is unset; `PHASESWEEP_WANDB_BASE_URL` selects another W&B server:

```bash
PHASESWEEP_WANDB_ENTITY=YOUR_ENTITY PHASESWEEP_WANDB_PROJECT=YOUR_PROJECT \
  pytest -m live tests/test_wandb_live.py
```

`@pytest.mark.reference_trainers` tests run the [reference trainers](#reference-trainers) through `phasesweep run`. They also carry `integration`, so `pytest -m integration` by itself selects them; add `and not reference_trainers` to keep them out. Each trainer's tests skip when its libraries are missing. Torchtitan also skips when CUDA device 0 is unavailable or lacks the free memory it needs.

A test is `@pytest.mark.integration` when it manages real processes, waits on wall-clock time, drives a multi-step durable recovery workflow, or is otherwise slow: its call phase takes at least one second. Everything else stays in the fast tier, including engine runs with quick trainers, such as `run_experiment` over an `echo` trainer, which spawn their subprocess inside the package.

Mark tests explicitly according to the rules above, including tests that call shared helpers. Use pytest's built-in duration report to identify slow cases. Durations are advisory; timing thresholds do not fail a run.

Mark a cross-module contract test with `@pytest.mark.contract`, or set `pytestmark = pytest.mark.contract` when it applies to the whole module. The commit hook and CI select `contract and not live`.

An autouse fixture, `guard_runner_signals` in `tests/conftest.py`, fails any test whose code would send a real signal to pytest, its parent, or either one's process group; a signal-0 liveness probe passes. A test that signals its own PID on purpose, to drive a shutdown handler, carries `@pytest.mark.signals_own_pid`, which lifts only that one target.

GitHub Actions runs one Linux job on pull requests: Ruff linting, Ruff format checking, mypy, the module-size check, and the contract tests (`pytest -m "contract and not live"`, which also collects the whole suite), with the tests importing from `src/` and no package build. That test step runs on one Python version and stays within about 20 seconds; the full suite stays local to control CI cost. Live tests are opt-in.

The supported Optuna range is `>=4.6,<4.10`. PhaseSweep relies on its local storage and sampler internals for read-only inspection and position-seeded draws. `tests/test_draw_positions.py::test_model_samplers_resume_exactly_as_an_uninterrupted_run` exercises TPE and CMA-ES after reopening the study. Validate those behaviors before widening the range.

The W&B reader supports `>=0.28,<0.29`. Tests exercise that SDK's summary decoding and error behavior with controlled responses, plus supervised worker fixtures for deadlines, cleanup faults, and recovery; only the live W&B round trip reaches the service. Input tests use the real Hydra 1.3 parser and entrypoint; rendering itself has no Hydra runtime dependency.

### Shared test setup

Use `tests/conftest.py` for isolation fixtures, model builders and trial records; `tests/experiments.py` for dictionary-based YAML configuration; `tests/ledger_fixtures.py` for golden publications and journal mutations; `tests/mcp_helpers.py` and `tests/recovery_helpers.py` for MCP and recovery setup; and `tests/tracking_helpers.py` for shared tracking fakes, experiment setup and local MLflow servers. Import shared setup from these support modules rather than another test module. Keep assertions and scenario-specific malformed input or trainer programs with their tests. Helpers that other modules import have public names.

When many cases of a module read the same published sweep, build it once in a module-scoped fixture (once per xdist worker) instead of once per case: run the build inside `isolated_module_build` from `tests/conftest.py`, which gives it the homes, lock directory, GPU inventory and signal state the autouse fixtures give each test, and serve it inside `readonly_tree` from `tests/ledger_fixtures.py`, which fails the first test that adds, removes, rewrites or re-modes anything below it. A case that damages or edits the publication builds its own. `published_run` in `tests/test_mcp_read_tools.py` restarts the MCP app over a private copy of the run state while the experiment tree stays read-only.

For a persisted format change, follow the [ledger fixture regeneration procedure](../tests/fixtures/ledgers/README.md#regeneration).

## PyPI releases

Use relative links for repository files in Markdown. The root [README](../README.md) also supplies the package description on PyPI, so its links to repository files and its phase diagram use absolute GitHub URLs. The [public metadata tests](../tests/test_public_metadata.py) require link targets that do not depend on a checkout and keep the diagram directly below the introduction.

Versions come from Git tags through setuptools-scm. The [`publish.yml` workflow](../.github/workflows/publish.yml) builds one wheel and one source distribution from the commit recorded by a published GitHub Release. The build restricts setuptools-scm's Git tag selection to that release's tag, so other tags on the same commit cannot determine the package version. It requires a stable `v`-prefixed PEP 440 tag whose commit is contained in `main`, then checks that both distributions contain the tag's normalized version and the project name `phasesweep`. GitHub prereleases are skipped, and prerelease version tags are rejected even for normal GitHub Releases.

PyPI trusts this publisher for the `phasesweep` project, configured in [PyPI account publishing](https://pypi.org/manage/account/publishing/):

| Field | Value |
| --- | --- |
| PyPI project name | `phasesweep` |
| GitHub owner | `pszemraj` |
| GitHub repository | `phasesweep` |
| Workflow filename | `publish.yml` |
| Environment name | `pypi` |

The publishing job uses the GitHub environment `pypi` with no required reviewer. GitHub creates it on first use if it does not exist. Only this job has `id-token: write`; it uploads the validated distributions with short-lived OIDC credentials and attestations. No PyPI API-token secret is needed.

For each release:

1. Complete the local quality gates above and merge the changes into `main`.
2. Publish a normal GitHub Release with a new stable version tag, pointing to a commit that includes the publishing workflow. Keep release notes in GitHub Releases. Publishing starts the workflow; draft creation and tag pushes do not.
3. Check the workflow result and the [PyPI project](https://pypi.org/p/phasesweep): version, wheel, source distribution, README rendering, and attestations.

Versions already uploaded to PyPI cannot be replaced; duplicate uploads fail visibly.

## Package map

- `phasesweep.config`: Pydantic Experiment models, strict YAML loading, and shared config `--set` path edits (`run_overrides`).
- `phasesweep.engine`: phase orchestration, fingerprints, local persistence, immutable generation publication, and read-only status.
- `phasesweep.evidence`: JSON, envelope, log, W&B, and MLflow extraction and gates, and the baseline (`evidence/baseline.py`) of the stamps of every path the readers and gates read before an attempt runs, which lets a rerun in its trial's directory tell its own results from earlier ones, and a re-read tell an earlier attempt's files from a later one's.
- `phasesweep.reporting`: trainer-side JSON-envelope objective writer.
- `phasesweep.tracking`: MLflow run bindings, supervised controller operations, result delivery, and upload retries.
- `phasesweep.runtime`: subprocess supervision, GPU leases, locks, local storage URLs, override rendering, and the terminal primitives of human-readable output (`runtime/terminal.py`: the colour decision, terminal width, prose wrapping, display paths). Keep `runtime/supervisor.py` stdlib-only; see the [launch ordering](invariants.md#9-nothing-runs-before-its-process-identity-is-durable).
- `phasesweep.mcp`: catalog registry, stdio server, detached runner, durable run handles, frozen snapshots, the failure payload a run read returns (`mcp/failures.py`), and operator recovery.
- `phasesweep.cli`: Click command surface.
- `phasesweep.next_steps`: the next steps the CLI prints, each naming a command to paste: the run's closing block, the line after a stopped run or `sync-tracking`, and the pending-MLflow lines of `run` and `status`. Every command spells the config path and `--set` assignments as typed, through `config_command`.
- `phasesweep.trial_table`: the plain-text trial tables of `status --trials`, rendered from the engine's trial tables with the width and colour decision passed in.
- `phasesweep.run_report` builds the [live run report](runtime.md#following-a-run). Progress blocks and `PhaseWarning` records share a one-line representation for `run.log` and a width-aware console rendering. A warning about a phase or one of its trials is a `PhaseWarning` (`runtime/terminal.py`), logged at `WARNING` by whichever layer finds it; a warning about the whole experiment, the ledger file, the lock or the machine stays a plain record. A supervisor with no phase context returns notices for `launch_trial` to log. The CLI writes the banner and closing report directly.
- `phasesweep.plan_report` renders the [inspection report](runtime.md#inspection-commands) shared by `validate` and `run --dry-run`.
- `phasesweep.errors`: the shared operator-facing error taxonomy and the operator steps behind the `fix:` lines.
- `phasesweep.formats`: every persisted-format version constant, grouped by where the record lives (Optuna ledger, artifact root, attempt directories, MCP state) under the front-door stamp that guards it. It imports nothing from PhaseSweep. The guardian (`runtime/supervisor.py`) runs without the package, so the controller passes it the lifecycle record's version on its command line.
- `phasesweep.examples`: the toy trainers `fake_train` and `mlflow_train`, which the templates and examples run as the `phasesweep-fake-train` and `phasesweep-mlflow-train` console scripts.
- Packaged data: `templates/` (the `init` templates), `config_reference.yaml` (parsed by `config/reference.py`, which expands its shared blocks into every key path for `explain`, `explain_config`, typo suggestions and validation hints), and `mcp/agent_prompt.md` (the agent guide that the MCP `get_guide` tool and `phasesweep_run_and_monitor` prompt return).

The configuration reference is written by hand. `tests/test_config_reference.py` compares its expanded key paths, variants, types and defaults with the schema. It does not validate prose about bounds, units or interactions.

Its first header block is the title, and the second is the general notes that `phasesweep explain --notes` prints and `explain_config` returns without a key, so keep that block to what someone writing a config acts on. A `# ---------- Title ----------` banner, at any indent, starts a section, and the comment block right after it, ending at a blank line, is the section's rules, which `explain` prints before the section's keys. A column-0 `TitleCase:` line below the Shared blocks banner defines a shared block, described by the comment lines directly above it. A signature that names blocks, such as `JsonExtractor | WandbExtractor (required)`, expands each block's fields below that key, tagged by the block's `type` field, and `<<: Name` merges a block's fields at its indent. The parser rejects an unknown or unused block and a comment block it cannot attach to a key, a section head or a block.

Common package-root calls are `load_experiment`, `run_experiment`, `experiment_status` and `report_objective`. Schema types are defined in `phasesweep.config.models` and `phasesweep.config.search`. Tests that need internals import direct modules under `engine`, `evidence`, `tracking`, `runtime`, or `mcp`.

Within `phasesweep.engine`, responsibilities map to modules as follows:

| Responsibility | Modules |
| --- | --- |
| Experiment and phase orchestration | `run`, `phase` |
| Trial launch, objective extraction and worker threads | `trial`, `workers` |
| Samplers and trial identity | `optuna` |
| Winner selection and repeat groups | `selection`, `repeats` |
| Feasibility under the configured metric and constraint bounds | `bounds` |
| Dry-run planning and the live progress report | `preview`, `progress` |
| Artifact serialization and generation provenance | `artifacts`, `provenance` |
| Typed engine failures | `errors` |
| Resume selection and continuation preflight | `resume`, `study_policy`, `guards` |
| Ledger storage: the only module that constructs Optuna storage | `ledger` |
| Locks and stale-attempt cleanup | `locking`, `attempts`, `cleanup` |
| Root ownership and retained evidence checks | `artifact_roots`, `evidence` |
| Paths, state records, and fingerprints | `paths`, `state`, `fingerprints` |
| Trial directory reuse, physical attempt lineage and the next launch that attributes shared evidence | `trial_dirs` |
| Re-reading the kept attempts of other reading studies into the addressed study | `reread` |
| Growing a search space in place, and the grid cell order across its recorded spaces | `growth`, `grid_order` |
| Advisory confound verdicts on the ranked population, frozen at selection | `confound` |
| Publication and read-only views | `generation`, `publication`, `read` |
| Why a recorded phase refuses a run or waits, as `status` reports it | `status_refusals` |

`mcp.recovery.recover_run` implements [operator recovery](mcp.md#run-state-and-recovery); the CLI owns its arguments and rendering.

See [durability invariants](invariants.md) for storage, publication, and process ordering.

The ordinary control flow is:

```mermaid
flowchart TD
    cli["CLI or detached MCP runner"] --> run["run.run_experiment"]
    run --> preflight["take experiment lock, check and bind artifact root and ledger, preflight attempts"]
    preflight --> phase["phase._run_phase"]
    phase --> retained["re-read kept attempts of other reading studies when available"]
    retained --> work{"trials to launch?"}
    work -->|yes| claim["pass launch checks and claim the generation once"]
    work -->|no| select
    claim --> optimize["Optuna optimize"]
    optimize --> launch["supervise trainer"]
    launch --> evidence["read configured scalar and gates"]
    evidence --> select["select feasible winner"]
    select --> next{"more phases?"}
    next -->|yes| phase
    next -->|no| changed{"claimed, or no matching publication?"}
    changed -->|yes| generation["write immutable generation"]
    changed -->|no| unchanged["make the matching publication current"]
    generation --> prepare["prepare an MCP snapshot when applicable"]
    prepare --> pointer["commit last-successful pointer"]
    pointer --> snapshot["record the MCP publication receipt when applicable"]
```

## Test map

The [durability invariants](invariants.md) identify the implementation and primary test for each storage, publication, process supervision, recovery, rerun and result reuse rule.

- `tests/test_e2e.py` covers a complete experiment and `--from-phase` replay. `tests/test_engine_read.py` covers inspection against a real journal, and `tests/test_publication_transaction.py` covers publication across failed writes, restart and configuration changes.
- `tests/test_config.py`, `tests/test_param_validation.py`, and `tests/test_overrides.py`: Experiment validation, composition, parameter domains, and retained input boundaries.
- `tests/test_run_overrides.py`: shared `--set` key syntax, created-key notes, derived-config validation and study inspection with overrides.
- `tests/test_config_reference.py` and `tests/test_explain.py`: the configuration reference against the schema, its parser's shared blocks and section rules, and `phasesweep explain`.
- [`test_extractors.py`](../tests/test_extractors.py) covers scalar extractors, shared W&B captures and gates. [`test_mlflow.py`](../tests/test_mlflow.py) covers native history selection, run bindings and shared captures. [`test_mlflow_integration.py`](../tests/test_mlflow_integration.py) exercises both ownership modes against local HTTP. Cases that leave the server running share a module-scoped server per worker and use separate experiments. Stopped-server replay uses a dedicated server. Each server starts on a copy of a database migrated once per session. On Linux it also receives a termination signal if its pytest worker dies.
- `tests/test_mcp_*.py` cover catalog validation, frozen results, detached launch and run state. `tests/test_mcp_cancel.py` and `tests/test_mcp_recovery.py` check operator remedies against persisted run records.
- `tests/test_terminal.py`, `tests/test_terminal_output.py`, `tests/test_trial_table.py` and `tests/test_cli_help.py` cover terminal formatting, `status --trials`, help text, and closed-terminal and closed-pipe behavior.
- `tests/test_run_report.py` and `tests/test_run_report_summary.py` cover live trial text, closing counts and repeat-group winners, including report ordering and terminal width. `tests/test_run_log.py` covers the saved report and diagnostics.
- `tests/test_init.py`, `tests/test_fake_train.py` and `tests/test_reporting.py`: template creation and runs, the toy trainer's seed noise, catalog scaffolding, and the objective-envelope writer (`report_objective` and `report-objective`).

## Reference trainers

Findings about trainer behavior must be reproduced in one of these six loops. They cover what counts as a step, what owns the learning rate, how skipped and accumulated steps behave, and what a checkpoint restores.

1. `hf_trainer` uses Hugging Face `Trainer` (transformers 5.26.0). The CPU example uses cosine decay with linear warmup and two micro-batches per optimizer update. `global_step`, the scheduler's `last_epoch` and AdamW's step count equal the update count, and the first update uses learning rate 0. An optimizer skip leaves the scheduler in place. Resume restores model, optimizer, scheduler, RNG and `global_step`. Transformers writes each `checkpoint-N` in place and writes `trainer_state.json` last. Both this example and GRPO restore the newest checkpoint with a trainer state the library can parse. With `--report_to=mlflow` from `experiment_mlflow.yaml`, `MLflowCallback` logs at `global_step` into the run the trainer opened from `MLFLOW_RUN_ID`. Final evaluation shares the last step with the loop's own evaluation. A rerun evaluates again at the same steps and produces the same values for evaluations the interrupted attempt logged past its checkpoint.
2. `trl_grpo` uses TRL `GRPOTrainer` (trl 1.19.0). It generates completions every `steps_per_generation × num_iterations` micro-steps and reuses them in between. `steps_per_generation` defaults to `gradient_accumulation_steps`. The buffer and the micro-step counter are outside the checkpoint, so a rerun starts a new generation cadence from the restored weights. With two micro-batches per update, `steps_per_generation=2` and `num_iterations=3`, a 40-update run generates 14 times at updates 0, 3, …, 39. A rerun from update 10 generates at 10, 13, …, 37, making its completions and losses diverge from the clean run. The trace reads the rate in `on_pre_optimizer_step` because `on_step_end` sees the next update's rate. `Trainer.train()` can run one extra update if it restores at `max_steps` with prompts left. The example loads the final weights directly for evaluation.
3. `accelerate_loop` is a hand-written loop on Accelerate (accelerate 1.16.0). A prepared scheduler advances `num_processes` times per optimizer update, or once with `split_batches=True`. It stays in place during accumulation and skipped updates. On one process the counter advances once per update over two micro-batches. A one-update run uses the configured rate and ends with the scheduler at zero. `save_state` stores model, optimizer, scheduler and RNG states, plus the accumulation counter. The checkpoint directory names the update count and `skip_first_batches` skips consumed batches.
4. `torch_loop` follows nanochat's `base_train.py` with the host's PyTorch install, which the extra does not pin. Each iteration derives the learning rate and AdamW's beta1 from the step integer and writes both into the optimizer's parameter groups. It accumulates two micro-batches per update. The checkpoint holds the step integer, model and optimizer.
5. `flax_optax` uses Flax NNX with Optax (flax 0.12.12, optax 0.2.9, jax 0.12.0.1). The schedule reads the optimizer transform's counter before incrementing it, so update k uses count k-1. That counter advances only on a gradient update. With `every_k_schedule=2`, `optax.MultiSteps` tracks micro-batch position as `mini_step` (1, 0, 1, 0) and actual updates as `gradient_step` (0, 1, 1, 2). `nnx.Optimizer.step` counts every `update` call (1, 2, 3, 4). Orbax checkpoints the model and the entire optimizer state.
6. `torchtitan` uses torchtitan's `Trainer` (torchtitan 0.4.0) with a two-layer Llama 3 debug model and FlexAttention. `train_step` counts optimizer updates. The accumulation count comes from `num_tokens_per_train_step` and the tokens per micro-batch across pipeline micro-batches and data-parallel ranks. The counter advanced once per update over two micro-batches. `LRSchedulersContainer` wraps a `LambdaLR` that steps after the optimizer with linear warmup, a stable phase and linear, sqrt or cosine decay. The first update uses `lr/warmup`. A non-finite loss or gradient norm stops the run. Resume restores model, optimizer rates, scheduler `last_epoch` (from which it recomputes the rate), step, tokens seen and dataloader position. RNG starts fresh. Torchtitan recognizes `step-N` only after DCP writes `.metadata`. The reference config saves a full final checkpoint because the model-only default cannot resume. If a rerun restores the final step, the script runs the trainer's validator on the restored weights before reporting. The trainer leases one GPU and runs a single process with rank variables in the experiment's `env`. Its `datasets` pin conflicts with the Transformers and TRL pins, so it uses the separate `dev-trainers-titan` extra.

Each [reference trainer](../examples/reference_trainers) is `<name>/train.py` with its `experiment.yaml` (`hf_trainer` also has `experiment_mlflow.yaml`) and runs a tiny synthetic workload for a few dozen updates. The trainer takes hyperparameters from the command line and its trial directory from the environment. The base configurations read the objective file written by `report_objective`. The managed `hf_trainer` configuration reads its objective from MLflow. `trace.jsonl` in the trial directory records each optimizer update, the library step, the rate the update used and its attempt ID.

[`test_reference_trainers.py`](../tests/test_reference_trainers.py) checks two runs for each trainer. A clean sweep must publish a winner. After a SIGINT past a checkpoint, the rerun must reuse the trial directory and match the clean run's step and learning rate on its first update. The suite also checks Accelerate's one-update budget and stops torchtitan and GRPO after the final checkpoint but before objective reporting. Those reruns must report without another update, and torchtitan must match the clean score.

With the [development checkout](#source-checkout) installed, add `pip install -e ".[dev-trainers]"` on Python 3.12 or later for the Flax and JAX pins. For torchtitan, use `pip install -e ".[dev,dev-trainers-titan]"` in a separate environment with a GPU. Run `pytest -m reference_trainers`.

The pins in `dev-trainers` and `dev-trainers-titan` are exact and frozen. A pin moves only as its own change, on a branch that re-runs the trainers and re-checks the behaviors recorded above.

Other training stacks join the list only once they have actually been run under PhaseSweep: modded-nanogpt, Levanter in the Marin monorepo, Lightning, verl, and Megatron or NeMo. Some are covered by an entry already: Axolotl, Unsloth and LLaMA-Factory by the Hugging Face and TRL entries, and MaxText by the Optax entry. torchtune and torchforge are inactive.

The `hf_trainer` MLflow cases score the run logged by Transformers' callback and use the same local server dependency as the [MLflow integration tests](#source-checkout). They skip without the server package. W&B service behavior has its own [live tests](#test-tiers).

## Single-node assumptions

PhaseSweep coordinates the processes on one machine through `flock` on local files, in three places, each marked in the code with a `Single-node assumption:` comment:

- The experiment lock, `.phasesweep.lock` in the artifact root plus one beside the journal (`engine.locking._run_lock_paths`), keeps a second run, a prune or a recovery off an experiment that is in use. It lives with the experiment, so it does not depend on the lock directory.
- The sweep marker, `sweep-<token>.lock` in the lock directory (`engine.locking.sweep_marker`), refuses a second sweep on the machine unless its config sets `allow_concurrent_sweeps` ([one sweep at a time](runtime.md#storage-and-locks)).
- The GPU leases, `gpu_<index>.lock` in the lock directory (`runtime.gpu._try_host_gpu_lease`), give each trial its own device.

`flock` assumes one kernel and local disks: two hosts mounting the same tree over a network filesystem do not exclude each other. The sweep guard and the GPU leases are also only as wide as the lock directory. `PHASESWEEP_LOCK_DIR` is how tests and sandboxes isolate themselves, and setting it opts the process out of machine-wide coordination, which `validate`, `run --dry-run` and `mcp check` state while it is set; the experiment lock does not depend on it. Closing that gap is a [tracked TODO](#tracked-todos). A multi-node extension must replace all three mechanisms.

## Tracked TODOs

- TODO(mcp): Replace the private FastMCP strict-schema patch when the SDK exposes a tested public closed-input-schema API; keep behavior-level request validation as the safety net until then.
- TODO(locking): Coordinate a process that relocates the lock directory with sweeps under the default. The sweep guard and GPU leases are only as wide as the lock directory, so a process that sets `PHASESWEEP_LOCK_DIR`, such as a sandboxed agent, neither sees nor is seen by sweeps under the default ([single-node assumptions](#single-node-assumptions)). The maintainer wants this closed. It needs a larger change because tests and sandboxes relocate the directory with the same variable, so the program cannot tell isolation from a forced relocation: the fix needs different mechanisms for those two cases, or a coordination point that is not on a relocatable path.
- TODO(runtime): Design an explicit completion-budget mode only if its attempt accounting, failure cap, and timeout semantics are specified separately.
- TODO(engine): An order check for a finished chain. Each phase sweeps one field and every later phase inherits the settled value ([phase composition](config.md#phase-composition)), which automates the case where the fields are mostly independent and the order to sweep them in is predictable. They are never fully independent, so a finished chain leaves one question open: was that order right? The check sweeps an early phase's field again with every later winner fixed, for example the learning rate once depth and regularization are settled, and reports whether the value the chain settled on still wins. It is a sanity check for the operator's own judgment, not a new winner: it changes no inherited value and starts no further round, because repeating it could go on forever. The configuration at the settled value is already measured, by the last phase's winning trial. Not designed yet: how the check is requested, where its trials live and what it prints. Until then config load refuses a phase that searches a key an inherited phase sampled, and that refusal is the design, not a gap. Tracked in [#40](https://github.com/pszemraj/phasesweep/issues/40).

## Declined requests

These have been requested and declined. Check this list before proposing one again, and reopen an item only with a reason its entry does not already answer.

- **Refusing symlinked, shared or hard-linked state, and a lock directory shared by several users.** PhaseSweep serves one user on one machine. Its state directories, `PHASESWEEP_HOME` and lock directory follow symlinks so they can live on another disk, an existing record is read whatever its mode or link count, and only creation modes are set. Defending one account's state against another local account, including a root-owned group lock directory for several accounts, is outside single-node scope. See the [trust boundary](runtime.md#trust-boundary).
- **Rejecting a touched result file on a retry.** A trainer can legitimately rewrite identical bytes in place. See the [trial-directory result rule](invariants.md#33-a-trials-rerun-continues-in-its-directory-alone-and-the-files-there-are-the-trials-result).
- **Rejecting an earlier attempt's result file when its ctime and link count both change.** Hard-linking the file for backup changes both without changing the bytes. The [evidence checks](invariants.md#32-a-trial-is-scored-only-from-files-inside-its-trainer-directory-or-its-producing-attempts-records) protect reproducibility. Replacing content while preserving size and mtime requires a deliberate edit.
- **Waiting for writes to an earlier tracker run during capture.** The trainer's process group has exited before capture starts, so a rerun that bound no run uses the earlier run as the tracker holds it. A change in run status triggers a repeat capture to keep the status and points from one reading.
- **Following links through directories prune does not walk.** Prune checks the symlinks inside every trial directory it keeps and the gate paths of the current and published configs. A kept trial that links to a directory outside the trial directories, inside the experiment directory or not, whose own entries link back into a trial prune would delete, is not searched. A gate path catches that arrangement, so it only escapes for a phase removed from the config before it published.
- **Reporting a recorded abort in `status` while a finished trainer's evidence is still unread.** The reading can change the step the phase needs, so status names the rerun that settles the trial, and that run reports the abort.
- **Scoring an older tracker run when a newer run trained without the objective.** The older point may be a mid-training value, so the attempt has nothing to score and reruns once ([invariant 39](invariants.md#39-a-run-that-trained-without-reporting-the-objective-is-never-scored-from-an-older-run)), whether the newer run is the attempt's own or the one standing in for a rerun that bound none.

- **Extending pooled noise calculations to objectives near `1e155`.** These values fall outside the numerical range targeted for sweep advice.
- **Distinguishing integers past `2**53` in numeric edge advice.** Sweep reporting does not require that precision for integer hyperparameters.
- **Escaping newlines inside a displayed categorical value.** Multiline categorical labels are outside the table's intended use.
- **Changing the notice for an external GPU lock.** The branch preserves the existing lock behavior and its message.
- **A separate refusal for an MLflow run binding of another record format inside a trial's objective provenance.** `_validate_objective_provenance` in `engine/evidence.py` reports it as malformed evidence. The study and artifact-root format stamps refuse a ledger or tree written under another format before any trial evidence is read, so only a hand-mixed tree reaches the nested check.
- **Clearing the stored TPE feasibility value from a trial that a re-read adopts as failed** (`_adopted_row` in `engine/reread.py`). Optuna's TPE never reads that value from a failed trial, only from complete, pruned and, with parallel workers, running ones, and nothing else reads it, so it changes no sampling and no selection.

- **Reading or migrating trees and ledgers written in an older format.** The repo is still unstable and we aren't supporting backward compatibility until it stabilizes. The checkout that produced the data can still inspect it. See the [persisted-format rules](../AGENTS.md#compatibility-and-persisted-formats).
- **Advice for removed config keys** such as `allow_seed_search`. A removed key fails as an unknown key, like any other; configs that use one stay on the revision that accepted it.
- **An `await_run` limit above 600 seconds, or a streaming watch tool.** MCP calls have a client-bounded request and response. The [tool workflow](mcp.md#tool-workflow) polls with the same `run_id`.
- **Importing trials from another experiment or a changed study.** Trials under a changed study fingerprint trained a different configuration. A changed reading setting can [re-read kept evidence](runtime.md#correct-a-reading-setting). Derive the new configuration with `run --set` under a new `experiment` name.
- **An audit-only mode for seed or repeat phases that publishes no winner.** `repeats` already publishes each group's spread with the winner, and a phase that publishes nothing would be a second phase kind for the same need.
- **A launch queue that chains sweeps.** A scheduler is outside a single-node sweep tool. An agent waits on the blocking run with `await_run` and launches the next one.
- **Per-item paired bootstrap.** This needs per-example data. [Repeat groups](runtime.md#repeat-groups) compare trial-level objectives.
- **Cost tiebreak for near ties.** Selection ranks the configured objective with draw position as the tiebreak. [`cost_key`](config.md#repeats) advises a cheaper configuration separately.
- **Visiting grid configurations in listed order.** A seeded configuration shuffle gives a partial or deadline-truncated search a spread across the space instead of one corner. Each configuration's repeat values stay consecutive in their listed order, so the shuffle does not scatter repeat groups.
- **Rewriting raw package files and PyPI metadata to pin documentation URLs.** Those static files link to `main`; the installed `explain` and `init` surfaces select release-tag links at read time. Build-time rewriting would add a second link mechanism and a build hook solely to change the raw-file view; the installed surfaces already provide the version-aware links.
- **Splitting `mcp/tools.py` by size alone.** Moving code without removing a responsibility or mechanism adds review scope without simplifying the implementation. A responsibility moves out as a unit when one is cohesive, as the read-time failure composition did into `mcp/failures.py`.
- **A nonzero exit for an accepted incomplete winner or pending MLflow uploads.** `allow_incomplete_on_timeout` expressly accepts the incomplete result. [MLflow delivery](mlflow.md#result-delivery-and-recovery) is independent of the sweep outcome.
- **Shorter trial directory names.** The name identifies both the trial number and the attempt that opened the directory. Scripts can use `trials.csv` from the [output tree](runtime.md#output-layout).
- **Reporting a name missing from `mlflow_required` as a gate failure rather than an objective read error.** The gate and objective share one capture. A required name missing across the bound runs fails that capture. The error identifies the missing name and lists available keys of that kind.
- **Restricting `record_env` to `true` and `false`.** It is a plain boolean, and every boolean key accepts the same YAML forms.
- **Treating a key that overrides a `<<:` merge as a duplicate key.** Keys written in a mapping win over merged ones under standard YAML merge semantics. A key written twice in one mapping, or a second `<<`, is still rejected.
- **Dropping the experiment-level `trainer_config` check because each phase's composition check repeats it.** The experiment-level check names the `trainer_config` key the override format cannot carry; the phase check only reports that composition failed for that phase.
- **A separate `slow` test marker with a counted budget.** `integration` is the slow tier: a test whose call phase takes at least one second carries it, and fast focused runs leave it out.
- **One shared failure boundary for the `json_equals`, `json_scalar_bound` and JSON `artifact_size` gates.** Each handler's read-and-report block is four lines and converts a different value. A shared boundary needs a new exception type or a union return, which adds more indirection than the three copies cost.
- **A shutdown wait for a trainer that has reported an objective but not exited.** Only the envelope extractor could know that an objective was reported before the trainer exits, a Ctrl-C asks the run to stop, and an interrupted trial resumes from its checkpoint in its own trial directory, so the stop costs only the steps since that checkpoint.
- **Running tracker SDK calls in the controller instead of a supervised worker.** A blocked SDK call cannot be cancelled in-process, so only a process the supervisor can kill keeps the one deadline over SDK construction, requests and retries.
- **`init` writing a toy `train.py` beside the config.** A project that already has a `train.py` would hit `init`'s no-overwrite refusal, and `init` would write two files. The local templates run the packaged `phasesweep-fake-train` console script and the mlflow template runs `phasesweep-mlflow-train`.
- **Dropping the launch preflight's trial-program check.** Without it a missing program fails every trial after its draw is allocated and records each as a failure. The check judges only what it can read without running a shell and never refuses a command it cannot judge; the [trainer contract](config.md#trainer-contract) lists what that is.
- **A failing exit status when every catalog entry fails to load.** The server starts in its stale-catalog state, where each response names the failing ids and their fix, whether one entry failed or all of them. A catalog that cannot be read as a whole still exits 2.
- **Growing string, boolean or mixed choice lists in place, or any choices under `random` or `tpe`.** Optuna rejects a changed categorical list when writing and drops that parameter when replaying the journal. To test added choices, use a separate grid with the original phase's other values fixed. [Phase composition](config.md#phase-composition) disallows searching a key the parent sampled.
- **Growing `repeats.values` in place.** Seeded random groups trials by draw position divided by the repeat count, so a new count regroups every recorded trial.
- **Growing a search space in place under `cmaes`.** CMA-ES models only parameters whose distribution is the same in every trial. A widened parameter would silently fall back to random sampling for the rest of the study. Use a separate seeded `random` or `tpe` phase with the other values fixed.
- **`validate` refusing an `n_trials` below a study's recorded target.** `validate` reads the ledger only to refuse a fixed-configuration or grid target above its retry ceiling. A lowered target is a resume refusal, which `run --dry-run` reports with the rest of the launch contract.
- **A new MCP failure code once `recover-run` settles a `cleanup_uncertain` run.** The code names why the run stopped. Whether a step remains is `recovery_required`, which reads false after recovery, and the `remediation` says that cleanup is settled and that a new run resumes.
- **Retrying a held lock inside `try_lock_file`.** Only a run taking its experiment locks must outlast a `status` probe. The probe, the GPU leases and the MCP launch and run leases need the immediate answer.
- **`mcp check` and `validate` resolving a trial program through `PATH`.** They run in the operator's shell. The [trainer contract](config.md#trainer-contract) describes which programs launch can check against the trainer's own `PATH`.
- **Loading an MCP catalog only when its trainers are ready to run.** A separate trainer directory can disappear without invalidating a catalog entry or its saved results. `mcp check` checks trainer readiness for launch-enabled entries, and launch checks it when work would start.
- **Dropping a pending MLflow run creation on the first lookup miss inside its request window.** The server may still commit the request. See [creation reconciliation](mlflow.md#result-delivery-and-recovery).
- **Restricting the exceptions that preserve a trial after an evidence write fails.** This boundary encloses only writes to the ledger. Storage adapters can raise different exceptions. Once a write is uncertain, the trial must remain recoverable regardless of the exception type.
- **Handling a bare `NaN` token in a JSON objective as a non-finite number.** The decoder refuses nonstandard JSON constants before the extractor looks up the objective, so the trial fails as an unreadable objective; its reason says the file holds `NaN`.
- **A generation-pruning command.** Generation records are kilobytes, and the `code_revision` check and MLflow delivery read them. [`phasesweep prune`](runtime.md#output-layout) frees the trial directories, which is where the disk goes.
- **Pruning trial directories automatically during `run`.** Deleted trainer files cannot be restored, so `prune` is a separate confirmed command until it has seen real use.
- **An MCP tool for `prune`.** It deletes files, so it stays an operator command with a report to read before `--confirm`.
- **Pruning past an unreadable or altered historical winner record.** Records are written atomically, so only outside damage produces one, and the refusal retrains or loses nothing. When the record cannot be restored, the refusal names the way out: move the generation's `summary.yaml`, `generation.yaml` and `phases/` out of its directory, keeping `config.snapshot.yaml` and `reproducibility.json`, which re-reads and prune's copies of its trials load. Removing the whole generation directory breaks both.
- **Naming GPUs by UUID or MIG token.** `gpu_ids` takes `nvidia-smi` indices, and every trainer that gets `CUDA_VISIBLE_DEVICES` also gets `CUDA_DEVICE_ORDER=PCI_BUS_ID` so an index means the same card everywhere. UUID and MIG naming served partitioned datacenter GPUs, which are outside single-node scope.
- **An MCP audit log and `list_experiments` paging.** The run handles, status files and runner logs under the catalog's `state_dir` already record what each run did, and a single-node catalog is short enough to return whole.
- **Telling a same-size rewrite apart within one second on a one-second-timestamp filesystem.** A rerun rewrites an earlier attempt's file only after a new `phasesweep run` starts, and the shortest gap measured between the two writes was 1.5 seconds, with a trainer that exits at once. The evidence, rerun and re-read tests pass with their files on an ext4 image with whole-second timestamps. One delivery test fails there about half the time: when two generations both lose their MLflow closeout to a kill and their lifecycle records get the same whole-second mtime, `tracking.publication._generation_timestamp` cannot order them and the older reading is sent as the current one. Two killed closeouts inside one second do not happen outside a script.
- **Refusing a dangling symlink at `XDG_STATE_HOME`.** Its target is created like any other missing state directory. `PHASESWEEP_HOME` and the lock directory refuse a dangling link by name, because they are explicit overrides the operator pointed somewhere.
- **Launching a grid's failed-cell retries beside its last undrawn cells.** With `n_jobs` above 1 the retries wait for the undrawn cells' batch, which idles workers for at most one trial duration. Ordering retries by attempt count instead of trial number changes which cell a replayed study retries, and keeping replay exact would need a new kind of ledger row that every reader handles.
- **Recovering a draw whose bookkeeping failed before the trainer started.** A runner killed between the draw and the launch already costs nothing. Only a failed write in that window, such as a full disk, spends the draw; it loses no training, and raising `n_trials` by one replaces it.
- **Rechecking process identity in `_signal_members` between enumeration and signalling.** The window is microseconds, and another process group would have to take the PID inside it.
- **Withholding edge advice when a restored journal does not match the population that selected the winner.** No interruption produces that state: Optuna never reopens a finished trial and reruns take new numbers, so only a ledger restored by hand from an older copy reaches it.
- **Passing a finished phase's trials to the closing summary instead of reopening the journal.** The reopen takes 39-59 ms on a 300-trial journal, once per phase, under the experiment lock, and the summary's other readers need every sibling study of the phase anyway.
- **Sharing phase trial reads across generations within an MLflow delivery pass.** A pass costs about 0.6 seconds at 5 generations of 20 trials and 1.8 seconds at 10.
- **Rewording `require_study` and `ORIGINAL_TARGET_STEP` for MCP agents.** Neither reaches an MCP result: `require_study` runs only under the CLI's `status`, `show-winners` and `sync-tracking`, and `ORIGINAL_TARGET_STEP` reaches an MCP run only as a run-log warning.
- **An MLflow status gate on the earlier run a trainer-owned rerun is scored from.** PhaseSweep cannot see a trainer's end of training, so a rerun that exits 0 without logging is taken at its word; the selected point existing in the trial's runs is the guard. See [MLflow](mlflow.md).
- **Leaving the banner and the closing `log:` line off a run that is refused before it starts.** The banner states what was asked for, which is what a refusal is read against, and the engine can refuse only after it has printed. The `log:` path is where the experiment's earlier runs are recorded.
- **Dates in the run report's timestamps.** The console line stays short; `run.log` records every line with its date.
- **Printing prose whole when a run's output is redirected and `COLUMNS` is unset.** The report has one width rule (`COLUMNS`, then the terminal's size, then 80 columns) that prose wraps to. A path is never split: one that does not fit after its label goes whole on its own line and runs past the width. Set `COLUMNS` to widen redirected output. A refusal's `phasesweep:` and `fix:` lines are the exception: they stay one line each off a terminal, because scripts match on them.
- **Reflowing the trial line and the summary for very long phase and parameter names.** Layout at natural width is best effort: tables and facts are never cut, and a long name can push a line past the terminal's width.
- **A directory line under every failed trial in `status --trials`.** The refusal after failed trials names the phase directory, and `trials.csv` there lists each trial's directory; a line per failure would bury the table.
- **Dropping `0 from a previous run` from the summary headline of a run that replayed nothing.** The headline keeps one shape, so the count that tells a resumed run from a fresh one is always in the same place.
- **Quoting the closing `log:` path.** It is a location to read, not a command; the lines meant to be pasted, the `Next:` command and the resume command, are shell-quoted.
- **Naming `timeout_seconds_per_trial` in a trial's `timeout after Ns` reason.** The reason is the stored record of what happened; the `fix:` line after a phase in which a trial timed out names the key to raise.
- **A console line, or a shorter wait, for a second Ctrl-C during shutdown.** A second signal can interrupt the first line's write, and cutting the wait can precede proof of cleanup. The first signal announces the wait, bounded under [interrupted trials](runtime.md#interrupted-trials-rerun).
- **Filling every refusal's `fix:` step with the invocation's exact command.** Only the CLI layer knows the command as typed, so the lines it builds itself (the `Next:` command, the resume command, `sync-tracking`'s steps) print it whole; a step raised by the engine names the command with `CONFIG` in place of the config path.
- **Ordering earlier-generation MLflow delivery by generation start time.** Delivery orders generations by their oldest pending record so a run named by two pending readings ends on the newer reading. See [managed run status](invariants.md#30-managed-run-status-follows-the-retained-attempt-outcome).
- **A delivery tally shared across per-trial MLflow uploads.** Each bound trial attempts its own upload so one unanswered request cannot silence live tracking for the rest of the sweep. The [batch delivery passes](mlflow.md#result-delivery-and-recovery) handle pending records.
- **A `run --dry-run` line for MLflow records earlier runs left pending.** A dry run previews what a run would launch and sends nothing. `status` reports the pending count with the command that sends it, and a run's closing lines say what it delivered.
- **Reading a tracking worker's slot with the recovery rule for trial attempts.** Recovery settles a `launching` attempt that has no process identity only because the experiment lock proves the controller that launched it is dead. A tracking operation is released by its own live controller, so its slot is retired only when the worker never launched or its cleanup is confirmed.
- **Dropping the underscore from engine names that `cli.py` imports.** The engine's module-level names are package-internal throughout and `cli.py` is inside the package; a rename across every import site would change no behavior.
- **Carrying the environment-cohort warning for a reused winner in MCP run results.** It would be a new result field for an advisory note. A launch that needs new trials under a changed trainer environment is already refused with the differing variables, and [MCP setup](mcp_setup.md) says how to pin them.
- **Recovering registered attempts before checking a new phase's trainer directory and program.** A phase with no study has nothing to replay, so it must be able to launch before the invocation does anything else; a launch refused there changes nothing, and the next launch that passes recovers the attempts. A phase that has a study is checked after recovery, which is what tells new work from a replay that needs no trainer.
- **Settling several pending trials in trainer completion order.** Recovery settles them in attempt-registry order, so with `n_jobs` above 1, pending trials of mixed verdict and a streak one short of `max_consecutive_failures`, whether the abort trips depends on that order. Parallel workers finish in a timing-dependent order in a live run too, so either order is one the run could have produced, and following completion order would mean reading every registry entry before resolving any.
- **`validate` skipping a relative trial program when `execution.cwd` is unset.** The trainer then starts in the directory PhaseSweep was started from, so `validate` judges the program against its own directory, which is what a run started there would resolve. The refusal prints the resolved path, and `validate` prints the `trainer cwd` it used.
- **Evaluating local gates before a trial is left pending for an unreadable tracker.** Gates run only on a result that has its objective. The pending trial keeps its training and meets its gates when a later read answers, with the same verdict and no retraining. Running them early would also need a split between local and tracker-backed gates, so that an outage is not paid for twice.
- **Checking a carried winner's reproducibility record against its generation before `show-winners` prints its code revision.** Only a record copied by hand from another generation's directory could differ, and the revision feeds one display line. Publication validation already checks the identity of the records a publication depends on.
- **Keeping or repairing a malformed tracking-operation registry entry instead of deleting it.** Recovery cannot read the entry, so it holds nothing recovery could use. The fix line has the operator confirm that no process of the operation's group is alive before deleting it.
- **Making the unreadable-record refusal's `pgrep -af <run-id>` immune to a wrapper shell.** Run through `ssh host '…'` or `sh -c`, the wrapper's own command line holds the run id and is listed, which only delays moving the records. The listing by environment does not match its own command.
- **A `fix:` line for a malformed MLflow delivery record in `status` and `sync-tracking`.** Delivery records are written atomically, so only a file edited or damaged from outside is malformed. `status` then ends with an internal error and `sync-tracking` with an error that names the record. A run's scores and winners do not depend on these records.
- **Naming `allow_incomplete_on_timeout` on the phase-timeout refusal.** The `fix:` line gives the one step that keeps what the config asked for, a longer timeout. Accepting an incomplete result is a different decision; `phasesweep explain 'phases[].allow_incomplete_on_timeout'` and [Timeouts, cleanup, and continuation](runtime.md#timeouts-cleanup-and-continuation) describe it.
- **An automatic rerun for a trainer killed by the out-of-memory killer.** Memory use rarely varies from trial to trial, so a rerun fails the same way. The first such failure is the signal to lower the batch size and run again.
- **Binding process ownership to a host identity, for recovery run from another machine.** One machine runs a sweep and recovers it. Records read from a second host over a shared filesystem are outside single-node scope.
- **Several GPUs per trial with `n_jobs` above 1, and a rendezvous port per trial.** `single_per_trial` gives each trial one GPU and `whole_node` gives one trial all of them. Splitting a node into multi-GPU slots is left to whoever extends the tool past one GPU per trial.
- **Keeping the ambient `CUDA_VISIBLE_DEVICES` under `gpu_policy: none`.** That policy assigns no binding, and the trainer's environment is what `inherit_env`, `passthrough_env` and `env` say it is; [GPU isolation](runtime.md#gpu-isolation) says to carry the ambient value through one of them.
- **A warning when the lock directory or the journal is on a network filesystem.** A sweep's state lives on the local disk of the one machine that runs it.
- **Delivering later generations to MLflow past a corrupt published one, and leaving a re-read pending when the producing config snapshot is damaged.** Both records are written atomically, so only a file damaged from outside is unreadable, and the refusal names it.
- **A trainer-written receipt before an earlier attempt's result is scored.** PhaseSweep cannot observe a trainer's own end of training. The [trial-directory result rule](invariants.md#33-a-trials-rerun-continues-in-its-directory-alone-and-the-files-there-are-the-trials-result) lets the rerun report the trial's existing value file.
- **Naming the earlier run as the source of a merged W&B extremum, and positioning an aggregate objective at the row of its extremum.** The capture lists the merged keys, and the position of an aggregate is where its series ends, which is what the evaluation-point check compares.
- **Scoring a rerun's `log_regex` over earlier attempts' streams.** `stdout.log` and `stderr.log` are the attempt's own captured streams; a trainer that wants its best value across a resume reports it through the objective file.
- **Hydra `+key` and `~key` override prefixes, and constraints between parameters checked before launch.** Override keys name existing trainer settings, and a combination the trainer rejects fails as a trial with the trainer's own message.
- **A canonical lock order for `whole_node` leases.** Each lease is a non-blocking try that releases everything on failure, so two runs listing the same devices in opposite order collide only while their retries stay in step.
- **Narrowing or skipping the unkeyed history scan that verifies a W&B run's row count.** A keyed scan omits rows missing a key. An unchanged index on a closed run lets the reader reuse scan coverage across polls. Revisit if a [reference trainer](#reference-trainers) times out scanning a real long history. The current loops have no W&B case.
- **Making the 10-second helper settle window and the SIGTERM grace configurable.** The settle window is twice the slowest observed helper exit after parent death. The [reference trainers](#reference-trainers), including the MLflow callback case, stayed within both limits. Revisit when a legitimate helper exit or checkpoint flush needs longer.
- **A trainer-reported restore position for merging a rerun's tracker history.** A gap between the checkpoint and the first new evaluation can retain stale points under the [MLflow](mlflow.md#select-metrics-and-require-evidence) and [W&B](config.md#wb-evidence) merge rules. In the Transformers MLflow run, stopping at update 32 left `eval_loss` at steps 10, 20 and 30. The rerun restored checkpoint 20, replaced step 30 and scored step 40. Revisit if a trainer's evaluations diverge from its restored step. The W&B merge still has no real reference-trainer case.
- **Detecting a framework callback that ends the managed MLflow run early.** Transformers registers `MLflowCallback` ahead of user callbacks and ends a run it opened in `on_train_end`. In a reference-trainer run this sent metrics from a user end callback and `trainer.evaluate()` to an untagged run. A trial then needed an in-loop final `eval_loss` in its bound run to score. [Opening the run in the trainer](mlflow.md#choose-run-ownership) with `mlflow.start_run()` before building the `Trainer` keeps all points in the bound run.
- **An environment variable that tells a trainer its attempt is a rerun.** The [reference trainers](#reference-trainers) resume from the checkpoint in the trial directory. `PHASESWEEP_ATTEMPT_ID` just labels the trace.
- **A `toml_file` override format.** The six [Reference trainers](#reference-trainers) take their overrides as `argparse` flags, so none needs a file. A reference trainer that cannot take its overrides on the command line brings this back.
- **An `evaluation_axis` for MLflow objectives.** An MLflow objective is compared on the selected observation's step, as [confound verdicts](runtime.md#confound-verdicts) describes. Transformers' MLflow callback logs at `global_step`, the optimizer-update count, so an `hf_trainer` sweep of 20 and 40 updates compared steps 20 and 40 under `select: last` and flagged `evaluation_point`, and read `n/a` under `select: min` ([Reference trainers](#reference-trainers)). A reference trainer whose logged step is not its training position, or a sweep over batch size or accumulation, where one update is a different amount of data, brings this back.
- **A rank guard in `report_objective`.** The rank variable depends on the launcher. The [multi-process contract](config.md#multi-process-and-multi-gpu-trainers) calls for rank 0 to write after gathering. Revisit if a multi-rank reference trainer loses an objective to a second writer.
- **Shared helpers for an exact-integer check, a finite-scalar check, a phase lookup by name, a monotonic deadline type, the baseline target path and an atomic JSON writer, and one delivery inventory per MLflow pass.** Each was measured and made the source larger. The existing spellings are one-line expressions (`type(x) is int`, a `next(...)` scan, `time.monotonic() + budget`), the scalar checks raise differently worded refusals, the JSON record writers split between the private and the ordinary atomic writer and share one serializer (`runtime.json.json_text`), and passing delivery records down a pass changes five signatures to save re-reads of small files.
- **Exit status 1 after a broken pipe.** A write to a pipe whose reader exited, or to a terminal that hung up, is dropped and the command keeps its own status (`cli._StandardStreamFile`). A dropped SSH session must not fail a run, and `phasesweep status CONFIG | grep -q …` under `pipefail` must not fail because `grep` stopped reading.
- **An `error:` word in the refusal prefix.** A refusal prints as `phasesweep: MESSAGE` with its `fix:` line, the ordinary form for a command-line tool. Scripts and tests match these lines.
- **Printing the run banner only once `run.log` exists.** The CLI prints the banner, with the path the log will have, before the engine takes the locks and opens the log, so a run refused at that point names a file that was never created. Moving the banner into the engine changes its entry point for one line above a refusal that already states the next step. Revisit if a refused run's banner misleads someone in practice.
- **Moving `REPRODUCIBILITY_SCHEMA_VERSION` when a config key is added or removed.** The constant versions `reproducibility.json`, whose layout a config key does not change; the record holds the config snapshot's path and SHA-256, not its fields, and no fingerprint reads `allow_concurrent_sweeps` or a GPU device list. `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` is the snapshot's guard and refuses a tree written under another set of keys before any snapshot is parsed.
- **A refusal for a regular file where the default lock directory belongs.** Nothing on one machine puts a file at `~/.cache/phasesweep/locks`. A symlink on that path that leads nowhere, as when a disk is not mounted, is named by every preview and by the run.
- **Checking the sweep guard before the experiment lock creates the experiment directory.** A run refused with exit status 75 because another sweep is running leaves `<workdir>/<experiment>` holding its `.gitignore`, `.ignore` and lock file. The experiment lock comes first so that a second run of the same experiment is refused as busy rather than named as the sweep it competes with; the directory is the one the rerun uses, and every reader treats it as an experiment that never ran.
- **A `prune` warning for tracker data inside a trial directory.** `mlflow.tracking_uri` accepts only an HTTP(S) or Databricks target, the trainer is always handed `MLFLOW_TRACKING_URI`, PhaseSweep's own tracking records live in `<experiment>/tracking/`, and results are read from the configured server only, so `status`, `show-winners`, `sync-tracking`, a raised `n_trials` and a changed reading setting all work after a confirmed prune. Only a second store a trainer chooses to write under `PHASESWEEP_TRIAL_DIR` goes with the directory, as its checkpoints do.
- **Telling a publication-only rerun apart from no rerun in MCP `get_latest_run`.** A `phasesweep run` that launches nothing and whose winners the current publication already holds claims no generation and leaves the pointer byte for byte as it was. If an MCP launch of that experiment failed before it claimed a generation, `get_latest_run` keeps reporting that launch after such a rerun. Nothing on disk records the rerun, and reads by the experiment ID return the published result either way.
- **Matching a pruned trial's recorded gate verdicts to the gates of the study that measured them.** A re-read pairs those verdicts with the config's gates by position. They come from another study's gates only when the study that launched the trial is missing from the ledger, and no PhaseSweep command deletes a study, so only a ledger edited by hand reaches it.
- **Reading a CLI sweep as succeeded in MCP when its publication committed but `generation.yaml` still says `running`.** A kill has to land in the few milliseconds between the two local writes that end a publication. `phasesweep status` reports the publication, the MCP read returns the winner with its integrity, and the rerun it recommends replays the publication without retraining.
- **A refusal for a lock directory that can be written but not listed, a lock file that can be read but not written, or a runner lease that cannot be read.** PhaseSweep creates the default lock directory `0700` and its lock and lease files `0600` and never changes a mode afterwards, so each state takes a `chmod` by hand. The run's own refusal names a lock file the OS will not open.
- **Releasing the sweep marker when its removal fails.** The removal fails only if the lock directory loses write access while the sweep runs, which no sequence on one machine produces without a `chmod` during the run.
- **Separate locks for journals whose names differ only by letter case.** The journal lock's name is case-folded so that two spellings of one journal share a lock on a case-insensitive macOS volume. Two such journals in one directory cannot exist there, and one config must work on both platforms.
- **Resolving `visible_params` through the catalog entry that launched a run after that entry is renamed.** A read by experiment ID applies the policy of the entry the agent names, which is the operator's current word for that tree, narrowed by the policy the run launched under. A read by the old run ID withholds every value because its entry is gone.
- **Failing an MCP launch when the sync of the runs directory fails.** Losing the handle takes that failure and then a power cut, two faults in one short window. A directory sync that fails is logged, as for [every state record](invariants.md#43-an-interrupted-state-write-leaves-a-record-every-reader-accepts), because the change is already visible.
- **Finishing `recover-run --confirm` past a tracker worker cache it cannot write.** The command stops with the directory and the step, loses nothing, and completes when rerun after the directory is fixed. Recording the cleanup while leaving the trial's evidence unread would add a half-recovered state for a condition one `mkdir` or `chmod` clears.
