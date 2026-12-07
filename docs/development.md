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

`worksteal` balances tests across workers. Test homes, caches, host-lock directories and every journal a test writes use per-test temporary paths; a read-only publication shared within a module lives in that worker's own temporary directory ([Shared test setup](#shared-test-setup)). Tests make no outbound calls: `disable_mlflow_telemetry` in `tests/conftest.py` sets `MLFLOW_DISABLE_TELEMETRY` for the session, which test servers, MLflow workers and command-line runs inherit, and a test whose trainer imports MLflow passes it through `execution.passthrough_env`, as trainers inherit no other ambient variable. For a manual CPU smoke test, use a scratch experiment directory, a fresh mode-0700 `PHASESWEEP_LOCK_DIR`, and scratch `XDG_STATE_HOME` and `XDG_CACHE_HOME` directories. Tracker workers write their request files under the cache. Keep the worker count bounded; `-n auto` can overload process-launch and deadline checks. For fast iteration, add `and not integration` to the parallel marker expression.

Run only the complementary self-signalling lane serially, after this checkout's parallel lane exits:

```bash
pytest -m "not live and signals_own_pid"
```

Both lanes run on Linux and macOS. Tests that require real Linux procfs or PID namespaces skip on macOS; native macOS identity tests require a macOS host. Synthetic providers exercise parsing and routing across hosts, while native identity and MPS lease tests cover macOS host paths. Together these lanes cover the same cases as plain `pytest`, so qualification needs no duplicate full serial pass. Only tests that signal their own runner require the serial lane within this checkout.

If tests fail under contention, wait for an idle machine and rerun only the failing node IDs serially. Do not rerun the whole suite. Add the duration-report options shown above to either lane to inspect its runtime.

> [!NOTE]
> A `-m` on the command line *replaces* the `-m 'not live and not reference_trainers'` in `addopts` rather than adding to it, which is why every marker command on this page that leaves those tests out spells them out.

`@pytest.mark.live` tests use real host hardware or a live external service, so every run leaves them out unless `-m live` selects them. The W&B round trip in `tests/test_wandb_live.py` runs a two-phase W&B-only sweep with a pure-Python trainer. It checks the per-attempt W&B run IDs and captured objectives, publication, inherited parameters, and a replay that reads no W&B state. Its resume test kills a trial's runner after the first attempt's rows reach W&B and checks that each attempt logs its own run, named by its attempt ID, and that the rerun's `eval/loss.min` objective with `merge_attempts: true` is scored from the retained history of both runs. A failure prints the runs' URLs, states, summaries and histories. W&B can serve a finished run's summary minutes late, so each read may wait up to its 600-second budget and a test can take tens of minutes. It needs the W&B SDK installed and credentials that may write to the project you name, and skips when `PHASESWEEP_WANDB_ENTITY` or `PHASESWEEP_WANDB_PROJECT` is unset; `PHASESWEEP_WANDB_BASE_URL` selects another W&B server:

```bash
PHASESWEEP_WANDB_ENTITY=YOUR_ENTITY PHASESWEEP_WANDB_PROJECT=YOUR_PROJECT \
  pytest -m live tests/test_wandb_live.py
```

`@pytest.mark.reference_trainers` tests run the [reference trainers](#reference-trainers) under a real `phasesweep run` and need the `dev-trainers` extra, or `dev-trainers-titan` for torchtitan. The default marker expression in `addopts` excludes them. A command-line `-m` replaces that expression, so `pytest -m integration` selects every reference-trainer test because each also carries the `integration` mark. Include `and not reference_trainers` in your own marker expression to keep them out. Each trainer's tests skip when its libraries are missing. Torchtitan also skips when CUDA device 0 is unavailable or lacks the free memory it needs.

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
- `phasesweep.run_report` builds the live run's report. Each progress block (phase start, trial, rerun, skipped phase, winner) is a message on the `phasesweep.report` logger with a one-line `str()` for `run.log` and `render(width, color=...)` for the console. A warning about a phase or one of its trials is the same kind of block, `PhaseWarning` in `runtime/terminal.py` (phase, text and optional trial, no experiment), logged at `WARNING` by whichever layer finds the condition, so it sits in the phase column and `run.log` keeps its `[phase]` or `[phase/trial_N]` text. The column's width is the console's: `ConsoleHandler.phase_width` is set once by `run` from the phase names, the same width the progress lines use, and a command that sets none pads a warning to its own phase name. A layer that knows a pid and an attempt but no phase, the process supervisor, returns its text on `ProcessResult.notices` and `launch_trial` logs it. A warning about the whole experiment, the ledger file, the lock or the machine stays a plain record. The handler in `runtime/console.py` timestamps these blocks and labels other diagnostics on stderr. The CLI writes the banner, closing summary or replay notice, and closing `log:` line directly to stderr.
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
    generation --> pointer["commit last-successful pointer"]
    pointer --> snapshot["freeze MCP terminal result when applicable"]
```

## Test map

The [durability invariants](invariants.md) identify the implementation and primary test for each storage, publication, process supervision, recovery, rerun and result reuse rule.

- `tests/test_e2e.py` covers a complete experiment and `--from-phase` replay. `tests/test_engine_read.py` covers inspection against a real journal, and `tests/test_publication_transaction.py` covers publication across failed writes, restart and configuration changes.
- `tests/test_config.py`, `tests/test_param_validation.py`, and `tests/test_overrides.py`: Experiment validation, composition, parameter domains, and retained input boundaries.
- `tests/test_run_overrides.py`: shared `--set` key syntax, created-key notes, derived-config validation and study inspection with overrides.
- `tests/test_config_reference.py` and `tests/test_explain.py`: the configuration reference against the schema, its parser's shared blocks and section rules, and `phasesweep explain`.
- `tests/test_extractors.py` covers scalar extractors, shared W&B captures and gates. `tests/test_mlflow.py` covers native history selection, run bindings and shared captures. `tests/test_mlflow_integration.py` covers both ownership modes and stopped-server replay against temporary HTTP servers: one per xdist worker, which each case uses through its own experiment, and one of its own for each replay that stops its server. Every server starts on a copy of a store migrated once per session, and stops if the worker that started it dies.
- `tests/test_mcp_*.py` cover catalog validation, frozen results, detached launch and run state. `tests/test_mcp_cancel.py` and `tests/test_mcp_recovery.py` check operator remedies against persisted run records.
- `tests/test_terminal.py`, `tests/test_terminal_output.py`, `tests/test_trial_table.py` and `tests/test_cli_help.py` cover terminal formatting, `status --trials`, help text, and closed-terminal and closed-pipe behavior.
- `tests/test_run_report.py` and `tests/test_run_report_summary.py` cover live trial text, closing counts and repeat-group winners, including report ordering and terminal width. `tests/test_run_log.py` covers the saved report and diagnostics.
- `tests/test_init.py`, `tests/test_fake_train.py` and `tests/test_reporting.py`: template creation and runs, the toy trainer's seed noise, catalog scaffolding, and the objective-envelope writer (`report_objective` and `report-objective`).

## Reference trainers

PhaseSweep sweeps hyperparameters over someone else's training loop, so a finding about what a trainer does (when its learning-rate schedule advances, what counts as a step, what a resumed run restores) is judged against six real training loops rather than argued in the abstract. A finding about trainer behavior counts when one of these trainers hits it; otherwise it is declined by reference to this list.

The trainers differ on four axes: what counts as a step, what owns the learning rate, what happens on skipped or accumulated steps, and what resume must restore.

1. `hf_trainer`: Hugging Face `Trainer` (transformers 5.26.0). The scheduler steps once per optimizer step and not on a skipped step; `global_step` counts optimizer steps. The reference run uses a cosine schedule with linear warmup and two accumulated micro-batches per update: `global_step`, the scheduler's `last_epoch` and AdamW's step count all equal the number of optimizer updates, so the scheduler does not advance per micro-batch, and the first update of a run uses a learning rate of 0 because the warmup starts there. `Trainer` writes `checkpoint-N` in place, with `trainer_state.json` last. Both the Transformers and GRPO examples resume from the newest checkpoint whose trainer state the library can parse, skipping a checkpoint if an interruption left that file absent or truncated. Resume restores model, optimizer, scheduler, RNG and `global_step` from the checkpoint alone, and the first update after a restore uses the learning rate and step of the same update in an uninterrupted run. With `--report_to=mlflow` (`experiment_mlflow.yaml`), Transformers' `MLflowCallback` logs every log and evaluation at `global_step` into the run the trainer opened from `MLFLOW_RUN_ID`, the evaluation after training landing at the last step beside the loop's own; a rerun evaluates on its restored step, so it logs again, with the same values, every evaluation the interrupted attempt logged past its checkpoint.
2. `trl_grpo`: TRL `GRPOTrainer` (trl 1.19.0). Completions are generated once every `steps_per_generation × num_iterations` micro-steps (forward and backward passes, so `gradient_accumulation_steps` of them make one optimizer update) and reused in between; `steps_per_generation` defaults to `gradient_accumulation_steps`. The trainer keeps the buffer and its own micro-step counter outside the checkpoint, so a resume starts with an empty buffer, generates at once with the restored weights, and then counts its generation cadence from the resume point rather than from step 0. Transformers stops at `max_steps` only once an update has finished, so `train()` restored at the final checkpoint with prompts left would run one more update: the script loads that checkpoint's weights and evaluates them without training. With two accumulated micro-batches, `steps_per_generation` 2 and `num_iterations` 3, an uninterrupted 40-update run generates 14 times (every third update, at updates 0, 3, …, 39); a run resumed from the checkpoint at update 10 generates at updates 10, 13, …, 37, so its completions, and its losses, differ from the clean run's from the first update after the restore while `global_step` and the learning rate match. The scheduler steps once per optimizer update, and a callback sees the next update's learning rate in `on_step_end`, so the trace reads the rate in `on_pre_optimizer_step`.
3. `accelerate_loop`: a hand-written loop on Accelerate (accelerate 1.16.0). A prepared scheduler steps `num_processes` times per optimizer step unless `split_batches=True`, and not while accumulating or on a skipped step: on one process the scheduler's counter advanced once per optimizer update across two accumulated micro-batches. A one-update run uses its configured learning rate and ends with the scheduler at zero. `save_state` stores the model, optimizer, prepared scheduler and RNG states and the accumulation counter; the update count comes from the checkpoint's directory name and `skip_first_batches` skips the consumed batches, and the first update after a restore uses the learning rate and scheduler counter of the same update in an uninterrupted run.
4. `torch_loop`: raw PyTorch in the pattern of nanochat's `base_train.py`, on the host's own PyTorch install, which the extra does not pin. There is no scheduler object: each iteration computes the learning rate and AdamW's beta1 from the step integer and writes them into the optimizer's param groups, over two accumulated micro-batches per update. Resume has only the step integer plus model and optimizer state, and the first update after a restore uses the learning rate and optimizer step count of the same update in an uninterrupted run.
5. `flax_optax`: plain Flax NNX with Optax (flax 0.12.12, optax 0.2.9, jax 0.12.0.1). The schedule is a function of a counter in the optimizer state, the inner transform's own `count`, which advances only on a real gradient update and which the update reads before incrementing it (update k uses the schedule at count k-1). `optax.MultiSteps` tracks `mini_step` (1, 0, 1, 0 over four mini-batches at `every_k_schedule=2`) and `gradient_step` (0, 1, 1, 2) separately, while `nnx.Optimizer.step` counts every `update` call, accumulated or not (1, 2, 3, 4). A checkpoint is an Orbax save of the model and the whole optimizer state, and the first update after a restore uses the step and learning rate of the same update in an uninterrupted run.
6. `torchtitan`: torchtitan's own `Trainer` (torchtitan 0.4.0), the secondary trainer, on a two-layer Llama 3 debug model with FlexAttention. One `train_step` is one optimizer update, and the number of accumulated micro-batches is derived from token counts (`num_tokens_per_train_step` over the tokens of one micro-batch across pipeline micro-batches and data-parallel ranks), not set as a count; the step counter advanced once per update over two accumulated micro-batches. `LRSchedulersContainer` wraps a `LambdaLR` (linear warmup, then a stable phase and linear, sqrt or cosine decay) that steps once per update, after the optimizer step, so the first update uses `lr/warmup`, not 0. Nothing is skipped: a non-finite loss or gradient norm stops the run. Resume restores the model, the optimizer with each param group's learning rate, the scheduler's `last_epoch` alone (the rate is recomputed from it), the step and tokens seen, and the dataloader's position, but no RNG state. A checkpoint is written in place as `step-N`, and torchtitan's own resume picks only a directory holding the `.metadata` file DCP writes last, so the trainer needs no completion filter; the final save is model-only by default, which a rerun would pick and could not resume from, so the reference run saves it whole. The loop saves the final checkpoint before its final validation, so a run stopped between them restores the last step, trains nothing and validates nowhere: the script then runs the trainer's own validator once on the restored weights before reporting. torchtitan's training engine selects an accelerator and has no CPU path, so this trainer leases one GPU as a single process with its rank variables in the experiment's `env`, and its tests skip without a visible GPU. Its `datasets` pin cannot be met beside the trl and transformers pins, so it installs from the `dev-trainers-titan` extra into an environment of its own. The first update after a restore uses the step and learning rate of the same update in an uninterrupted run.

Each trainer is `examples/reference_trainers/<name>/train.py` with its `experiment.yaml`: a tiny random-init model on synthetic data, CPU only except torchtitan's one GPU, a few dozen optimizer updates, integrated the one supported way (overrides on the command line, the trial directory from the environment, the objective through `report_objective`). Each appends one row per optimizer update to `trace.jsonl` in its trial directory, with the update count, the library's own step counter, the learning rate the update used and the attempt that wrote it. `tests/test_reference_trainers.py` runs every trainer directory through `phasesweep run` twice: a clean sweep that publishes a winner, and a sweep stopped with SIGINT once the trial passed a checkpoint and then run again, whose rerun must continue in the same trial directory and whose first update after the restore must match the clean run's step and learning rate. A third case, for torchtitan and `trl_grpo`, stops the sweep once the final checkpoint is complete and before the objective is reported; the rerun must train no further update and report an objective, torchtitan's equal to the clean run's. Install the libraries with `pip install -e ".[dev-trainers]"` on Python 3.12 or later (required by the pinned Flax and JAX), or `pip install -e ".[dev-trainers-titan]"` in a separate environment for torchtitan, and run the suite with `pytest -m reference_trainers`.

The pins in `dev-trainers` and `dev-trainers-titan` are exact and frozen. A pin moves only as its own change, on a branch that re-runs the trainers and re-checks the behaviors recorded above.

Other training stacks join the list only once they have actually been run under PhaseSweep: modded-nanogpt, Levanter in the Marin monorepo, Lightning, verl, and Megatron or NeMo. Some are covered by an entry already: Axolotl, Unsloth and LLaMA-Factory by the Hugging Face and TRL entries, and MaxText by the Optax entry. torchtune and torchforge are inactive.

`hf_trainer` also runs from `experiment_mlflow.yaml`, scored from the run Transformers' callback logs into, against a local MLflow server the test starts; those cases need MLflow's server package, as the MLflow integration tests do, and skip without it. W&B service behavior has only its own live test ([Test tiers](#test-tiers)).

## Tracked TODOs

- TODO(mcp): Replace the private FastMCP strict-schema patch when the SDK exposes a tested public closed-input-schema API; keep behavior-level request validation as the safety net until then.
- TODO(mcp): Resume a study started through the [SSH form](mcp_setup.md#over-ssh) from an interactive shell on the remote machine, to confirm that section's environment note on a real hop. Launching, a dropped connection, reconnecting from a new client and cancelling work between two machines.
- TODO(runtime): Design an explicit completion-budget mode only if its attempt accounting, failure cap, and timeout semantics are specified separately.
- TODO(engine): An order check for a finished chain. Each phase sweeps one field and every later phase inherits the settled value ([phase composition](config.md#phase-composition)), which automates the case where the fields are mostly independent and the order to sweep them in is predictable. They are never fully independent, so a finished chain leaves one question open: was that order right? The check sweeps an early phase's field again with every later winner fixed, for example the learning rate once depth and regularization are settled, and reports whether the value the chain settled on still wins. It is a sanity check for the operator's own judgment, not a new winner: it changes no inherited value and starts no further round, because repeating it could go on forever. The configuration at the settled value is already measured, by the last phase's winning trial. Not designed yet: how the check is requested, where its trials live and what it prints. Until then config load refuses a phase that searches a key an inherited phase sampled, and that refusal is the design, not a gap.

## Declined requests

These have been requested and declined. Check this list before proposing one again, and reopen an item only with a reason its entry does not already answer.

- **Rejecting a touched result file on a retry.** A trainer can legitimately rewrite identical bytes in place, and a value file in the trial directory is the trial's result whichever attempt wrote it.
- **Rejecting an earlier attempt's result file because its ctime changed along with its link count.** A later attempt that hard-links the file, as a backup does, changes both and leaves the bytes alone, so the earlier attempt is still read from it. A replacement that matches the size and mtime and differs in content has to be made on purpose, and the file checks are for reproducibility, not tamper resistance.
- **Waiting for a tracker run that is still being written while a rerun's evidence is captured.** Capture starts after the trainer and its process group are gone, so a run standing in for a rerun that bound none is read as the tracker holds it then. A point that something else logs to that run during the read is not waited for; the capture only reads again when the run's status changes under it, so that the point and the status come from one reading.
- **Following links through directories prune does not walk.** Prune checks the symlinks inside every trial directory it keeps and the gate paths of the current and published configs. A kept trial that links to a directory outside the trial directories, inside the experiment directory or not, whose own entries link back into a trial prune would delete, is not searched. A gate path catches that arrangement, so it only escapes for a phase removed from the config before it published.
- **Reporting a recorded abort in `status` while a finished trainer's evidence is still unread.** The reading can change the step the phase needs, so status names the rerun that settles the trial, and that run reports the abort.
- **Scoring a rerun from an older tracker run past a newer run that trained without the objective.** A run that logged trainer metrics and not the objective did not report its result, so the older point may be a mid-training value. The attempt has nothing to score and reruns once, for its own run and for the run standing in for a rerun that bound none ([invariant 39](invariants.md#39-a-run-that-trained-without-reporting-the-objective-is-never-scored-from-an-older-run)).

- **Extending pooled noise calculations to objectives near `1e155`.** These values fall outside the numerical range targeted for sweep advice.
- **Distinguishing integers past `2**53` in numeric edge advice.** Sweep reporting does not require that precision for integer hyperparameters.
- **Escaping newlines inside a displayed categorical value.** Multiline categorical labels are outside the table's intended use.
- **Special handling for `run --dry-run` output redirected to `/dev/full`.** A full output device is outside the closed-stream regression covered here.
- **Changing the notice for an external GPU lock.** The branch preserves the existing lock behavior and its message.

- **Reading or migrating trees and ledgers written in an older format.** PhaseSweep is still unstable and does not support backward compatibility until it stabilizes. Ledger and artifact format changes bump their record schemas and the respective study or artifact-root stamp; frozen MCP snapshot changes bump the MCP state-format marker. Older data is refused as an unsupported format with a fix line, and the checkout that produced it can still inspect it.
- **Advice for removed config keys** such as `allow_seed_search`. A removed key fails as an unknown key, like any other; configs that use one stay on the revision that accepted it.
- **An `await_run` limit above 600 seconds, or a streaming watch tool.** MCP tool calls are request and response, and clients bound how long one may block. An agent repeats `await_run` with the same `run_id`; [MCP](mcp.md) gives the loop.
- **Importing trials from another experiment or a changed study.** A changed study fingerprint means the recorded trials trained something else; only a changed reading setting [re-reads](runtime.md#correct-a-reading-setting) them. Derive the new configuration with `run --set` under a new `experiment` name and run it.
- **An audit-only mode for seed or repeat phases that publishes no winner.** `repeats` already publishes each group's spread with the winner, and a phase that publishes nothing would be a second phase kind for the same need.
- **A launch queue that chains sweeps.** A scheduler is outside a single-node sweep tool. An agent waits on the blocking run with `await_run` and launches the next one.
- **Per-item paired bootstrap.** This needs per-example evaluation data that PhaseSweep never collects. The tie warning reports each group's gap against a threshold from the sd pooled over the ranked configurations, and `show-winners` lists the groups' params; a phase's `cost_key` can advise a cheaper configuration within one pooled standard error from repeat-level objectives.
- **Cost tiebreak for near ties.** Selection ranks the configured objective and keeps its draw-position tiebreak. `cost_key` advises a cheaper configuration within the winning mean's pooled standard error.
- **Visiting grid configurations in listed order.** A seeded configuration shuffle gives a partial or deadline-truncated search a spread across the space instead of one corner. Each configuration's repeat values stay consecutive in their listed order, so the shuffle does not scatter repeat groups.
- **Rewriting raw package files and PyPI metadata to pin documentation URLs.** Those static files link to `main`; the installed `explain` and `init` surfaces select release-tag links at read time. Build-time rewriting would add a second link mechanism and a build hook solely to change the raw-file view; the installed surfaces already provide the version-aware links.
- **Splitting `mcp/tools.py` by size alone.** Moving code without removing a responsibility or mechanism adds review scope without simplifying the implementation. A responsibility moves out as a unit when one is cohesive, as the read-time failure composition did into `mcp/failures.py`.
- **A nonzero exit for an accepted incomplete winner or pending MLflow uploads.** Both are configured successes: an incomplete winner is published only under `allow_incomplete_on_timeout`, and its winner line says `INCOMPLETE`; pending uploads end with a closing line naming the next run or `sync-tracking`.
- **Shorter trial directory names.** `trials.csv` is the interface for scripts, since `status --trials` is a table for people; the directory name carries the trial number and the attempt that opened it, and each attempt's own records are kept apart under `attempts/<attempt-id>/`.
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
- **Growing string, boolean or mixed choice lists in place, or any choices under `random` or `tpe`.** Optuna's journal rejects a changed categorical list: the writing process raises and a process replaying the journal drops the param. An inheriting phase may not search a key its parent sampled, so the route is a phase with no `inherits`, the original phase's other values in its own `fixed_overrides` and a grid over only the added choices; the two phases' winners are compared by reading both.
- **Growing `repeats.values` in place.** Seeded random groups trials by draw position divided by the repeat count, so a new count regroups every recorded trial.
- **Growing a search space in place under `cmaes`.** CMA-ES uses only params whose distribution is the same in every trial, so a widened param would silently fall back to random sampling for the rest of the study. The route is a seeded `random` or `tpe` phase over the wider range with no `inherits` and the original phase's other values in its own `fixed_overrides`, since an inheriting phase may not search a key its parent sampled.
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
- **Launching a grid's failed-cell retries beside its last undrawn cells.** With `n_jobs` above 1 the retries wait for the undrawn cells' batch, which idles workers for at most one trial duration. Ordering retries by attempt count instead of trial number changes which cell a replayed study retries, and keeping replay exact would need a new kind of ledger row that every reader handles.
- **Recovering a draw whose bookkeeping failed before the trainer started.** A runner killed between the draw and the launch already costs nothing. Only a failed write in that window, such as a full disk, spends the draw; it loses no training, and raising `n_trials` by one replaces it.
- **Rechecking process identity in `_signal_members` between enumeration and signalling.** The window is microseconds, and another process group would have to take the PID inside it.
- **Withholding edge advice when a restored journal does not match the population that selected the winner.** No interruption produces that state: Optuna never reopens a finished trial and reruns take new numbers, so only a ledger restored by hand from an older copy reaches it.
- **Passing a finished phase's trials to the closing summary instead of reopening the journal.** The reopen takes 39–59 ms on a 300-trial journal, once per phase, under the experiment lock, and the summary's other readers need every sibling study of the phase anyway.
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
- **A console line, or a shorter wait, for a second Ctrl-C during shutdown.** The first signal's line says the run is waiting for its trials to exit, and [interrupted trials](runtime.md#interrupted-trials-rerun) gives the bound. A second signal arrives inside the shutdown the first one started, where a line it printed could land in the middle of the write it interrupted, and cutting the wait would report cleanup that had not finished.
- **Filling every refusal's `fix:` step with the invocation's exact command.** Only the CLI layer knows the command as typed, so the lines it builds itself (the `Next:` command, the resume command, `sync-tracking`'s steps) print it whole; a step raised by the engine names the command with `CONFIG` in place of the config path.
- **Sending earlier generations' MLflow records oldest first.** Nothing on the delivery path reads a generation's start time, and MLflow orders runs by their own start times. Records go out in generation-ID order, and no order among earlier generations is documented.
- **One delivery tally shared by a run's per-trial MLflow uploads.** Closeout and `sync-tracking` stop at the first request MLflow does not answer, because everything after it would wait out the same outage. A trial's upload during the sweep is tried by itself, since one unanswered request would otherwise silence live tracking for every later trial; what it leaves pending is sent at closeout.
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
- **Making the capacity refusal's `pgrep -af <run-id>` immune to a wrapper shell.** Run through `ssh host '…'` or `sh -c`, the wrapper's own command line holds the run id and is listed, which only delays moving the records. The listing by environment does not match its own command.
- **A `fix:` line for a malformed MLflow delivery record in `status` and `sync-tracking`.** Delivery records are written atomically, so only a file edited or damaged from outside is malformed. `status` then ends with an internal error and `sync-tracking` with an error that names the record. A run's scores and winners do not depend on these records.
- **Naming `allow_incomplete_on_timeout` on the phase-timeout refusal.** The `fix:` line gives the one step that keeps what the config asked for, a longer timeout. Accepting an incomplete result is a different decision; `phasesweep explain 'phases[].allow_incomplete_on_timeout'` and [Timeouts, cleanup, and continuation](runtime.md#timeouts-cleanup-and-continuation) describe it.
- **An automatic rerun for a trainer killed by the out-of-memory killer.** Memory use rarely varies from trial to trial, so a rerun fails the same way. The first such failure is the signal to lower the batch size and run again.
- **Binding process ownership to a host identity, for recovery run from another machine.** One machine runs a sweep and recovers it. Records read from a second host over a shared filesystem are outside single-node scope.
- **Several GPUs per trial with `n_jobs` above 1, and a rendezvous port per trial.** `single_per_trial` gives each trial one GPU and `whole_node` gives one trial all of them. Splitting a node into multi-GPU slots is left to whoever extends the tool past one GPU per trial.
- **Keeping the ambient `CUDA_VISIBLE_DEVICES` under `gpu_policy: none`.** That policy assigns no binding, and the trainer's environment is what `inherit_env`, `passthrough_env` and `env` say it is; [GPU isolation](runtime.md#gpu-isolation) says to carry the ambient value through one of them.
- **A warning when the lock directory or the journal is on a network filesystem.** A sweep's state lives on the local disk of the one machine that runs it.
- **Delivering later generations to MLflow past a corrupt published one, and leaving a re-read pending when the producing config snapshot is damaged.** Both records are written atomically, so only a file damaged from outside is unreadable, and the refusal names it.
- **A trainer-written receipt before an earlier attempt's result is scored.** A value file in the trial directory is the trial's result whichever attempt wrote it, and PhaseSweep cannot see a trainer's own end of training.
- **Naming the earlier run as the source of a merged W&B extremum, and positioning an aggregate objective at the row of its extremum.** The capture lists the merged keys, and the position of an aggregate is where its series ends, which is what the evaluation-point check compares.
- **Scoring a rerun's `log_regex` over earlier attempts' streams.** `stdout.log` and `stderr.log` are the attempt's own captured streams; a trainer that wants its best value across a resume reports it through the objective file.
- **Hydra `+key` and `~key` override prefixes, and constraints between parameters checked before launch.** Override keys name existing trainer settings, and a combination the trainer rejects fails as a trial with the trainer's own message.
- **A canonical lock order for `whole_node` leases.** Each lease is a non-blocking try that releases everything on failure, so two runs listing the same devices in opposite order collide only while their retries stay in step.
- **Stop guidance for an MCP runner in another PID namespace.** The server and its runners share one host and one process namespace.
- **Narrowing or skipping the unkeyed history scan that verifies a W&B run's row count.** The scan is unkeyed because W&B filters a keyed scan to rows that hold every key, and a matching summary and index can still hide a missing row; a closed run's coverage is kept while its row count and last indexed step are unchanged, so later polls do not scan it again. No reference trainer logs to W&B ([Reference trainers](#reference-trainers)), so none shows the scan's cost on a long history; one that does, and times out on it, brings this back.
- **Making the 10-second helper settle window and the SIGTERM grace configurable.** The settle window is twice the slowest helper known to exit by itself when its parent dies, and a trainer that leaves a process behind after exiting 0 is reported as failed. The [Reference trainers](#reference-trainers) are single-process runs, five on CPU and torchtitan on one GPU, and none left a process behind past the settle window, `hf_trainer` included when it logs through Transformers' MLflow callback, whose asynchronous logging runs on threads that ending the run flushes before the trainer exits; so none meets either limit. One that does, with a helper or checkpoint flush that legitimately needs longer, brings this back.
- **A trainer-reported restore position for merging a rerun's tracker history.** A rerun replaces each metric's earlier history from its first logged step, so a rerun that first logs past its checkpoint's next evaluation step would keep points the final model never trained into, as [MLflow](mlflow.md#select-metrics-and-require-evidence) and [W&B evidence](config.md#wb-evidence) say. `hf_trainer` with Transformers' MLflow callback, evaluating every 10 updates and checkpointing every 20, was stopped at update 32 after logging `eval_loss` at 10, 20 and 30; its rerun loaded checkpoint 20 and logged 30 again, because the Trainer evaluates on its restored `global_step`, so the merge dropped the interrupted point and scored the rerun's step 40 ([Reference trainers](#reference-trainers)). A trainer whose evaluations do not follow its restored step brings this back; the W&B merge has not been run with a reference trainer.
- **Detecting a framework callback that ends the managed MLflow run early.** Transformers registers its `MLflowCallback` ahead of user callbacks, and when the callback opened the run from `MLFLOW_RUN_ID` itself it ends the run in `on_train_end`: `hf_trainer` run that way sent `trainer.evaluate()` and a user callback's `on_train_end` metric to a new untagged run, and its trial failed for a missing `eval_loss` unless an in-loop evaluation at the last step was in the supplied run. PhaseSweep never finds runs by recency, so the fix is the trainer's: opening the run with `mlflow.start_run()` before building the `Trainer` kept every point in it, as [MLflow](mlflow.md#choose-run-ownership) and `phasesweep explain mlflow.run_mode` say.
- **An environment variable that tells a trainer its attempt is a rerun.** All six reference trainers resumed from nothing but their own checkpoint in the same trial directory, and the first update after the restore had the step and learning rate of the same update in an uninterrupted run; none read a rerun signal, and `PHASESWEEP_ATTEMPT_ID` only labels their trace rows ([Reference trainers](#reference-trainers)).
- **A `toml_file` override format.** The six [Reference trainers](#reference-trainers) take their overrides as `argparse` flags, so none needs a file. A reference trainer that cannot take its overrides on the command line brings this back.
- **An `evaluation_axis` for MLflow objectives.** An MLflow objective is compared on the selected observation's step, as [confound verdicts](runtime.md#confound-verdicts) describes. Transformers' MLflow callback logs at `global_step`, the optimizer-update count, so an `hf_trainer` sweep of 20 and 40 updates compared steps 20 and 40 under `select: last` and flagged `evaluation_point`, and read `n/a` under `select: min` ([Reference trainers](#reference-trainers)). A reference trainer whose logged step is not its training position, or a sweep over batch size or accumulation, where one update is a different amount of data, brings this back.
- **A rank guard in `report_objective`.** PhaseSweep sets nothing rank-specific and the rank variable depends on the launcher, so the call cannot tell the writing rank; [multi-process trainers](config.md#multi-process-and-multi-gpu-trainers) say to write from rank 0 after gathering. The [Reference trainers](#reference-trainers) are single-process, so none has a second rank overwriting the objective; one that is multi-rank and loses an objective that way brings this back.
- **Shared helpers for an exact-integer check, a finite-scalar check, a phase lookup by name, a monotonic deadline type, the baseline target path and an atomic JSON writer, and one delivery inventory per MLflow pass.** Each was measured and made the source larger. The existing spellings are one-line expressions (`type(x) is int`, a `next(...)` scan, `time.monotonic() + budget`), the scalar checks raise differently worded refusals, the JSON record writers split between the private and the ordinary atomic writer and share one serializer (`runtime.json.json_text`), and passing delivery records down a pass changes five signatures to save re-reads of small files.
