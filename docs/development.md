# Development

## Source checkout

Use Python 3.11 or later.

```bash
git clone https://github.com/pszemraj/phasesweep.git
cd phasesweep
pip install -e ".[dev,wandb,mlflow]"
```

The development extra includes MCP and Hydra for integration checks, pytest-xdist for local parallel tests, and setuptools-scm for the release-version regression. The W&B and MLflow extras exercise the installed SDKs. Tests that start a local tracking server need [the full MLflow package](mlflow.md#run-the-cpu-example-locally). Install it with `pip install "mlflow>=3.17,<4"` to run those tests.

Run Python-dependent commands in the environment where you installed the project. From the checkout root, verify that the printed module path is this checkout's `src/phasesweep/__init__.py` before relying on test results.

```bash
python -c 'import inspect, phasesweep; print(inspect.getfile(phasesweep))'
```

To install unreleased `main` without an editable checkout:

```bash
pip install git+https://github.com/pszemraj/phasesweep.git@main
```

## Quality gates

Exercise changed runnable code with minimal input first. Check storage, publication and recovery changes after a restart or interruption. During iteration, run the checks below and the changed subsystem's tests. For final qualification, run the static checks and [both non-live test lanes](#test-tiers).

```bash
pytest -m "contract and not live"
ruff check .
ruff format --check .
mypy src
bash scripts/check_module_size.sh
```

> [!IMPORTANT]
> Run one lane at a time in this checkout. Keep pytest, lint and type checks separate because process-supervision and timeout tests are timing-sensitive. Bounded test overlap with other projects is allowed.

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
| typing escapes | pre-commit | changed `src/` and `tests/` Python files, each checked in full |
| review-provenance tags | pre-commit | changed `src/` and `tests/` Python files |
| contract tests | pre-commit | every commit, collecting the whole suite and running the tests marked `contract` |
| `mypy src` | pre-push | the whole package |

The development environment hook stops the run when the `python` first on `PATH` has no `phasesweep` installed, which means another environment is active.

Ruff checks public docstrings and function annotations. The development extra and CI pin the same exact versions of Ruff, mypy and the YAML stubs. Raise them together. When Ruff rewrites a file, stage the fix and commit again.

See the [source rules](../AGENTS.md#code) for the 2000-line cap, allowed type narrowing and review provenance. The [typing-escapes hook](../scripts/check_typing_escapes.py) checks docstring type fields too. Ordinary prose and string values are allowed.

`pre-commit run --all-files` runs the commit hooks over the whole tree. Before handing off a `src/` change, run `pre-commit run --all-files --hook-stage pre-push` to check types.

### Source prose review

```bash
python scripts/sample_docstrings.py -n 30 --seed 42
python scripts/sample_docstrings.py --audit > /tmp/phasesweep-prose-review.txt
```

The audit scans every source docstring (including attribute documentation) and comment, reporting narrative wording, repeated paragraphs of at least 20 words, and prose blocks of at least 120 words before API sections. It reports every candidate with its location and reason; it does not edit files or fail because of findings. Review the context before removing text: emphasis and length can describe useful contracts, and stale behavior claims require checking the implementation. Runtime strings such as field descriptions, CLI help and error messages are outside this scan. This is an optional local review tool, not a hook or CI check.

### Test tiers

Start complete non-live qualification with the parallel lane, including integration tests. This example uses two workers and reports slow tests.

```bash
pytest -n 2 --dist worksteal -m "not live and not reference_trainers and not signals_own_pid" \
  --durations=25 --durations-min=1
```

`worksteal` balances tests across a bounded number of workers. `-n auto` can overload process-launch and deadline checks. For fast iteration, add `and not integration` to the parallel marker expression. The non-live lanes isolate their files in temporary directories and make no outbound calls. Test servers, workers and command-line runs inherit `MLFLOW_DISABLE_TELEMETRY` from [`conftest.py`](../tests/conftest.py). Tests that launch a trainer importing MLflow pass it through `execution.passthrough_env`.

Use the [scratch environment](../AGENTS.md#environment-and-commands) for manual CPU smoke tests. Tracker workers write their request files under the cache.

Run only the complementary self-signalling lane serially, after this checkout's parallel lane exits:

```bash
pytest -m "not live and signals_own_pid"
```

Both lanes run on Linux and macOS and together cover the same cases as plain `pytest`. On macOS, expect skips for Linux procfs, PID namespaces, child subreapers, the zombie tests that use `os.waitid` and the output test that needs `/dev/full`. Simulated macOS discovery exercises MPS host leases in `tests/test_gpu_macos.py`. The native identity test in `tests/test_darwin_process.py` requires a Mac.

Rerun only failing node IDs serially before diagnosing them. If contention could have caused a failure, wait for an idle machine for the rerun. The duration-report options work in both lanes. Default `addopts` already include `-q`, so use another `-q` only when you want to hide the final count.

> [!NOTE]
> A command-line `-m` replaces the default exclusions. The [reference trainer tests](#reference-trainers) also carry `integration`. Use `-m "integration and not live and not reference_trainers"` for ordinary integration tests.

`@pytest.mark.live` tests use real host hardware or a live external service. The [GPU discovery test](../tests/test_gpu_pool.py) checks index 0 against `nvidia-smi` and skips if the utility or CUDA devices are absent.

The [live W&B tests](../tests/test_wandb_live.py) run a two-phase W&B-only sweep and a separate checkpoint retry with a pure-Python trainer. The sweep checks per-attempt run IDs, captured objectives, inheritance, publication and replay without remote reads. The retry kills the runner after the first attempt logs rows, then verifies a distinct W&B run for each attempt and an `eval/loss.min` score from both histories with `merge_attempts: true`. A failure prints the runs' URLs, states, summaries and histories. Each test sets the extractor's wait budget to 600 seconds, so delayed W&B summaries can make a test take tens of minutes.

Install the W&B SDK and use credentials with write access to the named project. The tests skip if `PHASESWEEP_WANDB_ENTITY` or `PHASESWEEP_WANDB_PROJECT` is unset. Set `PHASESWEEP_WANDB_BASE_URL` to test another W&B server.

```bash
PHASESWEEP_WANDB_ENTITY=YOUR_ENTITY PHASESWEEP_WANDB_PROJECT=YOUR_PROJECT \
  pytest -m live tests/test_wandb_live.py
```

A test is `@pytest.mark.integration` when it manages real processes, waits on wall-clock time, drives a multi-step durable recovery workflow, or is otherwise slow: its call phase takes at least one second. Everything else stays in the fast tier, including engine runs with quick trainers, such as `run_experiment` over an `echo` trainer, which spawn their subprocess inside the package.

Mark tests explicitly according to the rules above, including tests that call shared helpers. Use pytest's built-in duration report to identify slow cases. Durations are advisory; timing thresholds do not fail a run.

Mark cross-module contract tests with `@pytest.mark.contract`. Use `pytestmark = pytest.mark.contract` to mark a whole module.

The autouse `guard_runner_signals` fixture in `tests/conftest.py` intercepts in-process `os.kill` and `os.killpg` calls. It fails a test that would signal pytest, its parent or either process group, and allows signal-0 liveness probes. Mark a test that deliberately signals its own PID to drive a shutdown handler with `@pytest.mark.signals_own_pid`. That mark lifts protection only for its own PID.

[GitHub Actions](../.github/workflows/ci.yml) runs the checks under [Quality gates](#quality-gates). The contract step imports from `src/`. See the [CI scope and budget](../AGENTS.md#ci-and-hooks).

The supported Optuna range is `>=4.6,<4.10`. PhaseSweep relies on its local storage and sampler internals for read-only inspection and position-seeded draws. `tests/test_draw_positions.py::test_model_samplers_resume_exactly_as_an_uninterrupted_run` exercises TPE and CMA-ES after reopening the study. Validate those behaviors before widening the range.

The W&B reader supports `>=0.28,<0.29`. Tests exercise that SDK's summary decoding and error behavior with controlled responses and use supervised worker fixtures for deadlines, cleanup faults and recovery. The live tests above reach W&B. Input tests use the Hydra 1.3 parser and entry point. Rendering works without Hydra installed.

### Shared test setup

When CPU-only fake trainers must run concurrently, set `n_jobs` above 1 and set both `gpu_policy: none` and `allow_no_gpu_isolation: true` on the phase. Under the [default GPU policy](runtime.md#gpu-isolation), a trainer waiting for its peers to start can hold the only MPS lease on an Apple silicon Mac, blocking those peers.

For Ctrl-C tests, have the trainer create `tmp_path / "started"` when it reaches the interruption point. The [`held_run(tmp_path, config)`](../tests/conftest.py) context manager waits for that file before entering the block. It sends SIGINT to the runner on exit, even if setup times out or an assertion fails. Killing the runner directly can [leave its trainers running](invariants.md#54-a-run-waits-for-a-killed-runs-trainers-before-recovery).

When testing [process-group recovery](invariants.md#22-a-pid-alone-is-never-authority), check which nonzero signals recovery sends to the group and whether the leader exits. On macOS, recovery can reap the child and consume its exit status before the test calls `Popen.wait()`.

Use `tests/conftest.py` for isolation fixtures, model builders and trial records; `tests/experiments.py` for dictionary-based YAML configuration; `tests/ledger_fixtures.py` for golden publications and journal mutations; `tests/mcp_helpers.py` and `tests/recovery_helpers.py` for MCP and recovery setup; `tests/plan_helpers.py` for reading the plan report a dry run logs; and `tests/tracking_helpers.py` for shared tracking fakes, experiment setup and local MLflow servers. Import shared setup from these support modules rather than another test module. Keep assertions and scenario-specific malformed input or trainer programs with their tests. Helpers that other modules import have public names.

When many cases of a module read the same published sweep, build it once in a module-scoped fixture (once per xdist worker) instead of once per case: run the build inside `isolated_module_build` from `tests/conftest.py`, which gives it the homes, lock directory, GPU inventory and signal state the autouse fixtures give each test, and serve it inside `readonly_tree` from `tests/ledger_fixtures.py`, which fails the first test that adds, removes, rewrites or re-modes anything below it. A case that damages or edits the publication builds its own. `published_run` in `tests/test_mcp_read_tools.py` restarts the MCP app over a private copy of the run state while the experiment tree stays read-only.

For tests that alter published records, see the [validation rules](../AGENTS.md#validation) and use [`reanchor_summary_pointer`](../tests/ledger_fixtures.py#L309) or [`reseal_winner`](../tests/ledger_fixtures.py#L330).

For a persisted format change, follow the [ledger fixture regeneration procedure](../tests/fixtures/ledgers/README.md#regeneration).

## PyPI releases

PyPI uses the root [README](../README.md) as the package description. The [metadata tests](../tests/test_public_metadata.py) check the [link policy](../AGENTS.md#writing-docs-prs-messages) and the position of the phase diagram below the introduction.

Versions come from Git tags through setuptools-scm. The [`publish.yml` workflow](../.github/workflows/publish.yml) builds one wheel and one source distribution from the commit recorded by a published GitHub Release. The build restricts setuptools-scm's Git tag selection to that release's tag, so other tags on the same commit cannot determine the package version. It requires a stable `v`-prefixed PEP 440 tag whose commit is contained in `main`, then checks that both distributions contain the tag's normalized version and the project name `phasesweep`. GitHub prereleases are skipped. A normal GitHub Release still rejects prerelease, development and local version tags.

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

- `phasesweep.config` defines the Pydantic experiment models, loads YAML and applies shared `--set` path edits in `run_overrides`.
- `phasesweep.engine` runs the phases, manages persistence and publication, and provides read-only views.
- `phasesweep.evidence` implements JSON, envelope, log, W&B and MLflow extraction and gates. `evidence/baseline.py` records the pre-launch file stamps for [rerun and re-read attribution](invariants.md#33-a-trials-rerun-continues-in-its-directory-alone-and-the-files-there-are-the-trials-result).
- `phasesweep.reporting`: trainer-side JSON-envelope objective writer.
- `phasesweep.tracking`: MLflow run bindings, supervised controller operations, result delivery, and upload retries.
- `phasesweep.runtime` provides subprocess supervision, GPU leases, file locks, local storage URLs and override rendering. Its `terminal` module determines colour, width, wrapping and display paths. Keep `runtime/supervisor.py` stdlib-only for the [launch ordering](invariants.md#9-nothing-runs-before-its-process-identity-is-durable).
- `phasesweep.mcp` owns the catalog registry, stdio server, detached runner, durable run handles, frozen snapshots and operator recovery. `mcp/failures.py` builds failure payloads and `mcp/outside_sweeps.py` reads sweeps started outside MCP. See [sweeps started outside MCP](mcp.md#sweeps-started-outside-mcp).
- `phasesweep.cli`: Click command surface.
- `phasesweep.next_steps` builds the CLI continuation and inspection commands through `config_command` and reports the pending uploads of an idle sweep. See [Following a run](runtime.md#following-a-run).
- `phasesweep.trial_table`: the plain-text trial tables of `status --trials`, rendered from the engine's trial tables with the width and colour decision passed in.
- `phasesweep.prune_report` renders the [prune plan](runtime.md#pruning-trial-directories).
- `phasesweep.run_report` builds the [live run report](runtime.md#following-a-run). Progress blocks and `PhaseWarning` records share a one-line representation for `run.log` and a width-aware console rendering. A warning about a phase or one of its trials is a `PhaseWarning` (`runtime/terminal.py`), logged at `WARNING` by whichever layer finds it; a warning about the whole experiment, the ledger file, the lock or the machine stays a plain record. A supervisor with no phase context returns notices for `launch_trial` to log. The CLI writes the banner and closing report directly.
- `phasesweep.plan_report` renders [validation and dry-run reports](runtime.md#validate-and-preview).
- `phasesweep.errors`: the shared operator-facing error taxonomy and the wording that several refusals share.
- `phasesweep.formats` defines the persisted-format versions. Internal records are grouped under their front-door stamp for the Optuna ledger, artifact tree or MCP state. The objective envelope has its own public version, described under [Reporting an objective](config.md#reporting-an-objective). The module imports nothing from PhaseSweep. The guardian (`runtime/supervisor.py`) runs without the package, so the controller passes it the lifecycle record's version on its command line.
- `phasesweep._metadata`: `__version__`, read from the installed distribution's metadata.
- `phasesweep.examples`: the toy trainers `fake_train` and `mlflow_train`, which the templates and examples run as the `phasesweep-fake-train` and `phasesweep-mlflow-train` console scripts.
- Packaged data: `templates/` (the `init` templates), `config_reference.yaml` (parsed by `config/reference.py`, which expands its shared blocks into every key path for `explain`, `explain_config`, typo suggestions and validation hints), and `mcp/agent_prompt.md` (the agent guide that the MCP `get_guide` tool and `phasesweep_run_and_monitor` prompt return).

The configuration reference is written by hand. `tests/test_config_reference.py` compares its expanded key paths, variants, types and defaults with the schema. It does not validate prose about bounds, units or interactions.

Its first header block is the title, and the second is the general notes that `phasesweep explain --notes` prints and `explain_config` returns without a key, so keep that block to what someone writing a config acts on. A `# ---------- Title ----------` banner, at any indent, starts a section, and the comment block right after it, ending at a blank line, is the section's rules, which `explain` prints before the section's keys. A column-0 `TitleCase:` line defines a shared block, described by the comment lines directly above it. Keep these definitions below the Shared blocks banner. A signature that names blocks, such as `JsonExtractor | WandbExtractor (required)`, expands each block's fields below that key, tagged by the block's `type` field, and `<<: Name` merges a block's fields at its indent. The parser rejects duplicate or empty block definitions, unknown merge targets, recursive expansion, unrecognized entry lines and duplicate documented paths.

Common package-root calls are `load_experiment`, `run_experiment`, `experiment_status` and `report_objective`. Schema types are defined in `phasesweep.config.models`, `phasesweep.config.search`, `phasesweep.evidence.models` and `phasesweep.tracking.models`. Tests that need internals import direct modules under `engine`, `evidence`, `tracking`, `runtime`, or `mcp`.

Within `phasesweep.engine`, responsibilities map to modules as follows:

| Responsibility | Modules |
| --- | --- |
| Experiment and phase orchestration | `run`, `phase` |
| Trial launch, objective extraction and worker threads | `trial`, `workers` |
| The trainer code each trial launched under, read from git | `code_state` |
| Samplers and trial identity | `optuna` |
| Winner selection and repeat groups | `selection`, `repeats` |
| Feasibility under the configured metric and constraint bounds | `bounds` |
| Dry-run planning and the live progress report | `preview`, `progress` |
| Artifact serialization and generation provenance | `artifacts`, `provenance` |
| Typed engine failures | `errors` |
| Resume selection and continuation preflight | `resume`, `study_policy`, `guards` |
| The trainer environment a study's trials share, and the launch checks on it, the trainer directory and the trial program | `launch_environment` |
| Ledger storage and read-only ledger inspection | `ledger` |
| Experiment locks and sweep markers | `locking` |
| Attempt registry, recovery and waiting for surviving trainers | `attempts`, `cleanup` |
| Root ownership and retained evidence checks | `artifact_roots`, `evidence` |
| Paths, state records, and fingerprints | `paths`, `state`, `fingerprints` |
| Trial directory reuse and physical attempt lineage | `trial_dirs` |
| Which phase of an earlier config each phase is, which phase owns the studies under a name, and the study a phase goes on in | `lineage` |
| Bringing compatible recorded rows into the selected study, re-reading evidence when needed, and planning those changes for read-only commands | `reread`, `adoption_plan` |
| Training-input identity, indexing recorded training, and borrowing another phase's result | `trainings`, `taking` |
| Results that earlier phases could supply later in the previewed run | `planned` |
| Advisory confound verdicts on the ranked population, frozen at selection | `confound` |
| Publication and read-only views | `generation`, `publication`, `read` |
| Why a recorded phase refuses a run or waits, as `status` reports it | `status_refusals` |
| Prune planning, link protection and retained evidence | `prune` |

`mcp.recovery.recover_run` implements [operator recovery](mcp.md#run-state-and-recovery); the CLI owns its arguments and rendering.

The CLI and detached MCP runner both enter `run.run_experiment`. The artifact root's binding determines [when the run checks trainer readiness](invariants.md#11-only-work-claims-a-generation-after-every-check-that-could-refuse-it). If there are registered attempts or a recorded child phase to run, PhaseSweep replays the plan to check refusals and parent selections before recovery. It [waits for surviving trainers](invariants.md#54-a-run-waits-for-a-killed-runs-trainers-before-recovery) whose work can count and stops those it no longer needs.

```mermaid
flowchart TD
    accTitle: From trainer readiness to publication
    tree["New tree only<br/>Check trainer readiness"] --> lock["Take experiment lock<br/>Check host sweep guard"]
    lock --> ledger["Validate and claim ledger"]
    ledger --> bound["Bound tree only<br/>Check new phases in reach"]
    bound --> recover["Check the plan<br/>Settle surviving trainers<br/>Verify continuation"]
    recover --> phases["Run phases in order<br/>Pass winners to children"]
    phases --> changed{"No generation claimed<br/>and publication matches?"}
    changed -->|Yes| replay["Replay the publication<br/>Make it current if needed"]
    changed -->|No| write["Claim if needed<br/>Publish a new generation"]
```

Within `phase._run_phase`, [reuse](runtime.md#reuse-the-parents-result) can fill the target before any launch. When the next draw depends on earlier scores, `launch_batch` can limit how many trials Optuna runs at once. After a bounded batch, PhaseSweep checks again for matching saved inputs before spending another slot.

```mermaid
flowchart TD
    accTitle: When a phase needs to launch a trainer
    reuse["Take matching results<br/>Re-read as needed"] --> work{"More trials needed?"}
    work -->|No| select["Select the feasible winner"]
    work -->|Yes| claim["Check launch requirements<br/>Claim the generation once"]
    claim --> batch["Choose the batch size<br/>Run trials with Optuna"]
    batch --> evidence["Supervise trainers<br/>Read scores and gates"]
    evidence -->|Target met| select
    evidence -->|Bounded batch, work left| check["Recheck saved inputs"]
    check -->|Slots remain| batch
    check -->|Target met| select
```

A run [claims the ledger](invariants.md#lock-and-ledger-order) before recovery. It claims a generation only when it needs to launch a trial or write a new publication. Even a phase comment can require a new publication with the same winners. For a new publication, the MCP runner prepares its snapshot before the last-successful pointer changes and records the publication receipt afterwards.

## Test map

The [durability invariants](invariants.md) map storage, process supervision, [publication](invariants.md#publication), [tracker recovery](invariants.md#30-managed-run-status-follows-the-retained-attempt-outcome) and [retained evidence](invariants.md#local-evidence) to their tests.

- [`test_e2e.py`](../tests/test_e2e.py) covers a complete experiment and `--from-phase` replay. [`test_engine_read.py`](../tests/test_engine_read.py) exercises inspection against a real journal.
- `tests/test_config.py`, `tests/test_param_validation.py`, and `tests/test_overrides.py`: Experiment validation, composition, parameter domains, and retained input boundaries.
- `tests/test_run_overrides.py`: shared `--set` key syntax, derived-config validation and study inspection with overrides.
- `tests/test_config_reference.py` and `tests/test_explain.py`: the configuration reference against the schema, its parser's shared blocks and section rules, and `phasesweep explain`.
- [`test_extractors.py`](../tests/test_extractors.py) covers scalar extractors, shared W&B captures and gates. [`test_mlflow.py`](../tests/test_mlflow.py) covers native history selection, run bindings and shared captures. [`test_mlflow_integration.py`](../tests/test_mlflow_integration.py) exercises both ownership modes against local HTTP. Cases that leave the server running share a module-scoped server per worker and use separate experiments. Stopped-server replay uses a dedicated server. Each server starts on a copy of a database migrated once per session. On Linux it also receives a termination signal if its pytest worker dies.
- The MCP tests cover catalog validation, frozen results, detached launch and run state. See the [MCP invariants](invariants.md#mcp-runs) for cancellation and recovery cases.
- `tests/test_terminal.py`, `tests/test_terminal_output.py`, `tests/test_trial_table.py` and `tests/test_cli_help.py` cover terminal formatting, `status --trials`, and closed-terminal and closed-pipe behavior.
- `tests/test_run_report.py` covers live trial text, closing counts and the commands a run prints. `tests/test_run_log.py` covers the saved report and diagnostics.
- [`test_one_training_per_input.py`](../tests/test_one_training_per_input.py) exercises result reuse and budgeting across phases. [`test_renamed_phase.py`](../tests/test_renamed_phase.py) covers ownership and continuation after an edit. [`test_left_trainers.py`](../tests/test_left_trainers.py) exercises which surviving trainers the run waits for, and [`test_prune_taken.py`](../tests/test_prune_taken.py) covers the directories and evidence required by a borrowing phase.
- `tests/test_init.py`, `tests/test_fake_train.py` and `tests/test_reporting.py`: template creation and runs, the toy trainer's seed noise, catalog scaffolding, and the objective-envelope writer (`report_objective` and `report-objective`).

## Reference trainers

Findings about trainer behavior must be reproduced in one of these six loops. They cover what counts as a step, what owns the learning rate, how skipped and accumulated steps behave, and what a checkpoint restores.

1. `hf_trainer` uses Hugging Face `Trainer` (transformers 5.26.0). The CPU example uses cosine decay with linear warmup and two micro-batches per optimizer update. `global_step`, the scheduler's `last_epoch` and AdamW's step count equal the update count, and the first update uses learning rate 0. An optimizer skip leaves the scheduler in place. Resume restores model, optimizer, scheduler, RNG and `global_step`. Transformers writes each `checkpoint-N` in place and writes `trainer_state.json` last. Both this example and GRPO restore the newest checkpoint with a trainer state the library can parse. With `--report_to=mlflow` from `experiment_mlflow.yaml`, `MLflowCallback` logs at `global_step` into the run the trainer opened from `MLFLOW_RUN_ID`. Final evaluation shares the last step with the loop's own evaluation. A rerun evaluates again at the same steps and produces the same values for evaluations the interrupted attempt logged past its checkpoint.
2. `trl_grpo` uses TRL `GRPOTrainer` (trl 1.19.0). It generates completions every `steps_per_generation * num_iterations` micro-steps and reuses them in between. `steps_per_generation` defaults to `gradient_accumulation_steps`. The buffer and the micro-step counter are outside the checkpoint, so a rerun starts a new generation cadence from the restored weights. With two micro-batches per update, `steps_per_generation=2` and `num_iterations=3`, a 40-update run generates 14 times at updates 0, 3, ..., 39. A rerun from update 10 generates at 10, 13, ..., 37, making its completions and losses diverge from the clean run. The trace reads the rate in `on_pre_optimizer_step` because `on_step_end` sees the next update's rate. `Trainer.train()` can run one extra update if it restores at `max_steps` with prompts left. The example loads the final weights directly for evaluation.
3. `accelerate_loop` is a hand-written loop on Accelerate (accelerate 1.16.0). A prepared scheduler advances `num_processes` times per optimizer update, or once with `split_batches=True`. It stays in place during accumulation and skipped updates. On one process the counter advances once per update over two micro-batches. A one-update run uses the configured rate and ends with the scheduler at zero. `save_state` stores model, optimizer, scheduler and RNG states, plus the accumulation counter. The checkpoint directory names the update count and `skip_first_batches` skips consumed batches.
4. `torch_loop` follows nanochat's `base_train.py` with the host's PyTorch install, which the extra does not pin. Each iteration derives the learning rate and AdamW's beta1 from the step integer and writes both into the optimizer's parameter groups. It accumulates two micro-batches per update. The checkpoint holds the step integer, model and optimizer.
5. `flax_optax` uses Flax NNX with Optax (flax 0.12.12, optax 0.2.9, jax 0.12.0.1). The schedule reads the optimizer transform's counter before incrementing it, so update k uses count k-1. That counter advances only on a gradient update. With `every_k_schedule=2`, `optax.MultiSteps` tracks micro-batch position as `mini_step` (1, 0, 1, 0) and actual updates as `gradient_step` (0, 1, 1, 2). `nnx.Optimizer.step` counts every `update` call (1, 2, 3, 4). Orbax checkpoints the model and the entire optimizer state.
6. `torchtitan` uses torchtitan's `Trainer` (torchtitan 0.4.0) with a two-layer Llama 3 debug model and FlexAttention. `train_step` counts optimizer updates. The accumulation count comes from `num_tokens_per_train_step` and the tokens per micro-batch across pipeline micro-batches and data-parallel ranks. The counter advanced once per update over two micro-batches. `LRSchedulersContainer` wraps a `LambdaLR` that steps after the optimizer with linear warmup, a stable phase and linear, sqrt or cosine decay. The first update uses `lr/warmup`. A non-finite loss or gradient norm stops the run. Resume restores model, optimizer rates, scheduler `last_epoch` (from which it recomputes the rate), step, tokens seen and dataloader position. RNG starts fresh. Torchtitan recognizes `step-N` only after DCP writes `.metadata`. The reference config saves a full final checkpoint because the model-only default cannot resume. If a rerun restores the final step, the script runs the trainer's validator on the restored weights before reporting. The trainer leases one GPU and runs a single process with rank variables in the experiment's `env`. Its `datasets` pin conflicts with the Transformers and TRL pins, so it uses the separate `dev-trainers-titan` extra.

Each [reference trainer](../examples/reference_trainers) is `<name>/train.py` with its `experiment.yaml` (`hf_trainer` also has `experiment_mlflow.yaml`) and runs a tiny synthetic workload for a few dozen updates. The trainer takes hyperparameters from the command line and its trial directory from the environment. The base configurations read the objective file written by `report_objective`. The managed `hf_trainer` configuration reads its objective from MLflow. `trace.jsonl` in the trial directory records each optimizer update, the library step, the rate the update used and its attempt ID.

For every trainer configuration, the suite uses `phasesweep run` to compare an uninterrupted sweep with an interrupted trial followed by a rerun. The uninterrupted sweep must publish a winner. After a SIGINT past a checkpoint, the rerun must reuse the trial directory and match the uninterrupted run's step and learning rate on its first update. The local Transformers and GRPO cases truncate the newest checkpoint's trainer state and check that the rerun falls back to the preceding checkpoint. The MLflow case checks that the rerun logs the evaluation step again and that its final evaluation supplies the trial's score. The suite also checks Accelerate's one-update budget and stops torchtitan and GRPO after the final checkpoint but before objective reporting. Those reruns must report without another update, and torchtitan must match the clean score within the test tolerance. The PyTorch loop checks that a fixed warmup ratio of 0.15 takes the stepped search's 0.15 trial with the expected first update rate. See [`test_reference_trainers.py`](../tests/test_reference_trainers.py).

For the five CPU examples, start from a [development checkout](#source-checkout) on Python 3.12 or later for the Flax and JAX pins. Use the host's PyTorch install, add `pip install -e ".[dev-trainers]"`, and run `pytest -m reference_trainers -k 'not torchtitan'`. Include the full MLflow package from the checkout instructions to exercise the Transformers tracker variant.

For torchtitan, use `pip install -e ".[dev,dev-trainers-titan]"` in a separate environment with CUDA-enabled PyTorch and an NVIDIA driver. Run `pytest -m reference_trainers -k torchtitan` with at least 3 GiB free on CUDA device 0. The tests skip when a trainer's libraries are missing or the required GPU is unavailable.

The pins in `dev-trainers` and `dev-trainers-titan` follow the [reference-trainer change policy](../AGENTS.md#scope-and-decisions).

Other training stacks join the list only once they have actually been run under PhaseSweep: modded-nanogpt, Levanter in the Marin monorepo, Lightning, verl, and Megatron or NeMo. Some are covered by an entry already: Axolotl, Unsloth and LLaMA-Factory by the Hugging Face and TRL entries, and MaxText by the Optax entry. torchtune and torchforge are inactive.

## Single-node assumptions

The implementation marks three sites with `Single-node assumption:` comments. See [storage and locks](runtime.md#storage-and-locks) and [GPU isolation](runtime.md#gpu-isolation) for their behavior.

- `engine.locking._run_lock_paths` locates the experiment locks with the artifact root and journal.
- `engine.locking.sweep_marker` applies the host sweep guard through `sweep-<token>.lock`.
- `runtime.gpu._try_host_gpu_lease` takes device leases in the host lock directory.

All three `flock` mechanisms assume one machine with local state. See [test isolation](#test-tiers) and the [lock directory TODO](#tracked-todos).

## Tracked TODOs

- TODO(mcp): Replace the private FastMCP strict-schema patch when the SDK exposes a tested public closed-input-schema API; keep behavior-level request validation as the safety net until then.
- TODO(locking): Coordinate sweeps using an alternate lock directory with sweeps using the default. Tests and sandboxes use the same setting for intentional isolation and forced relocation, so the fix needs separate mechanisms or a fixed coordination point. See [single-node assumptions](#single-node-assumptions).
- TODO(runtime): Design an explicit completion-budget mode only if its attempt accounting, failure cap, and timeout semantics are specified separately.
- TODO(engine): [Phase chains](config.md#phase-composition) work best when fields are mostly independent and their order is predictable. Once the chain finishes, check how much later choices affected an earlier winner. Re-sweep an early field with every later winner fixed, such as learning rate after depth and regularization are settled. The final winning trial already measured the settled combination. Report whether the early winner still wins, leaving inherited values in place and ending after one check. [#40](https://github.com/pszemraj/phasesweep/issues/40) leaves the request, trial storage and output to design. Until then, config load refuses a phase that searches a key sampled by an inherited phase.

## Declined requests

These have been requested and declined. Check this list before proposing one again, and reopen an item only with a reason its entry does not already answer.

A finding on a hand-made state is declined as a class and needs no entry of its own. PhaseSweep handles what happens to a sweep without anyone meaning it to (Ctrl-C, a killed runner, an out-of-memory kill, a closed terminal, a reboot, a drive that is not mounted) and what an operator ordinarily does to a whole project: moving, renaming or copying it, or moving its `workdir` to another disk. A state that takes more than that to reach is the operator's to sort out. That covers restoring one part of an experiment from an older backup while a newer part survives, such as an old artifact tree under a newer journal kept outside it; editing, deleting or relinking individual records; changing file modes by hand; and stacking a second unusual step on a first, such as renaming a project while a trainer orphaned by a killed run is still training, or putting another project at the path an unfinished MCP run launched in. PhaseSweep refuses there what it already detects, and the step it prints may not apply. Reopen such a finding only by naming an ordinary sequence that reaches the same state.

- **Refusing symlinked, shared or hard-linked state, and a lock directory shared by several users.** [The trust boundary](runtime.md#trust-boundary) permits state on another disk and hard-linked backups. Protecting one account from another, including through a root-owned group lock directory, is outside that boundary.
- **Rejecting a touched result file on a retry.** A trainer can rewrite identical bytes. See the [trial-directory result rule](invariants.md#33-a-trials-rerun-continues-in-its-directory-alone-and-the-files-there-are-the-trials-result).
- **Rejecting an earlier attempt's result file when its ctime and link count both change.** Hard-linking the file for backup changes both without changing the bytes. The [evidence checks](invariants.md#32-a-trial-is-scored-only-from-files-inside-its-trainer-directory-or-its-producing-attempts-records) protect reproducibility. Replacing content while preserving size and mtime requires a deliberate edit.
- **Waiting for writes to, or gating on the status of, the earlier tracker run a trainer-owned rerun is scored from.** The trainer's process group has exited before capture starts, so a rerun that bound no run uses the earlier run as the tracker holds it. A change in run status triggers a repeat capture to keep the status and points from one reading. PhaseSweep cannot see a trainer's end of training, so a rerun that exits 0 without logging is taken at its word; the selected point existing in the trial's runs is the guard. See [MLflow](mlflow.md).
- **Following links through directories prune does not walk.** [Prune protects links and artifact gates](invariants.md#37-a-finished-trials-value-outlives-its-directory). Recursively walking arbitrary directories reached through other links could scan an entire external dataset. A link inside such a directory is protected only when a gate reads it.
- **Reporting a recorded abort in `status` while a finished trainer's unread evidence can still undo it.** The next run settles the trial and reports the abort if it stands. An abort that stands [whatever the evidence says](invariants.md#54-a-run-waits-for-a-killed-runs-trainers-before-recovery) is reported at once.
- **Launching `--from-phase q` before a killed run's trainer of a skipped phase has ended.** The run waits for it first and keeps its result, so a `timeout_seconds_per_run` shorter than what that trainer has left can expire with nothing launched, and the same command then runs `q`. Stopping the trainer throws its training away, and leaving it running puts `q`'s first trainer beside it on the same GPU or behind it at the lease. Lowering the skipped phase's `n_trials` to what it has finished stops the trainer at once.
- **Counting a crash and a later [borrowed result](runtime.md#reuse-the-parents-result) at the same input as one trial.** Two attempts ran. Counting them as one would give a partial search an extra draw because another phase trained the retry. A target that [covers the whole grid](runtime.md#retry-fixed-configurations-and-grids) still tries every value.
- **Counting an earlier phase's first TPE draw among the results a later phase could take.** A draw is seeded with its phase's name, so another phase lists that exact value only after the TPE phase drew it, and then the recorded trial decides.
- **Forecasting that a trial to come will miss the gates of a phase that takes its result.** The dry run plans past each launch [as if it measures](invariants.md#36-a-changed-reading-setting-re-reads-kept-evidence-and-never-retrains), and the gate reads files that do not exist yet.
- **Leaving out what an attempt printed before the trainer was corrected.** With `min`, `max` or `first`, a wrongly scaled loss from before the correction can stand as the trial's score. Nothing on record tells such a loss apart. Joining only the attempts that ran the same code drops the best score of every trial resumed after a commit, an edited comment or a fixed crash, and a resumed attempt alone covers only the steps after its checkpoint. The text before the value is no position either: a trainer that prints `EPOCH 2:` and then `batch 500 val_loss: 0.5` repeats it every epoch, so a resumed epoch would replace the ones before its checkpoint. [Start under a new `experiment` name](config.md#objective-evidence-constraints-and-gates) instead.
- **Scoring an older tracker run when a newer run trained without the objective.** The older point may have been logged mid-training. The rule also covers a trainer-owned rerun that bound no run of its own. See [invariant 39](invariants.md#39-a-run-that-trained-without-reporting-the-objective-is-never-scored-from-an-older-run) for which attempt reruns.

- **Extending pooled noise calculations to objectives near `1e155`.** These values fall outside the numerical range targeted for sweep advice.
- **Distinguishing integers past `2**53` in numeric edge advice.** Sweep reporting does not require that precision for integer hyperparameters.
- **Escaping newlines inside a displayed categorical value.** Multiline categorical labels are outside the table's intended use.
- **Changing the notice for an external GPU lock.** The lock's behavior and its message are kept as they are.
- **A separate refusal for an MLflow run binding of another record format inside a trial's objective provenance.** `_validate_objective_provenance` in `engine/evidence.py` reports it as damaged evidence. The study and artifact-root format stamps refuse a ledger or tree written under another format before any trial evidence is read, so only a hand-mixed tree reaches the nested check.
- **Clearing the stored TPE feasibility value from a trial that a re-read adopts as failed** (`_adopted_row` in `engine/reread.py`). Optuna's TPE never reads that value from a failed trial, only from complete, pruned and, with parallel workers, running ones, and nothing else reads it, so it changes no sampling and no selection.

- **Reading or migrating trees and ledgers written in an older format.** The repo is still unstable and we aren't supporting backward compatibility until it stabilizes. See [storage and locks](runtime.md#storage-and-locks) for how to read the old data.
- **Advice for removed config keys** such as `allow_seed_search`. A removed key fails as an unknown key, like any other; configs that use one stay on the revision that accepted it.
- **An `await_run` limit above 600 seconds, or a streaming watch tool.** MCP calls have a client-bounded request and response. The [tool workflow](mcp.md#tool-workflow) polls with the same `run_id`.
- **Importing trials from another experiment, or trials whose trainer input differs.** They trained a different configuration. Within one experiment a finished trial answers every phase that draws [the same input](runtime.md#reuse-the-parents-result). Derive the new configuration with `run --set` under a new `experiment` name.
- **An audit-only mode for seed or repeat phases that publishes no winner.** `repeats` already publishes each group's spread with the winner, and a phase that publishes nothing would be a second phase kind for the same need.
- **A launch queue that chains sweeps.** A scheduler is outside a single-node sweep tool. An agent waits on the blocking run with `await_run` and launches the next one.
- **Per-item paired bootstrap.** This needs per-example data. [Repeat groups](runtime.md#repeat-groups) compare trial-level objectives.
- **Cost tiebreak for near ties.** Selection ranks the configured objective with draw position as the tiebreak. [`cost_key`](config.md#repeats) advises a cheaper configuration separately.
- **Visiting grid configurations in listed order.** A seeded configuration shuffle gives a partial or deadline-truncated search a spread across the space instead of one corner. Each configuration's repeat values stay consecutive in their listed order, so the shuffle does not scatter repeat groups.
- **Rewriting raw package files and PyPI metadata to pin documentation URLs.** The installed commands [resolve documentation links](config.md#reference-lookups) when they read packaged text. Rewriting files at build time would duplicate that work and require a build hook.
- **Splitting `mcp/tools.py` by size alone.** Moving code without removing a responsibility or mechanism adds review scope without simplifying the implementation. A responsibility moves out as a unit when one is cohesive, as the read-time failure composition did into `mcp/failures.py`.
- **A nonzero exit for an accepted incomplete winner or pending MLflow uploads.** See [command exit statuses](runtime.md#following-a-run) and [tracker delivery](mlflow.md#result-delivery-and-recovery).
- **Shorter trial directory names.** The name identifies both the trial number and the attempt that opened the directory. Scripts can use `trials.csv` from the [output tree](runtime.md#output-layout).
- **Reporting a name missing from `mlflow_required` as a gate failure rather than an objective read error.** The gate and objective share one capture. A required name missing across the bound runs fails that capture. The error identifies the missing name and lists available keys of that kind.
- **Restricting `record_env` to `true` and `false`.** It is a plain boolean, and every boolean key accepts the same YAML forms.
- **Treating a key that overrides a `<<:` merge as a duplicate key.** Keys written in a mapping win over merged ones under standard YAML merge semantics. A key written twice in one mapping, or a second `<<`, is still rejected.
- **Dropping the experiment-level `trainer_config` check because each phase's composition check repeats it.** The experiment-level check names the `trainer_config` key the override format cannot carry; the phase check only reports that composition failed for that phase.
- **A separate `slow` test marker with a counted budget.** Use the [integration tier](#test-tiers).
- **A shutdown wait for a trainer that has reported an objective but not exited.** Only the envelope extractor could know that an objective was reported before the trainer exits, a Ctrl-C asks the run to stop, and an interrupted trial resumes from its checkpoint in its own trial directory, so the stop costs only the steps since that checkpoint.
- **Running tracker SDK calls in the controller instead of a supervised worker.** A blocked SDK call cannot be cancelled in-process, so only a process the supervisor can kill keeps the one deadline over SDK construction, requests and retries.
- **`init` writing a toy `train.py` beside the config.** A project that already has a `train.py` would hit `init`'s no-overwrite refusal, and `init` would write two files. The local templates run the packaged `phasesweep-fake-train` console script and the mlflow template runs `phasesweep-mlflow-train`.
- **Dropping the launch preflight's trial-program check.** Without it a missing program fails every trial after its draw is allocated. See [Validate and preview](runtime.md#validate-and-preview) for what the check can judge without running the shell.
- **A failing exit status when every catalog entry fails to load.** The server starts even if every entry fails independently. `list_experiments` names the failed IDs and their remedy with `catalog_status.stale` false. [Catalog-wide failures](mcp.md#the-catalog) can block all launches, and a catalog that cannot be read as a whole still exits 2.
- **A new MCP failure code once `recover-run` settles a `cleanup_uncertain` run.** A recorded failure keeps its code, which names why the run stopped, and a run whose runner died without a status reads `result_snapshot_unavailable`. Whether a step remains is `recovery_required`, which reads false after recovery, and the `remediation` says that its processes are gone and that a new run keeps its finished trials.
- **Retrying a held lock inside `try_lock_file`.** Only a run taking its experiment locks must outlast a `status` probe. The probe, the GPU leases and the MCP launch and run leases need the immediate answer.
- **`mcp check` and `validate` resolving a trial program through `PATH`.** They run in the operator's shell. [Validate and preview](runtime.md#validate-and-preview) describes which programs launch can check against the trainer's own `PATH`.
- **Loading an MCP catalog only when its trainers are ready to run.** A separate trainer directory can disappear without invalidating a catalog entry or its saved results. `mcp check` checks trainer readiness for launch-enabled entries, and launch checks it when work would start.
- **Dropping a pending MLflow run creation on the first lookup miss inside its request window.** The server may still commit the request. See [creation reconciliation](mlflow.md#pending-uploads).
- **Restricting the exceptions that preserve a trial after an evidence write fails.** This boundary encloses only writes to the ledger. Storage adapters can raise different exceptions. Once a write is uncertain, the trial must remain recoverable regardless of the exception type.
- **A generation-pruning command.** Generation records are kilobytes and support `show-winners` and MLflow delivery. The [trial directories](runtime.md#pruning-trial-directories) are where the disk space goes.
- **Automatic pruning during `run` or an MCP prune tool.** Directory deletion is permanent. Keep it in the operator's shell with a [preview and explicit confirmation](runtime.md#pruning-trial-directories) until there is experience with real sweeps.
- **Pruning past an unreadable or altered historical winner record.** Records are written atomically, so only outside damage produces one, and the refusal retrains or loses nothing. When the record cannot be restored, move the generation's `summary.yaml`, `generation.yaml` and `phases/` out of its directory, keeping `config.snapshot.yaml` and `reproducibility.json`, which re-reads and prune's copies of its trials load. Removing the whole generation directory breaks both.
- **Naming GPUs by UUID or MIG token.** `gpu_ids` takes `nvidia-smi` indices, and every trainer PhaseSweep gives `CUDA_VISIBLE_DEVICES` also gets `CUDA_DEVICE_ORDER=PCI_BUS_ID` so an index means the same card everywhere. UUID and MIG naming served partitioned datacenter GPUs, which are outside single-node scope.
- **An MCP audit log and `list_experiments` paging.** The run handles, status files and runner logs under the catalog's `state_dir` already record what each run did, and a single-node catalog is short enough to return whole.
- **Telling a same-size rewrite apart within one second on a one-second-timestamp filesystem.** A rerun rewrites an earlier attempt's file only after a new `phasesweep run` starts, and the shortest gap measured between the two writes was 1.5 seconds, with a trainer that exits at once. The evidence, rerun and re-read tests pass with their files on an ext4 image with whole-second timestamps. One delivery test fails there about half the time: when two generations both lose their MLflow closeout to a kill and their lifecycle records get the same whole-second mtime, `tracking.publication._generation_timestamp` cannot order them and the older reading is sent as the current one. Two killed closeouts inside one second do not happen outside a script.
- **Refusing a dangling symlink at `XDG_STATE_HOME`.** Its target is created like any other missing state directory. `PHASESWEEP_HOME` and the lock directory refuse a dangling link by name, because they are explicit overrides the operator pointed somewhere.
- **Launching a finite search's retries beside its last undrawn cells.** With `n_jobs` above 1 the retries wait for the undrawn cells' batch, which idles workers for at most one trial duration. Ordering retries by attempt count instead of trial number changes which cell a replayed study retries, and keeping replay exact would need a new kind of ledger row that every reader handles.
- **Handling a full or failing disk.** PhaseSweep prints the operating system's error and stops. It has no recovery path, retry or advice for the state such a machine leaves behind.
- **Recovering a draw whose bookkeeping failed before the trainer started.** A runner killed between the draw and the launch already costs nothing. Only a failed write in that window, such as a full disk, spends the draw; it loses no training, and raising `n_trials` by one replaces it.
- **Rechecking process identity in `_signal_members` between enumeration and signalling.** The window is microseconds, and another process group would have to take the PID inside it.
- **Withholding edge advice when a restored journal does not match the population that selected the winner.** No interruption produces that state: Optuna never reopens a finished trial and reruns take new numbers, so only a ledger restored by hand from an older copy reaches it.
- **Passing a finished phase's trials to the closing summary instead of reopening the journal.** The reopen takes 39-59 ms on a 300-trial journal, once per phase, under the experiment lock, and the summary's other readers need every sibling study of the phase anyway.
- **Sharing phase trial reads across generations within an MLflow delivery pass.** A pass costs about 0.6 seconds at 5 generations of 20 trials and 1.8 seconds at 10.
- **Rewording `require_study` for MCP agents.** It never reaches an MCP result: `require_study` runs only under the CLI's `status`, `show-winners`, `prune` and `sync-tracking`, and under the Python `experiment_status`.
- **Delaying or omitting the run banner and closing `log:` line on refusal.** The CLI prints the requested run before the engine takes the locks and opens the log, so a refusal has context. The path may hold earlier runs or, on first refusal, name a file that does not exist yet. Moving the banner into the engine would change its entry point for one line above a refusal that already says what is wrong. Revisit if that path misleads someone in practice.
- **Dates in the run report's timestamps.** The console line stays short; `run.log` records every line with its date.
- **Printing prose whole when a run's output is redirected and `COLUMNS` is unset.** The report follows the [same width rule](runtime.md#environment-variables). Long paths go whole on their own line. A refusal's `phasesweep:` and `fix:` lines, the sentence above a rerun command, and prose from `prune`, `explain`, `init --list` and `mcp check` stay one line per sentence off a terminal because scripts match them.
- **Reflowing the trial line and the summary for very long phase and parameter names.** Layout at natural width is best effort: tables and facts are never cut, and a long name can push a line past the terminal's width.
- **A directory line under every failed trial in `status --trials`.** `trials.csv` in the phase directory lists each trial's directory; a line per failure would bury the table.
- **Dropping `0 from a previous run` from the summary headline of a run that replayed nothing.** The headline keeps one shape, so the count that tells a resumed run from a fresh one is always in the same place.
- **Quoting the closing `log:` path.** It is a location to read, not a command; the lines meant to be pasted, the `Next:` command and the resume command, are shell-quoted.
- **Naming `timeout_seconds_per_trial` in a trial's `timeout after Ns` reason.** The reason is the stored record of what happened, and its seconds are the value the config set.
- **A console line, or a shorter wait, for a second Ctrl-C during shutdown.** A second signal can interrupt the first line's write, and cutting the wait can precede proof of cleanup. The first signal announces the wait, bounded under [interrupted trials](runtime.md#interrupted-trials-rerun).
- **Filling every refusal's `fix:` step with the invocation's exact command.** Only the CLI layer knows the command as typed, so the lines it builds itself (the `Next:` command and the resume command) print it whole; a step raised by the engine names the config key, option or command, with `CONFIG` in place of the config path.
- **Ordering earlier-generation MLflow delivery by generation start time.** Delivery orders generations by their oldest pending record so a run named by two pending readings ends on the newer reading. See [managed run status](invariants.md#30-managed-run-status-follows-the-retained-attempt-outcome).
- **A delivery tally shared across per-trial MLflow uploads.** Each bound trial attempts its own upload so one unanswered request cannot silence live tracking for the rest of the sweep. The [batch delivery passes](mlflow.md#result-delivery-and-recovery) handle pending records.
- **A `run --dry-run` line for MLflow records earlier runs left pending.** A dry run previews what a run would launch and sends nothing. `status` reports the pending count, and a run says how many results it sends and how many stay pending.
- **Checking, in a dry run or `status`, the directory of a kept trial the run carries after a launch.** Whether that trial is selected depends on what the launches measure. The run checks the directory when it carries the trial, names it if it is gone, and keeps what it trained.
- **Reading a tracking worker's slot with the recovery rule for trial attempts.** Recovery settles a `launching` attempt that has no process identity only because the experiment lock proves the controller that launched it is dead. A tracking operation is released by its own live controller, so its slot is retired only when the worker never launched or its cleanup is confirmed.
- **Dropping the underscore from engine names that `cli.py` imports.** The engine's module-level names are package-internal throughout and `cli.py` is inside the package; a rename across every import site would change no behavior.
- **Carrying the environment-cohort warning for a reused winner in MCP run results.** It would be a new result field for an advisory note. A launch that needs new trials under a changed trainer environment is already refused with the differing variables, and [MCP setup](mcp_setup.md) says how to pin them.
- **Leaving `WANDB_BASE_URL`, `WANDB_ENTITY` and `WANDB_PROJECT` in `env` out of the study identity when PhaseSweep does not read W&B.** The trainer can load artifacts by that endpoint, entity and project, so the value can change what a trial trains on, and a study with trials refuses a change as it does for any other `env` value; listing the name in `passthrough_env` continues the study. When PhaseSweep reads W&B, the reading's target sets the three names and the study compares that target instead.
- **Recovering registered attempts before checking a new phase's trainer directory and program.** The [readiness check](invariants.md#11-only-work-claims-a-generation-after-every-check-that-could-refuse-it) leaves surviving trainers alone on refusal. It also covers a new phase whose draws a parent's winner could fill, since that is known only once the earlier phases have their winners. Restoring the program lets the run continue without retraining.
- **Settling several pending trials in trainer completion order.** Recovery settles them in attempt-registry order, so with `n_jobs` above 1, pending trials of mixed verdict and a streak one short of `max_consecutive_failures`, whether the abort trips depends on that order. Parallel workers finish in a timing-dependent order in a live run too, so either order is one the run could have produced, and following completion order would mean reading every registry entry before resolving any.
- **`validate` skipping a relative trial program when `execution.cwd` is unset.** The trainer then starts in the directory PhaseSweep was started from, so `validate` judges the program against its own directory, which is what a run started there would resolve. The refusal prints the resolved path, and `validate` prints the `trainer cwd` it used.
- **Evaluating local gates before a trial is left pending for an unreadable tracker.** Gates run only on a result that has its objective. The pending trial keeps its training and meets its gates when a later read answers, with the same verdict and no retraining. Running them early would also need a split between local and tracker-backed gates, so that an outage is not paid for twice.
- **Keeping or repairing a malformed tracking-operation registry entry instead of deleting it.** Recovery cannot read the entry, so it holds nothing recovery could use. The refusal names the file; confirm that no process of the operation's group is alive before deleting it.
- **A `fix:` line for a malformed MLflow delivery record in `status` and `sync-tracking`.** Delivery records are written atomically, so only a file edited or damaged from outside is malformed. `status` then ends with an internal error and `sync-tracking` with an error that names the record. A run's scores and winners do not depend on these records.
- **Naming `allow_incomplete_on_timeout` on a phase-timeout refusal.** A rerun can continue from finished trials or a checkpoint. Raising the time limit also preserves the requested target. Accepting an incomplete result is a separate decision. `phasesweep explain 'phases[].allow_incomplete_on_timeout'` and [Timeouts, cleanup, and continuation](runtime.md#timeouts-cleanup-and-continuation) describe it.
- **An automatic rerun for a trainer killed by the out-of-memory killer.** Memory use rarely varies from trial to trial, so a rerun fails the same way. The first such failure is the signal to lower the batch size and run again.
- **Binding process ownership to a host identity, for recovery run from another machine.** One machine runs a sweep and recovers it. Records read from a second host over a shared filesystem are outside single-node scope.
- **Several GPUs per trial with `n_jobs` above 1, and a rendezvous port per trial.** `single_per_trial` gives each trial one GPU and `whole_node` gives one trial all of them. Splitting a node into multi-GPU slots is left to whoever extends the tool past one GPU per trial.
- **Automatically keeping the ambient `CUDA_VISIBLE_DEVICES` under `gpu_policy: none`.** See [GPU isolation](runtime.md#gpu-isolation) for how the config controls visibility.
- **A warning for network filesystems under the lock directory or journal.** The [single-node design](#single-node-assumptions) assumes both are local.
- **Delivering later generations to MLflow past a corrupt published one, and leaving a re-read pending when the producing config snapshot is damaged.** Both records are written atomically, so only a file damaged from outside is unreadable, and the refusal names it.
- **A trainer-written receipt before an earlier attempt's result is scored.** PhaseSweep cannot observe a trainer's own end of training. See the [trial-directory result rule](invariants.md#33-a-trials-rerun-continues-in-its-directory-alone-and-the-files-there-are-the-trials-result).
- **Naming the earlier run as the source of a merged W&B extremum, and positioning an aggregate objective at the row of its extremum.** The capture lists the merged keys, and the position of an aggregate is where its series ends, which is what the evaluation-point check compares.
- **Hydra `+key` and `~key` override prefixes, and constraints between parameters checked before launch.** Override keys name existing trainer settings, and a combination the trainer rejects fails as a trial with the trainer's own message.
- **A canonical lock order for `whole_node` leases.** Each lease is a non-blocking try that releases everything on failure, so two runs listing the same devices in opposite order collide only while their retries stay in step.
- **Narrowing or skipping the unkeyed history scan that verifies a W&B run's row count.** A keyed scan omits rows missing a key. An unchanged index on a closed run lets the reader reuse scan coverage across polls. Revisit if a [reference trainer](#reference-trainers) times out scanning a real long history. The current loops have no W&B case.
- **Making the 10-second helper settle window and the SIGTERM grace configurable.** The settle window is twice the slowest observed helper exit after parent death. The [reference trainers](#reference-trainers), including the MLflow callback case, stayed within both limits. Revisit when a legitimate helper exit or checkpoint flush needs longer.
- **Combining step-zero MLflow histories or binding several attempts to one trainer-owned run.** Either can keep points from work a checkpoint restore undid. The [reference trainer](#reference-trainers) logs optimizer steps in a separate managed run per attempt. See [retry history](mlflow.md#select-metrics-and-require-evidence).
- **Inferring a misspelled trainer key from tied scores.** All six [reference trainers](#reference-trainers) reject unknown flags. A tie can be genuine, so the [tie check](runtime.md#confound-verdicts) reports the scores.
- **A trainer-reported restore position for merging a rerun's tracker history.** A gap between the checkpoint and the first new evaluation can retain stale points under the [MLflow](mlflow.md#select-metrics-and-require-evidence) and [W&B](config.md#wb-evidence) merge rules. In the Transformers MLflow run, stopping at update 32 left `eval_loss` at steps 10, 20 and 30. The rerun restored checkpoint 20, replaced step 30 and scored step 40. Revisit if a trainer's evaluations diverge from its restored step. The W&B merge still has no real reference-trainer case.
- **Detecting a framework callback that ends the managed MLflow run early.** Transformers registers `MLflowCallback` ahead of user callbacks and ends a run it opened in `on_train_end`. In a reference-trainer run this sent metrics from a user end callback and `trainer.evaluate()` to an untagged run. A trial then needed an in-loop final `eval_loss` in its bound run to score. [Opening the run in the trainer](mlflow.md#choose-run-ownership) with `mlflow.start_run()` before building the `Trainer` keeps all points in the bound run.
- **An environment variable that tells a trainer its attempt is a rerun.** The [reference trainers](#reference-trainers) resume from the checkpoint in the trial directory. `PHASESWEEP_ATTEMPT_ID` just labels the trace.
- **A `toml_file` override format.** The six [Reference trainers](#reference-trainers) take their overrides as `argparse` flags, so none needs a file. A reference trainer that cannot take its overrides on the command line brings this back.
- **An `evaluation_axis` for MLflow objectives.** An MLflow objective is compared on the selected observation's step, as [confound verdicts](runtime.md#confound-verdicts) describes. Transformers' MLflow callback logs at `global_step`, the optimizer-update count, so an `hf_trainer` sweep of 20 and 40 updates compared steps 20 and 40 under `select: last` and flagged `evaluation_point`, and read `n/a` under `select: min` ([Reference trainers](#reference-trainers)). A reference trainer whose logged step is not its training position, or a sweep over batch size or accumulation, where one update is a different amount of data, brings this back.
- **A rank guard in `report_objective`.** The rank variable depends on the launcher. The [multi-process contract](config.md#multi-process-and-multi-gpu-trainers) calls for rank 0 to write after gathering. Revisit if a multi-rank reference trainer loses an objective to a second writer.
- **Shared helpers for an exact-integer check, a finite-scalar check, a phase lookup by name, a monotonic deadline type, the baseline target path and an atomic JSON writer, and one delivery inventory per MLflow pass.** Each was measured and made the source larger. The existing spellings are one-line expressions (`type(x) is int`, a `next(...)` scan, `time.monotonic() + budget`), the scalar checks raise differently worded refusals, the JSON record writers split between the private and the ordinary atomic writer and between `runtime.json.json_text` and plain `json.dumps`, and passing delivery records down a pass changes five signatures to save re-reads of small files.
- **Exit status 1 after a broken pipe.** [Dropping unwritable output](runtime.md#following-a-run) lets `phasesweep status CONFIG | grep -q ...` under `pipefail` keep its own status after `grep` stops reading.
- **An `error:` word in the refusal prefix.** A refusal prints as `phasesweep: MESSAGE` with its `fix:` line, the ordinary form for a command-line tool. Scripts and tests match these lines.
- **Moving `REPRODUCIBILITY_SCHEMA_VERSION` when a config key is added or removed.** The constant versions `reproducibility.json`, whose layout a config key does not change; the record holds the config snapshot's path and SHA-256, not its fields, and no fingerprint reads `allow_concurrent_sweeps` or a GPU device list, apart from the number of devices a `whole_node` phase takes from `gpu_ids`. `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` is the snapshot's guard and refuses a tree written under another set of keys before any snapshot is parsed.
- **A refusal for a regular file where the default lock directory belongs.** Nothing on one machine puts a file at `~/.cache/phasesweep/locks`. A symlink on that path that leads nowhere, as when a disk is not mounted, is named by every preview and by the run.
- **Checking the sweep guard before the experiment lock creates the experiment directory.** A run refused with exit status 75 because another sweep is running leaves a `<workdir>/<experiment>` it created holding its `.gitignore`, `.ignore` and lock files, and adds only the lock files to one that already existed. The experiment lock comes first so that a second run of the same experiment is refused as busy rather than named as the sweep it competes with; the directory is the one the rerun uses, and every reader treats it as an experiment that never ran.
- **A `prune` warning for tracker data inside a trial directory.** The trainer receives `MLFLOW_TRACKING_URI`, which names the configured HTTP(S) or Databricks store. PhaseSweep's records stay under `<experiment>/tracking/` so reads, delivery, top-ups and changed tracker readings can continue. Only an extra store the trainer placed in `PHASESWEEP_TRIAL_DIR` goes with the pruned directory.
- **Telling an unchanged CLI replay apart from no rerun in MCP `get_latest_run`.** A replay that leaves the same publication current claims no generation and appears in `run.log`. [MCP launch records](mcp.md#sweeps-started-outside-mcp) can still be the latest run even when they claim no generation.
- **A refusal for a lock directory that can be written but not listed, a lock file that can be read but not written, or a runner lease that cannot be read.** PhaseSweep creates the default lock directory `0700` and its lock and lease files `0600` and never changes a mode afterwards, so each state takes a `chmod` by hand. The run's own refusal names a lock file the OS will not open.
- **Tolerating a sweep marker file whose removal fails.** Its lock is released first, so no later sweep is refused as competing. The removal fails only if the lock directory loses write access while the sweep runs, which no sequence on one machine produces without a `chmod` during the run.
- **Separate locks for journals whose names differ only by letter case.** The journal lock's name is case-folded so that two spellings of one journal share a lock on a case-insensitive macOS volume. Two such journals in one directory cannot exist there, and one config must work on both platforms.
- **Resolving `visible_params` through the catalog entry that launched a run after that entry is renamed.** A read by experiment ID applies the policy of the entry the agent names, which is the operator's current word for that tree, narrowed by the policy the run launched under. A read by the old run ID withholds every value because its entry is gone.
- **Failing an MCP launch when the sync of the runs directory fails.** Losing the handle takes that failure and then a power cut, two faults in one short window. A directory sync that fails is logged, as for [every state record](invariants.md#43-an-interrupted-state-write-leaves-a-record-every-reader-accepts), because the change is already visible.
- **Finishing `recover-run --confirm` past a tracker worker cache it cannot write.** The command stops with the directory and the OS error, loses nothing, and completes when rerun after the directory is fixed. Recording the cleanup while leaving the trial's evidence unread would add a half-recovered state for a condition one `mkdir` or `chmod` clears.
- **Refusing an MCP read by experiment ID when the artifact root has state but no binding record, or when its binding names another journal.** Every command that writes an artifact root writes the binding first, so a root without one was assembled by hand, and a `storage:` edited after the sweep is refused by the first `phasesweep status` or launch. The read already refuses a root in another format and a generation whose recorded `workdir` points to another root ([sweeps started outside MCP](mcp.md#sweeps-started-outside-mcp)).
- **Checking `visible_params_at_launch` when a publication is validated.** Only the engine writes `reproducibility.json`, atomically and with the field, so a record without it was edited by hand. The reads that use the field refuse such a record and name its generation.
- **Turning every `OSError` in prune planning into a prune refusal.** A directory prune cannot list comes from a hand `chmod` or another account's files. The error names the path and the OS error, and planning stops before anything is deleted.
- **A count of untestable artifact gates in `status`.** Status reports recorded results. Use the [dry run to preview a changed gate](runtime.md#pruning-trial-directories).
- **Signalling a stale macOS guardian whose process record is unreadable before the first signal.** Without a readable record the PID is unproven, so recovery refuses and signals nothing. The record is unreadable only while the guardian exits, and the next rerun settles it.
- **The recorded `PATH` in a missing-program refusal when a phase opens a new sibling study.** A new study has no recorded environment, and a study records `PATH` only when `execution.inherit_env` lists it. Borrowing a sibling's would add a second lookup for a shell that changed between two launches of different configurations, and the refusal already names the missing program.
- **A separate config reference entry reserving `phasesweep.*` MLflow names.** The reference states the rule on `metric_key` and `mlflow_required`, the [MLflow guide](mlflow.md) states it in full, and a config that names one fails at load with the reason.
- **Skipping the helper settle wait when a stop request is already recorded for a trainer root its signal killed.** The wait ends as soon as the group is empty, and ten seconds is only its ceiling. Deciding the verdict before the wait would add a second ordering of one race for a shorter worst case.
- **Non-winning trials, per-trial failure categories or search ranges in MCP results.** The agent launches, watches and reports sweeps for the operator and does not choose among trials. Trial tables hold values the catalog can withhold, so they stay with [`phasesweep status CONFIG --trials`](runtime.md#inspection-commands) in the operator's shell.
- **An MCP dry-run tool.** `inspect_experiment` shows the configured plan, and a launch that preflight refuses ends at once with `failure.stage: preflight` and a [path-free reason](mcp.md#reading-status-responses). A preview tool is a new surface for what a replay, resume or re-read would do, so it waits for evidence from agent-operated sweeps that the failed launch costs more than a second tool.
- **`mcp init-catalog` defaulting `visible_params` to `all`, printing a resolved client entry, or showing advisory values under an allowlist.** Withholding sampled values is the safe default for a catalog an agent reads, and [MCP setup](mcp_setup.md) gives the client entry. An advisory can name values of parameters outside an allowlist, so only `all` shows them, and other policies get a note without values.
- **Keeping `cancel_run` open for a run whose catalog entry a reload now refuses as an alias, hiding another MCP store placed behind the bound `state_dir` path, and re-reading the publication pointer on both sides of the launch-lock probe.** Each needs a second event inside a narrow window on one machine: a `workdir` link retargeted onto another entry's root while a run is in flight, the state directory moved and its path replaced by a link to a different valid store while the server runs, or a CLI replay that starts and finishes between two reads microseconds apart, followed by the runner dying before it claims a generation. The operator who made the first two changes can stop the run from a shell or restore the path, and the third leaves the run readable by its run ID.
- **Refusing a dangling symlink at an experiment's attempt registry when trials are allocated.** PhaseSweep creates the registry as a directory and never as a link, so only a hand-made link produces that state, and registering the first attempt already refuses it by name with the link's target.
- **Settling an unregistered `RUNNING` trial of a phase that was renamed away.** A run interrupted between allocating a trial and registering its attempt leaves no registry entry, and the study scan covers only the configured phases, so the trial stays `RUNNING` and out of rankings, and `status` goes on counting it as unsettled. Restoring the phase name and rerunning settles it.
- **Keeping a confirmed prune from recording a trainer-directory move in a tree that never claimed its ledger.** Reaching this case requires a second project sharing the first project's journal, an absolute trainer directory outside both, a refused run in the second project and a confirmed prune there.
- **Finding or recovering an MCP run killed before its claim after its project was renamed.** Such a run leaves no generation of its own, and the generation current at its launch is also in every copy of the project taken before the run, so nothing proves a renamed project the run's. `mcp recover-run` through a catalog naming the renamed project refuses, naming the directory the run was launched in; moved back there, the project can be recovered. After the rename, reading the run by ID still gives its recover-run step, with no winners and an unknown config match, as in place; `get_latest_run` names the newest run that wrote a generation, or, when none did, says the experiment's runs stay readable by ID.
- **Inferring which command or ledger a moved project meant.** Rewriting a path inside a shell command can select a different trainer. Accepting a journal moved on its own can attach a stale copy of the same experiment. [Move the project and its journal together](runtime.md#moving-a-project-or-its-runs).
- **Reading a moved explicit journal by experiment ID over MCP.** Re-rooting the recorded config would change what every reader compares. See [how to read the moved project](mcp.md#sweeps-started-outside-mcp).
- **Naming a moved-away artifact tree in MCP reads and launches.** With an explicit journal outside the tree and the tree moved away from the `workdir` the catalog's config names, the CLI refuses by naming the missing tree (`engine.ledger.refuse_missing_tree`). Over MCP the reads report the experiment as never run at that place, `launch_run` with `from_phase` says the earlier phase has no winner, and a launch creates nothing and fails saying that the tree cannot be read, with the CLI's message in the run's log. Nothing is trained or lost. The state needs an explicit journal, a tree moved without its config and a catalog left naming the old place, and the operator's first CLI command there names the missing tree.
- **Keeping a first run whose journal's drive goes away before anything is published from recreating the journal's directory at closeout.** The after-run claim (`engine/guards.py`, through `engine.ledger.claim_ledger` and `ensure_ledger_directory`) makes the directory again at the journal's place. The run has already failed, the directory is empty, and every read and the next run still refuse the missing journal by name. A desktop automount's parent directory is not writable by the user, so the drive's own mount point is not taken.
- **Reconciling pending MLflow summary creation after switching to another server with the same experiment ID.** The cost is one orphaned summary run on the old server.
- **Matching sweep guard markers across path spellings on a case-insensitive filesystem.** A path typed in another case makes the launch refuse, so a second trainer cannot start.
- **Making saved patches apply cleanly for CRLF or non-UTF-8 text, or when the config path is typed in another case on macOS.** Decoding with replacement keeps the Git read usable and gives equal digests for equal content. The consequence is a saved patch that may fail to apply.
- **Predicting a parent's next winner or the next run's draw placement in `prune`.** The next winner chooses the child study, and retained trials fill draws based on the other kept trials and the results of new launches. A wrong prediction can delete a directory the run needs. [Run before pruning](runtime.md#pruning-trial-directories).
- **Naming the changed variable when a `--from-phase` run reuses a `storage: null` winner under another environment.** The mapping the winning trial recorded lives in the ledger, and an in-memory study keeps none after its run, so the warning says only that the environment differs. Carrying the mapping in `winner.yaml` would add a persisted field for a disposable study.
- **Letting a copy taken while its original was idle start beside a sweep running in the original.** Telling it from a copy that holds that sweep's live trainers needs a read of every copied study and the attempt registry before the claim. See [when a copy can run](runtime.md#copies-and-backups).
- **Telling a project renamed aside from a copy when a new tree of the same experiment stands at its old root.** Both hold a binding and studies naming a root where another tree stands, and only comparing the two trees' trials would separate them. See [read and write behavior for copies](runtime.md#copies-and-backups).
- **Telling a copied MCP state directory's record of its original's run from a run of the copy.** A relative `state_dir` inside a project is copied with it, so a copy taken during a run holds that run's record with no outcome. The copy's server reports the run as unfinished and refuses a launch until `mcp recover-run` settles the copied record, which changes nothing in the original. Reading the outcome instead would mean opening another project's state directory. `mcp init-catalog` writes an absolute `state_dir`, which a copy shares, so its record is the run's own.
- **Proving a journal is a tree's own by the trial directories its studies name.** A study publishing into the tree's present root is accepted so that a move pass interrupted before the binding was rewritten continues. Taking another journal that way needs a same-named experiment's journal left behind after its tree was deleted, the tree moved in without its own journal, and that journal lost with its old project, which leaves no work of the tree's to lose.
- **Following a `workdir` that moved alone when its experiment directory is a link to a tree that stayed.** The study records the tree's root, which did not move, so nothing records where the `workdir` stood, and the checkout reads as a project that moved away from its `workdir`. The refusal names both trainer directories, and moving the `workdir` back beside the project restores the recorded one. Setting `execution.cwd` to the directory that now holds the `workdir` starts the trainer where its program is not, and the trial fails at launch.
- **Refusing a child before its parent selects an input.** A different parent winner can address a different child study. A refusal that depends on that choice must wait for it. Preflight still rejects known conflicts before training, and the ledger keeps completed parent trials if the child cannot run. See [preflight](invariants.md#11-only-work-claims-a-generation-after-every-check-that-could-refuse-it).
- **Requiring one check to prove both size bounds.** Two passing checks of the same artifact from the same physical attempt can establish its lower and upper bounds independently. Dropping either would force a new phase to train again after pruning. A failed check proves neither bound (`tests/test_gates.py::test_a_failed_size_check_cannot_prove_a_weaker_bound_after_prune`).
- **Rejecting every fine float step.** Some narrow ranges and exact binary steps are representable even with many points. Refusing all of them would discard usable searches. Validation checks small ranges point by point and bounds the rounding error on larger ones before the sampler can draw an unusable value.
- **Refusing a run whose changed reading cannot be applied to pruned trials.** The run ranks the surviving results and can choose a different winner. The live re-read line counts changed outcomes unless several earlier settings read those trials. The summary flags survivorship, and a missing-file failure names the file. See [what pruning keeps](runtime.md#pruning-trial-directories).
- **Continuing automatically in an MLflow store that lacks the experiment's runs.** An automatic switch can split a study's runs, and an agent may miss a warning. See [how to replace a lost store](mlflow.md#replace-a-lost-tracking-store).
- **Telling MLflow stores apart between `--new-store` and the next run.** Until a run binds a summary run in the new store, nothing in that store identifies it, so another store served at that address in that interval, with an experiment of the recorded ID, is accepted. It takes a lost store, the step, and then a wrong store served before any run.
- **Continuing when the `mlflow` block is removed while `env` still repeats its target.** The trainer environment leaves out the variables the block composes, so once the block is gone an `env` entry that repeated the address or the experiment reads as newly added and the run is refused, naming it. Removing the entry continues the study with nothing retrained.
- **Tracing a checkpoint through a variable that went from tracked to passed through and back.** While `execution.passthrough_env` names a variable, the config says its value does not change results, so a retry continues the checkpoint of an attempt that ran under another value. Tracking the variable again then compares each attempt by its own recorded environment, and the attempt it continues matches. Following the values a checkpoint passed through would record what the config said to ignore.
- **Judging a phase's environment only by the trials it still draws.** The first of the phase's studies whose trials hold an environment [sets the cohort](invariants.md#12-a-persistent-study-holds-one-environment-cohort). It costs a training only when a variable listed in `inherit_env` changes together with a search that shares no value with the old one, while another phase trained the same inputs. Restoring the variable reuses them.
- **Holding a parallel CMA-ES draw until its sibling has drawn.** A trainer that finishes before the second worker samples changes what that worker draws, so it can miss a saved input. Trainers run for minutes and a draw takes milliseconds.
- **Treating every occurrence of the same continuous value as one draw.** A long CMA-ES search can converge to the same float twice. Rereading its results under another metric must keep both independent scores and checkpoints. Only a retry shares the original draw's position. See [how a changed reading uses kept evidence](invariants.md#36-a-changed-reading-setting-re-reads-kept-evidence-and-never-retrains).
- **Ignoring bare phase or trial variable names for [cross-phase reuse](runtime.md#reuse-the-parents-result).** Shell arithmetic can read a variable without `$`, and a trainer can look up a name from its config. Guessing which mentions only unset or ignore a variable could reuse a result trained with a different input. None of the six reference trainers requires that exception.
- **Combining searches on a reused name alone.** Switching every searched key and the phase name in one edit gives no evidence that the two phases are the same. If `p` searches `x`, then `r` searches `y`, restoring the `x` search as `r` follows the original `p`. Counting the `y` trials unasked would also give a renumbered phase trials of the one it replaced. [Matching phases](invariants.md#55-an-edit-says-once-which-phase-each-phase-was) still lets the sampler take matching results when it draws them.
- **Treating a lower target as a request to train again.** Narrowing six values at `n_trials: 6` to three at `n_trials: 4` lowers the target. It can discard spent trials from the threshold for the next raise, but a failed reading still needs [a raise or a corrected reading](runtime.md#retry-fixed-configurations-and-grids). This also keeps a raise spent on an earlier expansion from paying for a retry when the expansion is undone.
- **Limiting result-dependent reuse to finite searches.** A seeded continuous search can draw a saved input from another phase even if it never sampled those coordinates together. A phase whose only saved input is its starting point can keep launching trials without waiting for a batch to finish. If a parent overrides a measured trainer default, that default can still fill a later draw.
