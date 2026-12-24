# AGENTS.md — phasesweep

> [!IMPORTANT]
> **Read `LOCAL.md` (beside this file) before running anything.** It holds this machine's setup: the Python environment, the parallel test command, tool and skill paths, hardware and GPU notes. This file holds only the repository's rules.

phasesweep automates hyperparameter sweeps over a training codebase on a single node with one or a few GPUs. It is unstable and unfinished, and nobody uses it yet, not even the maintainer. Most of it was written by agents, so treat code, defaults and docs as changeable unless this file says otherwise or the intent is blindingly obvious.

Execute every instruction fully. State conclusions, correct errors and challenge flawed assumptions, with no praise, disclaimers or preamble. Take evidence-based positions with concrete numbers, and when options exist, recommend one and justify it. If a request lacks necessary detail, name exactly what is missing.

## Scope and Decisions

- **Single-node scope.** Check every finding and proposal, your own included, against the single-node sweep use case, and say plainly when one only matters outside it. State its consequence as lost work, an incorrect result, how the user recovers, or user confusion, and rank it by that, never by the kind of code it touches. Test ergonomics (tiers, guards, run-selection tooling) is in scope.
- **No feature cuts.** Source is cut on two grounds only: it handles a state that no real sequence of events on one machine produces (a crash inside crash recovery, two interruptions in one short window, a malformed file the program just wrote, a second writer under a held lock), or a condition outside single-node scope (shared multi-user hosts, containers sharing state, datacenter GPU partitioning). Name the real sequence before keeping or adding such handling. A feature that looks unused is a question for the user, never a cut.
- **Interruptions are reality.** Ctrl-C, killed runners, OOM, closed terminals and reboots are normal on one machine. Work lost to one, or to any other real-world condition a probe or review surfaces, is an engine bug to fix, never a documented "known cost" or an optional decision handed to the user.
- **macOS is a development and test platform.** The maintainer edits, validates and tests on a Mac, and never trains there. The suite, the CLI, config loading, `validate` and `run --dry-run` must work on macOS, and one config must validate on both platforms; a difference is a bug.
- **Trainer findings are judged against the six [reference trainers](docs/development.md#reference-trainers).** A finding about trainer behavior counts when one of them hits it; otherwise decline it by reference to that list. Their dependency pins are frozen: never change one in a docs, dependency or cleanup pass. Moving a pin is its own change, on a branch that re-runs the six trainers and re-checks the behaviors the list records.
- **One way to do each thing.** The repo's recurring failure is a "this would be better with X" proposal that adds a second mechanism beside an existing one, whose bugs then breed more. Find the existing mechanism and extend it, but question it first: a shim around another tool's quirk is a finding, so tolerate the quirk where PhaseSweep reads results and delete the shim. Prefer refusing an unusual input over supporting it, and narrowing or removing an edge feature that keeps growing bugs over hardening it.
- **Trainer integration has one shape:** environment variables in; the tracker's API or the objective file out. PhaseSweep never wraps the trainer, runs inside its process, or asks for `python -m` anything.
- **Red-flag constructs.** Each needs a stated reason why nothing simpler works, and is a review finding by default:
  - `subprocess`, `os.system` or `shell=True`: call the library or API. Launching the trial command is the one standing exception.
  - `python -m` in commands, docs or entry points, and `runpy`: give the tool a console-script entry point. A packaged module with no script path keeps it, such as `python -m tests.fixtures.make_ledger_fixtures`.
  - Wrappers or launchers that run another program's command.
  - `sys.path` edits and `PYTHONPATH` hacks: install the package.
  - `os.path`: use `pathlib`.
- **Decide, don't ask, for anything that follows from the request:** raising a default the user's goal requires, fixing obvious drift, or anything cheap to measure (measure it). Make the change and put it at the top of the report under "Changed:", with any addition beyond the request. Never end a report with a hedged "needs your call" item. Genuine design questions still go to the user: whether a feature or check should exist at all, or something they might reasonably disagree with.
- **No unrequested features or defensive machinery.** Integrity checks here exist for reproducibility, not secrecy. Record the basics of a run, such as who ran it and in which directory, but never a whole `PATH` or other environment variables the config did not name, and never refuse a run because those changed. What a config does name (an `env` value, a name listed in `inherit_env`) is stored in plain text so a refusal can show old → new. Keep credentials out by scoping (`passthrough_env`), not by hashing everything.
- **Delete baggage, then report.** When a check, script, test or fallback is broken or stale, first ask whether it should exist. One nobody noticed breaking is unused: delete it, one commit per removal category, and report what was cut and why without asking for approval first.
- **Feedback is a discoverability report.** If any reader missed something that exists, the entry point they would have hit is broken. Never reply "FOO already exists, so the report is wrong." Fix the surface they saw: error text, `validate` / `run --dry-run` output, an MCP tool description, or the doc section they land on.
- **Invariants.** A rule that a change in another module could break belongs in `docs/invariants.md`, with the code that holds it and the test that proves it. A docstring alone is not enough.
- **Declined requests.** Check "Declined requests" in `docs/development.md` before treating an item as new work; its opening declines findings on hand-made states as a class. When a review round deliberately skips a request, add it there with its reason on the same branch.

## Compatibility and Persisted Formats

- **No backward compatibility.** When a format changes, change it outright. Keep no readers, migrations, normalizers or bespoke detection for older on-disk formats, fields that "predate the record" or older frozen MCP snapshots, and no deprecated aliases, and decline a reviewer's "keep accepting version N-1". In PR replies and public docs, write "the repo is still unstable and we aren't supporting backward compatibility until it stabilizes", never "no one uses it".
- **A branch moves each persisted-format version once,** so that data `main` wrote is refused up front instead of failing late as apparent corruption.
  - The first change on a branch that alters a persisted format sets two constants in `src/phasesweep/formats.py` to one more than `main`'s: the record's own (such as `MCP_STATE_FORMAT_VERSION`), and the front-door stamp that guards where the record lives. That stamp is `STUDY_SCHEMA_VERSION` for anything in the Optuna ledger, trial attrs included, and `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` for anything under the artifact root.
  - Later format changes on the same branch leave both alone, because the branch is squash-merged. Data created on the branch is disposable: after another layout change, start a new `experiment` name instead of resuming.
  - On the first change, move the fixture targets as `tests/fixtures/ledgers/README.md` describes. On every layout change, regenerate the fixture.
  - In every review, list each persisted format the diff against `main` touches and check that its version and its stamp are exactly one above `main`'s. A version is never an environment variable or a config key.

## Git

- One logical change per commit, conventional-commit messages, validated at commit time. Prefix `WIP:` for incomplete work. Stage explicit paths only.
- **Push only a branch that is already on the remote.** Once the gates for the change pass, push the designated topic branch to the remote branch of the same name. A branch's first push is the user's, because local work may not be meant to be public: hand them the command. Never force-push, push to `main`, or push tags.
- **Never merge**, locally or remotely: no `git merge`, merge-producing `git pull`, `gh pr merge` or auto-merge. The user squash-merges on GitHub, so only the final tree reaches `main`: judge the end state, and neither rebase away nor flag remove-then-restore churn inside a PR.
- **Never create, switch or delete branches without explicit permission.** All work, including cleanups and follow-ups, stays on the branch the user designated. Exception: delete temporary `worktree-agent-*` branches and their worktrees once their content has landed, without asking.
- No destructive git commands (`reset --hard`, reverting unrelated changes) on the user's branches without explicit confirmation.

## Versioning and Releases

- Never make, suggest or mention a package version bump in any summary, plan, commit or PR. Never create tags, GitHub releases or version-numbered release notes: a GitHub release publishes to PyPI, and releasing is the user's step.
- The version comes from git via `setuptools-scm`. Never reintroduce `_version.py` or a hardcoded version. Internal modules import `__version__` from `phasesweep._metadata`, and it stays the first import in `phasesweep/__init__.py`.
- Handoff is the source tree, never an archive, wheel or sdist. Local packaging checks may build under `/tmp` and must clean up afterwards.

## Environment and Commands

- Use the Python environment `LOCAL.md` names, with phasesweep installed editable (`pip install -e ".[dev]"`). Never create a virtual environment anywhere unless the user explicitly asks. Before trusting any test result, confirm `inspect.getfile(phasesweep)` points into this checkout's `src/`, not site-packages.
- That environment must come first on `PATH` for every commit and push, because the git hooks resolve their tools from it, and for test runs that spawn a trainer `python`. If a hook fails for environment reasons, say so at once and never work around it silently.
- `addopts` already has `-q`, so `pytest -q` drops the count line. Never pipe a full run through `tail`: redirect it to a file and grep `^FAILED|^ERROR` plus the count line.
- Never write or run a test or smoke against default caches or user state. Use a fresh 0700 `PHASESWEEP_LOCK_DIR`, scratch `XDG_STATE_HOME` and `XDG_CACHE_HOME` directories, and a scratch repo under `$TMPDIR`, and clean up afterwards. When testing whether phasesweep pollutes a user repo, first run `git config core.excludesFile /dev/null` in the scratch repo, so a global gitignore can't hide the result.
- Keep generated artifacts out of the worktree and commits: `dist/`, `runs/`, `build/`, `*.egg-info`, caches and `__pycache__`. Leave ignored local caches alone unless cleanup is requested.

## Validation

- **If you changed runnable code, run it now**, with minimal input or a short timeout, before anything else. Lint and type checks prove little by themselves. Exercise the changed path, confirm state after mutations, and never trust exit codes or log lines alone. Storage, write-path, publication and recovery changes need a check that survives a restart or interruption.
- Scale validation to the change. During iteration, run the mandatory checks plus the changed subsystem's tests; docs-only changes need targeted checks for the touched files. [Quality gates](docs/development.md#quality-gates) and [Test tiers](docs/development.md#test-tiers) describe the checks and lanes.
- Final qualification is the parallel non-live lane, integration tests included, with the command and worker count `LOCAL.md` gives, then the serial `signals_own_pid` lane. Do not add a duplicate full serial run. Never run pytest beside a lint or type check: the process-supervision tests are timing-sensitive.
- Rerun only failed node IDs serially before diagnosing them. If a failure could depend on contention and another project was active, wait for an idle machine first.
- mypy runs only at pre-push, so passing commit hooks prove nothing about types. Before handing off any `src/` change, run `pre-commit run --all-files --hook-stage pre-push`.
- A test that tampers with a published artifact must re-anchor the summary pointer (`reanchor_summary_pointer` and `reseal_winner` in `tests/ledger_fixtures.py`) and assert the intended error text, because an outcome-only assert usually passes on an earlier integrity check. The same shadowing hits config tests whose input a field validator rejects first.

## CI and Hooks

- CI minutes cost the user money. The approved scope, which you do not propose removing, is the single Linux job in `.github/workflows/ci.yml` on one Python version: Ruff check and format, mypy, the module-size check, and the contract tests. The test step's budget is about 20 seconds, with 40 seconds as the ceiling; going past about 20 seconds needs new approval.
- Beyond that, CI stays static: no matrix, no full or integration suite, no build or install checks. Never quietly reintroduce removed checks or move them into hooks or other workflows.
- Every hook in `.pre-commit-config.yaml` is mandatory.

## Sweep and Experiment Ownership

> [!IMPORTANT]
> You do **not** own experiment execution. The user does.

- Never launch sweeps on the user's projects, long training jobs or W&B/MLflow-logging runs unless the user says to run that exact command. Hand them the exact command and explain what it does.
- Allowed: short `phasesweep run` smokes on packaged example or fake trainers in scratch directories, and small GPU runs of `examples/tiny_decoder_enwik8` for testing and documentation probes. Check free VRAM first, and follow `LOCAL.md` for how GPU work runs on this machine. Never fall back to `gpu_policy: none` or a relocated lock dir to make a GPU smoke pass, because that changes what is verified.
- Do not silently change trial budgets, step counts, eval cadence or timeouts in sweep configs unless asked.
- `validate` and `run --dry-run` print the launch contract (environment and budgets; the dry run adds example commands). Preserve that on changes.
- **Sweep advice, templates, `explain` entries, agent prompts and probe briefs never lead with seeds.** Default to one trial per configuration and spend the budget on more distinct values, such as 7–8 log-spaced learning rates: neighbors support each other through the trend they share, and noise shows as scatter around it.
- **Add a seed only when noise limits the decision:** a comparison among a few credible candidates, a one-off noise check, or an explicit request. That is what `repeats` is for. While the promising region, its slope or curvature, or an interaction is unresolved, add coverage. Every recommendation of more seeds says what the same budget would buy as new configurations, and a conclusion that pools runs across configurations states what it assumes (a smooth response, similar noise). Assess the selected configuration separately, on seeds the search never used. [Noisy objectives and small budgets](docs/config.md#noisy-objectives-and-small-budgets) has the argument and its evidence, which does not prove that one seed is always enough.
- In fixed-data comparisons, don't give faster shapes extra training budget. That conflates two variables.

## Code

- Use the file read/write interface for code changes, never `sed`, `awk` or shell text manipulation.
- **No `Any`, `typing.cast` or `# type: ignore` anywhere in `src/` or `tests/`,** including as an annotation over a library call that returns `Any`. Narrow with `isinstance` (raise on the impossible branch), or use `TypedDict` for known shapes, `Protocol` for external APIs, `phasesweep.runtime.json.JsonValue` / `JsonObject` for open JSON, or `object` narrowed before use.
- Signature changes update annotations and docstrings in the same change. Docstrings use one-line Sphinx fields:

  ```python
  def forward(x: Tensor, mask: Tensor | None = None) -> Tensor:
      """Apply multi-head attention with optional causal mask.

      :param Tensor x: Input tensor of shape (B, T, C).
      :param Tensor | None mask: Optional attention mask, defaults to None.
      :raises ValueError: If x.ndim != 3.
      :return Tensor: Output tensor of shape (B, T, C).
      """
  ```

- Comments and docstrings state why the code is the way it is now, and a test docstring states the behavior it pins. No review provenance (`review vN`, `PR #N`, `blocker N`) and no fix history ("Pre-fix, the supervisor ran …", "previously returned True"); git holds both. Never copy that style from surrounding code.
- Edit the canonical source. Never create `foo_v2.py`, debug or test-* copies, and delete strays. Modules in `src/` and `tests/` are capped at 2000 lines: split them rather than stacking branches onto them.
- **Data nobody diffs is tracked as a zip archive, never as loose files.** Generated fixtures, captured artifact trees, ledgers, logs and manifests become one archive per data set, such as `tests/fixtures/ledgers/current-journal.zip`, that tests extract into a temporary directory. Write it with the standard library's `zipfile` at deflate level 9 (not 7z or LZMA), with sorted members and fixed timestamps and permissions, so that repacking unchanged data gives identical bytes. Small hand-edited files that people read and diff stay text: configs, templates, `config_reference.yaml` and the fixture READMEs.
- Don't delete unused variables or imports without first checking whether they indicate missing functionality.
- GPU code uses bf16 autocast by default, never fp16.

## Writing: Docs, PRs, Messages

- Never hard-wrap prose. In Markdown and docs, each paragraph and list item is one line.
- Update docs in place for every behavior change; never just append. Remove duplicates and link to the detailed doc instead of declaring anything "canonical".
- **The README's structure and wording are the maintainer's.** Never reorder, move, merge, cut or restyle its sections, prose or images unless the user asks for that specific change; a docs pass, dedup or cleanup is not such a request. When a behavior change makes a README command, flag or link wrong, fix that line in place and nothing else. The title, the description paragraph and the phase diagram stay at the top in that order. Prerequisites, copyable install and verify commands, and a first example stay inline; links supplement them and never replace them.
- **Repository links.** The root `README.md` is the sole exception to relative links because PyPI renders it as the package description. Keep absolute GitHub URLs for its repository files and raw GitHub URLs for its images. Verify the paths and anchors against the checkout. Use relative links everywhere else. Apply this exception without asking again, even during an all-relative docs pass. Only an explicit change to the README link policy overrides it.
- **Install wording:** write `pip install …`, never `python -m pip install …`. User guides install released extras from PyPI (`pip install "phasesweep[mlflow]"`), and `pip install -e .` appears only where a checkout is genuinely needed. Never name uv or uvx, and never put conda/mamba, local env names or anything from `LOCAL.md` in tracked or user-facing docs.
- **PR descriptions state the final diff against the base.** No changelog wording ("now also", "previously", "updated to"), no volatile figures (test counts, timings, sizes), and no claims about unpushed commits. After new commits, make the smallest set of edits in place: correct claims that no longer hold and cover what the branch now does. Text that still holds stays exactly as written, and text is removed only when it is wrong, redundant or changelog wording. Commits must be self-descriptive, so never post per-commit PR comments. The exception is when the user's pasted rules ask for one comment summarizing significant behavior changes.
- **Never tell a reviewer how to review**, whether LLM, human or both. No reading guides or orders, "files you can skip", "decisions that deserve a second opinion", or "how to verify" commands, even if a pasted prompt asks for them. The testing section states what ran and passed, as fact. If something is genuinely uncertain, fix it or file an issue.

## Skills

What a change touches triggers these, whatever the task is called. `LOCAL.md` says where they live and how to invoke Semble on this machine. A subagent sees only its brief, so the brief names the skill and, for the reference, the lint command.

- **`config-reference`:** any change that adds, removes or renames a config key, or edits `src/phasesweep/config_reference.yaml` or `examples/example.yaml`. Run the skill's `lint_reference.py` on the reference before and after. Its numbers (header lines, comment lines per key line, entries over five comment lines, comment lines over 160 characters) must be no worse than the base branch's, with no added repetition finding, and the branch's final report gives them beside the test results. `tests/test_config_reference.py` compares only key paths, types and defaults, so it passes while the prose drifts.
- **`python-cli`:** any change to a command's options, help text, exit status or terminal output. Walk the skill's review checklist on the changed output. The CLI stays on click, so read the skill's argparse rules as their click equivalents.
- **`semble-code-search`:** code search by behavior. Load it before grepping for a concept, hunting through a large module, asserting from memory where something happens, or writing a skip-rationalization. In this repo, also run `find-related` on every fix or confirmed finding, to tell one bug from a class of bugs (sibling raise sites, copied rationales, duplicate tests).
