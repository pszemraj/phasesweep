# Golden ledger fixture

`current-journal.zip` contains a publication of two seeded trials produced through PhaseSweep's public API. The ZIP layout is reproducible, while generated identities, timestamps, paths and Git metadata can vary between runs.

```text
manifest.json          inventory record: backend, modes, expected verdicts, provenance
ledger/study.journal   journal ledger, beside the experiment lock file the claiming run left
artifact_root/t/...    the artifact tree that claimed that ledger
```

Use [`golden_publication`](../../ledger_fixtures.py) for a temporary copy and its generation ID, or `materialize` to choose a read mode and snapshot the fixture before a read.

## Inventory

| Fixture | Backend | Study schema | Binding schema | `tree` format check | `ledger-only` format check |
| --- | --- | --- | --- | --- | --- |
| `current-journal` | journal | 31 | 39 | ok | ok |

`tree` extracts both the artifact root and the journal, then relocates their bindings before taking the snapshot. Its generation has a schema 6 `reproducibility.json` with `visible_params_at_launch: null`. `ledger-only` extracts the journal and its lock files and points the config at a workdir that has never existed. Both modes pass the format scan. Ownership is checked separately, so in `ledger-only` both `run --dry-run` and `mcp recover-run` without `--confirm` refuse because the studies still belong to the original artifact root.

See the [read-path and recovery-preview tests](../../test_ledger_read_paths.py) and the [read-path invariant](../../../docs/invariants.md#6-read-paths-construct-and-write-nothing).

The manifest records the generating Git revision, Optuna, SQLite and Python versions, and the working directory.

## Regeneration

Use an [editable source checkout](../../../docs/development.md#source-checkout). Regenerate the fixture from the repository root and run its read-path tests.

```bash
python -m tests.fixtures.make_ledger_fixtures
pytest tests/test_ledger_read_paths.py
```

`--out DIR` selects the output directory, `--notes TEXT` replaces the manifest notes and `-v` raises log verbosity.

When the front-door stamps change under the [persisted-format rules](../../../AGENTS.md#compatibility-and-persisted-formats), match `TARGET_STUDY_SCHEMA_VERSION` and `TARGET_BINDING_SCHEMA_VERSION` in [`make_ledger_fixtures.py`](../make_ledger_fixtures.py) to `STUDY_SCHEMA_VERSION` and `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` in [`formats.py`](../../../src/phasesweep/formats.py). Update the inventory when its schema values change and regenerate the fixture after every layout change, even when the stamps stay the same.

The generator isolates the run's state, cache and locks in a temporary directory. Its recorded trainer environment and fingerprint are independent of the generating host.

- The trainer uses the shell's `printf` builtin, and with `execution.inherit_env: none` and no `env` the ledger records no ambient value, as the [trainer contract](../../../docs/config.md#trainer-contract) describes.
- `execution.cwd: /` keeps the experiment fingerprints independent of the generating checkout and invocation directory.
