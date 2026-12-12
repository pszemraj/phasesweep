# Golden ledger fixture

`current-journal.zip` contains a publication produced through PhaseSweep's public API. The generator packs the files in a fixed order with fixed zip metadata. Generated identities, timestamps, paths and SCM metadata can vary between runs.

```text
manifest.json          inventory record: backend, modes, expected verdicts, provenance
ledger/study.journal   journal ledger
artifact_root/t/...    the artifact tree that claimed that ledger
```

Use `golden_publication` for a temporary copy of the published tree and its generation ID, or `materialize` to configure a read mode and snapshot bytes before the read. Both helpers are in [`ledger_fixtures.py`](../../ledger_fixtures.py). See the [read-path matrix](../../test_ledger_read_paths.py).

## Inventory

| Fixture | Backend | Study schema | Binding schema | `tree` verdict | `ledger-only` verdict |
| --- | --- | --- | --- | --- | --- |
| `current-journal` | journal | 29 | 38 | ok | ok |

`tree` reads the artifact root after relocating its bindings. Its generation has a schema 6 `reproducibility.json` with no MCP launch visibility policy. `ledger-only` pairs the same journal with a workdir that has never existed, exercising the ledger format scan without a binding. The table gives the direct-reader format verdicts. In `ledger-only` mode the read-path matrix records `study-absent` for CLI `status`, `status --trials` and `show-winners`.

The manifest records the generating toolchain: PhaseSweep Git revision, Optuna, SQLite library version, Python, and working directory.

## Regeneration

The fixture is regenerated, never hand-edited. From the repository root:

```bash
python -m tests.fixtures.make_ledger_fixtures
```

`--out DIR` selects the output directory, `--notes TEXT` replaces the manifest notes, and `-v` raises log verbosity. Generation fails if the produced files give any unexpected read verdict.

When the front-door stamps change under the [persisted-format rules](../../../AGENTS.md#compatibility-and-persisted-formats), match `TARGET_STUDY_SCHEMA_VERSION` and `TARGET_BINDING_SCHEMA_VERSION` in [`make_ledger_fixtures.py`](../make_ledger_fixtures.py) to `STUDY_SCHEMA_VERSION` and `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` in [`formats.py`](../../../src/phasesweep/formats.py). Update the inventory's schema columns and regenerate the fixture after every layout change, even when the stamps stay the same.

The generator keeps the trainer environment and its checksum independent of the generating host.

- The generator applies the pinned `FIXTURE_ENVIRONMENT` and runs a trainer that uses the shell's `printf` builtin. With `execution.inherit_env: none`, the ledger still records the base environment shown in the [trainer contract](../../../docs/config.md#trainer-contract). See the [generator](../make_ledger_fixtures.py) for the exact values.
- `execution.cwd: /` keeps the experiment fingerprints independent of the generating checkout and invocation directory.
