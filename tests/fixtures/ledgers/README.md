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

`tree` reads the artifact root after relocating its bindings. Its generation has a schema 6 `reproducibility.json` with `visible_params_at_launch: null`. `ledger-only` points the same journal at a workdir that has never existed. The format scan passes. The journal's studies still belong to their original artifact root, so the matrix expects `study-absent` from CLI `status`, `status --trials` and `show-winners`, and `study-owned-elsewhere` from dry runs and MCP recovery preflight. The table shows the verdicts before these path-specific expectations.

The matrix compares files and modes before and after each read. It also forbids file-backed storage construction on pure reads. Dry runs may create an in-memory study for the example command, and recovery preflight may open existing studies while leaving the fixture and MCP state untouched. See [the read-path invariant](../../../docs/invariants.md#6-read-paths-construct-and-write-nothing).

The manifest records the generating toolchain: PhaseSweep Git revision, Optuna, SQLite library version, Python, and working directory.

## Regeneration

The fixture is regenerated, never hand-edited. From the repository root:

```bash
python -m tests.fixtures.make_ledger_fixtures
```

`--out DIR` selects the output directory, `--notes TEXT` replaces the manifest notes, and `-v` raises log verbosity. Before packing the archive, the generator checks the binding and journal schema stamps against the expected format verdicts. The read-path matrix exercises the actual readers.

When the front-door stamps change under the [persisted-format rules](../../../AGENTS.md#compatibility-and-persisted-formats), match `TARGET_STUDY_SCHEMA_VERSION` and `TARGET_BINDING_SCHEMA_VERSION` in [`make_ledger_fixtures.py`](../make_ledger_fixtures.py) to `STUDY_SCHEMA_VERSION` and `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` in [`formats.py`](../../../src/phasesweep/formats.py). Update the inventory when its schema values change and regenerate the fixture after every layout change, even when the stamps stay the same.

The generator keeps the trainer environment and its checksum independent of the generating host.

- The generator applies the pinned `FIXTURE_ENVIRONMENT` and runs a trainer that uses the shell's `printf` builtin. With `execution.inherit_env: none`, the ledger still records the base environment shown in the [trainer contract](../../../docs/config.md#trainer-contract). See the [generator](../make_ledger_fixtures.py) for the exact values.
- `execution.cwd: /` keeps the experiment fingerprints independent of the generating checkout and invocation directory.
