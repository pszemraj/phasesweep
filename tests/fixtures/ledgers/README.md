# Golden ledger fixture

`current-journal.zip` contains a publication produced through PhaseSweep's public API. The generator packs the files in a fixed order with fixed zip metadata. Generated identities, timestamps, paths and SCM metadata can vary between runs.

```text
manifest.json          inventory record: backend, modes, expected verdicts, provenance
ledger/study.journal   journal ledger
artifact_root/t/...    the artifact tree that claimed that ledger
```

Use `golden_publication` from [`ledger_fixtures.py`](../../ledger_fixtures.py) for a temporary copy of the published tree and its generation ID. The [read-path matrix](../../test_ledger_read_paths.py) uses `materialize` from the same module to configure each mode, relocate bindings in `tree` mode, and snapshot bytes before the read.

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

The first change on a branch to a persisted format moves `STUDY_SCHEMA_VERSION` or `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` in [`formats.py`](../../../src/phasesweep/formats.py) to one above `main`'s ([persisted-format rules](../../../AGENTS.md#compatibility-and-persisted-formats)). Then match `TARGET_STUDY_SCHEMA_VERSION` and `TARGET_BINDING_SCHEMA_VERSION` in [`make_ledger_fixtures.py`](../make_ledger_fixtures.py) to them and update the schema columns in the inventory. Later layout changes on the same branch keep those numbers; regenerate the fixture after each one.

The generator keeps the trainer environment and its checksum independent of the generating host.

- `execution.inherit_env: none` uses the pinned `FIXTURE_ENVIRONMENT` in [`make_ledger_fixtures.py`](../make_ledger_fixtures.py), with `PATH=/usr/bin:/bin`, `HOME=/home/phasesweep`, `USER=LOGNAME=phasesweep`, `LANG=C.UTF-8`, `TZ=UTC`, and `LC_ALL` unset. The ledger stores those values under the [trainer contract](../../../docs/config.md#trainer-contract). The trainer uses the shell's `printf` builtin.
- `execution.cwd: /` keeps the experiment fingerprints independent of the generating checkout and invocation directory.
