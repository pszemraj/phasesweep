# Golden ledger fixture

The `current-journal` fixture contains on-disk output produced through PhaseSweep's public API. It is tracked as one deterministic zip, `current-journal.zip`, because its generated data is not reviewed line by line. The archive's members are:

```text
manifest.json          inventory record: backend, modes, expected verdicts, provenance
ledger/study.journal   journal ledger
artifact_root/t/...    the artifact tree that claimed that ledger
```

Use `golden_publication` from [`ledger_fixtures.py`](../../ledger_fixtures.py) for a temporary copy of the published tree and its generation ID. The [read-path matrix](../../test_ledger_read_paths.py) uses `materialize` from the same module to configure each mode, relocate bindings in `tree` mode, and snapshot bytes before the read.

## Inventory

| Fixture | Backend | Modes | Binding schema | tree verdict | ledger-only verdict |
| --- | --- | --- | --- | --- | --- |
| `current-journal` | journal | tree, ledger-only | 36 | ok | ok |

`tree` reads the fixture's own artifact root, so the artifact-root binding is validated first. `ledger-only` points the same ledger at a workdir that has never existed, testing the ledger format scan without a binding. The table reports direct-reader format verdicts; CLI `status`, `status --trials` and `show-winners` instead refuse the missing study directory, which the read-path matrix classifies as `study-absent`.

The manifest records the generating toolchain: PhaseSweep Git revision, Optuna, SQLite library version, Python, and working directory.

## Regeneration

The fixture is regenerated, never hand-edited. From the repository root:

```bash
python -m tests.fixtures.make_ledger_fixtures
```

`--out DIR` names the directory that receives `current-journal.zip`, `--notes TEXT` replaces its manifest notes, and `-v` raises log verbosity. Generation fails if the produced bytes disagree with the expected read verdicts. The first change on a branch to a persisted record sets its own schema and its enclosing stamp to one above `main`'s, all in [`src/phasesweep/formats.py`](../../../src/phasesweep/formats.py): `STUDY_SCHEMA_VERSION` for ledger records or `ARTIFACT_ROOT_BINDING_SCHEMA_VERSION` for artifact-root records. Then set `TARGET_STUDY_SCHEMA_VERSION` and `TARGET_BINDING_SCHEMA_VERSION` in [`make_ledger_fixtures.py`](../make_ledger_fixtures.py) to the matching source constants, and update the `Binding schema` column above. Later changes to a record's layout on the same branch keep those numbers; regenerate the fixture each time.

The generator keeps the fixture independent of the generating host:

- `execution.inherit_env: none` uses the pinned `FIXTURE_ENVIRONMENT` in [`make_ledger_fixtures.py`](../make_ledger_fixtures.py): `PATH=/usr/bin:/bin`, `HOME=/home/phasesweep`, `USER=LOGNAME=phasesweep`, `LANG=C.UTF-8`, `TZ=UTC`, and `LC_ALL` unset. These values are stored in the ledger under the [trainer contract](../../../docs/config.md#trainer-contract). The trainer uses the shell's `printf` builtin.
- `execution.cwd: /` keeps the experiment fingerprints independent of the generating checkout and invocation directory.

A test that resumes the fixture and allocates trials calls `pin_fixture_environment(monkeypatch)` from [`ledger_fixtures.py`](../../ledger_fixtures.py) to match the recorded environment.

Generated identities, timestamps, paths and SCM metadata vary between regenerations; the pinned trainer environment and its checksum stay fixed.
