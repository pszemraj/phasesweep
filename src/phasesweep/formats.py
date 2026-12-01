"""Every persisted-format version, in one place.

Each record PhaseSweep writes carries one of these numbers, and a reader refuses any other.
A branch that changes a record's layout moves that record's number and the front-door stamp
of the place it lives in to one above ``main``'s, once per branch, so reviewing a branch's
format changes is a diff of this file. The module imports nothing from PhaseSweep, so any
module can import it without a cycle.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

# Optuna ledger: study and trial attrs, guarded by STUDY_SCHEMA_VERSION.
STUDY_SCHEMA_VERSION = 28
PHASE_IDENTITY_SCHEMA_VERSION = 4
# Increment the schema versions when their fingerprint payloads change.
FINGERPRINT_SCHEMA_VERSION = 14
TRIAL_OUTCOME_SCHEMA_VERSION = 4
# The phase abort record a trial outcome carries when it tripped an abort policy.
ABORT_RECORD_SCHEMA_VERSION = 1
PHASE_RECOVERY_SCHEMA_VERSION = 1
PHASE_DECISION_SCHEMA_VERSION = 3
TRAINER_INPUT_SCHEMA_VERSION = 1
ALLOCATION_CONTEXT_SCHEMA_VERSION = 1
# Objective-evidence provenance, a trial attr copied into each winner record.
EVIDENCE_PROVENANCE_SCHEMA_VERSION = 10
# Log-regex evaluation revision, hashed into the extractor fingerprint the provenance records.
LOG_REGEX_EVALUATION_REVISION = 3
# The compiled MLflow query a provenance capture records and its verification re-checks.
MLFLOW_QUERY_REVISION = 1

# Artifact root: generations, winners and trial records, guarded by
# ARTIFACT_ROOT_BINDING_SCHEMA_VERSION.
ARTIFACT_ROOT_BINDING_SCHEMA_VERSION = 36
GENERATION_SUMMARY_SCHEMA_VERSION = 10
PUBLICATION_POINTER_SCHEMA_VERSION = 2
# generation_id_source records whether the caller supplied the generation ID or the engine minted it.
REPRODUCIBILITY_SCHEMA_VERSION = 5
EXPERIMENT_FINGERPRINT_SCHEMA_VERSION = 11
CONFOUND_SCHEMA_VERSION = 7
EVIDENCE_BASELINE_SCHEMA_VERSION = 9
# Retained evidence is indexed by configured path and named by its recorded file digest.
RETAINED_EVIDENCE_SCHEMA_VERSION = 1
ATTEMPT_REGISTRY_SCHEMA_VERSION = 6
TRACKING_RECEIPT_SCHEMA_VERSION = 1
SOURCE_SCHEMA_VERSION = 2
# MLflow tracking records: run identities and bindings, pending creations, inherited runs
# and delivery records. Identities and bindings are also copied into evidence provenance.
MlflowRecordSchemaVersion: TypeAlias = Literal[1]
MLFLOW_RECORD_SCHEMA_VERSION: MlflowRecordSchemaVersion = 1

# Runtime records in each attempt directory under the artifact root, guarded by
# ARTIFACT_ROOT_BINDING_SCHEMA_VERSION. The guardian runs without the package, so the
# controller passes it the lifecycle version on its command line.
PROCESS_IDENTITY_SCHEMA_VERSION = 4
ATTEMPT_LIFECYCLE_SCHEMA_VERSION = 4

# MCP state directory, guarded by MCP_STATE_FORMAT_VERSION.
MCP_STATE_FORMAT_VERSION = 17
CLEANUP_UNCERTAINTY_SCHEMA_VERSION = 1
ResultSnapshotSchemaVersion: TypeAlias = Literal[9]
RESULT_SNAPSHOT_SCHEMA_VERSION: ResultSnapshotSchemaVersion = 9

# The objective result envelope a trainer writes with phasesweep.report_objective, its
# layout documented in docs/config.md. It is a public trainer-facing contract, so it
# changes only with that contract, never by the once-per-branch stamp rule above.
OBJECTIVE_ENVELOPE_SCHEMA_VERSION = 1
