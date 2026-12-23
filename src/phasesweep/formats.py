"""Every persisted-format version, in one place; a reader refuses any other number.

It imports nothing from PhaseSweep, so any module can import it without a cycle.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

# Optuna ledger: study and trial attrs, guarded by STUDY_SCHEMA_VERSION.
STUDY_SCHEMA_VERSION = 31
PHASE_IDENTITY_SCHEMA_VERSION = 5
# Increment the schema versions when their fingerprint payloads change. The execution identity
# holds the trainer cwd and whether inherit_env is all, never the listed or pass-through names.
FINGERPRINT_SCHEMA_VERSION = 15
TRIAL_OUTCOME_SCHEMA_VERSION = 4
# The phase abort record a trial outcome carries when it tripped an abort policy.
ABORT_RECORD_SCHEMA_VERSION = 1
PHASE_RECOVERY_SCHEMA_VERSION = 2
PHASE_DECISION_SCHEMA_VERSION = 4
TRAINER_INPUT_SCHEMA_VERSION = 1
ALLOCATION_CONTEXT_SCHEMA_VERSION = 2
# Objective-evidence provenance, a trial attr copied into each winner record.
EVIDENCE_PROVENANCE_SCHEMA_VERSION = 10
# Log-regex evaluation revision, hashed into provenance. Revision 4 matches with UTF-8 replacement.
LOG_REGEX_EVALUATION_REVISION = 4
# The compiled MLflow query a provenance capture records and its verification re-checks.
MLFLOW_QUERY_REVISION = 1

# Artifact root: generations, winners and trial records, guarded by
# ARTIFACT_ROOT_BINDING_SCHEMA_VERSION.
ARTIFACT_ROOT_BINDING_SCHEMA_VERSION = 39
GENERATION_SUMMARY_SCHEMA_VERSION = 11
PUBLICATION_POINTER_SCHEMA_VERSION = 2
# The record includes the generation ID source and any MCP launch visibility policy.
REPRODUCIBILITY_SCHEMA_VERSION = 6
EXPERIMENT_FINGERPRINT_SCHEMA_VERSION = 12
# The code_revision check lists the distinct code states the ranked trials recorded at launch,
# and the tie check the widest difference between ranked runs of one configuration.
CONFOUND_SCHEMA_VERSION = 9
EVIDENCE_BASELINE_SCHEMA_VERSION = 9
# Retained evidence is indexed by configured path and named by its recorded file digest.
RETAINED_EVIDENCE_SCHEMA_VERSION = 2
ATTEMPT_REGISTRY_SCHEMA_VERSION = 7
TRACKING_RECEIPT_SCHEMA_VERSION = 1
# The MLflow address and experiment ID the tree's runs were last found at.
SOURCE_SCHEMA_VERSION = 3
# MLflow tracking records: run identities and bindings, pending creations, inherited runs
# and delivery records. Identities and bindings are also copied into evidence provenance.
MlflowRecordSchemaVersion: TypeAlias = Literal[3]
MLFLOW_RECORD_SCHEMA_VERSION: MlflowRecordSchemaVersion = 3

# Runtime records in each attempt directory under the artifact root, guarded by
# ARTIFACT_ROOT_BINDING_SCHEMA_VERSION. The guardian runs without the package, so the
# controller passes it the lifecycle version on its command line.
PROCESS_IDENTITY_SCHEMA_VERSION = 4
ATTEMPT_LIFECYCLE_SCHEMA_VERSION = 4

# MCP state directory, guarded by MCP_STATE_FORMAT_VERSION.
MCP_STATE_FORMAT_VERSION = 20
CLEANUP_UNCERTAINTY_SCHEMA_VERSION = 1
ResultSnapshotSchemaVersion: TypeAlias = Literal[12]
RESULT_SNAPSHOT_SCHEMA_VERSION: ResultSnapshotSchemaVersion = 12

# The objective result envelope a trainer writes with phasesweep.report_objective, its
# layout documented in docs/config.md. It is a public trainer-facing contract, so it
# changes only with that contract, never by the once-per-branch stamp rule above.
OBJECTIVE_ENVELOPE_SCHEMA_VERSION = 1
