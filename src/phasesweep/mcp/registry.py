"""Load an operator-authored experiment catalog.

An invalid entry fails alone and is kept in :attr:`Registry.failures`, where it refuses
only the tools called for its own id.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from phasesweep.config.common import VisibleParamsPolicy, _validate_safe_name
from phasesweep.config.io import (
    ConfigError,
    describe_validation_error,
    load_experiment_bytes,
    load_yaml_mapping,
)
from phasesweep.config.models import Experiment, _metric_semantics_payload
from phasesweep.engine.errors import LaunchEnvironmentError
from phasesweep.engine.launch_environment import _require_launch_target
from phasesweep.engine.locking import (
    BUSY_PROBE_ERRORS,
    BUSY_PROBE_FAILED,
    probe_launch_locks,
    unwritable_launch_directory,
)
from phasesweep.engine.paths import _artifact_root_identity
from phasesweep.errors import PhaseSweepError, operator_step
from phasesweep.mcp.errors import (
    LAUNCH_LOCK_BUSY,
    CatalogAliasError,
    CatalogEntryInvalidError,
    CatalogError,
    RunStateUnknownError,
    StateDirChangedError,
    UnknownExperimentError,
)
from phasesweep.mcp.runs import (
    _MAX_RUN_ID_LENGTH,
    FRESH_STATE_DIR_STEP,
    DamagedStateError,
    RunStore,
    UnsupportedStateFormatError,
    ends_like_minted_run_id,
)
from phasesweep.runtime.files import (
    PlatformCapabilityError,
    UnsafeLockPathError,
    file_sha256,
    journal_file_path,
    require_supported_runtime,
)
from phasesweep.runtime.json import JsonObject, JsonValue
from phasesweep.runtime.reaper import (
    READABLE_PID_NAMESPACE_STEP,
    read_pid_namespace,
    read_proc_starttime,
)
from phasesweep.runtime.terminal import command_line
from phasesweep.tracking.records import MLFLOW_GENERATION_ID_MAX_LENGTH

_STATE_DIR_STEP = "set state_dir to a directory path this user can write, not a file"


def require_supported_mcp_host() -> None:
    """Require Linux or macOS process identity for autonomous MCP control.

    :raises CatalogError: If the host is unsupported, or cannot provide the
        kernel process start times and this process's own PID namespace
        used to prevent PID-reuse mistakes during cancellation and crash
        recovery.
    """
    try:
        require_supported_runtime()
    except PlatformCapabilityError as exc:
        raise CatalogError(str(exc), suggestion="run the MCP server on Linux or macOS") from exc
    if read_proc_starttime(os.getpid()) is None:
        raise CatalogError(
            "the phasesweep MCP server cannot read this process's start time",
            suggestion="allow native process identity reads for the MCP server process",
        )
    if read_pid_namespace() is None:
        raise CatalogError(
            "the phasesweep MCP server cannot read its own PID namespace",
            suggestion=READABLE_PID_NAMESPACE_STEP,
        )


class _CatalogModel(BaseModel):
    """Strict base for operator-authored catalog documents."""

    model_config = ConfigDict(extra="forbid")


class _Allow(_CatalogModel):
    """Opt-in per-experiment permissions; omitted ``allow`` keeps the entry read-only."""

    launch: bool = False
    cancel: bool = False
    from_phase: bool = False


class _Entry(_CatalogModel):
    """One catalog entry: an opaque id mapped to a local config path."""

    id: str
    config: Path
    cwd: Path | None = Field(
        default=None,
        description="Directory used as the detached runner working directory.",
    )
    description: str = Field(default="", max_length=500)
    allow: _Allow = Field(default_factory=_Allow)
    visible_params: VisibleParamsPolicy = Field(
        default="none",
        description=(
            "Sampled winner param values exposed to agents: 'none', 'all', or an allowlist."
        ),
    )

    @field_validator("id")
    @classmethod
    def _safe_id(cls, value: str) -> str:
        """Validate that the catalog id is safe for run ids and filenames.

        :param str value: Operator-authored catalog id.
        :return str: The validated id.
        :raises ValueError: If the id is not ``[A-Za-z0-9_-]+``, the run ids minted from it
            would be longer than a run id may be, or it ends like a minted run id.
        """
        limit = _MAX_RUN_ID_LENGTH - len(RunStore.new_run_id(""))
        if len(_validate_safe_name("catalog id", value)) > limit:
            raise ValueError(
                f"catalog id {value!r} has {len(value)} characters, but at most {limit} fit in "
                "the run ids minted from it; shorten the id"
            )
        if ends_like_minted_run_id(value):
            # Tools read a reference equal to a catalog id as that experiment's sweep on disk.
            raise ValueError(
                f"catalog id {value!r} ends in '-' and 32 hex digits, as the run ids minted "
                "for every entry do, so a tool could not tell it from a run id; rename it"
            )
        return value

    @field_validator("visible_params")
    @classmethod
    def _valid_visible_params(cls, value: VisibleParamsPolicy) -> VisibleParamsPolicy:
        """Validate and normalize a sampled-parameter visibility policy.

        :param VisibleParamsPolicy value: Policy string or parameter-name allowlist.
        :return VisibleParamsPolicy: A valid policy string or deduplicated, stripped allowlist.
        :raises ValueError: An allowlist contains a blank key.
        """
        if isinstance(value, str):
            return value
        normalized = [key.strip() for key in value]
        bad = [key for key in normalized if not key]
        if bad:
            raise ValueError("visible_params keys must be non-empty")
        return list(dict.fromkeys(normalized))


class _Catalog(_CatalogModel):
    """Top-level catalog file: a server state dir plus one or more entries."""

    state_dir: Path
    experiments: list[_Entry] = Field(min_length=1)


@dataclass(frozen=True)
class RegisteredExperiment:
    """A validated catalog entry.

    ``config_path`` is server-internal and is never returned to the agent.
    """

    id: str
    config_path: Path  # absolute, frozen at load
    cwd: Path  # absolute, frozen at load
    _config_source: Path
    _cwd_source: Path
    config_sha256: str
    experiment: Experiment
    artifact_root: str  # Resolved when checking for catalog aliases.
    journal: Path
    description: str
    allow_launch: bool
    allow_cancel: bool
    allow_from_phase: bool
    visible_params: VisibleParamsPolicy

    def paths_unchanged(self) -> bool:
        """Check the catalog's paths even when a link's new target has identical bytes.

        :return bool: Whether both paths still name the loaded locations.
        """
        return (
            self._config_source.resolve() == self.config_path
            and self._cwd_source.resolve() == self.cwd
        )

    def namespaces_unchanged(self) -> bool:
        """Check that this entry still addresses the tree and study checked for aliases.

        :return bool: False if either path moved or can no longer be resolved.
        """
        try:
            storage = self.experiment.resolved_storage
            return (
                _artifact_root_identity(self.experiment) == self.artifact_root
                and storage is not None
                and journal_file_path(storage) == self.journal
            )
        except (OSError, RuntimeError):
            return False

    @property
    def phase_names(self) -> list[str]:
        """Declared phase names, in order.

        :return list[str]: Phase names exactly as declared by the experiment config.
        """
        return [phase.name for phase in self.experiment.phases]

    @property
    def metric_payload(self) -> JsonObject:
        """Return the agent-visible optimization metric descriptor.

        :return JsonObject: Metric name, goal, and the extractor kind under ``objective_evidence``.
        """
        return _metric_semantics_payload(self.experiment.metric)

    @property
    def capabilities(self) -> dict[str, bool]:
        """Return the agent-visible catalog permissions for this experiment.

        ``from_phase`` is an option of a launch, so it is false whenever ``launch`` is.
        """
        return {
            "launch": self.allow_launch,
            "cancel": self.allow_cancel,
            "from_phase": self.allow_launch and self.allow_from_phase,
        }


def without_launch(capabilities: dict[str, bool]) -> dict[str, bool]:
    """Clear what a server that refuses every launch cannot offer.

    :param dict[str, bool] capabilities: An experiment's catalog permissions.
    :return dict[str, bool]: The same permissions with ``launch`` and its ``from_phase``
        option false; ``cancel`` stays, since it covers runs launched earlier.
    """
    return {**capabilities, "launch": False, "from_phase": False}


@contextmanager
def _catalog_path_errors(label: str) -> Iterator[None]:
    """Report filesystem access and pathlib home or symlink resolution errors to the operator.

    :param str label: Catalog field or entry whose paths are being loaded.
    :raises CatalogError: If a configured path cannot be resolved or accessed.
    :return Iterator[None]: Context for accessing catalog paths.
    """
    try:
        yield
    except (OSError, RuntimeError) as exc:
        raise CatalogError(
            f"cannot access paths for {label}: {exc}",
            suggestion="Correct the path or restore access for the account running PhaseSweep.",
        ) from exc


def _resolve_catalog_relative_path(base: Path, path: Path, *, label: str) -> Path:
    """Resolve an operator path relative to the catalog file when not absolute.

    :param Path base: Directory containing the catalog file.
    :param Path path: Operator-authored path from the catalog.
    :param str label: Field and, for entry paths, the owning entry id.
    :return Path: Absolute, resolved filesystem path.
    """
    with _catalog_path_errors(f"{label} ({path})"):
        return (base / path.expanduser()).resolve()


def _prepare_state_dir(base: Path, path: Path, *, check_runs: bool = False) -> Path:
    """Resolve, initialize and probe the run-store directories.

    :param Path base: Directory containing the catalog file.
    :param Path path: Operator-authored ``state_dir`` path.
    :param bool check_runs: Check for run records that prevent launches.
    :return Path: Absolute initialized state directory.
    :raises CatalogError: If the run store cannot create or secure its directories.
    """
    resolved = _resolve_catalog_relative_path(base, path, label="state_dir")
    try:
        store = RunStore(resolved)
        for directory in (resolved, resolved / "runs", resolved / "logs"):
            with tempfile.NamedTemporaryFile(dir=directory):
                pass
        if check_runs:
            with store.launch_lock() as acquired:
                if not acquired:
                    raise CatalogError(
                        LAUNCH_LOCK_BUSY,
                        suggestion="Run this check again after the launch or recovery finishes.",
                    )
                blocking = {
                    record
                    for record in store.launch_inventory()[1]
                    if record.run_id is None or not store.is_pre_spawn_orphan(record.run_id)
                }
            if blocking:
                raise CatalogError(str(RunStateUnknownError(blocking)))
    except UnsupportedStateFormatError as exc:
        raise CatalogError(
            f"state_dir is not usable: {exc}", suggestion=FRESH_STATE_DIR_STEP
        ) from exc
    except ValueError as exc:
        raise CatalogError(f"state_dir is not usable: {resolved}: {exc}") from exc
    except (UnsafeLockPathError, DamagedStateError) as exc:
        # These name their own path, and a damaged layout carries its restore step.
        raise CatalogError(
            f"state_dir is not usable: {exc}",
            suggestion=exc.remediation or _STATE_DIR_STEP,
        ) from exc
    except OSError as exc:
        raise CatalogError(
            f"state_dir is not usable: {resolved}: {exc}", suggestion=_STATE_DIR_STEP
        ) from exc
    return resolved


def _parse_catalog(catalog_path: Path) -> tuple[_Catalog, Path, str]:
    """Read and schema-validate a catalog document.

    :param Path catalog_path: Path to the operator-authored catalog YAML.
    :return tuple[_Catalog, Path, str]: Parsed catalog, its base directory for
        resolving relative entry paths, and the SHA-256 of the bytes parsed.
    :raises CatalogError: If the file cannot be read, is not a UTF-8 YAML mapping,
        or fails catalog schema validation.
    """
    try:
        data = catalog_path.read_bytes()
        raw = load_yaml_mapping(data.decode(), catalog_path)
    except (OSError, ValueError) as exc:
        raise CatalogError(f"cannot read catalog {catalog_path}: {exc}") from exc
    try:
        catalog = _Catalog.model_validate(raw)
    except ValidationError as exc:
        raise CatalogError(
            f"catalog {catalog_path}: {describe_validation_error(exc, hints=False)}"
        ) from exc
    return catalog, catalog_path.resolve().parent, hashlib.sha256(data).hexdigest()


def _load_entry(base: Path, entry: _Entry) -> RegisteredExperiment:
    """Validate one catalog entry with the exact rules server startup applies.

    :param Path base: Directory containing the catalog file.
    :param _Entry entry: Schema-validated catalog entry to load.
    :return RegisteredExperiment: Frozen entry with resolved paths and config hash.
    :raises CatalogError: If the config path or ``cwd`` does not exist, the
        config cannot be parsed, its storage is not persistent, or the ID would mint an
        MLflow generation ID too long to publish.
    """
    config_source = base / entry.config.expanduser()
    cfg_path = config_source.resolve()
    if not cfg_path.is_file():
        raise CatalogError(
            f"{entry.id!r}: config not found: {cfg_path}",
            suggestion=(
                "point the entry's config at an existing experiment YAML file; a relative path "
                "resolves against the catalog's directory"
            ),
        )
    cwd_source = base / entry.cwd.expanduser() if entry.cwd is not None else cfg_path.parent
    cwd = cwd_source.resolve()
    if not cwd.is_dir():
        raise CatalogError(
            f"{entry.id!r}: cwd is not an existing directory: {cwd}",
            suggestion="create that directory, or point the entry's cwd at an existing one",
        )
    invalid_config_fix = (
        f"correct the config until `{command_line('validate', str(cfg_path))}` passes"
    )
    try:
        config_bytes = cfg_path.read_bytes()
        config = load_experiment_bytes(config_bytes, source=cfg_path, config_dir=cfg_path.parent)
    except ValidationError as exc:
        detail = describe_validation_error(exc)
        raise CatalogError(
            f"{entry.id!r}: invalid config {cfg_path}: {detail}", suggestion=invalid_config_fix
        ) from exc
    except ValueError as exc:
        # A parse error already leads with the file it read, which this message names once.
        detail = str(exc).removeprefix(f"{cfg_path}: ")
        raise CatalogError(
            f"{entry.id!r}: invalid config {cfg_path}: {detail}", suggestion=invalid_config_fix
        ) from exc
    storage = config.resolved_storage
    if storage is None:
        raise CatalogError(
            f"{entry.id!r}: storage must be persistent",
            suggestion="set storage: auto (a ledger at <workdir>/<experiment>/study.journal)",
        )
    if config.mlflow is not None:
        limit = MLFLOW_GENERATION_ID_MAX_LENGTH - len(RunStore.new_run_id(""))
        if len(entry.id) > limit:
            raise CatalogError(
                f"{entry.id!r}: at most {limit} characters fit in catalog IDs for MLflow",
                suggestion=f"Shorten the catalog ID to {limit} characters or fewer.",
            )
    if config.execution.cwd is None:
        # Server fingerprints use the runner's effective trainer cwd.
        config = config.model_copy(
            update={"execution": config.execution.model_copy(update={"cwd": str(cwd)})}
        )
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    return RegisteredExperiment(
        id=entry.id,
        config_path=cfg_path,
        cwd=cwd,
        _config_source=config_source,
        _cwd_source=cwd_source,
        config_sha256=config_sha256,
        experiment=config,
        artifact_root=_artifact_root_identity(config),
        journal=journal_file_path(storage),
        description=entry.description,
        allow_launch=entry.allow.launch,
        allow_cancel=entry.allow.cancel,
        allow_from_phase=entry.allow.from_phase,
        visible_params=entry.visible_params,
    )


def _alias_refusal(other: str, entry_id: str, kind: str, namespace: str) -> CatalogAliasError:
    """Build the refusal for two catalog ids that resolve to one engine namespace.

    :param str other: Catalog id that already governs the namespace.
    :param str entry_id: Catalog id that resolves to the same one.
    :param str kind: What the namespace names, for example ``study``.
    :param str namespace: The shared namespace.
    :return CatalogAliasError: The refusal, for the caller to raise.
    """
    return CatalogAliasError(
        f"catalog ids {other!r} and {entry_id!r} resolve to the same {kind} namespace "
        f"({namespace})",
        suggestion=(
            "keep one catalog entry per experiment: remove one of these entries, or give its "
            "config its own experiment name"
        ),
    )


def _claim_catalog_entry_identity(
    loaded: RegisteredExperiment,
    namespace_owners: dict[str, str],
    storage_owners: dict[tuple[Path, str], str],
) -> None:
    """Claim one entry's engine namespaces, rejecting aliases across catalog ids.

    Neither namespace is claimed unless both are free, so a refused entry holds nothing.

    :param RegisteredExperiment loaded: Validated catalog entry to claim.
    :param dict[str, str] namespace_owners: Catalog ids keyed by output namespace.
    :param dict[tuple[Path, str], str] storage_owners: Catalog ids keyed by Optuna study namespace.
    :raises CatalogAliasError: If another catalog id already governs either namespace.
    """
    namespace = loaded.artifact_root
    other = namespace_owners.get(namespace)
    if other is not None:
        raise _alias_refusal(other, loaded.id, "experiment output", namespace)

    storage_key = (loaded.journal, loaded.experiment.experiment)
    other = storage_owners.get(storage_key)
    if other is not None:
        study = f"{loaded.experiment.experiment!r} on {loaded.journal}"
        raise _alias_refusal(other, loaded.id, "study", study)
    storage_owners[storage_key] = loaded.id
    namespace_owners[namespace] = loaded.id


@dataclass(frozen=True)
class CatalogCheckEntry:
    """Operator-facing validation verdict for one catalog entry.

    ``trainer_cwd`` is set only for an entry that loaded; ``actions`` is set for every entry.
    ``alias`` marks an entry refused for sharing another id's engine namespace.
    """

    experiment_id: str
    error: str | None = None
    suggestion: str | None = None
    actions: tuple[str, ...] = ()
    trainer_cwd: Path | None = None
    alias: bool = False

    @property
    def ok(self) -> bool:
        """Whether the entry passed the requested catalog checks.

        :return bool: True when the entry passed every validation rule.
        """
        return self.error is None


@dataclass(frozen=True)
class CatalogCheckReport:
    """Operator-facing validation verdicts for a whole catalog.

    ``state_dir_error`` and ``state_dir_suggestion`` are set when the state directory or its run
    records failed the probe, which runs whatever the entries' verdicts.
    """

    entries: tuple[CatalogCheckEntry, ...]
    state_dir_error: str | None = None
    state_dir_suggestion: str | None = None

    @property
    def ok(self) -> bool:
        """Whether the catalog, its state directory and its launch-enabled trainer paths passed.

        :return bool: True when every entry passed validation and the state directory is usable.
        """
        return self.state_dir_error is None and all(entry.ok for entry in self.entries)


def _load_catalog_entries(
    catalog: _Catalog,
    base: Path,
    *,
    check_trainers: bool = False,
) -> tuple[dict[str, RegisteredExperiment], tuple[CatalogCheckEntry, ...]]:
    """Load entries and collect individual verdicts.

    :param _Catalog catalog: Parsed catalog whose entries should be loaded.
    :param Path base: Catalog directory used to resolve relative paths.
    :param bool check_trainers: Check launch-enabled trainer paths for the operator's preflight.
    :return tuple: Loaded entries keyed by id and each entry's verdict in catalog order.
    """
    items: dict[str, RegisteredExperiment] = {}
    verdicts: list[CatalogCheckEntry] = []
    seen: set[str] = set()
    # Catalog IDs cannot share an engine namespace or storage identity.
    namespace_owners: dict[str, str] = {}
    storage_owners: dict[tuple[Path, str], str] = {}
    for entry in catalog.experiments:
        allow = entry.allow
        granted = (
            ("launch", allow.launch),
            ("cancel", allow.cancel),
            ("from_phase", allow.from_phase),
        )
        actions = tuple(action for action, allowed in granted if allowed)
        try:
            if entry.id in seen:
                raise CatalogError(
                    f"duplicate catalog id {entry.id!r}",
                    suggestion="give each catalog entry its own id",
                )
            seen.add(entry.id)
            with _catalog_path_errors(f"entry {entry.id!r} ({entry.config})"):
                registered = _load_entry(base, entry)
                trainer_cwd = registered.experiment.execution.resolved_cwd()
                if check_trainers and registered.allow_launch:
                    try:
                        _require_launch_target(registered.experiment)
                    except LaunchEnvironmentError as exc:
                        raise CatalogError(
                            f"{entry.id!r}: {exc}", suggestion=operator_step(exc)
                        ) from exc
                    # The same probe a dry run reports, since a launch would refuse on it.
                    try:
                        probe_launch_locks(registered.experiment)
                    except BUSY_PROBE_ERRORS as exc:
                        raise CatalogError(
                            f"{entry.id!r}: {BUSY_PROBE_FAILED % exc}",
                            suggestion=(
                                operator_step(exc) if isinstance(exc, PhaseSweepError) else None
                            ),
                        ) from exc
                    try:
                        unwritable = unwritable_launch_directory(registered.experiment)
                    except ConfigError as exc:
                        raise CatalogError(f"{entry.id!r}: {exc}") from exc
                    if unwritable is not None:
                        raise CatalogError(
                            f"{entry.id!r}: {unwritable}", suggestion=operator_step(unwritable)
                        )
                # Last, so a refused entry leaves its namespaces to a later valid one.
                _claim_catalog_entry_identity(registered, namespace_owners, storage_owners)
        except CatalogError as exc:
            verdicts.append(
                CatalogCheckEntry(
                    entry.id,
                    error=str(exc),
                    suggestion=exc.suggestion,
                    actions=actions,
                    alias=isinstance(exc, CatalogAliasError),
                )
            )
            continue

        items[entry.id] = registered
        verdicts.append(CatalogCheckEntry(entry.id, actions=actions, trainer_cwd=trainer_cwd))
    return items, tuple(verdicts)


def check_catalog(catalog_path: Path) -> CatalogCheckReport:
    """Validate all catalog entries, then provision and probe the state directory.

    The probe needs nothing from the entries, so it runs beside a failed entry and one check
    reports both, as server startup would meet them. It checks for unreadable or orphaned run
    records, not for a recorded run that still needs ``mcp recover-run``.

    :param Path catalog_path: Path to the operator-authored catalog YAML.
    :raises CatalogError: The host is unsupported or the catalog file cannot be read or validated.
    :return CatalogCheckReport: One verdict per catalog entry, in catalog order, and the state
        directory's failure, if any.
    """
    require_supported_mcp_host()
    catalog, base, _catalog_sha256 = _parse_catalog(catalog_path)
    _, verdicts = _load_catalog_entries(catalog, base, check_trainers=True)
    try:
        _prepare_state_dir(base, catalog.state_dir, check_runs=True)
    except CatalogError as exc:
        return CatalogCheckReport(verdicts, str(exc), exc.suggestion)
    return CatalogCheckReport(verdicts)


@dataclass(frozen=True, eq=False)
class Registry:
    """Loaded catalog, including failures retained for retry and cancellation."""

    state_dir: Path
    catalog_path: Path
    catalog_sha256: str
    _catalog_base: Path
    _state_dir_source: Path
    failures: tuple[CatalogCheckEntry, ...]
    _cancellable_failed_ids: frozenset[str]
    _items: dict[str, RegisteredExperiment]

    def __len__(self) -> int:
        """Count the registered experiments.

        :return int: Number of catalog entries.
        """
        return len(self._items)

    def __iter__(self) -> Iterator[RegisteredExperiment]:
        """Iterate the registered experiments in catalog order.

        :return Iterator[RegisteredExperiment]: Entries that loaded.
        """
        return iter(self._items.values())

    @classmethod
    def load(
        cls,
        catalog_path: Path,
        *,
        bound_state_dir: Path | None = None,
    ) -> Registry:
        """Load validated experiments with persistent local journal storage.

        A running server reloads an edited catalog by passing the state directory its
        run store already serves as ``bound_state_dir``. That directory is neither
        provisioned nor probed again, so a reload writes nothing.

        :param Path catalog_path: Path to the operator-authored catalog YAML.
        :param Path | None bound_state_dir: State directory a running server is bound
            to, or ``None`` at startup, which provisions the catalog's own.
        :return Registry: Validated catalog entries and any individual failures.
        :raises StateDirChangedError: If ``bound_state_dir`` is given and the catalog
            resolves ``state_dir`` to another directory.
        :raises CatalogError: If the host is not a supported Linux or macOS MCP host, the
            catalog cannot be parsed, or the state directory cannot be prepared.
        """
        require_supported_mcp_host()
        catalog, base, catalog_sha256 = _parse_catalog(catalog_path)
        if bound_state_dir is not None:
            state_dir = _resolve_catalog_relative_path(base, catalog.state_dir, label="state_dir")
            if state_dir != bound_state_dir:
                raise StateDirChangedError(
                    f"catalog {catalog_path} now resolves state_dir to {state_dir}, but this "
                    f"server keeps its runs in {bound_state_dir}; restart the MCP server to "
                    "serve the new state_dir"
                )
        items, verdicts = _load_catalog_entries(catalog, base)
        failures = tuple(verdict for verdict in verdicts if not verdict.ok)
        failed_ids = {failure.experiment_id for failure in failures}
        for experiment_id in failed_ids:
            # A repeated id fails its second entry; the id is then served by neither.
            items.pop(experiment_id, None)
        # The entry that loaded before its duplicate failed still counts, so its revocation holds.
        deny_cancel = {
            verdict.experiment_id for verdict in verdicts if "cancel" not in verdict.actions
        }
        if bound_state_dir is None:
            state_dir = _prepare_state_dir(base, catalog.state_dir)
        return cls(
            state_dir=state_dir,
            _items=items,
            catalog_path=catalog_path.absolute(),
            catalog_sha256=catalog_sha256,
            _catalog_base=base,
            _state_dir_source=base / catalog.state_dir.expanduser(),
            failures=failures,
            _cancellable_failed_ids=frozenset(failed_ids - deny_cancel),
        )

    def unchanged_on_disk(self) -> bool:
        """Whether catalog bytes, config bytes and the roots checked for aliases still match.

        A registry with failed entries is never unchanged, so a fix that changes no file,
        such as creating a missing ``cwd``, is still noticed.

        :return bool: True when every entry loaded and its digests and root still match.
        """
        if self.failures:
            return False
        try:
            if (
                self.catalog_path.resolve().parent != self._catalog_base
                or self._state_dir_source.resolve() != self.state_dir
                or file_sha256(self.catalog_path) != self.catalog_sha256
            ):
                return False
            return all(
                item.paths_unchanged()
                and file_sha256(item.config_path) == item.config_sha256
                and item.namespaces_unchanged()
                for item in self._items.values()
            )
        except (OSError, RuntimeError):
            return False

    def get(self, experiment_id: str) -> RegisteredExperiment:
        """Look up a registered experiment by id, or raise ``UnknownExperimentError``.

        :param str experiment_id: Agent-visible catalog id.
        :return RegisteredExperiment: Validated registry entry for the id.
        :raises CatalogEntryInvalidError: If the entry failed to load or its root or journal moved.
        :raises UnknownExperimentError: If no catalog entry has that id.
        """
        if any(failure.experiment_id == experiment_id for failure in self.failures):
            raise CatalogEntryInvalidError(experiment_id)
        try:
            entry = self._items[experiment_id]
        except KeyError:
            raise UnknownExperimentError(experiment_id) from None
        # A refused reload still serves the previous registry. Its permissions apply
        # only to the namespaces that passed the alias check.
        if not entry.namespaces_unchanged():
            raise CatalogEntryInvalidError(experiment_id)
        return entry

    @property
    def alias_failures(self) -> tuple[CatalogCheckEntry, ...]:
        """Return the failures that refuse the whole catalog: entries sharing another id's namespace.

        Catalog order decides which of two aliased ids fails, so a later edit can move the
        failure onto an entry with a live run; every launch waits for the operator's fix.

        :return tuple[CatalogCheckEntry, ...]: The alias failures, in catalog order.
        """
        return tuple(failure for failure in self.failures if failure.alias)

    def failed_entry_allows_cancel(self, experiment_id: str) -> bool:
        """Return whether every catalog entry with this failed id still declares ``allow.cancel``.

        The catalog file parsed, so a failed entry's ``allow`` block is known even though
        its experiment did not load. A repeated id fails only its later entries, and the
        entry that loaded first is counted with them.

        :param str experiment_id: Catalog id of an entry that failed to load.
        :return bool: Whether an entry with that id failed and every catalog entry with that
            id grants cancellation.
        """
        return experiment_id in self._cancellable_failed_ids

    def summaries(self, *, launch_refused: bool) -> list[JsonValue]:
        """Path-free catalog listing for ``list_experiments``.

        :param bool launch_refused: The server refuses every launch, so no entry offers one.
            An entry that failed to load is left out; the catalog status names it.
        :return list[JsonValue]: Agent-visible summary objects without paths, commands,
            storage URLs, or env values.
        """
        return [
            {
                "id": item.id,
                "description": item.description,
                "phases": list(item.phase_names),
                "metric": item.metric_payload,
                "capabilities": dict(
                    without_launch(item.capabilities) if launch_refused else item.capabilities
                ),
            }
            for item in self._items.values()
        ]
