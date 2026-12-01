"""Lease CUDA or MPS devices and prevent double-booking through host lock files.

Numeric indices and GPU UUID spellings bind to one canonical GPU UUID.
Single-job CPU work needs no pool; parallel CPU work requires an explicit opt-in.
MIG tokens lock individual instances and do not exclude their parent GPU.

Locks coordinate orchestrators using the same directory. The default is per-user;
cross-user coordination requires a shared ``PHASESWEEP_LOCK_DIR``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import re
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Generator, Iterable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from phasesweep.config.models import GpuPolicy, Phase
from phasesweep.errors import GpuConfigurationError
from phasesweep.runtime.files import lock_dir, try_lock_file, unlock_file
from phasesweep.runtime.shutdown import (
    register_shutdown_waker,
    servicing_shutdown_signal,
    signal_name,
)
from phasesweep.runtime.terminal import REPORT_LOGGER, ReportText, plural

log = logging.getLogger("phasesweep.runtime.gpu")
# A wait on another process's lock can last as long as that process runs, so it is a
# report line the console shows; a wait on this run's own slots is routine queueing.
report = logging.getLogger(REPORT_LOGGER)
_HOST_LOCK_WAIT = ReportText("Waiting for a GPU: another process holds its lock.")

_SAFE_LOCK_TOKEN = re.compile(r"[^A-Za-z0-9_.-]+")
_MIG_UUID_INVENTORY = re.compile(r"\(UUID:\s*(MIG-[^)]+)\)", re.IGNORECASE)
_GPU_HOST_ACCESS_HINT = "In a sandboxed shell, rerun this from a host shell with GPU access."
_NVIDIA_SMI_BLIND = (
    "nvidia-smi could not enumerate GPUs, but /proc/driver/nvidia/gpus reports hardware"
)


class GpuLeaseTimeoutError(TimeoutError):
    """Raised only when a GPU lease wait exhausts its wallclock deadline."""


class GpuLeaseCancelledError(RuntimeError):
    """Raised when the owning phase cancels queued GPU lease waits, or a shutdown is being serviced."""


@dataclass(frozen=True)
class GpuDevice:
    """A CUDA visibility token or discovered MPS device with a safe lock stem.

    ``visible_token`` is what a CUDA trainer sees in ``CUDA_VISIBLE_DEVICES``;
    the discovered ``mps`` token leases the device without changing visibility.
    GPU/MIG prefixes are replaced with the inventory's canonical spelling;
    numeric indices keep the operator's ordinal.
    ``lock_token`` is the canonical physical-device identity the host lock keys
    on — normally the GPU UUID resolved from a numeric index at pool
    construction. It defaults to the visible token, while pool construction
    resolves every UUID spelling to the inventory's canonical identity.
    """

    visible_token: str
    lock_token: str | None = None

    @property
    def lock_identity(self) -> str:
        """Return the canonical device identity this device's host lock keys on."""
        return self.lock_token or self.visible_token

    @property
    def lock_name(self) -> str:
        """Return a stable, path-safe lock identifier for this device's physical GPU.

        Derived from :attr:`lock_identity`, never from the visible token, so a
        numeric index and the GPU UUID naming the same card share one lock file.
        """
        identity = self.lock_identity
        if identity.isdigit() or identity == "mps":
            return identity
        normalized = _SAFE_LOCK_TOKEN.sub("_", identity).strip("_") or "device"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        return f"{normalized[:48]}_{digest}"


@dataclass(frozen=True)
class GpuAssignment:
    """Trainer visibility plus descriptors transferred to its trusted guardian."""

    visible_devices: str | None
    lease_fds: tuple[int, ...]


@dataclass
class _GpuAcquisition:
    """One local GPU assignment plus the host locks that back it."""

    devices: list[GpuDevice]
    leases: list[IO[str]]
    visible_devices: str | None


def _gpu_lock_path(device: GpuDevice) -> Path:
    """Return the host-wide lock file for a CUDA or MPS device token.

    :param GpuDevice device: Canonical CUDA or MPS device identity.
    :return Path: Host-wide lock file path for ``device``.
    """
    return lock_dir() / f"gpu_{device.lock_name}.lock"


def _try_host_gpu_lease(device: GpuDevice) -> IO[str] | None:
    """Try to acquire the per-GPU host lock without blocking.

    :param GpuDevice device: CUDA device token to lease.
    :return IO[str] | None: Acquired lock handle, or ``None`` if already locked.
    """
    handle = try_lock_file(_gpu_lock_path(device))
    if handle is None:
        return None
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n")
        handle.flush()
    except BaseException:
        # The flock is already held; failing to stamp the pid must not leak a
        # locked handle that would exclude every other run from this GPU.
        unlock_file(handle)
        raise
    return handle


def _release_host_gpu_lease(lease: IO[str] | None) -> None:
    """Close this process's lease copy without unlocking guardian copies.

    ``flock(LOCK_UN)`` operates on the shared open-file description and would
    release the supervisor guardian's inherited lock too. The lock stays held
    until the last descriptor closes.
    """
    if lease is None:
        return
    with suppress(OSError):
        lease.close()


def _nvidia_smi(*args: str) -> str | None:
    """Run ``nvidia-smi`` with ``args`` and return its output when it succeeds.

    :param str args: Arguments passed to ``nvidia-smi``.
    :return str | None: Standard output on exit code 0; ``None`` when the binary is missing
        or not runnable, exits nonzero, or does not finish within 5 seconds.
    """
    # nvidia-smi is the inventory the refusals and docs name; NVML through ctypes would be
    # more code than these two probes.
    try:
        out = subprocess.run(
            ["nvidia-smi", *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _detect_gpu_inventory() -> tuple[list[int], dict[str, str]]:
    """Probe ``nvidia-smi`` once for visible indices and usable device UUIDs.

    :return tuple[list[int], dict[str, str]]: Numeric indices plus the subset mapped to a
        ``GPU-...`` or ``MIG-...`` identity, keyed by index. Both are empty when there is no
        usable ``nvidia-smi``: the binary is missing or not runnable, it exits nonzero, or it
        times out. Callers turn an empty inventory into their own refusal.
    """
    stdout = _nvidia_smi("--query-gpu=index,uuid", "--format=csv,noheader")
    if stdout is None:
        return [], {}
    ids: list[int] = []
    uuid_map: dict[str, str] = {}
    for line in stdout.strip().splitlines():
        index, _, uuid = line.partition(",")
        index, uuid = index.strip(), uuid.strip()
        if index.isdigit():
            ids.append(int(index))
        # Ignore driver placeholders; only GPU-/MIG- identities can bind lock tokens.
        if index.isdigit() and uuid.startswith(("GPU-", "MIG-")):
            uuid_map[index] = uuid
    return ids, uuid_map


def _detect_mig_uuid_set() -> set[str]:
    """Return MIG instance UUIDs reported by ``nvidia-smi -L``.

    :return set[str]: Canonical ``MIG-...`` identities, empty when the probe
        is unavailable or reports none.
    """
    stdout = _nvidia_smi("-L")
    if stdout is None:
        return set()
    return {match.group(1) for match in _MIG_UUID_INVENTORY.finditer(stdout)}


def _nvidia_driver_reports_gpus() -> bool:
    """Return whether the NVIDIA kernel driver lists any GPUs on this host.

    Distinguishes a genuinely CPU-only host from a GPU host whose
    ``nvidia-smi`` probe failed (missing from a minimal PATH, wedged, or
    timing out): ``/proc/driver/nvidia/gpus`` holds one directory per card
    the kernel driver knows about, independent of userspace tooling.

    :return bool: ``True`` when the driver procfs lists at least one GPU.
    """
    try:
        return any(Path("/proc/driver/nvidia/gpus").iterdir())
    except OSError:
        return False


def _validate_device_token_shapes(devices: list[GpuDevice]) -> None:
    """Reject device tokens that cannot syntactically name a CUDA device.

    :param list[GpuDevice] devices: Devices built from configured or ambient tokens.
    :raises GpuConfigurationError: A token is neither numeric nor ``GPU-``/``MIG-`` shaped.
    """
    for device in devices:
        token = device.visible_token
        if token.isdigit() or token[:4].upper() in ("GPU-", "MIG-"):
            continue
        raise GpuConfigurationError(
            f"CUDA device token {token!r} is not a numeric index, GPU- UUID or MIG- instance ID.",
            remediation="Fix gpu_ids, gpu_devices or CUDA_VISIBLE_DEVICES.",
        )


def _inventory_unusable(
    source: str, kind: str, tokens: list[str], settings: str
) -> GpuConfigurationError:
    """Build the refusal for configured tokens that no usable ``nvidia-smi`` inventory can validate.

    :param str source: The probe that reported nothing, such as ``nvidia-smi``.
    :param str kind: The inventory the tokens need, such as ``MIG`` or ``GPU UUID``.
    :param list[str] tokens: The configured tokens that cannot be validated.
    :param str settings: The settings that can carry these tokens, as ``a/b/c``.
    :return GpuConfigurationError: The refusal to raise.
    """
    return GpuConfigurationError(
        f"{source} reported no usable {kind} inventory to validate {tokens}.",
        remediation=f"Fix nvidia-smi or the configured {settings} value. {_GPU_HOST_ACCESS_HINT}",
    )


def _match_inventory_token(token: str, inventory: Iterable[str], kind: str) -> str:
    """Resolve a ``GPU-`` or ``MIG-`` token to the one inventory identity it prefixes.

    :param str token: Configured token, possibly an unambiguous prefix of an identity.
    :param Iterable[str] inventory: Canonical identities ``nvidia-smi`` reported.
    :param str kind: ``GPU UUID`` or ``MIG``, as the refusal names it.
    :raises GpuConfigurationError: The token matches no identity or several.
    :return str: The canonical identity.
    """
    matches = [uuid for uuid in inventory if uuid.lower().startswith(token.lower())]
    if len(matches) != 1:
        detail = "matches multiple devices" if matches else "matches no device"
        raise GpuConfigurationError(
            f"Configured CUDA {kind} token {token!r} {detail} in the nvidia-smi inventory.",
            remediation="Fix gpu_devices or CUDA_VISIBLE_DEVICES.",
        )
    return matches[0]


def _no_gpus_parallel(n_jobs: int, *, host: str = "") -> GpuConfigurationError:
    """Build the refusal for a parallel phase on a host where no GPU was detected.

    Explicit ``gpu_ids`` or ``gpu_devices`` resolve through the same inventory, so they cannot
    cure an empty one; only the opt-in admits the parallel CPU-only sweep.

    :param int n_jobs: The phase's parallel trial count.
    :param str host: Optional host qualifier appended to the fact, such as `` on this Intel Mac``.
    :return GpuConfigurationError: The refusal to raise.
    """
    return GpuConfigurationError(
        f"n_jobs={n_jobs} but no GPUs detected{host}.",
        remediation="Set allow_no_gpu_isolation: true for a CPU-only parallel sweep.",
    )


def _bind_lock_identities(
    devices: list[GpuDevice],
    *,
    uuid_map: dict[str, str] | None = None,
    mig_uuids: set[str] | None = None,
) -> list[GpuDevice]:
    """Bind CUDA tokens to canonical GPU or MIG lock identities.

    Indices and unique UUID prefixes resolve through the NVIDIA inventory. Missing or
    unreadable identities are refused. Preserve aliases and order so whole-node
    validation can detect a declared world size larger than the physical device set.

    :param list[GpuDevice] devices: Devices built from configured, ambient, or
        detected tokens.
    :param dict[str, str] | None uuid_map: Already-probed index-to-UUID map,
        when available.
    :param set[str] | None mig_uuids: Already-probed MIG instance identities,
        when available.
    :raises GpuConfigurationError: A token is neither a numeric index nor a
            ``GPU-``/``MIG-`` identity (see :func:`_validate_device_token_shapes`),
            ``nvidia-smi`` cannot validate an opaque token, or a configured
            numeric/UUID identity is absent from the readable inventory.
    :return list[GpuDevice]: The same devices, in order, with ``lock_token``
        set to its canonical GPU or MIG identity. A token that cannot be resolved
        raises instead, so no device is dropped.
    """
    _validate_device_token_shapes(devices)
    numeric = [device for device in devices if device.visible_token.isdigit()]
    gpu_tokens = [device for device in devices if device.visible_token[:4].upper() == "GPU-"]
    mig_tokens = [device for device in devices if device.visible_token[:4].upper() == "MIG-"]

    if uuid_map is None and (numeric or gpu_tokens):
        uuid_map = _detect_gpu_inventory()[1]
    uuid_map = uuid_map or {}
    if mig_uuids is None and mig_tokens:
        mig_uuids = _detect_mig_uuid_set()
    mig_uuids = mig_uuids or set()
    if mig_tokens and not mig_uuids:
        raise _inventory_unusable(
            "nvidia-smi -L",
            "MIG",
            [device.visible_token for device in mig_tokens],
            "gpu_devices/CUDA_VISIBLE_DEVICES",
        )
    if not uuid_map:
        if gpu_tokens:
            raise _inventory_unusable(
                "nvidia-smi",
                "GPU UUID",
                [device.visible_token for device in gpu_tokens],
                "gpu_devices/CUDA_VISIBLE_DEVICES",
            )
        if numeric:
            raise _inventory_unusable(
                "nvidia-smi",
                "index-to-UUID",
                [device.visible_token for device in numeric],
                "gpu_ids/gpu_devices/CUDA_VISIBLE_DEVICES",
            )

    resolved: list[GpuDevice] = []
    for device in devices:
        token = device.visible_token
        if token[:4].upper() == "GPU-":
            identity = _match_inventory_token(token, uuid_map.values(), "GPU UUID")
            resolved.append(GpuDevice(visible_token=identity, lock_token=identity))
            continue
        if token[:4].upper() == "MIG-":
            identity = _match_inventory_token(token, mig_uuids, "MIG")
            resolved.append(GpuDevice(visible_token=identity, lock_token=identity))
            continue
        uuid = uuid_map.get(token)
        if uuid is None:
            raise GpuConfigurationError(
                f"Configured CUDA device index {token} is not in the nvidia-smi inventory "
                f"(resolvable indices: {sorted(uuid_map, key=int)}).",
                remediation="Fix gpu_ids, gpu_devices or CUDA_VISIBLE_DEVICES.",
            )
        resolved.append(GpuDevice(visible_token=token, lock_token=uuid))
    return resolved


def _dedupe_by_lock_identity(devices: list[GpuDevice]) -> list[GpuDevice]:
    """Drop devices that resolve to a physical GPU an earlier device already claims.

    :param list[GpuDevice] devices: Devices with lock identities already resolved.
    :return list[GpuDevice]: First device per lock identity, in the original order.
    """
    unique: list[GpuDevice] = []
    seen: dict[str, str] = {}
    for device in devices:
        first = seen.get(device.lock_identity)
        if first is not None:
            log.warning(
                "CUDA device token %r names the same physical GPU as %r; leasing it once.",
                device.visible_token,
                first,
            )
            continue
        seen[device.lock_identity] = device.visible_token
        unique.append(device)
    return unique


def _require_distinct_whole_node_devices(requested: list[str], bound: list[GpuDevice]) -> None:
    """Refuse whole-node tokens that name fewer devices than the declared world size.

    Exact repeats, empty tokens and shared bound identities count as collapses.
    Single-per-trial pool deduplication is handled separately.

    :param list[str] requested: Stripped device tokens exactly as configured,
        before normalization dropped anything.
    :param list[GpuDevice] bound: Normalized devices with lock identities bound
        but not yet deduplicated.
    :raises GpuConfigurationError: The configured tokens name fewer distinct physical
        GPUs than the declared world size.
    """
    mig_devices = [device for device in bound if device.lock_identity[:4].upper() == "MIG-"]
    if mig_devices and len(bound) > 1:
        raise GpuConfigurationError(
            "gpu_policy='whole_node' cannot declare a multi-device world containing MIG tokens.",
            remediation="Configure exactly one MIG token, or use full-GPU tokens.",
        )

    aliases: list[str] = []
    first_by_identity: dict[str, str] = {}
    for device in bound:
        first = first_by_identity.get(device.lock_identity)
        if first is None:
            first_by_identity[device.lock_identity] = device.visible_token
            continue
        aliases.append(
            f"{device.visible_token!r} names the same physical GPU as {first!r} "
            f"(identity {device.lock_identity!r})"
        )
    repeats = sorted({token for token in requested if requested.count(token) > 1})
    effective = len(first_by_identity)
    if effective == len(requested):
        return
    detail = "; ".join(aliases + ([f"token(s) {repeats} appear more than once"] if repeats else []))
    raise GpuConfigurationError(
        f"gpu_policy='whole_node' declares {plural(len(requested), 'CUDA device token')} "
        f"({requested}) that resolve to {plural(effective, 'distinct physical GPU')}: "
        f"{detail or 'an empty token was dropped'}.",
        remediation="List one distinct GPU per world-size slot.",
    )


class GpuPool:
    """Lease CUDA or MPS device assignments and host locks across threads.

    :meth:`acquire` yields a :class:`GpuAssignment` with visibility and lease FDs,
    including an inactive assignment when no device is leased.
    """

    def __init__(
        self,
        devices: list[GpuDevice],
        *,
        whole_node: bool = False,
        pinned_visible_devices: str | None = None,
    ) -> None:
        """Build a pool from a fixed list of CUDA or MPS device tokens.

        :param list[GpuDevice] devices: Tokens to manage; empty means no GPU leases.
            Prefer :meth:`create` for discovery and policy handling.
        :param bool whole_node: Lease all devices as one comma-joined assignment.
        :param str | None pinned_visible_devices: Visibility for an inactive pool,
            including a CUDA-disable sentinel that must reach the trainer.
        """
        self._devices = devices
        self._whole_node = whole_node
        self._whole_node_in_use = False
        self._available: list[GpuDevice] = []
        self._condition = threading.Condition()
        self._cancelled = threading.Event()
        self._pinned_visible_devices = pinned_visible_devices

        if devices:
            self._available = list(devices)
        _live_pools.add(self)

    @classmethod
    def for_phase(cls, phase: Phase, *, cuda_visible_devices: str | None = None) -> GpuPool:
        """Resolve a phase's GPU inventory without acquiring host leases.

        :param Phase phase: Phase supplying isolation policy and requested devices.
        :param str | None cuda_visible_devices: Configured visibility, or None for ambient.
        :return GpuPool: Pool ready for acquisition, after inventory checks and diagnostics.
        :raises GpuConfigurationError: The phase's isolation policy cannot be honored.
        """
        return cls.create(
            n_jobs=phase.n_jobs,
            explicit_ids=phase.gpu_ids,
            explicit_devices=phase.gpu_devices,
            allow_no_gpu=phase.allow_no_gpu_isolation,
            policy=phase.gpu_policy,
            cuda_visible_devices=cuda_visible_devices,
        )

    @classmethod
    def create(
        cls,
        n_jobs: int,
        explicit_ids: list[int] | None = None,
        explicit_devices: list[str] | None = None,
        allow_no_gpu: bool = False,
        policy: GpuPolicy = "single_per_trial",
        cuda_visible_devices: str | None = None,
    ) -> GpuPool:
        """Build a pool, applying phasesweep's GPU isolation policy.

        :param int n_jobs: Number of parallel trials.
        :param list[int] | None explicit_ids: GPU indices, or None for autodetection,
            including single-job runs. Mutually exclusive with ``explicit_devices``.
        :param list[str] | None explicit_devices: Numeric, GPU UUID, or MIG instance tokens
            on Linux. macOS discovers its pool and refuses explicit device lists.
        :param bool allow_no_gpu: Allow unresolved inventory or auto-detected parallel
            CPU-only work. An explicit CUDA-disable value needs no opt-in.
        :param GpuPolicy policy: ``single_per_trial`` leases one token; ``whole_node``
            leases all tokens together; ``none`` disables isolation and GPU locks.
        :param str | None cuda_visible_devices: Configured visibility override;
            None uses the ambient value.
        :raises GpuConfigurationError: Parallel work has no GPUs without opt-in;
            hardware inventory cannot be read without opt-in; tokens cannot resolve
            to physical identities; or whole-node tokens collapse to fewer devices.
        :return GpuPool: Configured pool; inactive acquisitions retain disable sentinels.
        """
        if policy == "none":
            log.info("GPU isolation disabled by gpu_policy='none'.")
            return cls(devices=[])

        if sys.platform == "darwin":
            if explicit_ids is not None or explicit_devices is not None:
                raise GpuConfigurationError(
                    "gpu_ids and gpu_devices are unavailable on macOS.",
                    remediation="Remove gpu_ids and gpu_devices from the phase.",
                )
            if platform.machine().lower() in {"arm64", "aarch64"}:
                devices = [GpuDevice("mps")]
                _log_pool_size(n_jobs, ["mps"], "discovered")
                return cls(devices=devices, whole_node=policy == "whole_node")
            if n_jobs <= 1 or allow_no_gpu:
                log.info("No GPUs detected on this Intel Mac; phase will run without GPU leases.")
                return cls(devices=[])
            raise _no_gpus_parallel(n_jobs, host=" on this Intel Mac")

        # Explicit configuration always wins, even at n_jobs==1.
        explicit = explicit_ids if explicit_ids is not None else explicit_devices
        if explicit is not None:
            bound = _bind_lock_identities(_normalize_devices(explicit))
            if policy == "whole_node":
                # Only the probed inventory exposes physical aliases. Reject a smaller world
                # than the declared whole-node device count.
                _require_distinct_whole_node_devices(
                    [str(token).strip() for token in explicit], bound
                )
            devices = _dedupe_by_lock_identity(bound)
            _log_pool_size(n_jobs, [device.visible_token for device in devices], "configured")
            return cls(devices=devices, whole_node=policy == "whole_node")

        ambient_cvd = cuda_visible_devices is None and "CUDA_VISIBLE_DEVICES" in os.environ
        user_cvd = (
            cuda_visible_devices
            if cuda_visible_devices is not None
            else os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        detected_uuid_map: dict[str, str] | None = None
        ambient_inventory_failure = False
        if user_cvd is not None:
            try:
                devices = _devices_from_cuda_visible_devices(user_cvd)
            except GpuConfigurationError:
                if not ambient_cvd:
                    raise
                _warn_ambient_cvd_unusable(
                    user_cvd, "mixes the '-1' disable sentinel with device tokens"
                )
                devices = []
                user_cvd = ""
        else:
            detected_ids, detected_uuid_map = _detect_gpu_inventory()
            devices = _normalize_devices(detected_ids)
        if user_cvd is not None and not devices and not _is_cuda_disable_value(user_cvd):
            if not ambient_cvd:
                raise GpuConfigurationError(
                    f"Configured CUDA_VISIBLE_DEVICES value {user_cvd!r} is not the empty "
                    "string, '-1', or a comma-separated device list."
                )
            _warn_ambient_cvd_unusable(
                user_cvd, "does not name a device or a supported disable sentinel"
            )
            user_cvd = ""
        if devices:
            inventory_dependent_tokens = all(
                device.visible_token.isdigit()
                or device.visible_token[:4].upper() in {"GPU-", "MIG-"}
                for device in devices
            )
            try:
                devices = _dedupe_by_lock_identity(
                    _bind_lock_identities(devices, uuid_map=detected_uuid_map)
                )
            except GpuConfigurationError:
                if not ambient_cvd:
                    raise
                ambient_inventory_failure = inventory_dependent_tokens
                if not ambient_inventory_failure:
                    _warn_ambient_cvd_unusable(
                        user_cvd,
                        "cannot be resolved against the local GPU inventory",
                        exc_info=True,
                    )
                devices = []
                user_cvd = ""
        if not devices:
            # A configured or ambient sentinel ("" / "-1") is a decision, not
            # an absence: pin it so trial environments actually receive the
            # disable even when a narrowed inherit_env drops the ambient value.
            pinned = user_cvd.strip() if user_cvd is not None else None
            if (pinned is None or ambient_inventory_failure) and _nvidia_driver_reports_gpus():
                if not allow_no_gpu:
                    raise GpuConfigurationError(
                        f"{_NVIDIA_SMI_BLIND}, so no GPU locks can be derived.",
                        remediation=f"Fix nvidia-smi. {_GPU_HOST_ACCESS_HINT}",
                    )
                log.warning(
                    "%s; allow_no_gpu_isolation: true is set, so trials run without GPU host "
                    "locks %s.",
                    _NVIDIA_SMI_BLIND,
                    "and with CUDA_VISIBLE_DEVICES=''" if pinned == "" else "or CUDA isolation",
                )
                return cls(devices=[], pinned_visible_devices=pinned)
            if pinned is not None:
                if ambient_inventory_failure:
                    log.warning(
                        "Ambient CUDA_VISIBLE_DEVICES cannot be resolved, but the NVIDIA "
                        "driver reports no GPUs; pinning CUDA_VISIBLE_DEVICES='' for trial "
                        "processes."
                    )
                log.info(
                    "CUDA_VISIBLE_DEVICES exposes no devices; phase will pin "
                    "CUDA_VISIBLE_DEVICES=%r in trial environments without GPU host locks.",
                    pinned,
                )
                return cls(devices=[], pinned_visible_devices=pinned)
            if n_jobs <= 1:
                log.info("No GPUs detected; single-job phase will run without CUDA isolation.")
                return cls(devices=[])
            if allow_no_gpu:
                log.warning(
                    "n_jobs=%d, no GPUs detected — running without CUDA_VISIBLE_DEVICES "
                    "isolation (allow_no_gpu_isolation: true).",
                    n_jobs,
                )
                return cls(devices=[])
            raise _no_gpus_parallel(n_jobs)
        _log_pool_size(n_jobs, [device.visible_token for device in devices], "available")
        return cls(devices=devices, whole_node=policy == "whole_node")

    def _remaining_seconds(self, deadline: float | None) -> float | None:
        """Return seconds until ``deadline``, or raise when it has expired.

        :param float | None deadline: Optional ``time.monotonic()`` deadline.
        :return float | None: Remaining seconds, or ``None`` when no deadline is active.
        :raises GpuLeaseTimeoutError: The deadline has already passed, so
            waiting further would overrun the phase/run wallclock budget.
        :raises GpuLeaseCancelledError: The owning phase cancelled queued waits,
            or a shutdown signal is being serviced.
        """
        if self._cancelled.is_set():
            raise GpuLeaseCancelledError("GPU lease wait cancelled by phase abort.")
        signum = servicing_shutdown_signal()
        if signum is not None:
            raise GpuLeaseCancelledError(
                f"GPU lease wait cancelled by shutdown signal {signal_name(signum)}."
            )
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise GpuLeaseTimeoutError("Wallclock deadline reached while waiting for a GPU lease.")
        return remaining

    def _wait_for_retry(self, deadline: float | None) -> None:
        """Wait briefly before retrying a host lock, interruptible by abort.

        :param float | None deadline: Optional wallclock deadline for the lease wait.
        :raises GpuLeaseTimeoutError: The wallclock deadline expires.
        :raises GpuLeaseCancelledError: The owning phase cancels queued waits.
        """
        remaining_seconds = self._remaining_seconds(deadline)
        retry_seconds = 0.2 if remaining_seconds is None else min(0.2, remaining_seconds)
        if self._cancelled.wait(timeout=retry_seconds):
            raise GpuLeaseCancelledError("GPU lease wait cancelled by phase abort.")

    def cancel_waiters(self) -> None:
        """Cancel current and future lease waits and wake local-slot waiters."""
        self._cancelled.set()
        self.wake_waiters()

    def wake_waiters(self) -> None:
        """Wake local-slot waiters so each re-checks cancellation and shutdown."""
        with self._condition:
            self._condition.notify_all()

    def _acquire_single(self, *, deadline: float | None = None) -> _GpuAcquisition | None:
        """Block until a local slot and host-wide GPU lease are available.

        :param float | None deadline: Optional monotonic deadline for slot and lock waits.
        :return _GpuAcquisition | None: One-device acquisition, or None for an inactive pool.
        :raises GpuLeaseTimeoutError: The deadline expired before acquisition.
        :raises GpuLeaseCancelledError: The owning phase cancelled queued waits.
        """
        if not self._devices:
            return None
        waiting_logged = False
        while True:
            with self._condition:
                while not self._available:
                    wait_seconds = self._remaining_seconds(deadline)
                    if not waiting_logged:
                        log.info("Waiting for GPU lease: local GPU slots are in use.")
                        waiting_logged = True
                    self._condition.wait(timeout=wait_seconds)
                candidates = list(self._available)
                self._available.clear()

            # Return all candidates on failure so later acquires cannot lose pool capacity.
            acquired: _GpuAcquisition | None = None
            try:
                for device in candidates:
                    lease = _try_host_gpu_lease(device)
                    if lease is not None:
                        log.debug("GPU %s host lease acquired", device.visible_token)
                        acquired = _GpuAcquisition(
                            devices=[device],
                            leases=[lease],
                            visible_devices=(
                                None if device.visible_token == "mps" else device.visible_token
                            ),
                        )
                        break
            finally:
                leased = None if acquired is None else acquired.devices[0]
                give_back = [device for device in candidates if device is not leased]
                with self._condition:
                    self._available.extend(give_back)
                    self._condition.notify_all()
            if acquired is not None:
                return acquired
            if not waiting_logged:
                report.info(_HOST_LOCK_WAIT)
                waiting_logged = True
            self._wait_for_retry(deadline)

    def _acquire_whole_node(self, *, deadline: float | None = None) -> _GpuAcquisition | None:
        """Acquire every configured device token as one assignment.

        :param float | None deadline: Optional ``time.monotonic()`` deadline for waiting.
        :raises TimeoutError: If the deadline expires before all devices can be leased.
        :return _GpuAcquisition | None: Whole-node assignment, or ``None`` if inactive.
        """
        if not self._devices:
            return None
        waiting_logged = False
        while True:
            with self._condition:
                while self._whole_node_in_use:
                    wait_seconds = self._remaining_seconds(deadline)
                    if not waiting_logged:
                        log.info("Waiting for GPU lease: local GPU slots are in use.")
                        waiting_logged = True
                    self._condition.wait(timeout=wait_seconds)
                self._whole_node_in_use = True

            # ``_whole_node_in_use`` is already claimed: a lock-layer failure
            # that left it set (or leaked partial leases) would deadlock every
            # later acquisition, so failures must roll both back.
            leases: list[IO[str]] = []
            all_leased = False
            try:
                for device in self._devices:
                    lease = _try_host_gpu_lease(device)
                    if lease is None:
                        break
                    leases.append(lease)
                else:
                    all_leased = True
            finally:
                if not all_leased:
                    for lease in leases:
                        _release_host_gpu_lease(lease)
                    with self._condition:
                        self._whole_node_in_use = False
                        self._condition.notify_all()
            if not all_leased:
                if not waiting_logged:
                    report.info(_HOST_LOCK_WAIT)
                    waiting_logged = True
                self._wait_for_retry(deadline)
                continue

            visible_devices = (
                None
                if self._devices[0].visible_token == "mps"
                else ",".join(device.visible_token for device in self._devices)
            )
            log.debug("Whole-node GPU host leases acquired: %s", visible_devices)
            return _GpuAcquisition(
                devices=list(self._devices),
                leases=leases,
                visible_devices=visible_devices,
            )

    def _acquire(self, *, deadline: float | None = None) -> _GpuAcquisition | None:
        """Acquire a GPU assignment according to the configured policy.

        :param float | None deadline: Optional ``time.monotonic()`` deadline for waiting.
        :raises TimeoutError: If the deadline expires before an assignment can be leased.
        :return _GpuAcquisition | None: GPU assignment, or ``None`` if the pool is inactive.
        """
        if self._whole_node:
            return self._acquire_whole_node(deadline=deadline)
        return self._acquire_single(deadline=deadline)

    def _release(self, acquired: _GpuAcquisition | None) -> None:
        """Return a previously-acquired CUDA device token to the pool.

        :param _GpuAcquisition | None acquired: Assignment returned by :meth:`_acquire`.
            ``None`` is a no-op (inactive pool).
        """
        if acquired is None:
            return
        for lease in acquired.leases:
            _release_host_gpu_lease(lease)
        if self._whole_node:
            with self._condition:
                self._whole_node_in_use = False
                self._condition.notify_all()
            return
        device = acquired.devices[0]
        with self._condition:
            self._available.append(device)
            self._condition.notify()

    @contextmanager
    def acquire(self, *, deadline: float | None = None) -> Generator[GpuAssignment, None, None]:
        """Block until a GPU is available and yield its visibility plus lease FDs.

        :param float | None deadline: Optional monotonic deadline for the wait.
        :return Generator[GpuAssignment, None, None]: Context manager yielding GpuAssignment
            visibility and guardian-inherited lock FDs. Inactive pools carry a configured disable
            sentinel or None visibility.
        :raises GpuLeaseTimeoutError: The deadline expired before acquisition.
        :raises GpuLeaseCancelledError: The owning phase cancelled queued waits.
        """
        acquired = self._acquire(deadline=deadline)
        try:
            yield GpuAssignment(
                visible_devices=(
                    acquired.visible_devices
                    if acquired is not None
                    else self._pinned_visible_devices
                ),
                lease_fds=(
                    tuple(lease.fileno() for lease in acquired.leases)
                    if acquired is not None
                    else ()
                ),
            )
        finally:
            self._release(acquired)


# Every pool alive in this process, so a shutdown can wake the threads queued on
# any of them; a pool drops out once nothing references it.
_live_pools: weakref.WeakSet[GpuPool] = weakref.WeakSet()


def _wake_live_pools() -> None:
    """Wake every live pool's queued lease waiters to see a shutdown being serviced."""
    for pool in list(_live_pools):
        pool.wake_waiters()


register_shutdown_waker(_wake_live_pools)


def _normalize_devices(tokens: Iterable[int | str]) -> list[GpuDevice]:
    """Deduplicate non-empty CUDA device tokens while preserving order.

    :param Iterable[int | str] tokens: CUDA device tokens to normalize and deduplicate.
    :return list[GpuDevice]: Unique non-empty devices in their original order.
    """
    devices: list[GpuDevice] = []
    seen: set[str] = set()
    for raw in tokens:
        token = str(raw).strip()
        if not token or token in seen:
            continue
        seen.add(token)
        devices.append(GpuDevice(token))
    return devices


def _devices_from_cuda_visible_devices(value: str) -> list[GpuDevice]:
    """Parse CUDA_VISIBLE_DEVICES as opaque tokens.

    :param str value: Comma-separated CUDA visibility value to parse.
    :raises GpuConfigurationError: If ``-1`` is mixed with visible device tokens.
    :return list[GpuDevice]: Parsed, deduplicated devices, or an empty list for ``-1``.
    """
    raw = _cvd_tokens(value)
    if raw == ["-1"]:
        return []
    if "-1" in raw:
        raise GpuConfigurationError(
            "CUDA_VISIBLE_DEVICES=-1 cannot be mixed with visible device tokens."
        )
    return _normalize_devices(raw)


def _cvd_tokens(value: str) -> list[str]:
    """Split a CUDA visibility string into its non-empty, stripped tokens.

    :param str value: Comma-separated CUDA visibility value.
    :return list[str]: Tokens in order, without empty entries.
    """
    return [token.strip() for token in value.split(",") if token.strip()]


def _is_cuda_disable_value(value: str) -> bool:
    """Return whether a visibility string is an empty or ``-1`` sentinel.

    A value of only commas, such as ``","``, has no tokens but is not blank, so it is not
    a sentinel and its caller refuses it.

    :param str value: CUDA visibility string to classify.
    :return bool: Whether ``value`` disables CUDA device visibility.
    """
    if not value.strip():
        return True
    return _cvd_tokens(value) == ["-1"]


def _warn_ambient_cvd_unusable(value: str | None, reason: str, *, exc_info: bool = False) -> None:
    """Warn that an ambient ``CUDA_VISIBLE_DEVICES`` is unusable and trials get an empty one.

    :param str | None value: The ambient value.
    :param str reason: Why it cannot be used, as a clause that follows the value.
    :param bool exc_info: Attach the active exception to the record, defaults to False.
    """
    log.warning(
        "Ambient CUDA_VISIBLE_DEVICES=%r %s; trials get CUDA_VISIBLE_DEVICES=''.",
        value,
        reason,
        exc_info=exc_info,
    )


def _log_pool_size(n_jobs: int, tokens: list[str], source: str) -> None:
    """Log whether configured/available CUDA devices cover requested parallelism.

    :param int n_jobs: Requested number of parallel jobs.
    :param list[str] tokens: Configured or detected CUDA device tokens.
    :param str source: Description of the token source included in warnings.
    """
    if n_jobs > len(tokens):
        log.warning(
            "n_jobs=%d but only %d GPU device(s) %s (%s). Excess trials will queue for a GPU.",
            n_jobs,
            len(tokens),
            source,
            tokens,
        )
    else:
        log.info("GPU pool: %d GPU device(s) for %d parallel job(s).", len(tokens), n_jobs)
