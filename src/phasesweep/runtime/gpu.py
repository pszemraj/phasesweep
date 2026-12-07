"""Lease CUDA or MPS devices and prevent double-booking through host lock files.

MIG tokens lock individual instances and do not exclude their parent GPU. Locks coordinate only
orchestrators sharing a lock directory, so cross-user coordination needs a shared one.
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

from phasesweep.config.models import Phase
from phasesweep.errors import GpuConfigurationError
from phasesweep.runtime.files import lock_dir, try_lock_file, unlock_file
from phasesweep.runtime.shutdown import (
    register_shutdown_waker,
    servicing_shutdown_signal,
    signal_name,
)
from phasesweep.runtime.terminal import REPORT_LOGGER, PhaseWarning, ReportText, plural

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
    """Raised when the phase cancels queued GPU lease waits or a shutdown is being serviced."""


@dataclass(frozen=True)
class GpuDevice:
    """A CUDA visibility token or discovered MPS device with a safe lock stem.

    ``visible_token`` is what the trainer sees in ``CUDA_VISIBLE_DEVICES``; ``lock_token`` is the
    canonical physical-device identity the host lock keys on, defaulting to the visible token.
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

        Derived from :attr:`lock_identity`, so an index and the UUID of one card share a lock file.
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


def _try_host_gpu_lease(device: GpuDevice) -> IO[str] | None:
    """Try to acquire the per-GPU host lock without blocking.

    :param GpuDevice device: CUDA device token to lease.
    :return IO[str] | None: Acquired lock handle, or ``None`` if already locked.
    """
    handle = try_lock_file(lock_dir() / f"gpu_{device.lock_name}.lock")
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


def _release_host_gpu_lease(lease: IO[str]) -> None:
    """Close this process's lease copy without unlocking guardian copies.

    ``flock(LOCK_UN)`` acts on the shared open-file description and would release the guardian's
    inherited lock too; the lock stays held until the last descriptor closes.

    :param IO[str] lease: This process's lease handle.
    """
    with suppress(OSError):
        lease.close()


def _nvidia_smi(*args: str) -> str | None:
    """Run ``nvidia-smi`` with ``args`` and return its output when it succeeds.

    :param str args: Arguments passed to ``nvidia-smi``.
    :return str | None: Stdout on exit code 0; ``None`` if missing, failing or over 5 seconds.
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

    :return tuple[list[int], dict[str, str]]: Indices and the index-to-UUID map; empty if no probe.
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

    :return set[str]: Canonical ``MIG-...`` identities, empty when the probe reports none.
    """
    stdout = _nvidia_smi("-L")
    if stdout is None:
        return set()
    return {match.group(1) for match in _MIG_UUID_INVENTORY.finditer(stdout)}


def _nvidia_driver_reports_gpus() -> bool:
    """Return whether the NVIDIA kernel driver lists any GPUs on this host.

    Tells a CPU-only host from a GPU host whose ``nvidia-smi`` probe failed, since
    ``/proc/driver/nvidia/gpus`` is independent of userspace tooling.

    :return bool: ``True`` when the driver procfs lists at least one GPU.
    """
    try:
        return any(Path("/proc/driver/nvidia/gpus").iterdir())
    except OSError:
        return False


def _inventory_unusable(
    source: str, kind: str, tokens: list[str], settings: str
) -> GpuConfigurationError:
    """Build the refusal for configured tokens that no usable ``nvidia-smi`` inventory validates.

    :param str source: The probe that reported nothing, such as ``nvidia-smi``.
    :param str kind: The inventory the tokens need, such as ``MIG`` or ``GPU UUID``.
    :param list[str] tokens: The configured tokens that cannot be validated.
    :param str settings: The settings that can carry these tokens, as ``a/b/c``.
    :return GpuConfigurationError: The refusal to raise.
    """
    return GpuConfigurationError(
        f"{source} reported no usable {kind} inventory to validate {tokens}.",
        remediation=f"Fix nvidia-smi or the configured {settings} value. {_GPU_HOST_ACCESS_HINT}",
        nvidia_smi_blind=True,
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

    Explicit ``gpu_ids`` or ``gpu_devices`` use the same inventory, so only the opt-in cures it.

    :param int n_jobs: The phase's parallel trial count.
    :param str host: Optional host qualifier appended to the fact, such as `` on this Intel Mac``.
    :return GpuConfigurationError: The refusal to raise.
    """
    return GpuConfigurationError(
        f"n_jobs={n_jobs} but no GPUs detected{host}.",
        remediation="Set allow_no_gpu_isolation: true for a CPU-only parallel sweep.",
        opt_in_cures=True,
    )


def _cuda_token_groups(tokens: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Validate and group CUDA device tokens without reading the host inventory.

    :param list[str] tokens: Explicit, ambient, or detected CUDA visibility tokens.
    :raises GpuConfigurationError: A token is neither a numeric index nor a GPU or MIG token.
    :return tuple[list[str], list[str], list[str]]: Numeric indices, GPU UUID tokens, and MIG tokens.
    """
    numeric: list[str] = []
    gpu_tokens: list[str] = []
    mig_tokens: list[str] = []
    for token in tokens:
        if token.isdigit():
            numeric.append(token)
        elif token[:4].upper() == "GPU-":
            gpu_tokens.append(token)
        elif token[:4].upper() == "MIG-":
            mig_tokens.append(token)
        else:
            raise GpuConfigurationError(
                f"CUDA device token {token!r} is not a numeric index, GPU- UUID or "
                "MIG- instance ID.",
                remediation="Fix gpu_ids, gpu_devices or CUDA_VISIBLE_DEVICES.",
            )
    return numeric, gpu_tokens, mig_tokens


def _bind_lock_identities(
    tokens: list[str], *, uuid_map: dict[str, str] | None = None
) -> list[GpuDevice]:
    """Bind CUDA tokens to canonical GPU or MIG lock identities without dropping aliases.

    :param list[str] tokens: Explicit, ambient, or detected CUDA visibility tokens.
    :param dict[str, str] | None uuid_map: Already-probed index-to-UUID map, when available.
    :raises GpuConfigurationError: A token is malformed or absent from the readable inventory.
    :return list[GpuDevice]: Bound devices in visibility order.
    """
    numeric, gpu_tokens, mig_tokens = _cuda_token_groups(tokens)
    if uuid_map is None and (numeric or gpu_tokens):
        uuid_map = _detect_gpu_inventory()[1]
    uuid_map = uuid_map or {}
    mig_uuids = _detect_mig_uuid_set() if mig_tokens else set()
    if mig_tokens and not mig_uuids:
        raise _inventory_unusable(
            "nvidia-smi -L", "MIG", mig_tokens, "gpu_devices/CUDA_VISIBLE_DEVICES"
        )
    if not uuid_map:
        if gpu_tokens:
            raise _inventory_unusable(
                "nvidia-smi", "GPU UUID", gpu_tokens, "gpu_devices/CUDA_VISIBLE_DEVICES"
            )
        if numeric:
            raise _inventory_unusable(
                "nvidia-smi", "index-to-UUID", numeric, "gpu_ids/gpu_devices/CUDA_VISIBLE_DEVICES"
            )

    devices: list[GpuDevice] = []
    for token in tokens:
        prefix = token[:4].upper()
        if prefix == "GPU-":
            uuid = _match_inventory_token(token, uuid_map.values(), "GPU UUID")
            devices.append(GpuDevice(visible_token=uuid, lock_token=uuid))
        elif prefix == "MIG-":
            uuid = _match_inventory_token(token, mig_uuids, "MIG")
            devices.append(GpuDevice(visible_token=uuid, lock_token=uuid))
        elif (indexed_uuid := uuid_map.get(token)) is not None:
            devices.append(GpuDevice(visible_token=token, lock_token=indexed_uuid))
        else:
            raise GpuConfigurationError(
                f"Configured CUDA device index {token} is not in the nvidia-smi inventory "
                f"(resolvable indices: {sorted(uuid_map, key=int)}).",
                remediation="Fix gpu_ids, gpu_devices or CUDA_VISIBLE_DEVICES.",
            )
    return devices


def _dedupe_by_lock_identity(devices: list[GpuDevice], phase: str) -> list[GpuDevice]:
    """Drop devices that resolve to a physical GPU an earlier device already claims.

    :param list[GpuDevice] devices: Devices with lock identities already resolved.
    :param str phase: The phase the warning for each dropped device names.
    :return list[GpuDevice]: First device per lock identity, in the original order.
    """
    unique: list[GpuDevice] = []
    seen: dict[str, str] = {}
    for device in devices:
        first = seen.get(device.lock_identity)
        if first is not None:
            log.warning(
                PhaseWarning(
                    phase,
                    f"CUDA device token {device.visible_token!r} names the same physical GPU as "
                    f"{first!r}; leasing it once.",
                )
            )
            continue
        seen[device.lock_identity] = device.visible_token
        unique.append(device)
    return unique


def _require_distinct_whole_node_devices(requested: list[str], bound: list[GpuDevice]) -> None:
    """Refuse whole-node tokens that name fewer devices than the declared world size.

    Phase validation already refuses exact repeats and empty device tokens.

    :param list[str] requested: Stripped device tokens exactly as configured.
    :param list[GpuDevice] bound: One bound device per requested token, in order.
    :raises GpuConfigurationError: The tokens name fewer distinct GPUs than the world size.
    """
    identities = {device.lock_identity for device in bound}
    if len(identities) > 1 and any(identity[:4].upper() == "MIG-" for identity in identities):
        raise GpuConfigurationError(
            "gpu_policy='whole_node' cannot declare a multi-device world containing MIG tokens.",
            remediation="Configure exactly one MIG token, or use full-GPU tokens.",
        )

    aliases: list[str] = []
    first_by_identity: dict[str, str] = {}
    for token, device in zip(requested, bound, strict=True):
        first = first_by_identity.setdefault(device.lock_identity, token)
        if first != token:
            aliases.append(
                f"{token!r} names the same physical GPU as {first!r} "
                f"(identity {device.lock_identity!r})"
            )
    if not aliases:
        return
    effective = len(first_by_identity)
    detail = "; ".join(aliases)
    raise GpuConfigurationError(
        f"gpu_policy='whole_node' declares {plural(len(requested), 'CUDA device token')} "
        f"({requested}) that resolve to {plural(effective, 'distinct physical GPU')}: "
        f"{detail}.",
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
        :param bool whole_node: Lease all devices as one comma-joined assignment.
        :param str | None pinned_visible_devices: Visibility an inactive pool hands the trainer.
        """
        self._devices = devices
        # Free local slots: one per device, or one holding every device for a whole-node pool.
        self._available: list[tuple[GpuDevice, ...]] = (
            [tuple(devices)] if whole_node and devices else [(device,) for device in devices]
        )
        self._condition = threading.Condition()
        self._cancelled = threading.Event()
        self._pinned_visible_devices = pinned_visible_devices
        _live_pools.add(self)

    @classmethod
    def for_phase(
        cls, phase: Phase, *, cuda_visible_devices: str | None = None, preview: bool = False
    ) -> GpuPool:
        """Resolve a phase's GPU inventory without acquiring host leases.

        :param Phase phase: Phase supplying isolation policy and requested devices.
        :param str | None cuda_visible_devices: Configured visibility, or None for ambient.
        :param bool preview: Whether ``validate`` or a dry run asks, which may check a config for a host other than this one; macOS then accepts explicit devices that a run on macOS refuses.
        :return GpuPool: Pool ready for acquisition, after inventory checks and diagnostics.
        :raises GpuConfigurationError: The phase's isolation policy cannot be honored.
        """
        policy = phase.gpu_policy
        n_jobs = phase.n_jobs
        allow_no_gpu = phase.allow_no_gpu_isolation
        explicit = phase.gpu_ids if phase.gpu_ids is not None else phase.gpu_devices
        if policy == "none":
            log.info("GPU isolation disabled by gpu_policy='none'.")
            return cls(devices=[])

        macos = sys.platform == "darwin"
        # Explicit configuration always wins, even at n_jobs==1.
        if explicit is not None:
            if macos and not preview:
                raise GpuConfigurationError(
                    "gpu_ids and gpu_devices are unavailable on macOS.",
                    remediation="Remove gpu_ids and gpu_devices from the phase.",
                )
            requested = [str(token) for token in explicit]
            # A macOS preview has only the tokens. UUID matching is case-insensitive.
            if macos:
                _cuda_token_groups(requested)
                bound = [GpuDevice(token, lock_token=token.lower()) for token in requested]
            else:
                bound = _bind_lock_identities(requested)
            if policy == "whole_node":
                _require_distinct_whole_node_devices(requested, bound)
            devices = _dedupe_by_lock_identity(bound, phase.name)
            _log_pool_size(
                phase.name, n_jobs, [device.visible_token for device in devices], "configured"
            )
            return cls(devices=devices, whole_node=policy == "whole_node")

        if macos:
            if platform.machine().lower() in {"arm64", "aarch64"}:
                devices = [GpuDevice("mps")]
                _log_pool_size(phase.name, n_jobs, ["mps"], "discovered")
                return cls(devices=devices, whole_node=policy == "whole_node")
            if n_jobs <= 1 or allow_no_gpu:
                log.info("No GPUs detected on this Intel Mac; phase will run without GPU leases.")
                return cls(devices=[])
            raise _no_gpus_parallel(n_jobs, host=" on this Intel Mac")

        user_cvd = (
            os.environ.get("CUDA_VISIBLE_DEVICES")
            if cuda_visible_devices is None
            else cuda_visible_devices
        )
        ambient_cvd = cuda_visible_devices is None and user_cvd is not None
        detected_uuid_map: dict[str, str] | None = None
        ambient_inventory_failure = False
        if user_cvd is not None:
            tokens = [token.strip() for token in user_cvd.split(",") if token.strip()]
            if "-1" in tokens and tokens != ["-1"]:
                if not ambient_cvd:
                    raise GpuConfigurationError(
                        "CUDA_VISIBLE_DEVICES=-1 cannot be mixed with visible device tokens."
                    )
                _warn_ambient_cvd_unusable(
                    phase.name, user_cvd, "mixes the '-1' disable sentinel with device tokens"
                )
                tokens = []
                user_cvd = ""
            visible_tokens = [token for token in tokens if token != "-1"]
        else:
            detected_ids, detected_uuid_map = _detect_gpu_inventory()
            visible_tokens = [str(index) for index in detected_ids]
        # Only an empty value and '-1' disable CUDA; a value of only commas names nothing.
        if user_cvd is not None and user_cvd.strip() and not tokens:
            if not ambient_cvd:
                raise GpuConfigurationError(
                    f"Configured CUDA_VISIBLE_DEVICES value {user_cvd!r} is not the empty "
                    "string, '-1', or a comma-separated device list."
                )
            _warn_ambient_cvd_unusable(
                phase.name, user_cvd, "does not name a device or a supported disable sentinel"
            )
            user_cvd = ""
        devices = []
        if visible_tokens:
            try:
                devices = _dedupe_by_lock_identity(
                    _bind_lock_identities(visible_tokens, uuid_map=detected_uuid_map), phase.name
                )
            except GpuConfigurationError as exc:
                if not ambient_cvd:
                    raise
                ambient_inventory_failure = all(
                    token.isdigit() or token[:4].upper() in {"GPU-", "MIG-"}
                    for token in visible_tokens
                )
                if not ambient_inventory_failure:
                    _warn_ambient_cvd_unusable(
                        phase.name,
                        user_cvd,
                        f"cannot be resolved against the local GPU inventory ({exc})",
                    )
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
                        opt_in_cures=True,
                        nvidia_smi_blind=True,
                    )
                locks = "and with CUDA_VISIBLE_DEVICES=''" if pinned == "" else "or CUDA isolation"
                log.warning(
                    PhaseWarning(
                        phase.name,
                        f"{_NVIDIA_SMI_BLIND}; allow_no_gpu_isolation: true is set, so trials "
                        f"run without GPU host locks {locks}.",
                    )
                )
                return cls(devices=[], pinned_visible_devices=pinned)
            if pinned is not None:
                if ambient_inventory_failure:
                    log.warning(
                        PhaseWarning(
                            phase.name,
                            "Ambient CUDA_VISIBLE_DEVICES cannot be resolved, but the NVIDIA "
                            "driver reports no GPUs; pinning CUDA_VISIBLE_DEVICES='' for trial "
                            "processes.",
                        )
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
                    PhaseWarning(
                        phase.name,
                        f"n_jobs={n_jobs}, no GPUs detected — running without "
                        "CUDA_VISIBLE_DEVICES isolation (allow_no_gpu_isolation: true).",
                    )
                )
                return cls(devices=[])
            raise _no_gpus_parallel(n_jobs)
        _log_pool_size(
            phase.name, n_jobs, [device.visible_token for device in devices], "available"
        )
        return cls(devices=devices, whole_node=policy == "whole_node")

    def _remaining_seconds(self, deadline: float | None) -> float | None:
        """Return seconds until ``deadline``, or raise when it has expired.

        :param float | None deadline: Optional ``time.monotonic()`` deadline.
        :return float | None: Remaining seconds, or ``None`` when no deadline is active.
        :raises GpuLeaseTimeoutError: The deadline has already passed.
        :raises GpuLeaseCancelledError: The phase cancelled queued waits or a shutdown is serviced.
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

    def _acquire(self, deadline: float | None) -> tuple[tuple[GpuDevice, ...], list[IO[str]]]:
        """Block until a local slot is free and every device in it holds its host lease.

        :param float | None deadline: Optional monotonic deadline for slot and lock waits.
        :return tuple[tuple[GpuDevice, ...], list[IO[str]]]: Devices and their host leases.
        :raises GpuLeaseTimeoutError: The deadline expired before acquisition.
        :raises GpuLeaseCancelledError: The owning phase cancelled queued waits.
        """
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

            # Give back every slot not leased, even on a lock-layer failure, and release a
            # slot's partial leases, so no failure loses pool capacity or holds a GPU.
            leased: tuple[GpuDevice, ...] | None = None
            leases: list[IO[str]] = []
            try:
                for slot in candidates:
                    leases = []
                    try:
                        for device in slot:
                            lease = _try_host_gpu_lease(device)
                            if lease is None:
                                break
                            leases.append(lease)
                    finally:
                        if len(leases) != len(slot):
                            for lease in leases:
                                _release_host_gpu_lease(lease)
                    if len(leases) == len(slot):
                        leased = slot
                        break
            finally:
                with self._condition:
                    self._available.extend(slot for slot in candidates if slot is not leased)
                    self._condition.notify_all()
            if leased is not None:
                return leased, leases
            if not waiting_logged:
                report.info(_HOST_LOCK_WAIT)
                waiting_logged = True
            self._wait_for_retry(deadline)

    @contextmanager
    def acquire(self, *, deadline: float | None = None) -> Generator[GpuAssignment, None, None]:
        """Block until a GPU is available and yield its visibility plus lease FDs.

        :param float | None deadline: Optional monotonic deadline for the wait.
        :return Generator[GpuAssignment, None, None]: Context manager yielding the assignment.
        :raises GpuLeaseTimeoutError: The deadline expired before acquisition.
        :raises GpuLeaseCancelledError: The owning phase cancelled queued waits.
        """
        if not self._devices:
            yield GpuAssignment(self._pinned_visible_devices, ())
            return

        devices, leases = self._acquire(deadline)
        try:
            visible = ",".join(device.visible_token for device in devices)
            log.debug("GPU host leases acquired: %s", visible)
            yield GpuAssignment(
                visible_devices=None if visible == "mps" else visible,
                lease_fds=tuple(lease.fileno() for lease in leases),
            )
        finally:
            for lease in leases:
                _release_host_gpu_lease(lease)
            with self._condition:
                self._available.append(devices)
                self._condition.notify()


# Every pool alive in this process, so a shutdown can wake the threads queued on
# any of them; a pool drops out once nothing references it.
_live_pools: weakref.WeakSet[GpuPool] = weakref.WeakSet()


def _wake_live_pools() -> None:
    """Wake every live pool's queued lease waiters to see a shutdown being serviced."""
    for pool in list(_live_pools):
        pool.wake_waiters()


register_shutdown_waker(_wake_live_pools)


def _warn_ambient_cvd_unusable(phase: str, value: str | None, reason: str) -> None:
    """Warn that an ambient ``CUDA_VISIBLE_DEVICES`` is unusable and trials get an empty one.

    :param str phase: The phase the warning names.
    :param str | None value: The ambient value.
    :param str reason: Why it cannot be used, as a clause that follows the value.
    """
    log.warning(
        PhaseWarning(
            phase,
            f"Ambient CUDA_VISIBLE_DEVICES={value!r} {reason}; trials get CUDA_VISIBLE_DEVICES=''.",
        )
    )


def _log_pool_size(phase: str, n_jobs: int, tokens: list[str], source: str) -> None:
    """Log whether configured/available CUDA devices cover requested parallelism.

    :param str phase: The phase the warning names.
    :param int n_jobs: Requested number of parallel jobs.
    :param list[str] tokens: Configured or detected CUDA device tokens.
    :param str source: Description of the token source included in warnings.
    """
    if n_jobs > len(tokens):
        log.warning(
            PhaseWarning(
                phase,
                f"n_jobs={n_jobs} but only {len(tokens)} GPU device(s) {source} ({tokens}). "
                "Excess trials will queue for a GPU.",
            )
        )
    else:
        log.info("GPU pool: %d GPU device(s) for %d parallel job(s).", len(tokens), n_jobs)
