# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional CUDA 13 copies owned by the progress thread."""

import ctypes
import logging
import os
import uuid
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import chain, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import msgspec

from ..service.memory import KVCRPoolAttachment
from ..service.protocol import _GuardLeaseRefused, _PoolAccess
from ..types import RegionDescriptor

if TYPE_CHECKING:
    from .progress import _DeliveryRow, _RegionMaps, _TransferRef

_ResolveRegion = Callable[["_TransferRef"], RegionDescriptor]

logger = logging.getLogger(__name__)
_PROCESS_TOKEN = uuid.uuid4()
_IpcIdentity = tuple[bytes, bytes]
_NVML_P2P_CAPS_INDEX_WRITE = 1
_NVML_P2P_CAPS_INDEX_NVLINK = 2
_NVML_P2P_STATUS_UNKNOWN = 6
# A slow local service should yield to NIXL without stalling other transfers.
_GUARD_OPEN_TIMEOUT = 0.005


def _ipc_identity() -> _IpcIdentity | None:
    """Compare kernel boots across containers, where PIDs can coincide."""
    try:
        boot = uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    except (OSError, ValueError):
        return None
    if not boot.int:
        return None
    # Scope the boot ID to KVCR. Include the PID so a fork changes the token.
    node = uuid.uuid5(boot, "kvcr.cuda_ipc")
    process = uuid.uuid5(_PROCESS_TOKEN, str(os.getpid()))
    return node.bytes, process.bytes


def _nvlink_devices(
    visible: dict[bytes, int], target: bytes
) -> tuple[tuple[int, ...], bool]:
    """Return GPUs with NVLink write access and whether the scan completed."""
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    lookup = nvml.nvmlDeviceGetHandleByUUID
    query = nvml.nvmlDeviceGetP2PStatus
    shutdown = nvml.nvmlShutdown
    if nvml.nvmlInit_v2():
        raise RuntimeError("nvmlInit_v2 failed")

    def handle(raw: bytes) -> ctypes.c_void_p | None:
        name = f"GPU-{uuid.UUID(bytes=raw)}".encode("ascii")
        device = ctypes.c_void_p()
        return None if lookup(name, ctypes.byref(device)) else device

    try:
        dst = handle(target)
        if not dst:
            raise RuntimeError("NVML target lookup failed")
        candidates = []
        complete = True
        for device_uuid, ordinal in visible.items():
            src = handle(device_uuid)
            if not src:
                complete = False
                continue
            # PCIe peer copies can report success without updating the target.
            for capability in (_NVML_P2P_CAPS_INDEX_NVLINK, _NVML_P2P_CAPS_INDEX_WRITE):
                status = ctypes.c_uint(_NVML_P2P_STATUS_UNKNOWN)
                error = query(src, dst, capability, ctypes.byref(status))
                if error or status.value >= _NVML_P2P_STATUS_UNKNOWN:
                    complete = False
                    break
                if status.value:
                    break
            else:
                candidates.append(ordinal)
        return tuple(candidates), complete
    finally:
        shutdown()


class _IpcAllocation(msgspec.Struct, frozen=True, array_like=True):
    handle: bytes
    base: int
    size: int
    device_uuid: bytes

    def contains(self, region: RegionDescriptor) -> bool:
        extent = region.size + (region.count - 1) * (region.stride or region.size)
        return 0 <= region.addr - self.base <= self.size - extent


def _is_ipc_peer(local: _IpcIdentity | None, peer: _IpcIdentity | None) -> bool:
    return bool(
        local
        and peer
        and local[0] == peer[0]
        and len(peer[1]) == 16
        and local[1] != peer[1]
    )


class _IpcWrite(msgspec.Struct, frozen=True, omit_defaults=True):
    identity: _IpcIdentity
    allocations: tuple[_IpcAllocation, ...]
    guard: _PoolAccess | None = None

    @classmethod
    def for_guard(cls, access: _PoolAccess | None) -> "_IpcWrite | None":
        # A CPU-only destination doesn't need CUDA bindings or a visible GPU.
        if (
            access is None
            or os.getenv("KVCR_CUDA_IPC") != "1"
            or os.getenv("KVCR_LOCAL_CUDA_BATCH") == "0"
            or (identity := _ipc_identity()) is None
        ):
            return None
        # TODO: Fence outstanding GPU writers before Guard takeover reuses
        # uncommitted slots after a destination crash.
        return cls(identity, (), access)


class _IpcImports:
    """Search the offered ranges by peer address for one delivery."""

    def __init__(
        self,
        ipc: _IpcWrite,
        first: RegionDescriptor,
        clock: Callable[[], float],
        deadline: float,
    ):
        self.clock = clock
        self.deadline = deadline
        self.allocations = ipc.allocations
        self.bases: list[int] = []
        self.wildcards: dict[str, RegionDescriptor] = {}
        end = 0
        handles = set()
        for allocation in self.allocations:
            if (
                allocation.base < end
                or allocation.size <= 0
                or allocation.handle in handles
            ):
                raise ValueError("invalid CUDA IPC allocation list")
            end = allocation.base + allocation.size
            handles.add(allocation.handle)
            self.bases.append(allocation.base)
        # A partial delivery may serve just one of the target's GPUs.
        self.device_uuid = self.allocation_for(first).device_uuid

    def allocation_for(self, region: RegionDescriptor) -> _IpcAllocation:
        index = bisect_right(self.bases, region.addr)
        if not index or not self.allocations[index - 1].contains(region):
            raise ValueError("CUDA IPC allocation does not cover the registered view")
        return self.allocations[index - 1]


class _CudaContextUnavailable(RuntimeError):
    """The stream's context could not be activated before the runtime call."""


class _CudaContextLost(BaseException):
    """Bypass per-operation error handlers. Even NIXL cleanup is unsafe."""


@dataclass(slots=True)
class _CudaStream:
    device: int
    handle: Any
    context: Any
    fast_poll_until: float = 0.0
    imports: dict[bytes, int] = field(default_factory=dict)


# VRAM, DRAM and their effective strides, resolved once per label.
_RegionPair = tuple[RegionDescriptor, RegionDescriptor, int, int]
_CudaBatch = tuple[_CudaStream, list[int], list[int], list[int]]


class _IpcCleanupPending(Exception):
    """A failed setup left imports that progress must drain before completion."""

    def __init__(self, stream: _CudaStream) -> None:
        super().__init__("failed to release CUDA IPC imports")
        self.stream = stream


class _CudaCopier:
    """Lend a nonblocking stream exclusively to each outstanding batch.

    A successful stream query fences just that batch, even if submission
    raised after enqueueing work. Only idle streams can be reused.
    """

    def __init__(
        self,
        runtime: Any,
        driver: Any,
        devices: int,
        resolve_region: _ResolveRegion,
        has_vram: bool,
        framework_count: int,
    ) -> None:
        self._rt = runtime
        self._driver = driver
        self._resolve_region = resolve_region
        self.has_vram = has_vram
        self._framework_count = framework_count
        self._idle: list[list[_CudaStream]] = [[] for _ in range(devices)]
        self._allocation_contexts: dict[int, Any] = {}
        self.ipc_identity = (
            _ipc_identity() if os.getenv("KVCR_CUDA_IPC") == "1" else None
        )
        self._exports: dict[str, _IpcAllocation] = {}
        self._allocations: dict[int, _IpcAllocation] = {}
        # Prepared peer catalogs outlive every transfer using their addresses.
        self._guard_pools: dict[str, tuple[_PoolAccess, KVCRPoolAttachment, Any]] = {}
        self._devices: dict[bytes, int] = {}
        self._nvlink_peers: OrderedDict[bytes, tuple[int, ...]] = OrderedDict()
        self._attrs = runtime.cudaMemcpyAttributes()
        self._attrs.srcAccessOrder = (
            runtime.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        )

    @classmethod
    def create(
        cls, regions: "_RegionMaps", resolve_region: _ResolveRegion
    ) -> "_CudaCopier | None":
        framework, pools = regions
        has_vram = any(r.mem_type == "VRAM" for r in framework.values())
        if os.getenv("KVCR_LOCAL_CUDA_BATCH", "1") == "0" or (
            not (pools and has_vram) and os.getenv("KVCR_CUDA_IPC") != "1"
        ):
            return None
        try:
            from cuda.bindings import driver, runtime

            if runtime.CUDART_VERSION < 13000 or not hasattr(
                runtime, "cudaMemcpyBatchAsync"
            ):
                return None
            error, count = runtime.cudaGetDeviceCount()
            if error or not count:
                return None
            return cls(runtime, driver, count, resolve_region, has_vram, len(framework))
        except Exception:
            logger.debug("CUDA batch copies unavailable", exc_info=True)
            return None

    def prepare_batch(
        self,
        src: Sequence["_TransferRef"],
        dst: Sequence["_TransferRef"],
        peer: tuple[_ResolveRegion, _IpcImports, _CudaStream] | None = None,
        *,
        resolve_host: _ResolveRegion | None = None,
    ) -> _CudaBatch | None:
        """Resolve a single-device batch in copy order, respecting region strides."""
        if not src or len(src) != len(dst):
            return None
        deliver = dst[0].framework
        gpu, host = (dst, src) if deliver else (src, dst)
        if peer is None:
            resolve_gpu, stream = self._resolve_region, None
        else:
            resolve_gpu, imports, stream = peer
        framework_host = peer is not None and host[0].framework
        resolve_host = resolve_host or self._resolve_region
        device = None
        resolved: dict[str, _RegionPair] = {}
        gpu_addrs, host_addrs, sizes = [], [], []
        for gpu_ref, host_ref in zip(gpu, host):
            label = gpu_ref.label
            if (
                label != host_ref.label
                or not gpu_ref.framework
                or host_ref.framework is not framework_host
            ):
                return None
            # Refs are validated at ingress or allocated by the pool.
            # Resolve each label once, but check every index before copying.
            pair = resolved.get(label)
            gpu_index, host_index = gpu_ref.element_index, host_ref.element_index
            if pair is None:
                pair = self._region_pair(
                    resolve_gpu(gpu_ref), resolve_host(host_ref), device
                )
                if pair is None:
                    return None
                vram, dram, gpu_stride, host_stride = pair
                device = vram.device_Id
                if peer is not None:
                    vram = self._import_view(stream, imports, vram, label)
                    pair = vram, dram, gpu_stride, host_stride
                resolved[label] = pair
            else:
                vram, dram, gpu_stride, host_stride = pair
                if (
                    type(gpu_index) is not int
                    or not 0 <= gpu_index < vram.count
                    or type(host_index) is not int
                    or not 0 <= host_index < dram.count
                ):
                    raise ValueError(
                        "memory reference element_index is outside its region"
                    )
            gpu_addrs.append(vram.addr + gpu_index * gpu_stride)
            host_addrs.append(dram.addr + host_index * host_stride)
            sizes.append(vram.size)
        return self._finish_batch(
            device, gpu_addrs, host_addrs, sizes, deliver, resolved.values(), stream
        )

    def prepare_delivery_batch(
        self,
        rows: tuple["_DeliveryRow", ...],
        host: Sequence["_TransferRef"],
    ) -> _CudaBatch | None:
        """Build native arrays from the shared, ingress-validated delivery layout."""
        if not rows or len(host) != len(rows) * len(rows[0].labels):
            return None
        first = rows[0]
        device = None
        geometry = []
        resolved = []
        for label, ref in zip(first.labels, host):
            if label != ref.label or ref.framework:
                return None
            pair = self._region_pair(
                self._resolve_region(first.ref(label)),
                self._resolve_region(ref),
                device,
            )
            if pair is None:
                return None
            vram, dram, gpu_stride, host_stride = pair
            resolved.append(pair)
            device = vram.device_Id
            geometry.append(
                (
                    label,
                    vram.addr,
                    gpu_stride,
                    dram.addr,
                    host_stride,
                    dram.count,
                )
            )
        gpu_addrs, host_addrs = [], []
        host_refs = iter(host)
        for row in rows:
            index = row.index
            for label, gpu_base, gpu_stride, host_base, host_stride, count in geometry:
                ref = next(host_refs)
                if label != ref.label or ref.framework:
                    return None
                host_index = ref.element_index
                if type(host_index) is not int or not 0 <= host_index < count:
                    raise ValueError(
                        "memory reference element_index is outside its region"
                    )
                gpu_addrs.append(gpu_base + index * gpu_stride)
                host_addrs.append(host_base + host_index * host_stride)
        sizes = [vram.size for vram, _, _, _ in resolved] * len(rows)
        return self._finish_batch(device, gpu_addrs, host_addrs, sizes, True, resolved)

    @staticmethod
    def _region_pair(
        vram: RegionDescriptor, dram: RegionDescriptor, device: int | None
    ) -> _RegionPair | None:
        if vram.mem_type != "VRAM" or (device is not None and vram.device_Id != device):
            return None
        if dram.mem_type != "DRAM" or vram.size != dram.size:
            return None
        return vram, dram, vram.stride or vram.size, dram.stride or dram.size

    def _finish_batch(
        self,
        device: int | None,
        gpu_addrs: list[int],
        host_addrs: list[int],
        sizes: list[int],
        deliver: bool,
        resolved: Collection[_RegionPair],
        stream: _CudaStream | None = None,
    ) -> _CudaBatch | None:
        # CUDA can reorder copies within a batch. Pool slots are disjoint,
        # but two framework labels can alias the same destination.
        if deliver and len(resolved) == 1:
            # Registered strides are at least the element size.
            if len(set(gpu_addrs)) != len(gpu_addrs):
                return None
        elif deliver:
            spans = sorted(zip(gpu_addrs, sizes))
            if any(a + size > b for (a, size), (b, _) in pairwise(spans)):
                return None
        if stream is None:
            stream = self._acquire(device, resolved)
        if stream is None:
            return None
        if deliver:
            return stream, host_addrs, gpu_addrs, sizes
        return stream, gpu_addrs, host_addrs, sizes

    def _compatible(
        self, addr: int, device: int, context: Any, *, current: bool = False
    ) -> bool:
        # A custom context can coexist with the primary on the same GPU.
        # Registrations (including wildcard views) outlive the copier.
        owner = self._allocation_contexts.get(addr)
        if owner is None:
            error, owner = self._driver.cuPointerGetAttribute(
                self._driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_CONTEXT, addr
            )
            if error:
                raise RuntimeError(f"cuPointerGetAttribute failed: {error}")
            if int(owner) == 0:
                # VMM has no owning context. Some Python driver bindings
                # report ordinal zero even on other GPUs, so ask the runtime.
                with nullcontext() if current else self._activate(context):
                    error, attrs = self._rt.cudaPointerGetAttributes(addr)
                if error:
                    raise RuntimeError(f"cudaPointerGetAttributes failed: {error}")
                if (
                    attrs.type != self._rt.cudaMemoryType.cudaMemoryTypeDevice
                    or attrs.device != device
                ):
                    return False
                owner = context
            self._allocation_contexts[addr] = owner
        return owner == context

    def _primary_active(self, device: int) -> bool:
        # cudaSetDevice would create a second context if the framework
        # uses only a custom context.
        error, _, active = self._driver.cuDevicePrimaryCtxGetState(device)
        if error:
            raise RuntimeError(f"cuDevicePrimaryCtxGetState failed: {error}")
        return bool(active)

    @contextmanager
    def _device(self, device: int) -> Iterator[Any]:
        # Restore the exact context used by NIXL, including no context.
        # Restoring a device ordinal can initialize an unrelated GPU.
        error, previous = self._driver.cuCtxGetCurrent()
        if error:
            raise RuntimeError(f"cuCtxGetCurrent failed: {error}")
        try:
            (error,) = self._rt.cudaSetDevice(device)
            if error:
                raise RuntimeError(f"cudaSetDevice failed: {error}")
            error, context = self._driver.cuCtxGetCurrent()
            if error:
                raise RuntimeError(f"cuCtxGetCurrent failed: {error}")
            yield context
        finally:
            try:
                (error,) = self._driver.cuCtxSetCurrent(previous)
                if error:
                    raise RuntimeError(f"cuCtxSetCurrent failed: {error}")
            except Exception as exc:
                # CUDA can report an earlier error even if the restore worked.
                try:
                    error, current = self._driver.cuCtxGetCurrent()
                except Exception as check:
                    raise _CudaContextLost("cannot verify CUDA context") from check
                if error or current != previous:
                    raise _CudaContextLost("cannot restore CUDA context") from exc
                raise

    def _acquire(
        self,
        device: int | None,
        resolved: Collection[_RegionPair] = (),
    ) -> _CudaStream | None:
        if device is None or not 0 <= device < len(self._idle):
            return None
        idle = self._idle[device]
        if not idle:
            # A DRAM-only IPC source may need to initialize the importing GPU.
            if self.has_vram and not self._primary_active(device):
                return None
            with self._device(device) as context:
                error, stream = self._rt.cudaStreamCreateWithFlags(
                    self._rt.cudaStreamNonBlocking
                )
                if error:
                    raise RuntimeError(f"cudaStreamCreateWithFlags failed: {error}")
                # Keep ownership even if restoring the previous context fails.
                idle.append(_CudaStream(device, stream, context))
        for vram, _, _, _ in resolved:
            if not self._compatible(vram.addr, device, idle[-1].context):
                return None
        return idle.pop()

    def is_ipc_peer(self, peer: _IpcIdentity | None) -> bool:
        return _is_ipc_peer(self.ipc_identity, peer)

    def export_ipc(
        self, destinations: Sequence[Sequence["_TransferRef"]]
    ) -> _IpcWrite | None:
        if self.ipc_identity is None:
            return None
        exports = {}
        seen = set()
        remaining = self._framework_count
        for ref in chain.from_iterable(destinations):
            if not ref.framework:
                return None
            if ref.label in seen:
                continue
            region = self._resolve_region(ref)
            if region.mem_type != "VRAM":
                return None
            # A wildcard can satisfy many distinct layer labels.
            if region.label != ref.label:
                seen.add(ref.label)
                if region.label in seen:
                    continue
            seen.add(region.label)
            allocation = self._exports.get(region.label)
            if allocation is None:
                try:
                    allocation = self._export_allocation(region)
                except Exception:
                    logger.debug("CUDA IPC export unavailable", exc_info=True)
                    return None
                if allocation is None or not allocation.contains(region):
                    return None
                self._exports[region.label] = allocation
                self._allocations[allocation.base] = allocation
            exports[allocation.base] = allocation
            # deliver() validated the full request. Once all registrations
            # are covered, later blocks cannot add another allocation.
            remaining -= 1
            if not remaining:
                break
        if not exports:
            return None
        allocations = sorted(exports.values(), key=lambda allocation: allocation.base)
        return _IpcWrite(self.ipc_identity, tuple(allocations))

    def _export_allocation(self, region: RegionDescriptor) -> _IpcAllocation | None:
        """A registered view may start partway through a CUDA allocation."""
        if not self._primary_active(region.device_Id):
            return None
        with self._device(region.device_Id) as context:
            if not self._compatible(
                region.addr, region.device_Id, context, current=True
            ):
                return None
            error, base, size = self._driver.cuMemGetAddressRange(region.addr)
            if error:
                return None
            base = int(base)
            if base in self._allocations:
                return self._allocations[base]
            error, device = self._driver.cuDeviceGetUuid(region.device_Id)
            if error:
                return None
            error, handle = self._rt.cudaIpcGetMemHandle(base)
            if error:
                return None
            raw = ctypes.string_at(handle.getPtr(), self._rt.CUDA_IPC_HANDLE_SIZE)
            return _IpcAllocation(raw, base, size, device.bytes)

    def prepare_ipc(
        self,
        src: Sequence["_TransferRef"],
        dst: Sequence["_TransferRef"],
        ipc: _IpcWrite,
        resolve_peer: _ResolveRegion,
        *,
        agent: str,
        pools: Collection[RegionDescriptor],
        clock: Callable[[], float],
        deadline: float,
    ) -> _CudaBatch | None:
        """Prepare a peer write, releasing partial imports before fallback."""
        if not self.is_ipc_peer(ipc.identity) or not src or not dst:
            return None
        stream = None
        try:
            if ipc.guard is not None:
                if ipc.allocations or dst[0].framework or not src[0].framework:
                    return None
                batch = self.prepare_batch(src, dst, resolve_host=resolve_peer)
                if batch is None:
                    return None
                stream, sources, addresses, sizes = batch
                destinations = self._import_guard(
                    agent, stream, ipc.guard, pools, addresses, sizes, clock, deadline
                )
                return stream, sources, destinations, sizes
            if not dst[0].framework or not ipc.allocations:
                return None
            first = self._resolve_region(src[0])
            if first.mem_type != "DRAM":
                return None
            imports = _IpcImports(ipc, resolve_peer(dst[0]), clock, deadline)
            stream = self._acquire_ipc(imports.device_uuid)
            if stream is None:
                return None
            with self._activate(stream.context):
                batch = self.prepare_batch(src, dst, (resolve_peer, imports, stream))
            if batch is not None:
                return batch
        except _GuardLeaseRefused:
            # A rejected lease also rules out writing those slots through NIXL.
            if stream is not None:
                self.release(stream)
            raise
        except Exception:
            logger.debug("CUDA IPC setup unavailable", exc_info=True)
        if stream is not None:
            try:
                self.release(stream)
            except Exception as error:
                raise _IpcCleanupPending(stream) from error
        return None

    def _import_guard(
        self,
        agent: str,
        stream: _CudaStream,
        access: _PoolAccess,
        pools: Collection[RegionDescriptor],
        addresses: list[int],
        sizes: list[int],
        clock: Callable[[], float],
        deadline: float,
    ) -> list[int]:
        # Guard places all pools contiguously after the journal. Preserve
        # unused tails between pools by using their registered addresses.
        base = min(r.addr for r in pools)
        spans = sorted(zip(addresses, sizes))
        end = spans[-1][0] + spans[-1][1] - base
        if spans[0][0] < base or any(a + n > b for (a, n), (b, _) in pairwise(spans)):
            raise ValueError("invalid or overlapping Guard destinations")
        cached = self._guard_pools.get(agent)
        if cached is None:
            with self._activate(stream.context):
                pool = access.attach(_guard_timeout(clock, deadline))
                try:
                    if end > pool._spec.data_bytes:
                        raise ValueError("destination exceeds Guard pool")
                    if clock() >= deadline:
                        raise TimeoutError("expired before Guard registration")
                    (error,) = self._rt.cudaHostRegister(
                        pool.data_address,
                        pool._spec.data_bytes,
                        self._rt.cudaHostRegisterPortable,
                    )
                    if error:
                        raise RuntimeError(f"cudaHostRegister failed: {error}")
                except BaseException:
                    pool.close()
                    raise
                self._guard_pools[agent] = access, pool, stream.context
        else:
            lease, pool, _ = cached
            if lease != access:
                raise _GuardLeaseRefused(
                    "Guard lease changed without a metadata refresh"
                )
            if end > pool._spec.data_bytes:
                raise ValueError("destination exceeds Guard pool")
        delta = pool.data_address - base
        destinations = [addr + delta for addr in addresses]
        # Handback may have occurred since the last write or during registration.
        access.check(_guard_timeout(clock, deadline))
        return destinations

    def release_guard(self, agent: str) -> None:
        """Drop the peer mapping only after its transfers have drained."""
        cached = self._guard_pools.get(agent)
        if cached is None:
            return
        _, pool, context = cached
        with self._activate(context):
            (error,) = self._rt.cudaHostUnregister(pool.data_address)
            if error:
                raise RuntimeError(f"cudaHostUnregister failed: {error}")
            pool.close()
            del self._guard_pools[agent]

    def _acquire_ipc(self, device_uuid: bytes) -> _CudaStream | None:
        # CUDA_VISIBLE_DEVICES can reorder devices independently in each process.
        if len(device_uuid) != 16:
            return None
        if device_uuid in self._devices:
            return self._acquire(self._devices[device_uuid])
        if len(self._devices) < len(self._idle):
            for ordinal in range(len(self._idle)):
                error, device = self._driver.cuDeviceGetUuid(ordinal)
                if not error:
                    self._devices[device.bytes] = ordinal
            # Only a complete scan can establish that the target is hidden.
            if device_uuid in self._devices or len(self._devices) < len(self._idle):
                return self._acquire(self._devices.get(device_uuid))
        # Probe again after transient NVML failures. Active contexts can change
        # independently of the topology, so only cache the candidate ordinals.
        devices = self._nvlink_peers.get(device_uuid)
        if devices is None:
            devices, complete = _nvlink_devices(self._devices, device_uuid)
            if complete:
                if len(self._nvlink_peers) >= 128:
                    self._nvlink_peers.popitem(last=False)
                self._nvlink_peers[device_uuid] = devices
        for device in devices:
            if (stream := self._acquire(device)) is not None:
                return stream
        return None

    def _import_view(
        self,
        stream: _CudaStream,
        ipc: _IpcImports,
        region: RegionDescriptor,
        label: str,
    ) -> RegionDescriptor:
        """Open each allocation on first use, only for pieces the source serves."""
        if label != region.label and region.label in ipc.wildcards:
            return ipc.wildcards[region.label]
        allocation = ipc.allocation_for(region)
        if allocation.device_uuid != ipc.device_uuid:
            raise ValueError("CUDA IPC batch spans multiple devices")
        raw = allocation.handle
        if raw not in stream.imports:
            rt = self._rt
            if len(raw) != rt.CUDA_IPC_HANDLE_SIZE:
                raise ValueError("invalid CUDA IPC handle length")
            handle = rt.cudaIpcMemHandle_t()
            ctypes.memmove(handle.getPtr(), raw, len(raw))
            # Each new mapping must be closed even if the copy never launches.
            if ipc.clock() >= ipc.deadline:
                raise TimeoutError("expired before CUDA IPC import")
            error, ptr = rt.cudaIpcOpenMemHandle(
                handle, rt.cudaIpcMemLazyEnablePeerAccess
            )
            if error:
                raise RuntimeError(f"cudaIpcOpenMemHandle failed: {error}")
            # Retain even a failed validation until the import closes.
            stream.imports[raw] = int(ptr)
            error, base, size = self._driver.cuMemGetAddressRange(ptr)
            if error or int(base) != int(ptr) or size != allocation.size:
                raise ValueError("CUDA IPC mapping does not match exported extent")
        addr = stream.imports[raw] + (region.addr - allocation.base)
        view = msgspec.structs.replace(region, addr=addr)
        if label != region.label:
            ipc.wildcards[region.label] = view
        return view

    @contextmanager
    def _activate(self, context: Any) -> Iterator[None]:
        # Even with an explicit stream, the runtime can initialize GPU 0
        # when the progress thread has no current context.
        try:
            (error,) = self._driver.cuCtxPushCurrent(context)
        except Exception as exc:
            raise _CudaContextUnavailable("cuCtxPushCurrent failed") from exc
        if error:
            raise _CudaContextUnavailable(f"cuCtxPushCurrent failed: {error}")
        try:
            yield
        finally:
            # Retrying a failed pop could remove the caller's context.
            try:
                error, _ = self._driver.cuCtxPopCurrent()
                if error:
                    raise RuntimeError(f"cuCtxPopCurrent failed: {error}")
            except Exception as exc:
                raise _CudaContextLost("cannot pop CUDA context") from exc

    def submit(
        self,
        stream: _CudaStream,
        src: list[int],
        dst: list[int],
        sizes: list[int],
        *,
        clock: Callable[[], float],
        deadline: float,
    ) -> bool:
        """Return False if the deadline passed before launch."""
        with self._activate(stream.context):
            if clock() >= deadline:
                return False
            (error,) = self._rt.cudaMemcpyBatchAsync(
                dst, src, sizes, len(sizes), [self._attrs], [0], 1, stream.handle
            )
        if error:
            raise RuntimeError(f"cudaMemcpyBatchAsync failed: {error}")
        return True

    def poll(self, stream: _CudaStream) -> bool:
        with self._activate(stream.context):
            (error,) = self._rt.cudaStreamQuery(stream.handle)
            if error == self._rt.cudaError_t.cudaErrorNotReady:
                return False
            if error:
                raise RuntimeError(f"cudaStreamQuery failed: {error}")
            if stream.imports:
                self._close_imports(stream)
        self._idle[stream.device].append(stream)
        return True

    def release(self, stream: _CudaStream) -> None:
        if stream.imports:
            with self._activate(stream.context):
                self._close_imports(stream)
        self._idle[stream.device].append(stream)

    def _close_imports(self, stream: _CudaStream) -> None:
        imports = stream.imports
        # Keep each mapping until its close succeeds so progress can retry.
        while imports:
            ptr = next(reversed(imports.values()))
            (error,) = self._rt.cudaIpcCloseMemHandle(ptr)
            if error:
                raise RuntimeError(f"cudaIpcCloseMemHandle failed: {error}")
            imports.popitem()

    def close(self) -> None:
        while self._guard_pools:
            self.release_guard(next(iter(self._guard_pools)))
        for streams in self._idle:
            while streams:
                stream = streams.pop()
                try:
                    with self._activate(stream.context):
                        (error,) = self._rt.cudaStreamDestroy(stream.handle)
                    if error:
                        logger.warning("cudaStreamDestroy failed: %s", error)
                except Exception:
                    logger.warning("cudaStreamDestroy failed", exc_info=True)


def _guard_timeout(clock: Callable[[], float], deadline: float) -> float:
    remaining = deadline - clock()
    if remaining <= 0:
        raise TimeoutError("expired before Guard access")
    return min(remaining, _GUARD_OPEN_TIMEOUT)
