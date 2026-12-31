# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional CUDA 13 copies owned by the progress thread."""

import ctypes
import logging
import os
import select
import socket
import time
import uuid
import weakref
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import chain
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np

from ..types import RegionDescriptor
from .cuda_ipc import _connect_lease, _ExportLeases

if TYPE_CHECKING:
    from .progress import (
        _CompactCopy,
        _DeliveryBatch,
        _RegionMaps,
        _TransferRef,
        _TransferState,
    )

_ResolveRegion = Callable[["_TransferRef"], RegionDescriptor]
_Vector = list[int] | np.ndarray
_MAX_GEOMETRY_CACHE = 256
# For small IPC batches, building NumPy vectors costs more than passing lists.
_IPC_VECTOR_THRESHOLD = 256
_SLOT_INDEX = itemgetter(1)
_PROCESS_TOKEN = uuid.uuid4()
_IpcIdentity = tuple[bytes, bytes]
_NVML_P2P_CAPS_INDEX_WRITE = 1
_NVML_P2P_CAPS_INDEX_NVLINK = 2
_NVML_P2P_STATUS_UNKNOWN = 6

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class _CompactGeometry:
    """Cached registration geometry for one (endpoint, labels) layout."""

    device: int
    vram_addrs: tuple[int, ...]
    gpu_bases: np.ndarray
    gpu_strides: np.ndarray
    dram_bases: np.ndarray
    dram_sizes: np.ndarray
    dram_counts: np.ndarray
    gpu_min_count: int
    dram_min_count: int
    sizes_list: list[int]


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
            if device_uuid == target:
                continue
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


class _IpcWrite(msgspec.Struct, frozen=True):
    identity: _IpcIdentity
    allocations: tuple[_IpcAllocation, ...]
    lease: bytes = b""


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
        self.cached: dict[_IpcAllocation, int] = {}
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
    imports: dict[_IpcAllocation, int] = field(default_factory=dict)
    lease: bytes = b""


@dataclass(slots=True)
class _CachedImports:
    token: bytes
    peer: socket.socket
    mappings: dict[int, tuple[Any, dict[_IpcAllocation, int]]] = field(
        default_factory=dict
    )

    def for_stream(self, stream: _CudaStream) -> dict[_IpcAllocation, int]:
        if stream.device not in self.mappings:
            self.mappings[stream.device] = stream.context, {}
        return self.mappings[stream.device][1]


# VRAM, DRAM and their effective strides, resolved once per label.
_RegionPair = tuple[RegionDescriptor, RegionDescriptor, int, int]
_CudaBatch = tuple[_CudaStream, _Vector, _Vector, _Vector]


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
        self._driver_copy = self._load_cu_memcpy_batch()
        self_ref = weakref.ref(self)

        @lru_cache(maxsize=_MAX_GEOMETRY_CACHE)
        def _compact_geometry(
            endpoint: str, labels: tuple[str, ...]
        ) -> _CompactGeometry | None:
            copier = self_ref()
            return (
                None
                if copier is None
                else copier._build_compact_geometry(endpoint, labels)
            )

        self._compact_geometry = _compact_geometry
        self._registered_pools: list[int] = []
        self._pool_context: Any = None
        self.ipc_identity = (
            _ipc_identity() if os.getenv("KVCR_CUDA_IPC") == "1" else None
        )
        self._exports: dict[str, _IpcAllocation] = {}
        self._allocations: dict[int, _IpcAllocation] = {}
        self._leases: _ExportLeases | None = None
        self._imports: dict[str, _CachedImports] = {}
        self._logged_lease_fallback = False
        self._lease_poll = select.poll()
        self._next_lease_poll = 0.0
        self._devices: dict[bytes, int] = {}
        self._nvlink_peers: OrderedDict[bytes, tuple[int, ...]] = OrderedDict()
        self._attrs = runtime.cudaMemcpyAttributes()
        self._attrs.srcAccessOrder = (
            runtime.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        )

    def _load_cu_memcpy_batch(self) -> Any | None:
        """Bind driver cuMemcpyBatchAsync_v2 (CUDA 13 8-arg ABI, no failIdx)."""
        # TODO: replace ctypes once cuda-bindings 13.5+ NumPy buffer support stabilizes.
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        if ctypes.sizeof(ptr) != 8 or ctypes.sizeof(size) != 8:
            return None
        driver = self._driver
        try:
            cuda_ver = driver.CUDA_VERSION
            if not isinstance(cuda_ver, int) or cuda_ver // 1000 != 13:
                return None
            err, drv_ver = driver.cuDriverGetVersion()
            if err or int(drv_ver) < 13000:
                return None
            attrs_cls = (
                getattr(driver, "CUmemcpyAttributes_v1", None)
                or driver.CUmemcpyAttributes
            )
            dr_attrs = attrs_cls()
            dr_attrs.srcAccessOrder = (
                driver.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
            )
            attrs_ptr = dr_attrs.getPtr()
            if not isinstance(attrs_ptr, int) or attrs_ptr <= 0:
                return None
            fn = ctypes.CDLL("libcuda.so.1").cuMemcpyBatchAsync_v2
            fn.argtypes = (ptr, ptr, ptr, size, ptr, ctypes.POINTER(size), size, ptr)
            fn.restype = ctypes.c_int
        except Exception:
            return None
        # Keep the wrapper alive so _ct_attrs_ptr (from getPtr()) stays valid.
        self._driver_attrs = dr_attrs
        self._ct_attrs_ptr = attrs_ptr
        self._ct_attr_idx = size(0)
        return fn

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

    def register_pools(self, regions: "_RegionMaps") -> None:
        """Pin local DRAM once. NIXL registration alone may leave it pageable."""
        rt = self._rt
        started = time.monotonic()
        registered_bytes = 0
        framework, pools = regions
        if not pools or not self.has_vram:
            return
        vram = [
            r
            for r in framework.values()
            if r.mem_type == "VRAM" and 0 <= r.device_Id < len(self._idle)
        ]
        gpu_pools = {r.label.partition(":")[0] for r in vram}
        devices = {r.device_Id for r in vram}
        try:
            device = next((d for d in devices if self._primary_active(d)), None)
            if device is None:
                logger.info("CUDA registration skipped: no active primary context")
                return
            with self._device(device) as context:
                self._pool_context = context
                for name, pool in pools.items():
                    if name not in gpu_pools:
                        continue
                    size = pool.size * pool.count
                    (error,) = rt.cudaHostRegister(
                        pool.addr, size, rt.cudaHostRegisterPortable
                    )
                    # A caller may already own the registration. Release only ours.
                    if not error:
                        self._registered_pools.append(pool.addr)
                        registered_bytes += size
                    elif error != rt.cudaError_t.cudaErrorHostMemoryAlreadyRegistered:
                        logger.warning(
                            "cudaHostRegister failed for pool %r: %s", name, error
                        )
        except Exception:
            logger.warning("CUDA host registration failed", exc_info=True)
        if registered_bytes:
            logger.info(
                "KVCR CUDA host registration pools=%d size=%.3f GiB elapsed=%.3fs",
                len(self._registered_pools),
                registered_bytes / (1 << 30),
                time.monotonic() - started,
            )

    def prepare_batch(
        self,
        src: Sequence["_TransferRef"],
        dst: Sequence["_TransferRef"],
        peer: tuple[_ResolveRegion, _IpcImports, _CudaStream] | None = None,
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
        device = None
        resolved: dict[str, _RegionPair] = {}
        gpu_addrs, host_addrs, sizes, vram_addrs = [], [], [], []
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
                pair = self._region_pair(resolve_gpu(gpu_ref), host_ref, device)
                if pair is None:
                    return None
                vram, dram, gpu_stride, host_stride = pair
                device = vram.device_Id
                if peer is not None:
                    vram = self._import_view(stream, imports, vram, label)
                    pair = vram, dram, gpu_stride, host_stride
                else:
                    vram_addrs.append(vram.addr)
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
            device,
            gpu_addrs,
            host_addrs,
            sizes,
            deliver,
            vram_addrs,
            stream,
        )

    def _build_compact_geometry(
        self, endpoint: str, labels: tuple[str, ...]
    ) -> _CompactGeometry | None:
        from .progress import _TransferRef

        device = None
        gpu_bases: list[int] = []
        gpu_strides: list[int] = []
        dram_bases: list[int] = []
        dram_sizes: list[int] = []
        gpu_counts: list[int] = []
        dram_counts: list[int] = []
        for label in labels:
            pair = self._region_pair(
                self._resolve_region(_TransferRef(endpoint, 0, label)),
                _TransferRef(endpoint, 0, label, False),
                device,
            )
            if pair is None:
                return None
            vram, dram, gpu_stride, _ = pair
            device = vram.device_Id
            gpu_bases.append(vram.addr)
            gpu_strides.append(gpu_stride)
            dram_bases.append(dram.addr)
            dram_sizes.append(dram.size)
            gpu_counts.append(vram.count)
            dram_counts.append(dram.count)
        assert device is not None
        dram_sizes_arr = np.asarray(dram_sizes, dtype=np.uint64)
        dram_sizes_arr.setflags(write=False)
        return _CompactGeometry(
            device=device,
            vram_addrs=tuple(dict.fromkeys(gpu_bases)),
            gpu_bases=np.asarray(gpu_bases, dtype=np.uint64),
            gpu_strides=np.asarray(gpu_strides, dtype=np.uint64),
            dram_bases=np.asarray(dram_bases, dtype=np.uint64),
            dram_sizes=dram_sizes_arr,
            dram_counts=np.asarray(dram_counts, dtype=np.int64),
            gpu_min_count=min(gpu_counts),
            dram_min_count=min(dram_counts),
            sizes_list=dram_sizes,
        )

    def prepare_compact_batch(self, compact: "_CompactCopy") -> _CudaBatch | None:
        """Build batch addresses for H2D/D2H from cached region geometry."""
        k = len(compact.fw_indices)
        p = len(compact.labels)
        total = k * p
        if not total or len(compact.slot_rows) != k:
            return None
        geom = self._compact_geometry(compact.endpoint, compact.labels)
        if geom is None:
            return None
        fw_idx = np.fromiter(compact.fw_indices, dtype=np.int64, count=k)
        dram_2d = np.fromiter(
            map(_SLOT_INDEX, chain.from_iterable(compact.slot_rows)),
            dtype=np.int64,
            count=total,
        ).reshape(k, p)
        if int(fw_idx.min()) < 0 or int(fw_idx.max()) >= geom.gpu_min_count:
            raise ValueError("memory reference element_index is outside its region")
        if int(dram_2d.min()) < 0 or (
            int(dram_2d.max()) >= geom.dram_min_count
            and bool(np.any(dram_2d >= geom.dram_counts))
        ):
            raise ValueError("memory reference element_index is outside its region")
        fw_u = fw_idx.view(np.uint64)[:, None]
        dram_u = dram_2d.view(np.uint64)
        gpu_arr = (geom.gpu_bases + fw_u * geom.gpu_strides).ravel()
        host_arr = (geom.dram_bases + dram_u * geom.dram_sizes).ravel()
        if self._driver_copy is None:
            gpu_arr, host_arr = gpu_arr.tolist(), host_arr.tolist()
            sizes: _Vector = geom.sizes_list * k
        elif k == 1:
            sizes = geom.dram_sizes
        else:
            sizes = np.full((k, p), geom.dram_sizes, dtype=np.uint64).ravel()
        return self._finish_batch(
            geom.device,
            gpu_arr,
            host_arr,
            sizes,
            compact.deliver,
            geom.vram_addrs,
        )

    def _region_pair(
        self, vram: RegionDescriptor, host: "_TransferRef", device: int | None
    ) -> _RegionPair | None:
        if vram.mem_type != "VRAM" or (device is not None and vram.device_Id != device):
            return None
        dram = self._resolve_region(host)
        if dram.mem_type != "DRAM" or vram.size != dram.size:
            return None
        return vram, dram, vram.stride or vram.size, dram.stride or dram.size

    def _finish_batch(
        self,
        device: int | None,
        gpu_addrs: _Vector,
        host_addrs: _Vector,
        sizes: _Vector,
        deliver: bool,
        vram_addrs: Collection[int],
        stream: _CudaStream | None = None,
    ) -> _CudaBatch | None:
        if stream is None:
            stream = self._acquire(device, vram_addrs)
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
        vram_addrs: Collection[int] = (),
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
        for addr in vram_addrs:
            if not self._compatible(addr, device, idle[-1].context):
                return None
        return idle.pop()

    def is_ipc_peer(self, peer: _IpcIdentity | None) -> bool:
        local = self.ipc_identity
        return bool(
            local
            and peer
            and local[0] == peer[0]
            and len(peer[1]) == 16
            and local[1] != peer[1]
        )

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
        if self._leases is None:
            with suppress(OSError):
                self._leases = _ExportLeases()
        return _IpcWrite(
            self.ipc_identity,
            tuple(allocations),
            self._leases.token if self._leases else b"",
        )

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
        dst: "Sequence[_TransferRef] | _DeliveryBatch",
        ipc: _IpcWrite,
        resolve_peer: _ResolveRegion,
        *,
        agent: str,
        clock: Callable[[], float],
        deadline: float,
    ) -> _CudaBatch | None:
        """Prepare a peer write, releasing partial imports before fallback."""
        from .progress import _DeliveryBatch, _TransferRef

        if (
            not self.is_ipc_peer(ipc.identity)
            or not src
            or not dst
            or not ipc.allocations
        ):
            return None
        target = (
            _TransferRef(dst.endpoint, 0, dst.labels[0])
            if isinstance(dst, _DeliveryBatch)
            else dst[0]
        )
        if not target.framework:
            return None
        first = self._resolve_region(src[0])
        if first.mem_type != "DRAM":
            return None
        stream = None
        try:
            imports = _IpcImports(ipc, resolve_peer(target), clock, deadline)
            stream = self._acquire_ipc(imports.device_uuid)
            if stream is None:
                return None
            cache = self._imports.get(agent)
            if cache is not None and cache.token == ipc.lease:
                imports.cached = cache.for_stream(stream)
            with self._activate(stream.context):
                if isinstance(dst, _DeliveryBatch):
                    batch = self._prepare_ipc_rows(
                        src, dst, resolve_peer, imports, stream
                    )
                else:
                    batch = self.prepare_batch(
                        src, dst, (resolve_peer, imports, stream)
                    )
            if batch is not None:
                stream.lease = ipc.lease
                return batch
        except Exception:
            with suppress(Exception):
                logger.debug("CUDA IPC setup unavailable", exc_info=True)
        if stream is not None:
            try:
                self.release(stream)
            except Exception as error:
                raise _IpcCleanupPending(stream) from error
        return None

    def _prepare_ipc_rows(
        self,
        src: Sequence["_TransferRef"],
        dst: "_DeliveryBatch",
        resolve_peer: _ResolveRegion,
        imports: _IpcImports,
        stream: _CudaStream,
    ) -> _CudaBatch | None:
        """Resolve each imported column once, then emit addresses in key order."""
        if len(src) != len(dst) * len(dst.labels):
            return None
        device = None
        columns = []
        sizes = []
        # Wire indices are nonnegative, so the largest one bounds every row.
        last = dst.refs_for_element(max(dst.element_indices))
        for ref, host in zip(last, src):
            if host.label != ref.label:
                return None
            pair = self._region_pair(resolve_peer(ref), host, device)
            if pair is None:
                return None
            vram, dram, gpu_stride, host_stride = pair
            device = vram.device_Id
            view = self._import_view(stream, imports, vram, ref.label)
            columns.append((ref.label, view.addr, gpu_stride, dram, host_stride))
            sizes.append(vram.size)

        vectorize = self._driver_copy is not None and len(src) >= _IPC_VECTOR_THRESHOLD
        if vectorize:
            slots = []
        else:
            gpu_addrs, host_addrs = [], []
        framework = src[0].framework
        hosts = iter(src)
        for index in dst.element_indices:
            for label, base, stride, dram, host_stride in columns:
                host = next(hosts)
                if host.label != label or host.framework is not framework:
                    return None
                slot = host.element_index
                if type(slot) is not int or not 0 <= slot < dram.count:
                    raise ValueError(
                        "memory reference element_index is outside its region"
                    )
                if vectorize:
                    slots.append(slot)
                else:
                    gpu_addrs.append(base + index * stride)
                    host_addrs.append(dram.addr + slot * host_stride)
        if not vectorize:
            return stream, host_addrs, gpu_addrs, sizes * len(dst)

        # Imported addresses can change between leases. Framework DRAM may
        # have a stride different from the copy size.
        gpu_bases, gpu_strides, host_bases, host_strides = np.asarray(
            [(gpu, stride, dram.addr, step) for _, gpu, stride, dram, step in columns],
            dtype=np.uint64,
        ).T
        shape = len(dst), len(columns)
        rows = np.asarray(dst.element_indices, dtype=np.uint64)[:, None]
        indices = np.asarray(slots, dtype=np.uint64).reshape(shape)
        return (
            stream,
            (host_bases + indices * host_strides).ravel(),
            (gpu_bases + rows * gpu_strides).ravel(),
            np.full(shape, sizes, dtype=np.uint64).ravel(),
        )

    def _acquire_ipc(self, device_uuid: bytes) -> _CudaStream | None:
        # CUDA_VISIBLE_DEVICES can reorder devices independently in each process.
        if len(device_uuid) != 16:
            return None
        if device_uuid not in self._devices and len(self._devices) < len(self._idle):
            for ordinal in range(len(self._idle)):
                error, device = self._driver.cuDeviceGetUuid(ordinal)
                if not error:
                    self._devices[device.bytes] = ordinal
        # A visible GPU may have no active primary context in this worker.
        direct = self._acquire(self._devices.get(device_uuid))
        if direct is not None or len(self._devices) < len(self._idle):
            return direct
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
        ptr = ipc.cached.get(allocation) or stream.imports.get(allocation)
        if ptr is None:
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
            stream.imports[allocation] = int(ptr)
            error, base, size = self._driver.cuMemGetAddressRange(ptr)
            if error or int(base) != int(ptr) or size != allocation.size:
                raise ValueError("CUDA IPC mapping does not match exported extent")
        addr = int(ptr) + (region.addr - allocation.base)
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
        src: _Vector,
        dst: _Vector,
        sizes: _Vector,
        *,
        clock: Callable[[], float],
        deadline: float,
    ) -> bool:
        """Return False if the deadline passed before launch."""
        native = self._driver_copy is not None and isinstance(src, np.ndarray)
        if native and not (src.size == dst.size == sizes.size):
            raise ValueError("mismatched batch descriptor array lengths")
        with self._activate(stream.context):
            if clock() >= deadline:
                return False
            if native:
                error = self._driver_copy(
                    dst.ctypes.data,
                    src.ctypes.data,
                    sizes.ctypes.data,
                    sizes.size,
                    self._ct_attrs_ptr,
                    ctypes.byref(self._ct_attr_idx),
                    1,
                    int(stream.handle),
                )
            else:
                (error,) = self._rt.cudaMemcpyBatchAsync(
                    dst, src, sizes, len(sizes), [self._attrs], [0], 1, stream.handle
                )
        if error:
            api = "cudaMemcpyBatchAsync"
            if native:
                api = "cuMemcpyBatchAsync_v2"
                with suppress(Exception):
                    res = self._driver.CUresult(error)
                    error = getattr(res, "name", res)
            raise RuntimeError(f"{api} failed: {error}")
        return True

    def poll(self, stream: _CudaStream, agent: str | None = None) -> bool:
        with self._activate(stream.context):
            (error,) = self._rt.cudaStreamQuery(stream.handle)
            if error == self._rt.cudaError_t.cudaErrorNotReady:
                return False
            if error:
                raise RuntimeError(f"cudaStreamQuery failed: {error}")
            if stream.imports:
                if agent:
                    self._cache_imports(agent, stream)
                self._close_imports(stream.imports)
        stream.lease = b""
        self._idle[stream.device].append(stream)
        return True

    def release(self, stream: _CudaStream) -> None:
        if stream.imports:
            with self._activate(stream.context):
                self._close_imports(stream.imports)
        stream.lease = b""
        self._idle[stream.device].append(stream)

    def _cache_imports(self, agent: str, stream: _CudaStream) -> None:
        # Subscribe before write_done so the exporter can revoke at close.
        cache = self._imports.get(agent)
        if cache is None and (peer := _connect_lease(stream.lease)) is not None:
            self._lease_poll.register(peer, select.POLLIN)
            cache = self._imports[agent] = _CachedImports(stream.lease, peer)
        if cache is not None and cache.token == stream.lease:
            cached = cache.for_stream(stream)
            # Overlapping first writes may each have opened the same handle.
            for allocation in tuple(stream.imports):
                if allocation not in cached:
                    cached[allocation] = stream.imports.pop(allocation)
        elif not self._logged_lease_fallback:
            self._logged_lease_fallback = True
            with suppress(Exception):
                logger.info(
                    "KVCR CUDA IPC lease unavailable for %s, opening and closing "
                    "imports per write",
                    agent,
                )

    def poll_leases(self, transfers: dict[int, "_TransferState"]) -> None:
        if not self._imports or time.monotonic() < self._next_lease_poll:
            return
        self._next_lease_poll = time.monotonic() + 0.02
        expired = self._lease_poll.poll(0)
        if expired:
            fds = {fd for fd, _ in expired}
            for agent, cache in list(self._imports.items()):
                if cache.peer.fileno() in fds and not any(
                    isinstance(t.handle, _CudaStream) and t.remote_side_agent == agent
                    for t in transfers.values()
                ):
                    # Failed closes retain ownership and retry on the next poll.
                    with suppress(Exception):
                        self.release_imports(agent)

    def release_imports(self, agent: str) -> None:
        cache = self._imports.get(agent)
        if cache is None:
            return
        for context, mappings in cache.mappings.values():
            with self._activate(context):
                self._close_imports(mappings)
        self._lease_poll.unregister(cache.peer)
        with cache.peer, suppress(OSError):
            cache.peer.sendall(b"+")
        del self._imports[agent]

    def _close_imports(self, imports: dict[_IpcAllocation, int]) -> None:
        # Keep each mapping until its close succeeds so progress can retry.
        while imports:
            ptr = next(reversed(imports.values()))
            (error,) = self._rt.cudaIpcCloseMemHandle(ptr)
            if error:
                raise RuntimeError(f"cudaIpcCloseMemHandle failed: {error}")
            imports.popitem()

    def close(self) -> None:
        # Release our imports first, including when both peers close together.
        for agent in list(self._imports):
            self.release_imports(agent)
        if self._leases is not None:
            self._leases.close()
        self._compact_geometry.cache_clear()
        for streams in self._idle:
            while streams:
                stream = streams.pop()
                try:
                    with self._activate(stream.context):
                        (error,) = self._rt.cudaStreamDestroy(stream.handle)
                    if error:
                        with suppress(Exception):
                            logger.warning("cudaStreamDestroy failed: %s", error)
                except Exception:
                    with suppress(Exception):
                        logger.warning("cudaStreamDestroy failed", exc_info=True)

        if not self._registered_pools:
            return
        failure = None
        pending = []
        with self._activate(self._pool_context):
            for addr in reversed(self._registered_pools):
                try:
                    (error,) = self._rt.cudaHostUnregister(addr)
                    if error:
                        raise RuntimeError(f"cudaHostUnregister failed: {error}")
                except Exception as exc:
                    pending.append(addr)
                    if failure is None:
                        failure = exc
            self._registered_pools = pending
        if failure is not None:
            raise failure
