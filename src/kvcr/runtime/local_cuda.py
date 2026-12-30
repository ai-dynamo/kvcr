# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional CUDA 13 copies owned by the progress thread."""

import ctypes
import ctypes.util
import logging
import os
import time
import types
import weakref
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from operator import itemgetter
from typing import TYPE_CHECKING, Any

import numpy as np

from ..types import RegionDescriptor

if TYPE_CHECKING:
    from .progress import _CompactCopy, _RegionMaps, _TransferRef

_ResolveRegion = Callable[["_TransferRef"], RegionDescriptor]
_MAX_GEOMETRY_CACHE = 256
_SLOT_INDEX = itemgetter(1)
_CUDA_SUCCESS = 0
_CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1

logger = logging.getLogger(__name__)


class _CudaMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CudaMemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _CudaMemLocation),
        ("dstLocHint", _CudaMemLocation),
        ("flags", ctypes.c_uint),
    ]


def _load_ctypes_cudart() -> Any | None:
    if ctypes.sizeof(ctypes.c_void_p) != 8 or ctypes.sizeof(ctypes.c_size_t) != 8:
        return None
    lib_name = ctypes.util.find_library("cudart") or "libcudart.so"
    try:
        lib = ctypes.CDLL(lib_name)
    except OSError:
        return None
    if not hasattr(lib, "cudaMemcpyBatchAsync"):
        return None
    try:
        lib.cudaMemcpyBatchAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_CudaMemcpyAttributes),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.cudaMemcpyBatchAsync.restype = ctypes.c_int
    except AttributeError:
        return None
    return lib


def _coalesce_contiguous(
    src: np.ndarray, dst: np.ndarray, sizes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if src.size <= 1:
        return src, dst, sizes
    cont = (src[1:] == src[:-1] + sizes[:-1]) & (dst[1:] == dst[:-1] + sizes[:-1])
    if not bool(cont.any()):
        return src, dst, sizes
    starts = np.empty(src.size, dtype=np.bool_)
    starts[0] = True
    starts[1:] = ~cont
    idx = np.flatnonzero(starts)
    return src[idx], dst[idx], np.add.reduceat(sizes, idx)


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
    sizes_arr: np.ndarray


class _CudaContextUnavailable(RuntimeError):
    """The stream's context could not be activated before the runtime call."""


class _CudaContextLost(BaseException):
    """Bypass per-operation error handlers. Even NIXL cleanup is unsafe."""


@dataclass(slots=True)
class _CudaStream:
    device: int
    handle: Any
    context: Any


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
        *,
        ctypes_lib: Any | None = None,
    ) -> None:
        self._rt = runtime
        self._driver = driver
        self._ct_lib = ctypes_lib
        self._resolve_region = resolve_region
        self._idle: list[list[_CudaStream]] = [[] for _ in range(devices)]
        self._allocation_contexts: dict[int, Any] = {}
        self._high_priority: dict[int, int] = {}
        if ctypes_lib is not None:
            self._ct_attr = _CudaMemcpyAttributes(
                srcAccessOrder=_CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM,
                srcLocHint=_CudaMemLocation(0, 0),
                dstLocHint=_CudaMemLocation(0, 0),
                flags=0,
            )
            self._ct_attr_idx = ctypes.c_size_t(0)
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
        self._attrs = runtime.cudaMemcpyAttributes()
        self._attrs.srcAccessOrder = (
            runtime.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        )

    @classmethod
    def create(
        cls, regions: "_RegionMaps", resolve_region: _ResolveRegion
    ) -> "_CudaCopier | None":
        framework, pools = regions
        if (
            not pools
            or not any(r.mem_type == "VRAM" for r in framework.values())
            or os.getenv("KVCR_LOCAL_CUDA_BATCH", "1") == "0"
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
            ctypes_lib = (
                _load_ctypes_cudart() if isinstance(runtime, types.ModuleType) else None
            )
            return cls(runtime, driver, count, resolve_region, ctypes_lib=ctypes_lib)
        except Exception:
            logger.debug("CUDA batch copies unavailable", exc_info=True)
            return None

    def register_pools(self, regions: "_RegionMaps") -> None:
        """Pin local DRAM once. NIXL registration alone may leave it pageable."""
        rt = self._rt
        started = time.monotonic()
        registered_bytes = 0
        framework, pools = regions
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
        self, src: Sequence["_TransferRef"], dst: Sequence["_TransferRef"]
    ) -> tuple[_CudaStream, list[int], list[int], list[int]] | None:
        """Resolve a single-device batch in copy order, respecting region strides."""
        if not src or len(src) != len(dst):
            return None
        deliver = dst[0].framework
        gpu, host = (dst, src) if deliver else (src, dst)
        device = None
        resolved: dict[str, tuple[RegionDescriptor, RegionDescriptor]] = {}
        gpu_addrs, host_addrs, sizes, vram_addrs = [], [], [], []
        for gpu_ref, host_ref in zip(gpu, host):
            label = gpu_ref.label
            if label != host_ref.label or not gpu_ref.framework or host_ref.framework:
                return None
            # Local refs are validated at ingress or allocated by the pool.
            # Resolve each label once, but check every index before copying.
            pair = resolved.get(label)
            gpu_index, host_index = gpu_ref.element_index, host_ref.element_index
            if pair is None:
                pair = self._region_pair(gpu_ref, host_ref, device)
                if pair is None:
                    return None
                vram, dram = resolved[label] = pair
                device = vram.device_Id
                vram_addrs.append(vram.addr)
            else:
                vram, dram = pair
                if (
                    type(gpu_index) is not int
                    or not 0 <= gpu_index < vram.count
                    or type(host_index) is not int
                    or not 0 <= host_index < dram.count
                ):
                    raise ValueError(
                        "memory reference element_index is outside its region"
                    )
            gpu_addrs.append(vram.addr + gpu_index * (vram.stride or vram.size))
            host_addrs.append(dram.addr + host_index * dram.size)
            sizes.append(vram.size)
        return self._finish_batch(
            device,
            gpu_addrs,
            host_addrs,
            sizes,
            deliver,
            vram_addrs,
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
                _TransferRef(endpoint, 0, label, True),
                _TransferRef(endpoint, 0, label, False),
                device,
            )
            if pair is None:
                return None
            vram, dram = pair
            device = vram.device_Id
            gpu_bases.append(vram.addr)
            gpu_strides.append(vram.stride or vram.size)
            dram_bases.append(dram.addr)
            dram_sizes.append(dram.size)
            gpu_counts.append(vram.count)
            dram_counts.append(dram.count)
        assert device is not None
        return _CompactGeometry(
            device=device,
            vram_addrs=tuple(dict.fromkeys(gpu_bases)),
            gpu_bases=np.asarray(gpu_bases, dtype=np.uint64),
            gpu_strides=np.asarray(gpu_strides, dtype=np.uint64),
            dram_bases=np.asarray(dram_bases, dtype=np.uint64),
            dram_sizes=np.asarray(dram_sizes, dtype=np.uint64),
            dram_counts=np.asarray(dram_counts, dtype=np.int64),
            gpu_min_count=min(gpu_counts),
            dram_min_count=min(dram_counts),
            sizes_list=dram_sizes,
            sizes_arr=np.asarray(dram_sizes, dtype=np.uint64),
        )

    def prepare_compact_batch(
        self, compact: "_CompactCopy"
    ) -> (
        tuple[
            _CudaStream,
            list[int] | np.ndarray,
            list[int] | np.ndarray,
            list[int] | np.ndarray,
        ]
        | None
    ):
        """Build native arrays (layer-major coalesced) for H2D/D2H from cached geometry."""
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
        # Transpose to (p, k) so contiguous pages within a layer coalesce cleanly.
        gpu_arr = np.ascontiguousarray((geom.gpu_bases + fw_u * geom.gpu_strides).T).ravel()
        host_arr = np.ascontiguousarray((geom.dram_bases + dram_u * geom.dram_sizes).T).ravel()
        sizes_arr = np.repeat(geom.sizes_arr, k)
        src_arr, dst_arr = (host_arr, gpu_arr) if compact.deliver else (gpu_arr, host_arr)
        src_arr, dst_arr, sizes_arr = _coalesce_contiguous(src_arr, dst_arr, sizes_arr)
        if self._ct_lib is not None:
            return self._finish_batch_arrays(
                geom.device, src_arr, dst_arr, sizes_arr, geom.vram_addrs
            )
        return self._finish_batch_arrays(
            geom.device,
            src_arr.tolist(),
            dst_arr.tolist(),
            sizes_arr.tolist(),
            geom.vram_addrs,
        )

    def _region_pair(
        self, gpu: "_TransferRef", host: "_TransferRef", device: int | None
    ) -> tuple[RegionDescriptor, RegionDescriptor] | None:
        vram = self._resolve_region(gpu)
        if vram.mem_type != "VRAM" or (device is not None and vram.device_Id != device):
            return None
        dram = self._resolve_region(host)
        if dram.mem_type != "DRAM" or vram.size != dram.size:
            return None
        return vram, dram

    def _finish_batch_arrays(
        self,
        device: int | None,
        src: list[int] | np.ndarray,
        dst: list[int] | np.ndarray,
        sizes: list[int] | np.ndarray,
        vram_addrs: Collection[int],
    ) -> (
        tuple[
            _CudaStream,
            list[int] | np.ndarray,
            list[int] | np.ndarray,
            list[int] | np.ndarray,
        ]
        | None
    ):
        if device is None or not 0 <= device < len(self._idle):
            return None
        idle = self._idle[device]
        if not idle and not self._create_stream(device):
            return None
        for addr in vram_addrs:
            if not self._compatible(addr, idle[-1]):
                return None
        return idle.pop(), src, dst, sizes

    def _finish_batch(
        self,
        device: int | None,
        gpu_addrs: list[int],
        host_addrs: list[int],
        sizes: list[int],
        deliver: bool,
        vram_addrs: Collection[int],
    ) -> tuple[_CudaStream, list[int], list[int], list[int]] | None:
        src, dst = (host_addrs, gpu_addrs) if deliver else (gpu_addrs, host_addrs)
        return self._finish_batch_arrays(device, src, dst, sizes, vram_addrs)

    def _compatible(self, addr: int, stream: _CudaStream) -> bool:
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
                with self._activate(stream.context):
                    error, attrs = self._rt.cudaPointerGetAttributes(addr)
                if error:
                    raise RuntimeError(f"cudaPointerGetAttributes failed: {error}")
                if (
                    attrs.type != self._rt.cudaMemoryType.cudaMemoryTypeDevice
                    or attrs.device != stream.device
                ):
                    return False
                owner = stream.context
            self._allocation_contexts[addr] = owner
        return owner == stream.context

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

    def _create_stream(self, device: int) -> bool:
        if not self._primary_active(device):
            return False
        with self._device(device) as context:
            priority = self._high_priority.get(device)
            if priority is None and hasattr(self._rt, "cudaDeviceGetStreamPriorityRange"):
                try:
                    p_err, least, greatest = self._rt.cudaDeviceGetStreamPriorityRange()
                    if not p_err:
                        priority = min(least, greatest)
                        self._high_priority[device] = priority
                except Exception:
                    priority = None
            if priority is not None and hasattr(self._rt, "cudaStreamCreateWithPriority"):
                error, stream = self._rt.cudaStreamCreateWithPriority(
                    self._rt.cudaStreamNonBlocking, priority
                )
            else:
                error, stream = self._rt.cudaStreamCreateWithFlags(
                    self._rt.cudaStreamNonBlocking
                )
            if error:
                raise RuntimeError(f"cudaStreamCreate failed: {error}")
            # Keep ownership even if restoring the previous context fails.
            self._idle[device].append(_CudaStream(device, stream, context))
        return True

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
        src: list[int] | np.ndarray,
        dst: list[int] | np.ndarray,
        sizes: list[int] | np.ndarray,
        *,
        clock: Callable[[], float],
        deadline: float,
    ) -> bool:
        """Return False if the deadline passed before launch."""
        with self._activate(stream.context):
            if clock() >= deadline:
                return False
            if self._ct_lib is not None and isinstance(src, np.ndarray):
                error = self._ct_lib.cudaMemcpyBatchAsync(
                    dst.ctypes.data_as(ctypes.c_void_p),
                    src.ctypes.data_as(ctypes.c_void_p),
                    sizes.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_size_t(sizes.size),
                    ctypes.byref(self._ct_attr),
                    ctypes.byref(self._ct_attr_idx),
                    ctypes.c_size_t(1),
                    ctypes.c_void_p(int(stream.handle)),
                )
            else:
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
        self.release(stream)
        return True

    def release(self, stream: _CudaStream) -> None:
        self._idle[stream.device].append(stream)

    def close(self) -> None:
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
