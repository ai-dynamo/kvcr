# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Optional CUDA 13 copies owned by the progress thread."""

import ctypes
import logging
import os
import time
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
_Vector = list[int] | np.ndarray
_MAX_GEOMETRY_CACHE = 256
_SLOT_INDEX = itemgetter(1)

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


class _CudaContextUnavailable(RuntimeError):
    """The stream's context could not be activated before the runtime call."""


class _CudaContextLost(BaseException):
    """Bypass per-operation error handlers. Even NIXL cleanup is unsafe."""


@dataclass(slots=True)
class _CudaStream:
    device: int
    handle: Any
    context: Any
    polls_to_recheck: int = 0


class _CudaCopier:
    """Lend a nonblocking stream exclusively to each outstanding batch.

    A successful stream query fences just that batch, even if submission
    raised after enqueueing work. Only idle streams can be reused.
    """

    def __init__(
        self, runtime: Any, driver: Any, devices: int, resolve_region: _ResolveRegion
    ) -> None:
        self._rt = runtime
        self._driver = driver
        self._resolve_region = resolve_region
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
            return cls(runtime, driver, count, resolve_region)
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

    def prepare_compact_batch(
        self, compact: "_CompactCopy"
    ) -> tuple[_CudaStream, _Vector, _Vector, _Vector] | None:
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
        self, gpu: "_TransferRef", host: "_TransferRef", device: int | None
    ) -> tuple[RegionDescriptor, RegionDescriptor] | None:
        vram = self._resolve_region(gpu)
        if vram.mem_type != "VRAM" or (device is not None and vram.device_Id != device):
            return None
        dram = self._resolve_region(host)
        if dram.mem_type != "DRAM" or vram.size != dram.size:
            return None
        return vram, dram

    def _finish_batch(
        self,
        device: int | None,
        gpu_addrs: _Vector,
        host_addrs: _Vector,
        sizes: _Vector,
        deliver: bool,
        vram_addrs: Collection[int],
    ) -> tuple[_CudaStream, _Vector, _Vector, _Vector] | None:
        if device is None or not 0 <= device < len(self._idle):
            return None
        idle = self._idle[device]
        if not idle and not self._create_stream(device):
            return None
        for addr in vram_addrs:
            if not self._compatible(addr, idle[-1]):
                return None
        stream = idle.pop()
        # Launch already gets an immediate poll. A delivery often finishes
        # during the next query, just before the progress loop would sleep.
        stream.polls_to_recheck = 2 if deliver else 0
        if deliver:
            return stream, host_addrs, gpu_addrs, sizes
        return stream, gpu_addrs, host_addrs, sizes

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
            error, stream = self._rt.cudaStreamCreateWithFlags(
                self._rt.cudaStreamNonBlocking
            )
            if error:
                raise RuntimeError(f"cudaStreamCreateWithFlags failed: {error}")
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

    def poll(
        self, stream: _CudaStream, clock: Callable[[], float] | None, deadline: float
    ) -> bool:
        with self._activate(stream.context):
            (error,) = self._rt.cudaStreamQuery(stream.handle)
            if (
                stream.polls_to_recheck
                and error == self._rt.cudaError_t.cudaErrorNotReady
            ):
                stream.polls_to_recheck -= 1
                # If the operation expired, let its next progress pass latch
                # failure before draining the stream, even if it is ready now.
                if (
                    not stream.polls_to_recheck
                    and clock is not None
                    and clock() < deadline
                ):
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
