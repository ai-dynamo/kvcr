# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Threaded progress and NIXL transfer lifecycle for KVCR backends."""

import ctypes
import ctypes.util
import logging
import operator
import os
import queue
import select
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import chain
from multiprocessing.connection import Connection
from typing import Annotated, Any

import msgspec
import numpy as np
from nixl import nixl_agent, nixl_agent_config, nixlRemoteDisconnectError

from .. import _nvtx
from ..types import BlockKey, OpEntryResult, OpEntryStatus, Reason, RegionDescriptor

logger = logging.getLogger(__name__)
_REAL_NIXL_AGENT = nixl_agent

_CUDA_SUCCESS = 0
_CUDA_ERROR_NOT_READY = 600
_CUDA_STREAM_NON_BLOCKING = 0x01
_CUDA_EVENT_DISABLE_TIMING = 0x02
_CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
_CUDA_MIN_BATCH_RUNTIME_VERSION = 13000
_CUDA_EVENT_POOL_MAX = 128

_GET_REF_INDEX = operator.attrgetter("element_index")
_GET_REF_LABEL = operator.attrgetter("label")
_GET_REF_FRAMEWORK = operator.attrgetter("framework")


@dataclass(slots=True)
class _NamespaceRegionTable:
    """Precomputed vectorized region lookup for one catalog namespace."""

    label_to_id: dict[str, int]
    addrs: np.ndarray
    strides: np.ndarray
    sizes: np.ndarray
    counts: np.ndarray
    devices: np.ndarray
    mem_types: tuple[str, ...]
    single_mem_type: str | None
    single_device: int | None
    single_size: int | None


def _build_namespace_table(
    registered: dict[str, RegionDescriptor],
) -> _NamespaceRegionTable:
    items = list(registered.items())
    label_to_id = {label: idx for idx, (label, _) in enumerate(items)}
    n = len(items)
    addrs = np.empty(n, dtype=np.uint64)
    strides = np.empty(n, dtype=np.uint64)
    sizes = np.empty(n, dtype=np.uint64)
    counts = np.empty(n, dtype=np.int64)
    devices = np.empty(n, dtype=np.int32)
    mem_types_list: list[str] = []
    for idx, (_, r) in enumerate(items):
        addrs[idx] = r.addr
        strides[idx] = r.stride or r.size
        sizes[idx] = r.size
        counts[idx] = r.count
        devices[idx] = r.device_Id
        mem_types_list.append(r.mem_type)
    mem_types = tuple(mem_types_list)
    unique_mems = set(mem_types)
    unique_devs = set(int(d) for d in devices) if n else set()
    unique_sizes = set(int(s) for s in sizes) if n else set()
    return _NamespaceRegionTable(
        label_to_id=label_to_id,
        addrs=addrs,
        strides=strides,
        sizes=sizes,
        counts=counts,
        devices=devices,
        mem_types=mem_types,
        single_mem_type=next(iter(unique_mems)) if len(unique_mems) == 1 else None,
        single_device=next(iter(unique_devs)) if len(unique_devs) == 1 else None,
        single_size=next(iter(unique_sizes)) if len(unique_sizes) == 1 else None,
    )


class _CudaMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CudaMemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _CudaMemLocation),
        ("dstLocHint", _CudaMemLocation),
        ("flags", ctypes.c_uint),
    ]


class _LocalCudaBatchCopier:
    """CUDA 13 cudaMemcpyBatchAsync fast-path for same-process DRAM<->VRAM copies.

    Owned exclusively by the single ``_KVCRProgress`` thread: maintains one
    high-priority H2D stream and one background D2H stream per GPU device,
    plus a per-device pool of timing-disabled completion events.
    """

    def __init__(self, lib: Any, runtime_version: int, device_count: int) -> None:
        self._lib = lib
        self._runtime_version = runtime_version
        self._device_count = device_count
        self._current_device: int | None = None
        self._streams: dict[int, tuple[int, int]] = {}
        self._free_events: dict[int, list[int]] = {}
        self._attr = _CudaMemcpyAttributes(
            srcAccessOrder=_CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            srcLocHint=_CudaMemLocation(0, 0),
            dstLocHint=_CudaMemLocation(0, 0),
            flags=0,
        )
        self._attr_idx = ctypes.c_size_t(0)
        self._logged_devices: set[int] = set()

    @classmethod
    def create(cls) -> "_LocalCudaBatchCopier | None":
        toggle = os.environ.get("KVCR_LOCAL_CUDA_BATCH", "1").strip().lower()
        if toggle in ("0", "false", "off", "no"):
            logger.info("KVCR local CUDA batch copier disabled via KVCR_LOCAL_CUDA_BATCH")
            return None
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
            lib.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
            lib.cudaRuntimeGetVersion.restype = ctypes.c_int
            lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
            lib.cudaGetDeviceCount.restype = ctypes.c_int
            lib.cudaSetDevice.argtypes = [ctypes.c_int]
            lib.cudaSetDevice.restype = ctypes.c_int
            lib.cudaDeviceGetStreamPriorityRange.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.cudaDeviceGetStreamPriorityRange.restype = ctypes.c_int
            lib.cudaStreamCreateWithPriority.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint,
                ctypes.c_int,
            ]
            lib.cudaStreamCreateWithPriority.restype = ctypes.c_int
            lib.cudaStreamCreateWithFlags.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint,
            ]
            lib.cudaStreamCreateWithFlags.restype = ctypes.c_int
            lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
            lib.cudaStreamDestroy.restype = ctypes.c_int
            lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
            lib.cudaStreamSynchronize.restype = ctypes.c_int
            lib.cudaEventCreateWithFlags.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint,
            ]
            lib.cudaEventCreateWithFlags.restype = ctypes.c_int
            lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.cudaEventRecord.restype = ctypes.c_int
            lib.cudaEventQuery.argtypes = [ctypes.c_void_p]
            lib.cudaEventQuery.restype = ctypes.c_int
            lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
            lib.cudaEventDestroy.restype = ctypes.c_int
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
            lib.cudaGetErrorString.argtypes = [ctypes.c_int]
            lib.cudaGetErrorString.restype = ctypes.c_char_p
        except AttributeError:
            return None

        runtime_version = ctypes.c_int(0)
        if lib.cudaRuntimeGetVersion(ctypes.byref(runtime_version)) != _CUDA_SUCCESS:
            return None
        if runtime_version.value < _CUDA_MIN_BATCH_RUNTIME_VERSION:
            return None
        device_count = ctypes.c_int(0)
        if lib.cudaGetDeviceCount(ctypes.byref(device_count)) != _CUDA_SUCCESS:
            return None
        if device_count.value <= 0:
            return None
        return cls(lib, runtime_version.value, device_count.value)

    @property
    def device_count(self) -> int:
        return self._device_count

    def error_string(self, rc: int) -> str:
        raw = self._lib.cudaGetErrorString(rc)
        return raw.decode("utf-8", errors="replace") if raw else f"cudaError({rc})"

    def _set_device(self, device_id: int) -> None:
        if self._current_device == device_id:
            return
        rc = self._lib.cudaSetDevice(device_id)
        if rc != _CUDA_SUCCESS:
            raise RuntimeError(
                f"cudaSetDevice({device_id}) failed: {self.error_string(rc)} (rc={rc})"
            )
        self._current_device = device_id

    def _get_stream(self, device_id: int, *, is_h2d: bool) -> int:
        pair = self._streams.get(device_id)
        if pair is None:
            self._set_device(device_id)
            least = ctypes.c_int(0)
            greatest = ctypes.c_int(0)
            use_priority = (
                self._lib.cudaDeviceGetStreamPriorityRange(
                    ctypes.byref(least), ctypes.byref(greatest)
                )
                == _CUDA_SUCCESS
                and greatest.value != least.value
            )
            h2d = ctypes.c_void_p()
            d2h = ctypes.c_void_p()
            if use_priority:
                rc_h2d = self._lib.cudaStreamCreateWithPriority(
                    ctypes.byref(h2d), _CUDA_STREAM_NON_BLOCKING, greatest.value
                )
                rc_d2h = self._lib.cudaStreamCreateWithPriority(
                    ctypes.byref(d2h), _CUDA_STREAM_NON_BLOCKING, least.value
                )
            else:
                rc_h2d = self._lib.cudaStreamCreateWithFlags(
                    ctypes.byref(h2d), _CUDA_STREAM_NON_BLOCKING
                )
                rc_d2h = self._lib.cudaStreamCreateWithFlags(
                    ctypes.byref(d2h), _CUDA_STREAM_NON_BLOCKING
                )
            if rc_h2d != _CUDA_SUCCESS or rc_d2h != _CUDA_SUCCESS:
                if rc_h2d == _CUDA_SUCCESS and h2d.value:
                    self._lib.cudaStreamDestroy(h2d)
                if rc_d2h == _CUDA_SUCCESS and d2h.value:
                    self._lib.cudaStreamDestroy(d2h)
                err_rc = rc_h2d if rc_h2d != _CUDA_SUCCESS else rc_d2h
                raise RuntimeError(
                    f"CUDA stream creation failed on device={device_id}: "
                    f"{self.error_string(err_rc)} (rc={err_rc})"
                )
            pair = (int(h2d.value), int(d2h.value))
            self._streams[device_id] = pair
            if device_id not in self._logged_devices:
                self._logged_devices.add(device_id)
                logger.info(
                    "KVCR local CUDA batch copier active on device=%d "
                    "(CUDA %d.%d, priority_streams=%s)",
                    device_id,
                    self._runtime_version // 1000,
                    (self._runtime_version % 1000) // 10,
                    use_priority,
                )
        return pair[0] if is_h2d else pair[1]

    def _acquire_event(self, device_id: int) -> int:
        pool = self._free_events.get(device_id)
        if pool:
            return pool.pop()
        self._set_device(device_id)
        ev = ctypes.c_void_p()
        rc = self._lib.cudaEventCreateWithFlags(
            ctypes.byref(ev), _CUDA_EVENT_DISABLE_TIMING
        )
        if rc != _CUDA_SUCCESS:
            raise RuntimeError(
                f"cudaEventCreateWithFlags failed on device={device_id}: "
                f"{self.error_string(rc)} (rc={rc})"
            )
        return int(ev.value)

    def submit(
        self,
        device_id: int,
        *,
        is_h2d: bool,
        dsts: np.ndarray,
        srcs: np.ndarray,
        sizes: np.ndarray,
    ) -> int:
        self._set_device(device_id)
        stream = self._get_stream(device_id, is_h2d=is_h2d)
        event = self._acquire_event(device_id)
        rc = self._lib.cudaMemcpyBatchAsync(
            dsts.ctypes.data,
            srcs.ctypes.data,
            sizes.ctypes.data,
            len(sizes),
            ctypes.byref(self._attr),
            ctypes.byref(self._attr_idx),
            1,
            stream,
        )
        if rc != _CUDA_SUCCESS:
            self.release_event(device_id, event)
            raise RuntimeError(
                f"cudaMemcpyBatchAsync failed on device={device_id} "
                f"(count={len(sizes)}, h2d={is_h2d}): "
                f"{self.error_string(rc)} (rc={rc})"
            )
        rc = self._lib.cudaEventRecord(event, stream)
        if rc != _CUDA_SUCCESS:
            self._lib.cudaStreamSynchronize(stream)
            self.release_event(device_id, event)
            raise RuntimeError(
                f"cudaEventRecord failed on device={device_id}: "
                f"{self.error_string(rc)} (rc={rc})"
            )
        return event

    def query_event(self, device_id: int, event: int) -> int:
        self._set_device(device_id)
        return int(self._lib.cudaEventQuery(event))

    def release_event(self, device_id: int, event: int) -> None:
        pool = self._free_events.setdefault(device_id, [])
        if len(pool) < _CUDA_EVENT_POOL_MAX:
            pool.append(event)
            return
        self._set_device(device_id)
        rc = self._lib.cudaEventDestroy(event)
        if rc != _CUDA_SUCCESS:
            logger.warning(
                "cudaEventDestroy failed on device=%d: %s (rc=%d)",
                device_id,
                self.error_string(rc),
                rc,
            )

    def close(self) -> None:
        for device_id, pool in list(self._free_events.items()):
            try:
                self._set_device(device_id)
            except RuntimeError:
                logger.warning(
                    "cudaSetDevice(%d) failed during event cleanup",
                    device_id,
                    exc_info=True,
                )
                continue
            for ev in pool:
                rc = self._lib.cudaEventDestroy(ev)
                if rc != _CUDA_SUCCESS:
                    logger.warning(
                        "cudaEventDestroy failed on device=%d during close: %s (rc=%d)",
                        device_id,
                        self.error_string(rc),
                        rc,
                    )
        self._free_events.clear()
        for device_id, (h2d, d2h) in list(self._streams.items()):
            try:
                self._set_device(device_id)
            except RuntimeError:
                logger.warning(
                    "cudaSetDevice(%d) failed during stream cleanup",
                    device_id,
                    exc_info=True,
                )
                continue
            for stream in (h2d, d2h):
                rc = self._lib.cudaStreamDestroy(stream)
                if rc != _CUDA_SUCCESS:
                    logger.warning(
                        "cudaStreamDestroy failed on device=%d during close: %s (rc=%d)",
                        device_id,
                        self.error_string(rc),
                        rc,
                    )
        self._streams.clear()
        self._current_device = None
_SUCCESS_RESULT = OpEntryResult(OpEntryStatus.SUCCESS)
_FAILED_RESULT = OpEntryResult(OpEntryStatus.FAILED)
_TIMEOUT_RESULT = OpEntryResult(OpEntryStatus.TIMEOUT, reason=Reason.DEADLINE.value)
_DROPPED_RESULT = OpEntryResult(OpEntryStatus.DROPPED)
_IDLE_WAIT_SECONDS = 0.001
# Bound latency for work without wakeup notifications.
_IDLE_WAIT_MAX_SECONDS = 0.02
_OP_CLEANUP_TIMEOUT_SECONDS = 5.0
_JOIN_TIMEOUT_SECONDS = 10.0
_STARTUP_TIMEOUT_SECONDS = 60.0
_PREPARE_LOG_INTERVAL_SECONDS = 10.0
_RELEASE_LOG_INTERVAL_SECONDS = 1.0
_STOP = object()


def _wait_for_wake(wake_fd: int, timeout: float) -> bool:
    """Wait for input when only local submissions can arrive."""
    # poll(), unlike select(), accepts descriptors numbered past FD_SETSIZE.
    poller = select.poll()
    poller.register(wake_fd, select.POLLIN)
    return bool(poller.poll(timeout * 1000))


_OpId = tuple[str, Any]
_RegionMaps = tuple[dict[str, RegionDescriptor], dict[str, RegionDescriptor]]


class _MemDescriptor(msgspec.Struct, frozen=True):
    """Raw memory addresses or file offsets for FILE transfers."""

    mem_type: str
    addr: int
    size: int
    device_Id: int


class _TransferRef(msgspec.Struct, frozen=True, gc=False):
    """An element in an agent's framework or KVCR-owned registered memory."""

    # Cached per served piece of a local DRAM block. It holds only atomics, so it
    # is untracked (gc=False) and keeps the cache that holds it untracked too.

    end_point_name: Annotated[str, msgspec.Meta(min_length=1)]
    element_index: Annotated[int, msgspec.Meta(ge=0)]
    label: str = ""
    framework: bool = True


def _resolve_region(
    ref: _TransferRef, regions: _RegionMaps, agent_name: str
) -> RegionDescriptor:
    if not isinstance(ref, _TransferRef):
        raise ValueError("memory transfers require _TransferRef entries")
    if ref.end_point_name != agent_name:
        raise ValueError("memory reference has the wrong owning agent")
    if type(ref.framework) is not bool:
        raise ValueError("memory reference framework selector must be a bool")
    if not isinstance(ref.label, str):
        raise ValueError("memory reference label must be a string")
    framework, kvcr = regions
    if ref.framework:
        region = framework.get(ref.label)
        if region is None and ":" in ref.label:
            region = framework.get(ref.label.partition(":")[0] + ":*")
    else:
        region = kvcr.get(ref.label.partition(":")[0])
    if region is None:
        owner = "framework" if ref.framework else "KVCR"
        raise ValueError(f"no {owner} registration for {ref.label!r}")
    if type(ref.element_index) is not int or not 0 <= ref.element_index < region.count:
        raise ValueError("memory reference element_index is outside its region")
    return region


@dataclass(slots=True)
class _TransferState:
    """Hold one progress-owned transfer handle (NIXL or local CUDA batch)."""

    handle: Any
    remote_side_agent: str
    capture_telemetry: bool = False
    outcome: bool | None = None
    telemetry: Any | None = None
    next_release_log_at: float = 0.0
    trace: _nvtx._LifecycleTrace | None = None
    cuda_device_id: int | None = None


@dataclass
class _Op:
    """Identity and block dependencies shared by all KVCR operations."""

    op_id: _OpId
    keys: frozenset[BlockKey]


class _ProgressOp(_Op, ABC):
    """An operation that can be owned and advanced by progress."""

    @abstractmethod
    def progress(
        self, progress: "_KVCRProgress", event: object | None
    ) -> tuple[bool, bool]:
        """Return whether the operation completed and whether work occurred."""

    def close(self, progress: "_KVCRProgress") -> bool:
        return True


_Initialize = Callable[["_KVCRProgress"], None]
_Poll = Callable[["_KVCRProgress", list[object]], tuple[dict[object, object], bool]]
_Flush = Callable[[], list[object]]
_Close = Callable[[], None]


class _KVCRProgress:
    """Run backend progress on one exclusively owning thread."""

    def __init__(
        self,
        initialize: _Initialize,
        poll: _Poll,
        flush: _Flush,
        close: _Close,
        *,
        dram_backends: list[str] = [],
        batch_size: int = 64,
        nixl_agent_name: str | None = None,
        nixl_listen_port: int | None = None,
        memory_regions: _RegionMaps | None = None,
        startup_timeout_seconds: float | None = None,
        wait_for_input: Callable[[int, float], bool] = _wait_for_wake,
        needs_poll: Callable[[], bool] | None = None,
        on_completed: Callable[[], None] | None = None,
    ) -> None:
        if batch_size < 0:
            raise ValueError("batch_size must be non-negative")
        self._initialize = initialize
        self._poll = poll
        self._flush = flush
        self._close = close
        self._batch_size = batch_size or sys.maxsize
        self._nixl_agent_name = nixl_agent_name
        self._nixl_agent: Any | None = None
        self._local_cuda_copier: _LocalCudaBatchCopier | None = None
        self._active_transfers: dict[int, _TransferState] = {}
        self._disconnected_remote_agents: set[str] = set()
        self._next_transfer_id = 0
        self._nixl_listen_port = nixl_listen_port
        self._dram_backends = dram_backends
        self._memory_regions = (
            memory_regions if memory_regions is not None else ({}, {})
        )
        self._memory_registrations: list[Any] = []
        self._prepared: dict[
            str, dict[str, tuple[Any, tuple[dict[str, int], dict[str, int]]]]
        ] = {}
        self._catalogs: dict[str, tuple[str, _RegionMaps]] = {}
        self._region_tables: dict[
            str, tuple[_NamespaceRegionTable, _NamespaceRegionTable]
        ] = {}
        self._nixl_agent_metadata: bytes | None = None
        self._submissions: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._completed: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._completed_backlog: deque[object] = deque()
        self._in_flight_ops: dict[_OpId, _ProgressOp] = {}
        self._ready = threading.Event()
        self._prepare_ready = threading.Event()
        self._activate = threading.Event()
        self._wait_for_input = wait_for_input
        # Backend retries may need polling without a wakeup signal.
        self._needs_poll = needs_poll
        self._on_completed = on_completed
        self._wake_pipe: tuple[Connection, Connection, int] | None = None
        self._close_requested = False
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="kvcr-progress",
        )
        self._failure: BaseException | None = None
        self._stop_requested = False
        self._startup_stage = "thread startup"
        self._startup_timeout_seconds = startup_timeout_seconds

    @property
    def nixl_agent(self) -> Any:
        agent = self._nixl_agent
        if agent is None:
            raise RuntimeError("KVCR NIXL agent is not initialized")
        return agent

    @property
    def nixl_agent_metadata(self) -> bytes | None:
        return self._nixl_agent_metadata

    @property
    def nixl_agent_name(self) -> str:
        name = self._nixl_agent_name
        if not name:
            raise RuntimeError("KVCR NIXL agent name is not configured")
        return name

    def poll_transfer(
        self,
        transfer_id: int,
        *,
        require_completion: bool = False,
    ) -> tuple[bool, Any | None] | None:
        """Advance a transfer and return its result after releasing its handle."""
        state = self._active_transfers.get(transfer_id)
        if state is None:
            raise KeyError(f"unknown transfer {transfer_id}")
        if state.cuda_device_id is not None:
            return self._poll_local_cuda_transfer(
                transfer_id, state, require_completion=require_completion
            )
        agent = self.nixl_agent
        outcome = state.outcome
        if outcome is None or (require_completion and not outcome):
            try:
                xfer_state = agent.check_xfer_state(state.handle)
            except Exception as error:
                if isinstance(error, nixlRemoteDisconnectError):
                    self._disconnected_remote_agents.add(state.remote_side_agent)
                    # NIXL keeps this as the handle's final status; releasing it
                    # cancels any request still queued on the failed endpoint.
                    require_completion = False
                if state.outcome is not False:
                    logger.warning("NIXL transfer progress failed", exc_info=True)
                xfer_state = "ERR"
            if state.trace is not None:
                if xfer_state == "DONE":
                    state.trace.mark(
                        "nixl.done_observed",
                        once=True,
                        transfer_id=transfer_id,
                        status=_nvtx.Status.SUCCESS,
                    )
                elif xfer_state not in ("PROC", "PEND"):
                    state.trace.mark(
                        "nixl.write.error",
                        once=True,
                        transfer_id=transfer_id,
                        status=_nvtx.Status.FAILED,
                        reason=Reason.PROGRESS_ERROR,
                    )
            # Releasing a pending NIXL/UCX handle can leave DMA running and lose
            # its completion signal. Retain it until native access has stopped.
            # TODO: Enable timeout cancellation for NIXL backends that guarantee
            # cancellation stops native access before releasing the handle.
            if require_completion and xfer_state != "DONE":
                if xfer_state not in ("PROC", "PEND"):
                    state.outcome = False
                return None
            pending = xfer_state in ("PROC", "PEND")
            if pending:
                return None
            outcome = xfer_state == "DONE" and state.outcome is not False
            state.outcome = outcome
        if outcome and state.capture_telemetry:
            get_telemetry = getattr(agent, "get_xfer_telemetry", None)
            if get_telemetry is not None:
                try:
                    state.telemetry = get_telemetry(state.handle)
                except Exception:
                    logger.debug("NIXL telemetry failed", exc_info=True)
            state.capture_telemetry = False
        if not self._release_transfer(transfer_id, state):
            return None
        return bool(outcome), state.telemetry

    def submit_transfer(
        self,
        operation: str,
        local_descriptors: Sequence[_TransferRef] | Sequence[_MemDescriptor],
        remote_descriptors: Sequence[_TransferRef] | Sequence[_MemDescriptor],
        *,
        remote_side_agent: str,
        backend: str | None = None,
        notif_msg: bytes = b"",
        capture_telemetry: bool = False,
        trace: _nvtx._LifecycleTrace | None = None,
    ) -> tuple[int, bool]:
        """Submit aligned descriptors validated at ingress or constructed internally."""
        pushed = trace.push("nixl.write.submit") if trace is not None else False
        try:
            if not local_descriptors or not remote_descriptors:
                raise ValueError("NIXL transfer descriptors must be non-empty")
            if not isinstance(remote_side_agent, str) or not remote_side_agent:
                raise ValueError("NIXL remote-side agent must be non-empty")
            if (
                self._local_cuda_copier is not None
                and remote_side_agent == self._nixl_agent_name
                and not notif_msg
                and not capture_telemetry
                and operation in ("WRITE", "READ")
                and isinstance(local_descriptors[0], _TransferRef)
                and isinstance(remote_descriptors[0], _TransferRef)
            ):
                resolved = self._resolve_local_cuda_batch(
                    operation,
                    local_descriptors,
                    remote_descriptors,
                    remote_side_agent,
                )
                if resolved is not None:
                    return self._submit_local_cuda_transfer(
                        resolved,
                        remote_side_agent=remote_side_agent,
                        trace=trace,
                    )
            agent = self.nixl_agent
            if any(
                isinstance(descriptors[0], _MemDescriptor)
                and descriptors[0].mem_type == "FILE"
                for descriptors in (local_descriptors, remote_descriptors)
            ):
                handle = agent.initialize_xfer(
                    operation,
                    self._make_transfer_descriptors(local_descriptors),
                    self._make_transfer_descriptors(remote_descriptors),
                    remote_side_agent,
                    notif_msg=notif_msg,
                    backends=[backend] if backend else [],
                )
            else:
                local, local_indices = self._prepared_indices("", local_descriptors)
                remote, remote_indices = self._prepared_indices(
                    remote_side_agent, remote_descriptors
                )
                handle = agent.make_prepped_xfer(
                    operation,
                    local,
                    local_indices,
                    remote,
                    remote_indices,
                    notif_msg=notif_msg,
                    backends=[backend] if backend else [],
                )
            if handle is None:
                raise RuntimeError("NIXL transfer creation returned None")
            self._next_transfer_id += 1
            transfer_id = self._next_transfer_id
            state = _TransferState(
                handle, remote_side_agent, capture_telemetry, trace=trace
            )
            self._active_transfers[transfer_id] = state
            if trace is not None:
                trace.start("nixl.write", transfer_id=transfer_id)
            submitted = True
            try:
                post_state = agent.transfer(handle)
                if post_state == "DONE":
                    state.outcome = True
                elif post_state == "ERR":
                    state.outcome = False
                    submitted = False
                elif post_state not in ("PROC", "PEND"):
                    submitted = False
                    logger.warning(
                        "NIXL transfer returned unexpected state %r", post_state
                    )
            except Exception as error:
                if isinstance(error, nixlRemoteDisconnectError):
                    self._disconnected_remote_agents.add(state.remote_side_agent)
                submitted = False
                logger.warning("NIXL transfer submission was ambiguous", exc_info=True)
            if trace is not None:
                if submitted:
                    post_status, post_reason = _nvtx.Status.PENDING, Reason.NONE
                elif state.outcome is False:
                    post_status, post_reason = (
                        _nvtx.Status.REJECTED,
                        Reason.SUBMIT_REJECTED,
                    )
                else:
                    post_status, post_reason = (
                        _nvtx.Status.AMBIGUOUS,
                        Reason.SUBMIT_AMBIGUOUS,
                    )
                trace.mark(
                    "nixl.write.posted",
                    once=True,
                    transfer_id=transfer_id,
                    status=post_status,
                    reason=post_reason,
                )
                if state.outcome is True:
                    trace.mark(
                        "nixl.done_observed",
                        once=True,
                        transfer_id=transfer_id,
                        status=_nvtx.Status.SUCCESS,
                    )
            return transfer_id, submitted
        except Exception:
            if trace is not None:
                trace.reject("nixl.write.rejected", Reason.CREATE_ERROR)
            raise
        finally:
            if trace is not None:
                trace.tracer.pop(pushed)

    def _resolve_local_cuda_batch(
        self,
        operation: str,
        local_descriptors: Sequence[_TransferRef],
        remote_descriptors: Sequence[_TransferRef],
        remote_side_agent: str,
    ) -> tuple[int, bool, np.ndarray, np.ndarray, np.ndarray] | None:
        copier = self._local_cuda_copier
        n = len(local_descriptors)
        if copier is None or n != len(remote_descriptors):
            return None
        local_catalog = self._catalogs.get("")
        remote_catalog = self._catalogs.get(remote_side_agent)
        if local_catalog is None or remote_catalog is None:
            return None
        if operation == "WRITE":
            src_refs, (src_owner, src_regions) = local_descriptors, local_catalog
            dst_refs, (dst_owner, dst_regions) = remote_descriptors, remote_catalog
            src_tables = self._region_tables.get("")
            dst_tables = self._region_tables.get(remote_side_agent)
        else:
            src_refs, (src_owner, src_regions) = remote_descriptors, remote_catalog
            dst_refs, (dst_owner, dst_regions) = local_descriptors, local_catalog
            src_tables = self._region_tables.get(remote_side_agent)
            dst_tables = self._region_tables.get("")

        first_src_ref = src_refs[0]
        first_dst_ref = dst_refs[0]
        first_src = _resolve_region(first_src_ref, src_regions, src_owner)
        first_dst = _resolve_region(first_dst_ref, dst_regions, dst_owner)
        src_mem_type = first_src.mem_type
        dst_mem_type = first_dst.mem_type
        if src_mem_type == "DRAM" and dst_mem_type == "VRAM":
            is_h2d = True
            device_id = first_dst.device_Id
        elif src_mem_type == "VRAM" and dst_mem_type == "DRAM":
            is_h2d = False
            device_id = first_src.device_Id
        else:
            return None
        if not 0 <= device_id < copier.device_count:
            return None
        if first_src.size != first_dst.size:
            return None

        resolved = self._resolve_local_cuda_fast(
            n,
            src_refs,
            dst_refs,
            first_src_ref.framework,
            first_dst_ref.framework,
            src_mem_type,
            dst_mem_type,
            device_id,
            is_h2d,
            src_tables,
            dst_tables,
        )
        if resolved is None:
            resolved = self._resolve_local_cuda_slow(
                src_refs,
                dst_refs,
                src_owner,
                src_regions,
                dst_owner,
                dst_regions,
                first_src,
                first_dst,
                src_mem_type,
                dst_mem_type,
                device_id,
                is_h2d,
            )
        if resolved is None:
            return None
        srcs, dsts, sizes = resolved
        if len(sizes) > 1:
            adj = (srcs[1:] == srcs[:-1] + sizes[:-1]) & (
                dsts[1:] == dsts[:-1] + sizes[:-1]
            )
            if adj.any():
                starts = np.empty(len(sizes), dtype=np.bool_)
                starts[0] = True
                starts[1:] = ~adj
                idx = np.flatnonzero(starts)
                srcs = np.ascontiguousarray(srcs[idx])
                dsts = np.ascontiguousarray(dsts[idx])
                sizes = np.add.reduceat(sizes, idx)
        return device_id, is_h2d, dsts, srcs, sizes

    def _resolve_local_cuda_fast(
        self,
        n: int,
        src_refs: Sequence[_TransferRef],
        dst_refs: Sequence[_TransferRef],
        src_fw: bool,
        dst_fw: bool,
        src_mem_type: str,
        dst_mem_type: str,
        device_id: int,
        is_h2d: bool,
        src_tables: tuple[_NamespaceRegionTable, _NamespaceRegionTable] | None,
        dst_tables: tuple[_NamespaceRegionTable, _NamespaceRegionTable] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if src_tables is None or dst_tables is None:
            return None
        s_tbl = src_tables[0 if src_fw else 1]
        d_tbl = dst_tables[0 if dst_fw else 1]
        if (
            s_tbl.single_mem_type != src_mem_type
            or d_tbl.single_mem_type != dst_mem_type
        ):
            return None
        vram_tbl = d_tbl if is_h2d else s_tbl
        if vram_tbl.single_device != device_id:
            return None
        try:
            if set(map(_GET_REF_FRAMEWORK, src_refs)) != {src_fw}:
                return None
            if set(map(_GET_REF_FRAMEWORK, dst_refs)) != {dst_fw}:
                return None
            s_raw = list(map(_GET_REF_INDEX, src_refs))
            d_raw = list(map(_GET_REF_INDEX, dst_refs))
            if set(map(type, s_raw)) != {int} or set(map(type, d_raw)) != {int}:
                return None
            s_ids = np.fromiter(
                map(s_tbl.label_to_id.__getitem__, map(_GET_REF_LABEL, src_refs)),
                dtype=np.intp,
                count=n,
            )
            d_ids = np.fromiter(
                map(d_tbl.label_to_id.__getitem__, map(_GET_REF_LABEL, dst_refs)),
                dtype=np.intp,
                count=n,
            )
        except (KeyError, TypeError, AttributeError):
            return None

        s_idxs = np.array(s_raw, dtype=np.int64)
        d_idxs = np.array(d_raw, dtype=np.int64)
        if (s_idxs < 0).any() or (s_idxs >= s_tbl.counts[s_ids]).any():
            raise ValueError("memory reference element_index is outside its region")
        if (d_idxs < 0).any() or (d_idxs >= d_tbl.counts[d_ids]).any():
            raise ValueError("memory reference element_index is outside its region")

        if s_tbl.single_size is not None and s_tbl.single_size == d_tbl.single_size:
            sizes = np.full(n, s_tbl.single_size, dtype=np.uint64)
        else:
            s_sizes = s_tbl.sizes[s_ids]
            d_sizes = d_tbl.sizes[d_ids]
            if not np.array_equal(s_sizes, d_sizes):
                return None
            sizes = s_sizes

        srcs = s_tbl.addrs[s_ids] + s_idxs.astype(np.uint64, copy=False) * s_tbl.strides[s_ids]
        dsts = d_tbl.addrs[d_ids] + d_idxs.astype(np.uint64, copy=False) * d_tbl.strides[d_ids]
        return srcs, dsts, sizes

    def _resolve_local_cuda_slow(
        self,
        src_refs: Sequence[_TransferRef],
        dst_refs: Sequence[_TransferRef],
        src_owner: str,
        src_regions: _RegionMaps,
        dst_owner: str,
        dst_regions: _RegionMaps,
        first_src: RegionDescriptor,
        first_dst: RegionDescriptor,
        src_mem_type: str,
        dst_mem_type: str,
        device_id: int,
        is_h2d: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        first_src_ref = src_refs[0]
        first_dst_ref = dst_refs[0]
        src_cache: tuple[dict[str, tuple[int, int, int, int, int]], ...] = ({}, {})
        dst_cache: tuple[dict[str, tuple[int, int, int, int, int]], ...] = ({}, {})
        first_src_stride = first_src.stride or first_src.size
        first_dst_stride = first_dst.stride or first_dst.size
        src_cache[0 if first_src_ref.framework else 1][first_src_ref.label] = (
            first_src.addr,
            first_src_stride,
            first_src.size,
            first_src.count,
            first_src.device_Id,
        )
        dst_cache[0 if first_dst_ref.framework else 1][first_dst_ref.label] = (
            first_dst.addr,
            first_dst_stride,
            first_dst.size,
            first_dst.count,
            first_dst.device_Id,
        )
        srcs_list = [first_src.addr + first_src_ref.element_index * first_src_stride]
        dsts_list = [first_dst.addr + first_dst_ref.element_index * first_dst_stride]
        sizes_list = [first_src.size]
        if len(src_refs) > 1:
            s_iter = iter(src_refs)
            d_iter = iter(dst_refs)
            next(s_iter)
            next(d_iter)
            for s_ref, d_ref in zip(s_iter, d_iter):
                if type(s_ref) is not _TransferRef:
                    _resolve_region(s_ref, src_regions, src_owner)
                if type(d_ref) is not _TransferRef:
                    _resolve_region(d_ref, dst_regions, dst_owner)
                s_fw = s_ref.framework
                if type(s_fw) is not bool:
                    _resolve_region(s_ref, src_regions, src_owner)
                s_bucket = src_cache[0 if s_fw else 1]
                s_entry = s_bucket.get(s_ref.label)
                if s_entry is None:
                    s_reg = _resolve_region(s_ref, src_regions, src_owner)
                    if s_reg.mem_type != src_mem_type:
                        raise ValueError("one NIXL descriptor list cannot mix memory types")
                    s_entry = (
                        s_reg.addr,
                        s_reg.stride or s_reg.size,
                        s_reg.size,
                        s_reg.count,
                        s_reg.device_Id,
                    )
                    s_bucket[s_ref.label] = s_entry
                    s_idx = s_ref.element_index
                else:
                    if s_ref.end_point_name != src_owner:
                        raise ValueError("memory reference has the wrong owning agent")
                    s_idx = s_ref.element_index
                    if type(s_idx) is not int or not 0 <= s_idx < s_entry[3]:
                        raise ValueError(
                            "memory reference element_index is outside its region"
                        )

                d_fw = d_ref.framework
                if type(d_fw) is not bool:
                    _resolve_region(d_ref, dst_regions, dst_owner)
                d_bucket = dst_cache[0 if d_fw else 1]
                d_entry = d_bucket.get(d_ref.label)
                if d_entry is None:
                    d_reg = _resolve_region(d_ref, dst_regions, dst_owner)
                    if d_reg.mem_type != dst_mem_type:
                        raise ValueError("one NIXL descriptor list cannot mix memory types")
                    d_entry = (
                        d_reg.addr,
                        d_reg.stride or d_reg.size,
                        d_reg.size,
                        d_reg.count,
                        d_reg.device_Id,
                    )
                    d_bucket[d_ref.label] = d_entry
                    d_idx = d_ref.element_index
                else:
                    if d_ref.end_point_name != dst_owner:
                        raise ValueError("memory reference has the wrong owning agent")
                    d_idx = d_ref.element_index
                    if type(d_idx) is not int or not 0 <= d_idx < d_entry[3]:
                        raise ValueError(
                            "memory reference element_index is outside its region"
                        )

                s_size = s_entry[2]
                if s_size != d_entry[2]:
                    return None
                if (d_entry[4] if is_h2d else s_entry[4]) != device_id:
                    return None
                srcs_list.append(s_entry[0] + s_idx * s_entry[1])
                dsts_list.append(d_entry[0] + d_idx * d_entry[1])
                sizes_list.append(s_size)

        return (
            np.array(srcs_list, dtype=np.uint64),
            np.array(dsts_list, dtype=np.uint64),
            np.array(sizes_list, dtype=np.uint64),
        )

    def submit_local_cuda_resolved(
        self,
        resolved: tuple[int, bool, np.ndarray, np.ndarray, np.ndarray],
        *,
        remote_side_agent: str,
        trace: _nvtx._LifecycleTrace | None = None,
    ) -> tuple[int, bool]:
        """Submit a pre-resolved local DRAM<->VRAM CUDA batch transfer directly."""
        device_id, is_h2d, dsts, srcs, sizes = resolved
        if len(sizes) > 1:
            adj = (srcs[1:] == srcs[:-1] + sizes[:-1]) & (
                dsts[1:] == dsts[:-1] + sizes[:-1]
            )
            if adj.any():
                starts = np.empty(len(sizes), dtype=np.bool_)
                starts[0] = True
                starts[1:] = ~adj
                idx = np.flatnonzero(starts)
                srcs = np.ascontiguousarray(srcs[idx])
                dsts = np.ascontiguousarray(dsts[idx])
                sizes = np.add.reduceat(sizes, idx)
                resolved = (device_id, is_h2d, dsts, srcs, sizes)
        return self._submit_local_cuda_transfer(
            resolved,
            remote_side_agent=remote_side_agent,
            trace=trace,
        )

    def _submit_local_cuda_transfer(
        self,
        resolved: tuple[int, bool, np.ndarray, np.ndarray, np.ndarray],
        *,
        remote_side_agent: str,
        trace: _nvtx._LifecycleTrace | None = None,
    ) -> tuple[int, bool]:
        device_id, is_h2d, dsts, srcs, sizes = resolved
        copier = self._local_cuda_copier
        if copier is None:
            raise RuntimeError("local CUDA batch copier is not initialized")
        self._next_transfer_id += 1
        transfer_id = self._next_transfer_id
        state = _TransferState(
            None,
            remote_side_agent,
            False,
            trace=trace,
            cuda_device_id=device_id,
        )
        self._active_transfers[transfer_id] = state
        if trace is not None:
            trace.start("nixl.write", transfer_id=transfer_id)
        submitted = True
        try:
            state.handle = copier.submit(
                device_id,
                is_h2d=is_h2d,
                dsts=dsts,
                srcs=srcs,
                sizes=sizes,
            )
        except Exception:
            state.outcome = False
            submitted = False
            logger.warning("Local CUDA batch transfer submission failed", exc_info=True)
        if trace is not None:
            post_status, post_reason = (
                (_nvtx.Status.PENDING, Reason.NONE)
                if submitted
                else (_nvtx.Status.REJECTED, Reason.SUBMIT_REJECTED)
            )
            trace.mark(
                "nixl.write.posted",
                once=True,
                transfer_id=transfer_id,
                status=post_status,
                reason=post_reason,
            )
        return transfer_id, submitted

    def _poll_local_cuda_transfer(
        self,
        transfer_id: int,
        state: _TransferState,
        *,
        require_completion: bool = False,
    ) -> tuple[bool, Any | None] | None:
        copier = self._local_cuda_copier
        device_id = state.cuda_device_id
        if state.handle is None:
            outcome = False
            state.outcome = False
        else:
            if copier is None or device_id is None:
                raise RuntimeError("local CUDA batch copier is not initialized")
            rc = copier.query_event(device_id, state.handle)
            if rc == _CUDA_ERROR_NOT_READY:
                return None
            if rc == _CUDA_SUCCESS:
                outcome = state.outcome is not False
                state.outcome = outcome
                if state.trace is not None:
                    state.trace.mark(
                        "nixl.done_observed",
                        once=True,
                        transfer_id=transfer_id,
                        status=_nvtx.Status.SUCCESS,
                    )
            else:
                if state.outcome is not False:
                    logger.warning(
                        "Local CUDA batch transfer progress failed on device=%d: %s (rc=%d)",
                        device_id,
                        copier.error_string(rc),
                        rc,
                    )
                state.outcome = False
                if state.trace is not None:
                    state.trace.mark(
                        "nixl.write.error",
                        once=True,
                        transfer_id=transfer_id,
                        status=_nvtx.Status.FAILED,
                        reason=Reason.PROGRESS_ERROR,
                    )
                if require_completion:
                    return None
                outcome = False
            copier.release_event(device_id, state.handle)
            state.handle = None

        self._active_transfers.pop(transfer_id, None)
        if state.trace is not None:
            state.trace.mark(
                "nixl.write.released",
                once=True,
                transfer_id=transfer_id,
                status=_nvtx.Status.SUCCESS if outcome else _nvtx.Status.FAILED,
                reason=Reason.NONE if outcome else Reason.UNKNOWN,
            )
            state.trace.end("nixl.write")
        return bool(outcome), None

    def _make_transfer_descriptors(self, descriptors: Sequence[_MemDescriptor]) -> Any:
        mem_type = descriptors[0].mem_type
        if any(descriptor.mem_type != mem_type for descriptor in descriptors):
            raise ValueError("one NIXL descriptor list cannot mix memory types")
        return self.nixl_agent.get_xfer_descs(
            [
                (descriptor.addr, descriptor.size, descriptor.device_Id)
                for descriptor in descriptors
            ],
            mem_type=mem_type,
        )

    def prepare_memory(
        self,
        agent_name: str,
        regions: _RegionMaps,
        *,
        owner_name: str | None = None,
    ) -> None:
        """Initialize physical grids after registration or new metadata install."""
        if agent_name in self._prepared:
            raise RuntimeError("NIXL prepared memory is already initialized")
        owner = (
            owner_name
            if owner_name is not None
            else (agent_name or self.nixl_agent_name)
        )
        self._catalogs[agent_name] = (owner, regions)
        by_type: dict[str, list[tuple[bool, RegionDescriptor]]] = {}
        framework, kvcr = regions
        for is_framework, registered in ((True, framework), (False, kvcr)):
            for region in registered.values():
                by_type.setdefault(region.mem_type, []).append((is_framework, region))
        prepared = self._prepared.setdefault(agent_name, {})
        try:
            for mem_type, entries in by_type.items():
                framework_offsets: dict[str, int] = {}
                kvcr_offsets: dict[str, int] = {}
                offset = 0
                for is_framework, region in entries:
                    offsets = framework_offsets if is_framework else kvcr_offsets
                    offsets[region.label] = offset
                    offset += region.count
                rows = np.array(
                    [
                        (r.addr, r.size, r.device_Id, r.stride or r.size, r.count)
                        for _, r in entries
                    ],
                    dtype=np.uint64,
                )
                handle = self.nixl_agent.prep_xfer_dlist(
                    agent_name, rows, mem_type=mem_type, backends=self._dram_backends
                )
                if handle is None:
                    raise RuntimeError("prep_xfer_dlist returned None")
                prepared[mem_type] = (handle, (framework_offsets, kvcr_offsets))
        except BaseException:
            self.release_prepared(agent_name)
            raise
        if not prepared:
            self._prepared.pop(agent_name, None)
            self._catalogs.pop(agent_name, None)
            self._region_tables.pop(agent_name, None)
        else:
            self._region_tables[agent_name] = (
                _build_namespace_table(framework),
                _build_namespace_table(kvcr),
            )

    def release_prepared(self, agent_name: str) -> None:
        """Release a catalog only after every transfer using it has released."""
        if any(
            agent_name == "" or state.remote_side_agent == agent_name
            for state in self._active_transfers.values()
        ):
            raise RuntimeError("cannot release prepared memory with active transfers")
        prepared = self._prepared.get(agent_name, {})
        for mem_type, (handle, _) in list(prepared.items()):
            if self.nixl_agent.release_dlist_handle(handle) is False:
                raise RuntimeError("NIXL prepared memory did not close")
            del prepared[mem_type]
        self._prepared.pop(agent_name, None)
        self._catalogs.pop(agent_name, None)
        self._region_tables.pop(agent_name, None)

    def _prepared_indices(
        self, agent_name: str, descriptors: Sequence[_TransferRef]
    ) -> tuple[Any, list[int]]:
        """Use API/wire-validated metadata; recheck every index's type and bounds."""
        catalog = self._catalogs.get(agent_name)
        if catalog is None:
            raise ValueError(f"no prepared memory for agent {agent_name!r}")
        owner, regions = catalog
        refs = iter(descriptors)
        first_ref = next(refs)
        first = _resolve_region(first_ref, regions, owner)
        handle, offsets = self._prepared[agent_name][first.mem_type]
        resolved: tuple[dict[str, tuple[int, int]], ...] = ({}, {})
        namespace = 0 if first_ref.framework else 1
        offset = offsets[namespace][first.label]
        resolved[namespace][first_ref.label] = (first.count, offset)
        indices = [offset + first_ref.element_index]
        for ref in refs:
            namespace = 0 if ref.framework else 1
            cache = resolved[namespace]
            entry = cache.get(ref.label)
            index = ref.element_index
            if entry is None:
                region = _resolve_region(ref, regions, owner)
                if region.mem_type != first.mem_type:
                    raise ValueError("one NIXL descriptor list cannot mix memory types")
                offset = offsets[namespace][region.label]
                cache[ref.label] = (region.count, offset)
            else:
                count, offset = entry
                if type(index) is not int or not 0 <= index < count:
                    raise ValueError(
                        "memory reference element_index is outside its region"
                    )
            indices.append(offset + index)
        return handle, indices

    def _release_transfer(self, transfer_id: int, state: _TransferState) -> bool:
        release_xfer = getattr(self.nixl_agent, "release_xfer_handle", None)
        try:
            released = (
                release_xfer is not None and release_xfer(state.handle) is not False
            )
        except Exception:
            released = False
            now = time.monotonic()
            if now >= state.next_release_log_at:
                logger.warning(
                    "NIXL transfer release failed for %r",
                    state.handle,
                    exc_info=True,
                )
                state.next_release_log_at = now + _RELEASE_LOG_INTERVAL_SECONDS
        if not released:
            if state.trace is not None:
                state.trace.mark(
                    "nixl.write.release_retry",
                    detail=True,
                    transfer_id=transfer_id,
                    status=_nvtx.Status.UNRESOLVED,
                    reason=Reason.RELEASE_ERROR,
                )
            return False
        self._active_transfers.pop(transfer_id, None)
        if state.trace is not None:
            state.trace.mark(
                "nixl.write.released",
                once=True,
                transfer_id=transfer_id,
                status=_nvtx.Status.SUCCESS if state.outcome else _nvtx.Status.FAILED,
                reason=Reason.NONE if state.outcome else Reason.UNKNOWN,
            )
            state.trace.end("nixl.write")
        return True

    def start(self) -> None:
        # A failed preparer is not restarted; its error is raised below.
        if self._thread.ident is None or not (self._thread.is_alive() or self._failure):
            self._activate.set()
            self._thread.start()
        else:
            # Wait out a background preparation, then activate on its own budget.
            self._wait_prepared()
            self._activate.set()
        timeout = self._startup_budget()
        if not self._ready.wait(timeout=timeout):
            raise RuntimeError(
                "KVCR progress initialization timed out after "
                f"{timeout:g}s (stage: {self._startup_stage})"
            )
        self.raise_if_failed()

    def prepare(self, wait: bool = True) -> None:
        """Create the agent and register memory without starting backends."""
        self._thread.start()
        if not wait:
            return
        self._wait_prepared()
        self.raise_if_failed()

    def _wait_prepared(self) -> None:
        timeout = self._startup_budget()
        deadline = time.monotonic() + timeout
        while not self._prepare_ready.wait(
            min(_PREPARE_LOG_INTERVAL_SECONDS, deadline - time.monotonic())
        ):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "KVCR progress preparation timed out after "
                    f"{timeout:g}s (stage: {self._startup_stage})"
                )
            logger.info("KVCR waiting for preparation: %s", self._startup_stage)

    def _startup_budget(self) -> float:
        if self._startup_timeout_seconds is not None:
            return self._startup_timeout_seconds
        return _STARTUP_TIMEOUT_SECONDS

    def submit(self, item: object) -> None:
        self.raise_if_failed()
        self._submissions.put(item)
        self._signal_wake()

    def take_completed(self) -> list[object]:
        completed: list[object] = []
        while len(completed) < self._batch_size:
            try:
                completed.append(self._completed.get_nowait())
            except queue.Empty:
                break
        return completed

    def raise_if_failed(self) -> None:
        if self._failure is not None:
            raise self._failure

    def is_quiescent(self) -> bool:
        """Report whether nothing native can still touch backend resources.

        A stopped thread is not enough: teardown leaves the loop as soon as a
        transfer, prepared catalog or registration will not release.
        """
        if self._thread.is_alive():
            return False
        return not (
            self._active_transfers
            or self._in_flight_ops
            or self._prepared
            or self._memory_registrations
        )

    def close(self) -> None:
        if self._thread.is_alive():
            self._close_requested = True
            self._activate.set()
            self._submissions.put(_STOP)
            self._signal_wake()
            # An interrupt can cut join() short, so the recheck below is
            # what callers rely on, not that join() returned.
            self._thread.join(timeout=_JOIN_TIMEOUT_SECONDS)
            if self._thread.is_alive():
                raise RuntimeError("KVCR progress thread did not stop")
        self.raise_if_failed()

    def _log_startup_stage(self, stage: str) -> None:
        self._startup_stage = stage
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVCR_EVENT progress_startup_stage stage=%s agent=%s tid=%d "
                "monotonic_ns=%d thread_cpu_ns=%d",
                stage,
                self._nixl_agent_name,
                threading.get_native_id(),
                time.monotonic_ns(),
                time.thread_time_ns(),
            )

    def _run(self) -> None:
        try:
            read_fd, write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
            self._wake_pipe = (
                Connection(read_fd, writable=False),
                Connection(write_fd, readable=False),
                write_fd,  # Cache fileno() for the submission path.
            )
            self._log_startup_stage("NIXL agent initialization")
            self._initialize_nixl()
            if self._close_requested:
                return
            if not self._activate.is_set():
                self._log_startup_stage("memory registration")
                self._register_memory_regions()
                self._prepare_ready.set()
                self._activate.wait()
                if self._close_requested:
                    return
                self._log_startup_stage("backend initialization")
                self._initialize(self)
            else:
                # Preserve the normal ordering for backends that create NIXL
                # resources before common memory registration.
                self._log_startup_stage("backend initialization")
                self._initialize(self)
                self._log_startup_stage("memory registration")
                self._register_memory_regions()
                self._prepare_ready.set()
            self._log_startup_stage("agent metadata capture")
            self._capture_agent_metadata()
            self._log_startup_stage("ready")
            self._ready.set()
            idle_wait = _IDLE_WAIT_SECONDS
            while not self._stop_requested:
                if self._run_one_iteration():
                    idle_wait = _IDLE_WAIT_SECONDS
                    continue
                if self._stop_requested:
                    break
                if (
                    self._in_flight_ops
                    or self._active_transfers
                    or (self._needs_poll is not None and self._needs_poll())
                ):
                    # Keep polling when work cannot signal its completion, while
                    # still waking immediately for new submissions or peer messages.
                    idle_wait = _IDLE_WAIT_SECONDS
                    self._wait_for_work(_IDLE_WAIT_SECONDS)
                    continue
                self._wait_for_work(idle_wait)
                idle_wait = min(idle_wait * 2, _IDLE_WAIT_MAX_SECONDS)
        except BaseException as error:
            self._failure = error
        finally:
            self._prepare_ready.set()
            self._log_startup_stage("cleanup")
            try:
                try:
                    self._close_progress_ops()
                finally:
                    try:
                        self._completed_backlog.extend(self._flush())
                        self._publish_completed(sys.maxsize)
                    finally:
                        try:
                            self._close()
                        finally:
                            self._close_nixl()
            except BaseException as error:
                if self._failure is None:
                    self._failure = error
            self._ready.set()
            # Both ends close once the worker and any in-flight wake release the pair.
            self._wake_pipe = None

    def _signal_wake(self) -> None:
        # Hold both ends through the write, even if the worker exits mid-submit.
        pipe = self._wake_pipe
        if pipe is not None:
            try:
                os.write(pipe[2], b"\0")
            except BlockingIOError:
                # The pipe is full, so a wakeup is already pending.
                pass

    def _wait_for_work(self, timeout: float) -> None:
        """Wait for input, then drain pending wake signals."""
        read_fd = self._wake_pipe[0].fileno()
        self._wait_for_input(read_fd, timeout)
        try:
            while os.read(read_fd, 4096):
                pass
        except BlockingIOError:
            pass

    def _close_progress_ops(self) -> None:
        self._stop_requested = True
        deadline = time.monotonic() + _OP_CLEANUP_TIMEOUT_SECONDS
        while self._in_flight_ops:
            events, _ = self._poll(self, [])
            for op_id, op in list(self._in_flight_ops.items()):
                closed = op.close(self)
                # Pending cleanup still needs timers and peer replies.
                if not closed:
                    closed, _ = op.progress(self, events.get(op_id))
                if closed:
                    self._in_flight_ops.pop(op_id, None)
            if not self._in_flight_ops:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("KVCR progress operations did not close")
            time.sleep(_IDLE_WAIT_SECONDS)

    def _run_one_iteration(self) -> bool:
        published = self._publish_completed(self._batch_size)
        submissions: list[object] = []
        while len(submissions) < self._batch_size:
            try:
                item = self._submissions.get_nowait()
            except queue.Empty:
                break
            if item is _STOP:
                self._stop_requested = True
                break
            submissions.append(item)

        backend_items: list[object] = []
        for item in submissions:
            if isinstance(item, _ProgressOp):
                self._in_flight_ops[item.op_id] = item
            else:
                backend_items.append(item)

        events, backend_work = self._poll(self, backend_items)
        completed_ops: list[object] = []
        for op_id, op in list(self._in_flight_ops.items()):
            done, op_work = op.progress(self, events.pop(op_id, None))
            backend_work |= op_work
            if done and self._in_flight_ops.get(op_id) is op:
                self._in_flight_ops.pop(op_id)
                completed_ops.append(op)
        completed = self._flush()
        completed.extend(completed_ops)
        self._completed_backlog.extend(completed)
        published += self._publish_completed(self._batch_size - published)
        return bool(submissions) or backend_work or bool(completed) or published > 0

    def _publish_completed(self, limit: int) -> int:
        count = 0
        while self._completed_backlog and count < limit:
            self._completed.put(self._completed_backlog.popleft())
            count += 1
        if count and self._on_completed is not None:
            self._on_completed()
        return count

    def _initialize_nixl(self) -> None:
        if self._nixl_agent is None and self._nixl_agent_name is not None:
            if self._nixl_listen_port is None:
                raise RuntimeError("KVCR NIXL listen port is not configured")
            self._nixl_agent = nixl_agent(
                self._nixl_agent_name,
                nixl_agent_config(
                    num_threads=4,
                    capture_telemetry=True,
                    enable_listen_thread=True,
                    listen_port=self._nixl_listen_port,
                    backends=self._dram_backends,
                ),
            )
        if self._local_cuda_copier is None and isinstance(
            self._nixl_agent, _REAL_NIXL_AGENT
        ):
            self._local_cuda_copier = _LocalCudaBatchCopier.create()

    def _register_memory_regions(self) -> None:
        if self._nixl_agent is None or not any(self._memory_regions):
            return
        for region in chain.from_iterable(
            regions.values() for regions in self._memory_regions
        ):
            # Assume the entire extent, including stride gaps, is valid to register.
            extent = region.size + (region.count - 1) * (region.stride or region.size)
            self._memory_registrations.append(
                self._nixl_agent.register_memory(
                    [(region.addr, extent, region.device_Id, "")],
                    mem_type=region.mem_type,
                )
            )
        self.prepare_memory("", self._memory_regions)
        self.prepare_memory(self.nixl_agent_name, self._memory_regions)

    def _capture_agent_metadata(self) -> None:
        get_agent_metadata = getattr(self._nixl_agent, "get_agent_metadata", None)
        if get_agent_metadata is not None:
            self._nixl_agent_metadata = get_agent_metadata()

    def _close_nixl(self) -> None:
        if self._active_transfers:
            raise RuntimeError("cannot close NIXL with active transfers")
        if self._in_flight_ops:
            raise RuntimeError("cannot close NIXL with unresolved operations")
        if self._local_cuda_copier is not None:
            self._local_cuda_copier.close()
            self._local_cuda_copier = None
        for agent_name in list(self._prepared):
            self.release_prepared(agent_name)
        failure: BaseException | None = None
        pending_registrations: list[Any] = []
        if self._nixl_agent is not None:
            for registration in reversed(self._memory_registrations):
                try:
                    released = (
                        self._nixl_agent.deregister_memory(registration) is not False
                    )
                except BaseException as error:
                    released = False
                    if failure is None:
                        failure = error
                if not released:
                    pending_registrations.append(registration)
        self._memory_registrations = list(reversed(pending_registrations))
        if not self._memory_registrations:
            self._nixl_agent_metadata = None
            self._nixl_agent = None
        if failure is not None:
            raise failure
        if self._memory_registrations:
            raise RuntimeError("NIXL memory registrations did not close")
