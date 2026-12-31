# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Threaded progress and transfer lifecycle for KVCR backends."""

import logging
import os
import queue
import select
import sys
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from itertools import chain
from multiprocessing.connection import Connection
from typing import Annotated, Any

import msgspec
import numpy as np
from nixl import nixl_agent, nixl_agent_config, nixlRemoteDisconnectError

from .. import _nvtx
from ..types import BlockKey, OpEntryResult, OpEntryStatus, Reason, RegionDescriptor
from .local_cuda import (
    _CudaBatch,
    _CudaContextLost,
    _CudaContextUnavailable,
    _CudaCopier,
    _CudaStream,
    _IpcCleanupPending,
    _IpcWrite,
)

logger = logging.getLogger(__name__)
_SUCCESS_RESULT = OpEntryResult(OpEntryStatus.SUCCESS)
_FAILED_RESULT = OpEntryResult(OpEntryStatus.FAILED)
_TIMEOUT_RESULT = OpEntryResult(OpEntryStatus.TIMEOUT, reason=Reason.DEADLINE.value)
_DROPPED_RESULT = OpEntryResult(OpEntryStatus.DROPPED)
_NOT_RESIDENT_RESULT = OpEntryResult(
    OpEntryStatus.UNAVAILABLE, reason=Reason.NOT_RESIDENT.value
)
_LAYOUT_MISMATCH_RESULT = OpEntryResult(
    OpEntryStatus.FAILED, reason=Reason.LAYOUT_MISMATCH.value
)
_IDLE_WAIT_SECONDS = 0.001
_CUDA_POLL_SECONDS = 0.00005
_CUDA_PROGRESS_SECONDS = 0.004
# Bound latency for work without wakeup notifications.
_IDLE_WAIT_MAX_SECONDS = 0.02
_OP_CLEANUP_TIMEOUT_SECONDS = 5.0
_NIXL_NUM_THREADS = 4
_JOIN_TIMEOUT_SECONDS = 10.0
_STARTUP_TIMEOUT_SECONDS = 60.0
_PREPARE_LOG_INTERVAL_SECONDS = 10.0
_RELEASE_LOG_INTERVAL_SECONDS = 1.0
_STOP = object()

# Context loss or a cleanup timeout can leave native work outstanding.
# Keep the agent, registrations and KVCR-owned resources alive until process exit.
_NONQUIESCENT_PROGRESS: list["_KVCRProgress"] = []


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


class _DeliveryRow(msgspec.Struct, frozen=True, gc=False):
    """Destination for one key whose pieces share a validated buffer index."""

    endpoint: str
    index: int
    labels: tuple[str, ...]

    def __iter__(self):
        return (_TransferRef(self.endpoint, self.index, label) for label in self.labels)


class _DeliveryBatch(msgspec.Struct, frozen=True, gc=False):
    """Framework destinations sharing one layout, in delivery order."""

    endpoint: Annotated[str, msgspec.Meta(min_length=1)]
    labels: Annotated[tuple[str, ...], msgspec.Meta(min_length=1)]
    element_indices: tuple[Annotated[int, msgspec.Meta(ge=0)], ...] = msgspec.field(
        name="indices"
    )

    def __len__(self) -> int:
        return len(self.element_indices)

    def refs_for_element(self, element_index: int) -> tuple[_TransferRef, ...]:
        return tuple(
            _TransferRef(self.endpoint, element_index, label) for label in self.labels
        )

    def __iter__(self):
        return (self.refs_for_element(index) for index in self.element_indices)


_Destinations = tuple[tuple[_TransferRef, ...], ...] | _DeliveryBatch


class _CompactCopy(msgspec.Struct, frozen=True, gc=False):
    """Uniform local DRAM <-> VRAM batch sharing one endpoint and label order."""

    endpoint: str
    labels: tuple[str, ...]
    fw_indices: tuple[int, ...]
    slot_rows: tuple[Sequence[tuple[str, int]], ...]
    deliver: bool

    def dram_refs(self) -> tuple[_TransferRef, ...]:
        return tuple(
            _TransferRef(self.endpoint, slot, label, framework=False)
            for row in self.slot_rows
            for label, slot in row
        )

    def expand_refs(self) -> tuple[tuple[_TransferRef, ...], tuple[_TransferRef, ...]]:
        fw = tuple(
            _TransferRef(self.endpoint, index, label)
            for index in self.fw_indices
            for label in self.labels
        )
        dram = self.dram_refs()
        return (dram, fw) if self.deliver else (fw, dram)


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


class _IpcTelemetry(msgspec.Struct, frozen=True):
    started_at: float
    total_bytes: int


@dataclass(slots=True)
class _TransferState:
    """Hold a progress-owned NIXL handle or local CUDA stream."""

    handle: Any
    remote_side_agent: str
    capture_telemetry: bool = False
    outcome: bool | None = None
    telemetry: Any | None = None
    next_release_log_at: float = 0.0
    trace: _nvtx._LifecycleTrace | None = None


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
        dram_backends: Mapping[str, Mapping[str, str]] | None = None,
        batch_size: int = 64,
        nixl_agent_name: str | None = None,
        nixl_listen_port: int | None = None,
        memory_regions: _RegionMaps | None = None,
        local_dram_backend: str | None = None,
        register_dram_for_gpu: bool = False,
        startup_timeout_seconds: float | None = None,
        wait_for_input: Callable[[int, float], bool] = _wait_for_wake,
        needs_poll: Callable[[], bool] | None = None,
        schedule_poll: Callable[[], None] | None = None,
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
        self._cuda: _CudaCopier | None = None
        self._logged_cuda: set[str] = set()
        self._healthy_cuda_pending = False
        self._cuda_poll_until = 0.0
        self._active_transfers: dict[int, _TransferState] = {}
        self._disconnected_remote_agents: set[str] = set()
        self._next_transfer_id = 0
        self._nixl_listen_port = nixl_listen_port
        self._dram_backend_options: Mapping[str, Mapping[str, str]] = (
            dram_backends or {}
        )
        self._dram_backends = list(self._dram_backend_options)
        self._memory_regions = (
            memory_regions if memory_regions is not None else ({}, {})
        )
        self._local_dram_backend = local_dram_backend
        self._register_dram_for_gpu = register_dram_for_gpu
        self._memory_registrations: list[Any] = []
        self._prepared: dict[
            str, dict[str, tuple[Any, tuple[dict[str, int], dict[str, int]]]]
        ] = {}
        self._catalogs: dict[str, tuple[str, _RegionMaps]] = {}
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
        self._schedule_poll = schedule_poll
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
        if isinstance(state.handle, _CudaStream):
            assert self._cuda is not None
            stream = state.handle
            try:
                done = self._cuda.poll(
                    stream,
                    state.remote_side_agent if state.outcome is not False else None,
                )
            except Exception:
                # An error can be from earlier asynchronous work. Only a
                # successful query proves these buffers can be returned.
                if state.outcome is not False:
                    with suppress(Exception):
                        logger.warning("CUDA copy progress failed", exc_info=True)
                state.outcome = False
                return None
            if not done:
                if state.outcome is None:
                    self._healthy_cuda_pending = True
                return None
            del self._active_transfers[transfer_id]
            if state.outcome is False:
                return False, None
            # A completed copy frees bandwidth for remaining streams.
            if self._active_transfers:
                self._cuda_poll_until = time.monotonic() + _CUDA_PROGRESS_SECONDS
            path = (
                "local" if state.remote_side_agent == self._nixl_agent_name else "IPC"
            )
            if path not in self._logged_cuda:
                self._logged_cuda.add(path)
                with suppress(Exception):
                    logger.info(
                        "KVCR %s CUDA batch completed agent=%s device=%d",
                        path,
                        state.remote_side_agent,
                        stream.device,
                    )
            return True, state.telemetry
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
                    with suppress(Exception):
                        logger.warning("NIXL transfer progress failed", exc_info=True)
                xfer_state = "ERR"
            if (
                state.trace is not None
                and xfer_state not in ("DONE", "PROC", "PEND")
                and state.trace.failure_reason is Reason.UNKNOWN
            ):
                state.trace.failure_reason = Reason.PROGRESS_ERROR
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
                    with suppress(Exception):
                        logger.debug("NIXL telemetry failed", exc_info=True)
            state.capture_telemetry = False
        if not self._release_transfer(transfer_id, state):
            return None
        return bool(outcome), state.telemetry

    @property
    def supports_compact_copy(self) -> bool:
        return self._cuda is not None and self._cuda.has_vram

    def submit_local_copy(
        self,
        src: Sequence[_TransferRef],
        dst: Sequence[_TransferRef],
        *,
        clock: Callable[[], float],
        deadline: float,
        compact: _CompactCopy | None = None,
    ) -> tuple[int, bool] | None:
        """Return None if the local copy could not be submitted."""
        batch = None
        cuda = self._cuda if self.supports_compact_copy else None
        if cuda is not None:
            if compact is not None:
                batch = cuda.prepare_compact_batch(compact)
            else:
                batch = cuda.prepare_batch(src, dst)
        # Only unsupported batches fall back. Retrying a CUDA runtime error
        # could start a new transfer after the operation deadline.
        if batch is None:
            nixl_dst: Sequence[_TransferRef] | _DeliveryBatch = dst
            if compact is not None and compact.deliver:
                src = compact.dram_refs()
                nixl_dst = _DeliveryBatch(
                    compact.endpoint, compact.labels, compact.fw_indices
                )
            elif compact is not None:
                src, nixl_dst = compact.expand_refs()
            # Both CUDA preparation and rebuilding the references take time.
            if (cuda is not None or compact is not None) and clock() >= deadline:
                return None
            return self.submit_transfer(
                "WRITE",
                src,
                nixl_dst,
                remote_side_agent=self.nixl_agent_name,
                backend=self._local_dram_backend,
            )

        return self._submit_cuda(
            batch, self.nixl_agent_name, clock=clock, deadline=deadline
        )

    def _submit_cuda(
        self,
        batch: _CudaBatch,
        agent: str,
        *,
        clock: Callable[[], float],
        deadline: float,
        capture_telemetry: bool = False,
    ) -> tuple[int, bool] | None:
        cuda = self._cuda
        assert cuda is not None
        stream, sources, destinations, sizes = batch
        self._next_transfer_id += 1
        transfer_id = self._next_transfer_id
        state = _TransferState(stream, agent)
        if capture_telemetry:
            state.telemetry = _IpcTelemetry(
                time.monotonic(),
                int(sizes.sum()) if isinstance(sizes, np.ndarray) else sum(sizes),
            )
        self._active_transfers[transfer_id] = state
        try:
            if cuda.submit(
                stream, sources, destinations, sizes, clock=clock, deadline=deadline
            ):
                self._cuda_poll_until = time.monotonic() + _CUDA_PROGRESS_SECONDS
                return transfer_id, True
            cuda.release(stream)
            del self._active_transfers[transfer_id]
            return None
        except Exception as exc:
            if isinstance(exc, _CudaContextUnavailable) and not stream.imports:
                with suppress(Exception):
                    logger.warning("CUDA context activation failed", exc_info=True)
                cuda.release(stream)
                del self._active_transfers[transfer_id]
                return None
            # Drain a possible launch or an open IPC import before releasing buffers.
            state.outcome = False
            # A user log handler must not prevent returning the drain handle.
            with suppress(Exception):
                logger.warning("CUDA copy submission failed", exc_info=True)
            return transfer_id, False

    def ipc_copier_for(self, backend: str) -> _CudaCopier | None:
        return self._cuda if backend == "UCX" else None

    def export_ipc(self, destinations: _Destinations) -> _IpcWrite | None:
        if isinstance(destinations, _DeliveryBatch):
            # Every row uses the same registered regions.
            destinations = (destinations.refs_for_element(0),)
        return self._cuda.export_ipc(destinations) if self._cuda else None

    def submit_ipc_write(
        self,
        src: Sequence[_TransferRef],
        dst: Sequence[_TransferRef] | _DeliveryBatch,
        agent: str,
        ipc: _IpcWrite,
        *,
        clock: Callable[[], float],
        deadline: float,
        capture_telemetry: bool,
    ) -> tuple[int, bool] | None:
        """Return None only if no copy launched and no temporary imports remain."""
        if self._cuda is None or agent not in self._catalogs:
            return None
        owner, regions = self._catalogs[agent]
        try:
            batch = self._cuda.prepare_ipc(
                src,
                dst,
                ipc,
                lambda ref: _resolve_region(ref, regions, owner),
                agent=agent,
                clock=clock,
                deadline=deadline,
            )
        except _IpcCleanupPending as pending:
            # An open import still pins the export, even before launch.
            with suppress(Exception):
                logger.warning("CUDA IPC cleanup pending", exc_info=True)
            self._next_transfer_id += 1
            self._active_transfers[self._next_transfer_id] = _TransferState(
                pending.stream, agent, outcome=False
            )
            return self._next_transfer_id, False
        if batch is None:
            return None
        return self._submit_cuda(
            batch,
            agent,
            clock=clock,
            deadline=deadline,
            capture_telemetry=capture_telemetry,
        )

    def submit_transfer(
        self,
        operation: str,
        local_descriptors: Sequence[_TransferRef] | Sequence[_MemDescriptor],
        remote_descriptors: Sequence[_TransferRef]
        | Sequence[_MemDescriptor]
        | _DeliveryBatch,
        *,
        remote_side_agent: str,
        backend: str | None = None,
        notif_msg: bytes = b"",
        capture_telemetry: bool = False,
        trace: _nvtx._LifecycleTrace | None = None,
    ) -> tuple[int, bool]:
        """Submit aligned descriptors validated at ingress or constructed internally."""
        if not local_descriptors or not remote_descriptors:
            raise ValueError("NIXL transfer descriptors must be non-empty")
        if not isinstance(remote_side_agent, str) or not remote_side_agent:
            raise ValueError("NIXL remote-side agent must be non-empty")
        agent = self.nixl_agent
        if any(
            not isinstance(descriptors, _DeliveryBatch)
            and isinstance(descriptors[0], _MemDescriptor)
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
        try:
            post_state = agent.transfer(handle)
            submitted = post_state in ("DONE", "PROC", "PEND")
            if post_state in ("DONE", "ERR"):
                state.outcome = post_state == "DONE"
            elif not submitted:
                with suppress(Exception):
                    logger.warning(
                        "NIXL transfer returned unexpected state %r", post_state
                    )
        except Exception as error:
            if isinstance(error, nixlRemoteDisconnectError):
                self._disconnected_remote_agents.add(state.remote_side_agent)
            submitted = False
            with suppress(Exception):
                logger.warning("NIXL transfer submission was ambiguous", exc_info=True)
        if trace is not None:
            if not submitted:
                trace.failure_reason = (
                    Reason.SUBMIT_REJECTED
                    if state.outcome is False
                    else Reason.SUBMIT_AMBIGUOUS
                )
            try:
                get_trace_info = getattr(agent, "get_xfer_trace_info", None)
                info = get_trace_info(handle) if get_trace_info is not None else None
                if info is not None:
                    trace.mark(
                        "nixl.write.correlated",
                        transfer_id=transfer_id,
                        nixl_request_id=info.requestId,
                        nixl_execution=info.execution,
                    )
            except Exception:
                pass  # Native diagnostics cannot affect transfer ownership.
        return transfer_id, submitted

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

    def release_prepared(self, agent_name: str) -> None:
        """Release a catalog only after every transfer using it has released."""
        if any(
            agent_name == "" or state.remote_side_agent == agent_name
            for state in self._active_transfers.values()
        ):
            raise RuntimeError("cannot release prepared memory with active transfers")
        prepared = self._prepared.get(agent_name, {})
        if self._cuda is not None:
            self._cuda.release_imports(agent_name)
        for mem_type, (handle, _) in list(prepared.items()):
            if self.nixl_agent.release_dlist_handle(handle) is False:
                raise RuntimeError("NIXL prepared memory did not close")
            del prepared[mem_type]
        self._prepared.pop(agent_name, None)
        self._catalogs.pop(agent_name, None)

    def _prepared_indices(
        self, agent_name: str, descriptors: Sequence[_TransferRef] | _DeliveryBatch
    ) -> tuple[Any, list[int] | np.ndarray]:
        """Resolve API or wire references against the current prepared catalog."""
        catalog = self._catalogs.get(agent_name)
        if catalog is None:
            raise ValueError(f"no prepared memory for agent {agent_name!r}")
        owner, regions = catalog
        # Resolve only the first row of the registered grid for a shared layout.
        batch = None
        if isinstance(descriptors, _DeliveryBatch):
            batch = descriptors
            descriptors = batch.refs_for_element(0)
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
        if batch is not None:
            min_count = min(count for count, _ in resolved[0].values())
            if max(batch.element_indices) >= min_count:
                raise ValueError("memory reference element_index is outside its region")
            # All rows share the framework labels checked above. Registration
            # limits each prepared list to 2**31 elements, so offsets fit int32.
            rows = np.asarray(batch.element_indices, dtype=np.int32)
            bases = np.asarray(indices, dtype=np.int32)
            return handle, np.add.outer(rows, bases).ravel()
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
                with suppress(Exception):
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

    def has_poll_work(self) -> bool:
        return self._failure is not None or not self._completed.empty()

    def raise_if_failed(self) -> None:
        if (failure := self._failure) is not None:
            if isinstance(failure, _CudaContextLost):
                raise RuntimeError(str(failure)) from failure
            raise failure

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
            or self._cuda is not None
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
                self._healthy_cuda_pending = False
                if self._run_one_iteration():
                    idle_wait = _IDLE_WAIT_SECONDS
                    continue
                if self._stop_requested:
                    break
                if (
                    self._healthy_cuda_pending
                    and time.monotonic() < self._cuda_poll_until
                ):
                    # CUDA cannot wake the input pollers, which use whole
                    # milliseconds. Yield briefly while copies make progress.
                    time.sleep(_CUDA_POLL_SECONDS)
                    continue
                if (
                    self._in_flight_ops
                    or self._active_transfers
                    or (self._needs_poll is not None and self._needs_poll())
                ):
                    # Bound polling when work cannot signal its completion while
                    # still waking immediately on submissions or control traffic.
                    idle_wait = _IDLE_WAIT_SECONDS
                    self._wait_for_work(idle_wait)
                    continue
                self._wait_for_work(idle_wait)
                idle_wait = min(idle_wait * 2, _IDLE_WAIT_MAX_SECONDS)
        except BaseException as error:
            self._failure = error
        finally:
            self._prepare_ready.set()
            with suppress(Exception):
                self._log_startup_stage("cleanup")
            failure = self._failure
            for cleanup in (
                self._close_progress_ops,
                self._flush_completed,
                self._close,
                self._close_nixl,
            ):
                # Leave registrations and operations pinned if we cannot
                # safely call native code on this thread anymore.
                if isinstance(failure, _CudaContextLost):
                    break
                try:
                    cleanup()
                except BaseException as error:
                    failure = error
            lost_context = isinstance(failure, _CudaContextLost)
            if self._failure is None or lost_context:
                self._failure = failure
            # A failed CUDA teardown can still own host registrations.
            if lost_context or self._active_transfers or self._cuda is not None:
                _NONQUIESCENT_PROGRESS.append(self)
            if (
                self._ready.is_set()
                and self._failure is not None
                and not self._close_requested
                and self._schedule_poll is not None
            ):
                self._schedule_poll()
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
        if not self._wait_for_input(read_fd, timeout):
            return
        try:
            while os.read(read_fd, 4096):
                pass
        except BlockingIOError:
            pass

    def _flush_completed(self) -> None:
        self._completed_backlog.extend(self._flush())
        self._publish_completed(sys.maxsize)

    def _close_progress_ops(self) -> None:
        self._stop_requested = True
        deadline = time.monotonic() + _OP_CLEANUP_TIMEOUT_SECONDS
        while self._in_flight_ops:
            if self._cuda is not None:
                self._cuda.poll_leases(self._active_transfers)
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
        if self._cuda is not None and self._cuda.ipc_identity:
            self._cuda.poll_leases(self._active_transfers)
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
        if count and not self._close_requested and self._schedule_poll is not None:
            self._schedule_poll()
        return count

    def _initialize_nixl(self) -> None:
        if self._nixl_agent is None and self._nixl_agent_name is not None:
            if self._nixl_listen_port is None:
                raise RuntimeError("KVCR NIXL listen port is not configured")
            default_backends = [
                backend
                for backend, options in self._dram_backend_options.items()
                if not options
            ]
            agent = None
            try:
                agent = nixl_agent(
                    self._nixl_agent_name,
                    nixl_agent_config(
                        num_threads=_NIXL_NUM_THREADS,
                        capture_telemetry=True,
                        enable_listen_thread=True,
                        listen_port=self._nixl_listen_port,
                        backends=default_backends,
                    ),
                )
                for backend, options in self._dram_backend_options.items():
                    if not options:
                        continue
                    # TODO: pass backend options via nixl_agent_config once supported.
                    init = dict(options)
                    if backend in ("UCX", "LIBFABRIC"):
                        init.setdefault("num_threads", str(_NIXL_NUM_THREADS))
                    agent.create_backend(backend, init)
            except BaseException as error:
                # The stored traceback can retain the failed agent and its listener.
                traceback.clear_frames(error.__traceback__)
                del agent
                raise
            self._nixl_agent = agent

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
        regions = self._memory_regions
        owner = self.nixl_agent_name
        self.prepare_memory("", regions)
        self.prepare_memory(owner, regions)
        self._cuda = _CudaCopier.create(
            regions, lambda ref: _resolve_region(ref, regions, owner)
        )
        if self._cuda is not None and self._register_dram_for_gpu:
            self._cuda.register_pools(regions)

    def _capture_agent_metadata(self) -> None:
        get_agent_metadata = getattr(self._nixl_agent, "get_agent_metadata", None)
        if get_agent_metadata is not None:
            self._nixl_agent_metadata = get_agent_metadata()

    def _close_nixl(self) -> None:
        if self._active_transfers:
            raise RuntimeError("cannot close NIXL with active transfers")
        if self._in_flight_ops:
            raise RuntimeError("cannot close NIXL with unresolved operations")
        if self._cuda is not None:
            self._cuda.close()
            self._cuda = None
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
