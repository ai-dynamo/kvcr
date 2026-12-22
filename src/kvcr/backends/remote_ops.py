# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Remote transfer operations and wire-format helpers."""

import logging
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from itertools import chain
from typing import TYPE_CHECKING, Any

import msgspec

from .. import _nvtx
from ..runtime.core import (
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
    logger,
)
from ..runtime.local_cuda import _IpcIdentity, _IpcWrite
from ..runtime.progress import (
    _FAILED_RESULT,
    _SUCCESS_RESULT,
    _DeliveryBatch,
    _Destinations,
    _KVCRProgress,
    _ProgressOp,
    _RegionMaps,
    _TransferRef,
)
from ..types import BlockKey, OpEntryResult, OpEntryStatus, OpHandle, Reason

if TYPE_CHECKING:
    from .local_dram_pools import _LocalDramResidency
    from .remote_fw_dram import _RemoteFWDram, _RequestHint


class _PeerMessage(msgspec.Struct, kw_only=True, omit_defaults=True):
    target_agent: str | msgspec.UnsetType = msgspec.UNSET
    target_agent_metadata: bytes | None = None
    target_regions: _RegionMaps | msgspec.UnsetType = msgspec.UNSET
    sender_incarnation: str | None = None
    sender_control_endpoint: str | None = None
    source_control_endpoint: str | None = None


class _StartWrite(_PeerMessage, tag="start_write"):
    op_handle: OpHandle
    remaining_timeout_ms: float
    keys: tuple[BlockKey, ...]
    dst_descriptors: _Destinations
    key_layout: tuple[str, ...] = ()
    source_incarnation: str | None = None
    move: bool = False
    # Independent operations must not acquire or reuse framework memory.
    g2_only: bool = False
    cuda_ipc: _IpcWrite | None = None


class _FetchGroup(msgspec.Struct, frozen=True):
    """Resolved keys sharing one layout and its piece sizes."""

    keys: tuple[BlockKey, ...]
    block_hashes: tuple[int, ...]
    key_layout: tuple[str, ...]
    sizes: tuple[int, ...]


class _KeysToFetch(_PeerMessage, tag="keys_to_fetch"):
    """All resolved layout groups for one independent hint."""

    action_id: str | None
    message_id: str | None
    move: bool
    groups: tuple[_FetchGroup, ...]


class _Invalidate(_PeerMessage, tag="invalidate"):
    """Remove eligible source G2 copies already held completely at the destination."""

    keys: tuple[BlockKey, ...]
    key_layout: tuple[str, ...]


class _TargetMetadata(_PeerMessage, tag="target_metadata"):
    pass


class _TargetMetadataAck(_PeerMessage, tag="target_metadata_ack"):
    op_handle: OpHandle | None = None
    supports_delivery_batch: bool = msgspec.field(name="supports_batch", default=False)
    # Peers using per-label handles must not negotiate allocation-based writes.
    ipc_identity: _IpcIdentity | None = msgspec.field(
        default=None, name="ipc_allocations_v1"
    )


class _WriteRefused(_PeerMessage, tag="write_refused"):
    op_handle: OpHandle
    reason: str | None = None


class _WriteAccepted(_PeerMessage, tag="write_accepted"):
    op_handle: OpHandle
    keys: tuple[BlockKey, ...]
    source_incarnation: str | None = None


class _WriteProbe(_PeerMessage, tag="write_probe"):
    op_handle: OpHandle
    source_incarnation: str | None = None


class _WriteProbeAck(_PeerMessage, tag="write_probe_ack"):
    op_handle: OpHandle
    terminal: bool
    dead_incarnation: str | None = None


class _LayoutProbe(_PeerMessage, tag="layout_probe"):
    """Check peer block availability and optional piece requirements."""

    op_handle: OpHandle
    keys: tuple[BlockKey, ...]
    key_layout: tuple[str, ...] = ()


class _LayoutProbeAck(_PeerMessage, tag="layout_probe_ack"):
    """Reply classifying probed keys into matching and layout-mismatched sets."""

    op_handle: OpHandle
    present_keys: tuple[BlockKey, ...] = ()
    mismatched_keys: tuple[BlockKey, ...] = ()


_ControlMessage = (
    _StartWrite
    | _Invalidate
    | _KeysToFetch
    | _TargetMetadata
    | _TargetMetadataAck
    | _WriteRefused
    | _WriteAccepted
    | _WriteProbe
    | _WriteProbeAck
    | _LayoutProbe
    | _LayoutProbeAck
)
_CONTROL_DECODER = msgspec.msgpack.Decoder(_ControlMessage)


def _select_destinations(
    destinations: _Destinations, positions: Sequence[int]
) -> _Destinations:
    """Keep the selected rows in the same order as the source claims."""
    if len(positions) == len(destinations):
        return destinations
    if isinstance(destinations, _DeliveryBatch):
        return _DeliveryBatch(
            destinations.endpoint,
            destinations.labels,
            tuple(destinations.element_indices[i] for i in positions),
        )
    return tuple(destinations[i] for i in positions)


# Known reasons map identically for whole-write failures and unserved blocks.
_STATUS_BY_REASON = {
    Reason.NOT_RESIDENT: OpEntryStatus.UNAVAILABLE,
    Reason.REMEMBERED_MISS: OpEntryStatus.UNAVAILABLE,
    Reason.HINT_UNAVAILABLE: OpEntryStatus.UNAVAILABLE,
    Reason.HINT_INVALIDATED: OpEntryStatus.UNAVAILABLE,
    Reason.DEADLINE: OpEntryStatus.TIMEOUT,
    Reason.CANCELLED: OpEntryStatus.ABORTED,
    Reason.STOPPING: OpEntryStatus.ABORTED,
    Reason.SHUTDOWN: OpEntryStatus.ABORTED,
    Reason.ROUTE_CHANGED: OpEntryStatus.ABORTED,
    Reason.REFUSED: OpEntryStatus.ABORTED,
    Reason.SOURCE_RESTARTED: OpEntryStatus.ABORTED,
    Reason.METADATA_REQUIRED: OpEntryStatus.ABORTED,
    Reason.PIN_FAILED: OpEntryStatus.FAILED,
    Reason.INVALID_RESULT: OpEntryStatus.FAILED,
    Reason.LAYOUT_MISMATCH: OpEntryStatus.FAILED,
    Reason.CREATE_ERROR: OpEntryStatus.FAILED,
    Reason.TRANSFER_FAILED: OpEntryStatus.FAILED,
    Reason.SETUP_FAILED: OpEntryStatus.FAILED,
    Reason.MALFORMED: OpEntryStatus.FAILED,
    Reason.REMOTE_FAILURE: OpEntryStatus.FAILED,
    Reason.CONTROL_ERROR: OpEntryStatus.FAILED,
    Reason.INVALID_NOTIFICATION: OpEntryStatus.FAILED,
}
# One immutable result per known reason; per-key results select from here.
_RESULT_BY_REASON = {
    reason.value: OpEntryResult(status, reason=reason.value)
    for reason, status in _STATUS_BY_REASON.items()
}
# An unserved block whose cause the source did not specify.
_UNAVAILABLE_RESULT = OpEntryResult(OpEntryStatus.UNAVAILABLE)
_MISS_REASONS = frozenset((Reason.NOT_RESIDENT.value, Reason.REMEMBERED_MISS.value))
_LABEL_BY_STATUS = {
    OpEntryStatus.UNAVAILABLE: "unavailable",
    OpEntryStatus.TIMEOUT: "timeout",
    OpEntryStatus.ABORTED: "aborted",
    OpEntryStatus.FAILED: "failed",
}


def _failed_result(reason: str | None) -> OpEntryResult:
    """Result for a write that did not happen; an unlisted reason is a failure."""
    return _RESULT_BY_REASON.get(reason or "", _FAILED_RESULT)


def _unserved_result(reason: str) -> OpEntryResult:
    """Result for one block the source left out; an unlisted reason is unavailable."""
    return _RESULT_BY_REASON.get(reason, _UNAVAILABLE_RESULT)


def _duration_label(result: OpEntryResult) -> str:
    """Duration result label; a miss is told apart from other unavailability."""
    return "miss" if result.reason in _MISS_REASONS else _LABEL_BY_STATUS[result.status]


def _outcome(reason: str | None) -> str:
    return _duration_label(_failed_result(reason))


class _TargetPullState(Enum):
    START_WRITE = auto()
    WAITING_WRITE_DONE = auto()
    WAITING_TERMINAL = auto()
    QUARANTINED = auto()
    FINISHED = auto()


class _SourceWriteState(Enum):
    READY_TO_WRITE = auto()
    NOTIFY_FAILURE = auto()
    WRITING = auto()
    CANCEL_PENDING = auto()
    WAITING_ACK = auto()
    FINISHED = auto()


@dataclass
class _RemoteOp(_ProgressOp):
    """Timing shared by remote framework-DRAM progress operations."""

    started_at: float | None
    deadline: float


@dataclass
class _TargetLayoutProbeOp(_ProgressOp):
    """In-flight metadata-only remote layout probe owned by target progress."""

    deadline: float
    remote_ctrl_ep: str
    _backend: "_RemoteFWDram" = field(repr=False, compare=False)
    ordered_keys: tuple[BlockKey, ...] = ()
    key_layout: tuple[str, ...] = ()
    initial_results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    present_keys: frozenset[BlockKey] = frozenset()
    mismatched_keys: frozenset[BlockKey] = frozenset()
    sent: bool = False
    replied: bool = False
    failure_reason: Reason | None = None

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        if self.replied:
            return True, True
        backend = self._backend
        if backend._kvcr._clock() >= self.deadline:
            self.failure_reason = Reason.DEADLINE
            return True, True
        if self.sent:
            return False, False
        if not backend._send_control(
            progress,
            self.remote_ctrl_ep,
            _LayoutProbe(
                op_handle=self.op_id[1],
                keys=self.ordered_keys,
                key_layout=self.key_layout,
            ),
        ):
            self.failure_reason = Reason.CONTROL_ERROR
            return True, True
        self.sent = True
        return False, True


@dataclass
class _TargetPullOp(_RemoteOp):
    """Target-side remote write into framework or KVCR-owned memory."""

    state: _TargetPullState
    local_fill: bool
    remote_ctrl_ep: str
    _backend: "_RemoteFWDram" = field(repr=False, compare=False)
    # Keys sent to the source; keys also includes remembered misses.
    ordered_keys: tuple[BlockKey, ...] = ()
    dst_descriptors: _Destinations = ()
    request_id: str | None = None
    fetch_hint: "_RequestHint | None" = field(default=None, repr=False, compare=False)
    key_layout: tuple[str, ...] = ()
    move: bool = False
    g2_only: bool = False
    handed_off: set[BlockKey] | None = field(default=None, repr=False, compare=False)
    success: bool = False
    completed_keys: set[BlockKey] = field(default_factory=set)
    probe_sent: bool = False
    retry_probe_at: float = float("-inf")
    source_incarnation: str | None = None
    uncertain: bool = False
    retried: bool = False
    # Why the whole operation failed, or why each unserved key was not written.
    failure_reason: str | None = None
    unserved: dict[BlockKey, str] = field(default_factory=dict)
    awaiting_source: bool = False
    ipc_attempted: bool = False
    ipc_exposed: bool = False
    trace: _nvtx._LifecycleTrace | None = field(default=None, repr=False, compare=False)

    def progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        completed, did_work = self._progress(progress, event)
        if completed and self.trace is not None:
            self.trace.end("target.remote")
        return completed, did_work

    def _await_source(
        self, progress: _KVCRProgress, now: float
    ) -> tuple[bool, bool] | None:
        """Ask a quiet source to answer; None if the request could not be sent."""
        backend = self._backend
        endpoint = self.remote_ctrl_ep
        self.awaiting_source = True
        # One exchange in flight serves every operation waiting on this source.
        if now < backend._metadata_retry_after.get(endpoint, 0):
            return False, False
        # The source acks only a target_metadata that carries metadata, and an
        # earlier ack may have gone stale before this operation resumed.
        backend._metadata_acked_sources.pop(endpoint, None)
        if not backend._send_control(progress, endpoint, _TargetMetadata()):
            return None
        return False, True

    def _progress(
        self, progress: _KVCRProgress, event: object | None
    ) -> tuple[bool, bool]:
        backend = self._backend
        trace = self.trace
        now = backend._kvcr._clock()
        cancelled = isinstance(event, Mapping) and event.get("cancelled", False)
        scope = "remote_fetch" if self.local_fill else "remote_deliver"
        if (
            self.state is _TargetPullState.WAITING_WRITE_DONE
            and not self.retried
            and isinstance(event, Mapping)
            and isinstance(event.get("retry_metadata"), str)
        ):
            # Pre-submit refusal: nothing was written, so resend in this poll.
            logger.debug(
                "KVCR_EVENT metadata_refresh_retry op=%d endpoint=%s incarnation=%s",
                self.op_id[1],
                self.remote_ctrl_ep,
                event["retry_metadata"],
            )
            self.source_incarnation = event["retry_metadata"]
            self.retried = True
            self.state = _TargetPullState.START_WRITE
        if self.state is _TargetPullState.START_WRITE:
            if not self.retried:
                self.source_incarnation = backend._dangling_ops.sources.get(
                    self.remote_ctrl_ep
                )
            else:
                # A stale ACK from the dead peer may have re-acked the endpoint.
                backend._metadata_acked_sources.pop(self.remote_ctrl_ep, None)
            capabilities = backend._metadata_acked_sources.get(self.remote_ctrl_ep)
            quiet = backend._source_quiet(
                self.remote_ctrl_ep, now, self.source_incarnation
            )
            ipc = None
            if (
                not quiet
                and not self.local_fill
                and self.source_incarnation
                and capabilities is not None
                and capabilities.ipc_incarnation == self.source_incarnation
                and not self.ipc_attempted
                and now < self.deadline
            ):
                # If export outlasts the ACK, use NIXL after refreshing it.
                self.ipc_attempted = True
                ipc = progress.export_ipc(self.dst_descriptors)
                now = backend._kvcr._clock()
                quiet = backend._source_quiet(
                    self.remote_ctrl_ep, now, self.source_incarnation
                )
            if now >= self.deadline:
                if self.awaiting_source:
                    logger.warning(
                        "KVCR source %s did not answer before the deadline; op=%d "
                        "fails without exposing its destinations",
                        self.remote_ctrl_ep,
                        self.op_id[1],
                    )
                if trace is not None:
                    trace.reject(
                        "target.start_write.rejected",
                        Reason.DEADLINE,
                        status=_nvtx.Status.TIMEOUT,
                    )
                self.success = False
                self.failure_reason = Reason.DEADLINE.value
                self.state = _TargetPullState.FINISHED
                backend._record_progress_duration(
                    scope,
                    self.started_at,
                    "source_unresponsive" if self.awaiting_source else "timeout",
                )
                self._record_unserved(scope)
                return True, True
            sent = False
            # start_write lets the source write into the destinations, so a source
            # that may be gone must answer first.
            if quiet:
                awaiting = self._await_source(progress, now)
                if awaiting is not None:
                    return awaiting
            else:
                destinations = self.dst_descriptors
                if isinstance(destinations, _DeliveryBatch) and (
                    capabilities is None or not capabilities.supports_delivery_batch
                ):
                    destinations = tuple(destinations)
                    now = backend._kvcr._clock()
                    if now >= self.deadline:
                        return False, True
                self.ipc_exposed = ipc is not None
                sent = backend._send_control(
                    progress,
                    self.remote_ctrl_ep,
                    _StartWrite(
                        op_handle=self.op_id[1],
                        remaining_timeout_ms=(self.deadline - now) * 1000,
                        source_incarnation=self.source_incarnation,
                        keys=self.ordered_keys,
                        dst_descriptors=destinations,
                        key_layout=self.key_layout if self.local_fill else (),
                        move=self.move,
                        g2_only=self.g2_only,
                        cuda_ipc=ipc,
                    ),
                )
            if not sent:
                if trace is not None:
                    trace.reject("target.start_write.rejected", Reason.CONTROL_ERROR)
                self.success = False
                self.failure_reason = Reason.CONTROL_ERROR.value
                self.state = _TargetPullState.FINISHED
                backend._record_progress_duration(scope, self.started_at, "failed")
                self._record_unserved(scope)
                return True, True
            self.state = _TargetPullState.WAITING_WRITE_DONE
            if trace is not None:
                trace.mark("target.start_write.enqueued", once=True)
            return False, True

        if (
            self.state
            in (
                _TargetPullState.WAITING_WRITE_DONE,
                _TargetPullState.WAITING_TERMINAL,
                _TargetPullState.QUARANTINED,
            )
            and isinstance(event, Mapping)
            and event.get("terminal", True) is True
        ):
            if self.uncertain:
                if trace is not None:
                    trace.mark(
                        "target.quiesced", once=True, status=_nvtx.Status.SUCCESS
                    )
                backend._dangling_ops.report_target(self, "quiesced")
                self.state = _TargetPullState.FINISHED
                return True, True
            # After cancellation, native success only permits cleanup.
            if isinstance(incarnation := event.get("source_incarnation"), str):
                self.source_incarnation = incarnation
            success = (
                event.get("success") is True
                and not cancelled
                and self.state is _TargetPullState.WAITING_WRITE_DONE
                and (not self.local_fill or now < self.deadline)
            )
            if trace is not None:
                reason = Reason.NONE
                if not success:
                    reason = trace.failure_reason
                    if reason is Reason.UNKNOWN:
                        reason = Reason.REMOTE_FAILURE
                        if (
                            self.local_fill
                            and not cancelled
                            and self.state is _TargetPullState.WAITING_WRITE_DONE
                            and event.get("success") is True
                            and now >= self.deadline
                        ):
                            reason = Reason.DEADLINE
            invalid = type(event.get("success")) is not bool
            completed_indices: Sequence[int] = ()
            try:
                if invalid:
                    raise TypeError("invalid success flag")
                if success:
                    completed_indices = _notification_completed_indices(
                        event, len(self.ordered_keys)
                    )
            except TypeError:
                success = False
                invalid = True
                if trace is not None:
                    reason = Reason.INVALID_NOTIFICATION
            completed_keys = {self.ordered_keys[i] for i in completed_indices}
            all_completed = success and completed_keys == self.keys
            self.success = success
            self.completed_keys = completed_keys
            if success:
                self.unserved = _notification_unserved(
                    event,
                    self.ordered_keys,
                    self.keys - completed_keys,
                    self.unserved,
                )
            elif self.failure_reason is None:
                self.failure_reason = (
                    Reason.INVALID_NOTIFICATION.value
                    if invalid
                    else Reason.DEADLINE.value
                    if event.get("success") is True and not cancelled
                    else _known_reason(event.get("reason"))
                    or Reason.REMOTE_FAILURE.value
                )
                # A stale ACK may advertise batch support after a source rollback.
                if self.failure_reason == Reason.MALFORMED.value and isinstance(
                    self.dst_descriptors, _DeliveryBatch
                ):
                    backend._invalidate_control_peer(self.remote_ctrl_ep)
            unserved_counts = self._record_unserved(scope)
            # The most common unserved reason labels zero-block completions.
            dominant = (
                unserved_counts.most_common(1)[0][0]
                if success and unserved_counts
                else None
            )
            debug = logger.isEnabledFor(logging.DEBUG)
            completed_bytes = 0
            if completed_indices and (
                backend._telemetry_enabled
                or debug
                or (trace is not None and trace.tracer.level == "medium")
            ):
                completed_bytes = backend._kvcr._batch_descriptor_bytes(
                    self.dst_descriptors, completed_indices
                )
            if trace is not None:
                if not success and reason is Reason.REMOTE_FAILURE:
                    reason = _nvtx.reason_from_name(self.failure_reason)
                    if reason is Reason.UNKNOWN:
                        reason = Reason.REMOTE_FAILURE
                elif success and not all_completed:
                    reason = _nvtx.reason_from_name(dominant)
                trace.target_result(self, reason, completed_bytes)
            self.state = _TargetPullState.FINISHED
            if completed_keys and backend._telemetry_enabled:
                backend._record_progress_counter(
                    TRANSFER_BLOCKS_METRIC, len(completed_keys), (scope,)
                )
                backend._record_progress_counter(
                    TRANSFER_BYTES_METRIC, completed_bytes, (scope,)
                )
            result = (
                "success"
                if all_completed
                else "partial"
                if completed_keys
                else _duration_label(_unserved_result(dominant or ""))
                if success
                else _outcome(self.failure_reason)
            )
            backend._record_progress_duration(scope, self.started_at, result)
            if debug:
                logger.debug(
                    "KVCR_EVENT target_transfer_completed scope=%s request_id=%s "
                    "op=%d source=%s requested=%d blocks=%d bytes=%d result=%s "
                    "unserved=%s",
                    scope,
                    self.request_id,
                    self.op_id[1],
                    self.remote_ctrl_ep,
                    len(self.keys),
                    len(completed_keys),
                    completed_bytes,
                    result,
                    _format_counts(unserved_counts),
                )
            return True, True

        if self.state is _TargetPullState.QUARANTINED:
            # Retain this tombstone indefinitely until quiescence is proven;
            # elapsed time alone cannot make its destination safe to reuse.
            return False, backend._dangling_ops.poll_target(progress, self, now)

        if self.state is _TargetPullState.WAITING_TERMINAL:
            if now >= self.deadline:
                self.state = _TargetPullState.QUARANTINED
                if trace is not None:
                    trace.mark(
                        "target.quarantined",
                        once=True,
                        status=_nvtx.Status.UNRESOLVED,
                        reason=Reason.DEADLINE,
                        retain_cause=True,
                    )
                backend._dangling_ops.poll_target(progress, self, now)
                backend._record_progress_duration(scope, self.started_at, "timeout")
                # Quarantine only ever ends in quiescence, so count here.
                self._record_unserved(scope)
                return False, True
            if not self.probe_sent:
                # Retry failed enqueues without extending the deadline.
                self.probe_sent = backend._dangling_ops.probe(progress, self)
                return False, self.probe_sent
            return False, False

        if now >= self.deadline or cancelled:
            self.failure_reason = (
                (_known_reason(event.get("reason")) or Reason.REMOTE_FAILURE.value)
                if cancelled
                else Reason.DEADLINE.value
            )
            self.state = _TargetPullState.WAITING_TERMINAL
            self.fetch_hint = None
            if trace is not None:
                trace.cancel_requested("target.cancel_requested", cancelled)
            config = backend._kvcr.config
            self.deadline += (
                config.abandon_timeout_ms - config.operation_timeout_ms
            ) / 1000
            backend._invalidate_control_peer(self.remote_ctrl_ep)
            self.probe_sent = backend._dangling_ops.probe(progress, self)
            if self.local_fill:
                backend._progress_outbound.append(
                    replace(
                        self,
                        completed_keys=set(self.completed_keys),
                    )
                )
            return False, True
        return False, False

    def close(self, progress: _KVCRProgress) -> bool:
        # Shutdown must not release destinations still awaiting a remote write.
        safe = self.state in (_TargetPullState.START_WRITE, _TargetPullState.FINISHED)
        if not safe and self.trace is not None:
            self.trace.shutdown_unresolved("target.shutdown_unresolved")
        elif safe and self.trace is not None:
            self.trace.end("target.remote")
        return safe

    def _record_unserved(self, scope: str) -> Counter[str]:
        """Count every requested key that was not written, by reason."""
        counts = Counter(self.unserved.values())
        if not self.success:
            failure = self.failure_reason or Reason.UNKNOWN.value
            counts[failure] += len(self.keys) - len(self.unserved)
        for reason, count in counts.items():
            self._backend._record_progress_counter(
                UNSERVED_BLOCKS_METRIC, count, (scope, reason)
            )
        return counts

    def key_results(self) -> dict[BlockKey, OpEntryResult]:
        """Per-key results: delivered, the block's own reason, or the write's."""
        completed = self.completed_keys if self.success else ()
        failure = _failed_result(self.failure_reason)
        return {
            key: _SUCCESS_RESULT
            if key in completed
            else _unserved_result(reason)
            if (reason := self.unserved.get(key)) is not None
            else failure
            for key in self.keys
        }


@dataclass(slots=True)
class _NvtxState:
    requested_blocks: int = -1
    target_incarnation: str | None = None
    trace: _nvtx._LifecycleTrace | None = field(default=None, repr=False, compare=False)
    trace_initialized: bool = False


@dataclass
class _SourceWriteOp(_RemoteOp):
    """Progress-owned write from prepared source descriptors."""

    state: _SourceWriteState
    remote_agent: str
    op_handle: int
    source_keys: tuple[BlockKey, ...]
    dst_descriptors: _Destinations
    _backend: "_RemoteFWDram" = field(repr=False, compare=False)
    src_descriptors: tuple[tuple[_TransferRef, ...], ...] = ()
    # Retain the source restriction across progress retries and owner admission.
    g2_only: bool = False
    transfer_id: int | None = None
    success: bool = False
    completed_indices: tuple[int, ...] = ()
    route: tuple[str, int] = ("", 0)
    nvtx_state: _NvtxState | None = None
    # Pending move keys; unacknowledged keys are reopened at completion.
    moving: tuple[BlockKey, ...] = ()
    # None means copy; else the keys to evict by layout, set at source preparation.
    evictions: dict[tuple[str, ...], list[BlockKey]] | None = None
    # None uses caller cleanup; a tuple (even empty) is owned by progress.
    local_sources: tuple["_LocalDramResidency", ...] | None = None
    # Reported to the target: why the operation failed, or why requested
    # indices were left out of completed_indices.
    failure_reason: Reason = Reason.UNKNOWN
    unserved: dict[str, list[int]] = field(default_factory=dict)
    ipc_notification: bytes | None = None

    def progress(
        self, progress: _KVCRProgress, _event: object | None
    ) -> tuple[bool, bool]:
        backend = self._backend
        nvtx_state = self.nvtx_state
        if nvtx_state is not None and not nvtx_state.trace_initialized:
            nvtx_state.trace_initialized = True
            if backend._nvtx is not None:
                nvtx_state.trace = backend._nvtx.source(self, backend._kvcr)
        trace = nvtx_state.trace if nvtx_state is not None else None
        observed_work = False
        write_id = (self.route[0], self.op_handle)
        status = backend._dangling_ops.source_writes[write_id]
        if self.state is _SourceWriteState.WAITING_ACK:
            accepted = status.accepted_keys
            if status.cancel_requested or backend._kvcr._clock() >= self.deadline:
                accepted = set()
            elif accepted is None:
                return False, False
            self.moving = tuple(key for key in self.moving if key not in accepted)
            if self.evictions:
                backend._progress_outbound.extend(
                    _Invalidate(keys=retained, key_layout=layout)
                    for layout, keys in self.evictions.items()
                    if (retained := tuple(key for key in keys if key in accepted))
                )
            self.state = _SourceWriteState.FINISHED
            backend._dangling_ops.finish_source(self)
            return True, True
        if self.transfer_id is None:
            if status.cancel_requested:
                self.state = _SourceWriteState.NOTIFY_FAILURE
            if (
                self.state is _SourceWriteState.NOTIFY_FAILURE
                or backend._kvcr._clock() >= self.deadline
            ):
                if status.cancel_requested:
                    failure_reason = Reason.CANCELLED
                elif self.state is _SourceWriteState.NOTIFY_FAILURE:
                    failure_reason = self.failure_reason
                else:
                    failure_reason = Reason.DEADLINE
                if failure_reason is Reason.UNKNOWN and trace is not None:
                    failure_reason = trace.failure_reason
                backend._send_write_done(
                    progress,
                    self.remote_agent,
                    self.op_handle,
                    False,
                    reason=_wire_reason(failure_reason),
                )
                self.success = False
                self.state = _SourceWriteState.FINISHED
                backend._record_progress_duration(
                    "source_write",
                    self.started_at,
                    _outcome(_wire_reason(failure_reason)),
                )
                backend._dangling_ops.finish_source(self)
                if trace is not None:
                    trace.complete_source(False, 0, reason=failure_reason)
                return True, True
            if self.state is not _SourceWriteState.READY_TO_WRITE:
                raise RuntimeError(f"KVCR source operation {self.op_id!r} is not ready")
            route_name, route_generation = self.route
            if route_name and (
                backend._route_generation.get(route_name, 0) != route_generation
            ):
                # Recheck on the submitting thread: a queued route may change,
                # and NIXL can reuse the old handle for the replacement peer.
                self.state = _SourceWriteState.NOTIFY_FAILURE
                self.failure_reason = Reason.ROUTE_CHANGED
                if trace is not None:
                    trace.reject("source.write.refused", Reason.ROUTE_CHANGED)
                return False, True
            if not self.src_descriptors:
                backend._send_write_done(
                    progress,
                    self.remote_agent,
                    self.op_handle,
                    True,
                    unserved=self.unserved,
                )
                self.success = True
                self.state = _SourceWriteState.FINISHED
                # Nothing to write: a miss, or this source's own fault.
                dominant = _dominant_reason(self.unserved)
                result = _outcome(dominant or Reason.NOT_RESIDENT.value)
                backend._record_progress_duration(
                    "source_write", self.started_at, result
                )
                self._log_completed(result)
                backend._dangling_ops.finish_source(self)
                if trace is not None:
                    trace.complete_source(
                        True, 0, reason=_nvtx.reason_from_name(dominant)
                    )
                return True, True
            submit_started_at = backend._kvcr._timer()
            try:
                status.submitted = True
                src = tuple(chain.from_iterable(self.src_descriptors))
                dst = (
                    self.dst_descriptors
                    if isinstance(self.dst_descriptors, _DeliveryBatch)
                    else tuple(chain.from_iterable(self.dst_descriptors))
                )
                notification = _write_done_notif(
                    self.op_handle,
                    True,
                    completed_indices=self.completed_indices,
                    source_incarnation=(
                        backend._dangling_ops.incarnation
                        if self.moving or self.evictions
                        else None
                    ),
                    unserved=self.unserved,
                )
                transfer = None
                if status.cuda_ipc is not None:
                    transfer = progress.submit_ipc_write(
                        src,
                        dst,
                        self.remote_agent,
                        status.cuda_ipc,
                        clock=backend._kvcr._clock,
                        deadline=self.deadline,
                        capture_telemetry=backend._telemetry_enabled,
                    )
                    if transfer is None and backend._kvcr._clock() >= self.deadline:
                        status.submitted = False
                        return False, True  # Report deadline on the next poll.
                if transfer is None:
                    transfer = progress.submit_transfer(
                        "WRITE",
                        src,
                        dst,
                        remote_side_agent=self.remote_agent,
                        backend=backend._options.backend,
                        notif_msg=notification,
                        capture_telemetry=backend._telemetry_enabled,
                        trace=trace,
                    )
                else:
                    self.ipc_notification = notification
                transfer_id, submitted = transfer
                self.transfer_id = transfer_id
                if submitted:
                    self.state = _SourceWriteState.WRITING
                else:
                    self._enter_cancel_pending(Reason.TRANSFER_FAILED)
                result = "success" if submitted else "failed"
                backend._record_progress_duration(
                    "transfer_submit", submit_started_at, result
                )
                if not submitted:
                    # Keep draining the write even if its warning fails.
                    with suppress(Exception):
                        logger.warning(
                            "KVCR start_write submission failed for op=%d",
                            self.op_handle,
                        )
                observed_work = True
            except Exception:
                logger.warning(
                    "KVCR start_write failed for op=%d",
                    self.op_handle,
                    exc_info=True,
                )
                backend._record_progress_duration(
                    "transfer_submit", submit_started_at, "failed"
                )
                self.success = False
                backend._send_write_done(
                    progress,
                    self.remote_agent,
                    self.op_handle,
                    False,
                    reason=_wire_reason(Reason.CREATE_ERROR),
                )
                backend._record_progress_duration(
                    "source_write", self.started_at, "failed"
                )
                self.state = _SourceWriteState.FINISHED
                backend._dangling_ops.finish_source(self)
                if trace is not None:
                    trace.complete_source(False, 0, reason=Reason.CREATE_ERROR)
                return True, True

        transfer_id = self.transfer_id
        if transfer_id is None:
            raise RuntimeError(f"KVCR source operation {self.op_id!r} lost transfer")
        if self.state is not _SourceWriteState.CANCEL_PENDING and (
            status.cancel_requested or backend._kvcr._clock() >= self.deadline
        ):
            self._enter_cancel_pending(
                Reason.CANCELLED if status.cancel_requested else Reason.DEADLINE
            )
            if trace is not None:
                trace.cancel_requested(
                    "source.write.cancel_requested", status.cancel_requested
                )
            observed_work = True
        cancelling = self.state is _SourceWriteState.CANCEL_PENDING
        transfer_result = backend._dangling_ops.poll_source(
            progress, self, cancelling=cancelling
        )
        if transfer_result is None:
            if progress._active_transfers[transfer_id].outcome is False:
                self._enter_cancel_pending(Reason.TRANSFER_FAILED)
            return False, observed_work
        self.transfer_id = None
        success, telemetry = transfer_result
        self.success = success and not cancelling
        failure_reason: str | None = None
        if self.success:
            backend._record_transfer_telemetry(telemetry)
            if self.ipc_notification is not None:
                # NIXL normally sends this as part of the WRITE. An IPC write
                # is terminal only after its stream drains and all imports close.
                backend._send_notification(
                    progress, self.remote_agent, self.op_handle, self.ipc_notification
                )
            backend._record_progress_counter(
                TRANSFER_BLOCKS_METRIC,
                len(self.keys),
                ("source_write",),
            )
        else:
            if self.failure_reason is Reason.UNKNOWN:
                # Native completion failed (or disconnected) with no earlier cause.
                self.failure_reason = Reason.TRANSFER_FAILED
            failure_reason = self.failure_reason.value
            backend._send_write_done(
                progress,
                self.remote_agent,
                self.op_handle,
                False,
                reason=failure_reason,
            )
        result = (
            ("partial" if self.unserved else "success")
            if self.success
            else _outcome(failure_reason)
        )
        backend._record_progress_duration("source_write", self.started_at, result)
        self._log_completed(result)
        waiting_ack = self.success and bool(self.moving or self.evictions)
        self.state = (
            _SourceWriteState.WAITING_ACK if waiting_ack else _SourceWriteState.FINISHED
        )
        backend._dangling_ops.finish_source(self)
        if trace is not None:
            trace.complete_source(
                self.success,
                len(self.source_keys),
                reason=_nvtx.reason_from_name(_dominant_reason(self.unserved))
                if self.success and self.unserved
                else None,
            )
        if waiting_ack:
            config = backend._kvcr.config
            self.deadline += (
                config.abandon_timeout_ms - config.operation_timeout_ms
            ) / 1000
            # Release framework pins now; keep move dependencies until acceptance.
            backend._progress_outbound.append(replace(self))
            return False, True
        return True, True

    def _log_completed(self, result: str) -> None:
        if not logger.isEnabledFor(logging.DEBUG):
            return
        logger.debug(
            "KVCR_EVENT source_transfer_completed op=%d source_op=%d target=%s "
            "blocks=%d bytes=%d result=%s unserved=%s",
            self.op_handle,
            self.op_id[1],
            self.route[0],
            len(self.source_keys) if self.success else 0,
            self._backend._kvcr._batch_descriptor_bytes(self.src_descriptors)
            if self.success
            else 0,
            result,
            _format_counts(
                {reason: len(indices) for reason, indices in self.unserved.items()}
            ),
        )

    def _enter_cancel_pending(self, cause: Reason) -> None:
        # A failed transfer also passes through CANCEL_PENDING. The first cause
        # stays the reported one however long cleanup takes.
        self.state = _SourceWriteState.CANCEL_PENDING
        if self.failure_reason is Reason.UNKNOWN:
            self.failure_reason = cause

    def close(self, progress: _KVCRProgress) -> bool:
        trace = self.nvtx_state.trace if self.nvtx_state is not None else None
        if self.state is _SourceWriteState.WAITING_ACK:
            self.state = _SourceWriteState.FINISHED
            self._backend._dangling_ops.finish_source(self)
            return True
        if self.transfer_id is not None:
            if (
                progress.poll_transfer(self.transfer_id, require_completion=True)
                is None
            ):
                if trace is not None:
                    trace.shutdown_unresolved("source.write.shutdown_unresolved")
                return False
            self.transfer_id = None
        self._backend._send_write_done(
            progress,
            self.remote_agent,
            self.op_handle,
            False,
            # Shutdown is only the fallback; a recorded cause stays the reason.
            reason=_wire_reason(
                Reason.SHUTDOWN
                if self.failure_reason is Reason.UNKNOWN
                else self.failure_reason
            ),
        )
        self._backend._dangling_ops.finish_source(self)
        if trace is not None:
            trace.complete_source(
                False,
                0,
                reason=self.failure_reason
                if self.failure_reason is not Reason.UNKNOWN
                else trace.failure_reason
                if trace.failure_reason is not Reason.UNKNOWN
                else Reason.SHUTDOWN,
            )
        return True


_NOTIF_PREFIX = b"KVCR:"


def _write_done_notif(
    op_handle: OpHandle,
    success: bool,
    completed_indices: tuple[int, ...] = (),
    *,
    terminal: bool = True,
    source_incarnation: str | None = None,
    reason: str | None = None,
    unserved: Mapping[str, list[int]] | None = None,
) -> bytes:
    # reason and unserved are diagnostics; older targets ignore unknown fields.
    payload: dict[str, Any] = {
        "type": "write_done",
        "op_handle": op_handle,
        "success": success,
    }
    if success:
        payload["completed_indices"] = completed_indices
        if unserved:
            payload["unserved"] = unserved
    elif reason is not None:
        payload["reason"] = reason
    if source_incarnation is not None:
        payload["source_incarnation"] = source_incarnation
    if not terminal:
        payload["terminal"] = False
    return _NOTIF_PREFIX + msgspec.msgpack.encode(payload)


def _format_counts(counts: Mapping[str, int]) -> str:
    return ",".join(f"{key}:{count}" for key, count in sorted(counts.items())) or "-"


def _dominant_reason(unserved: Mapping[str, list[int]]) -> str | None:
    """The reason with the most indices; the first wins a tie."""
    return max(unserved, key=lambda reason: len(unserved[reason]), default=None)


def _wire_reason(reason: Reason) -> str | None:
    return None if reason is Reason.UNKNOWN else reason.value


# Peer-supplied reasons reach logs and metric labels, so only known names pass.
_KNOWN_REASONS = frozenset(
    reason.value for reason in Reason if reason not in (Reason.UNKNOWN, Reason.NONE)
)


def _known_reason(reason: object) -> str | None:
    return reason if type(reason) is str and reason in _KNOWN_REASONS else None


def _notification_unserved(
    payload: Mapping[str, Any],
    ordered_keys: tuple[BlockKey, ...],
    missing: Collection[BlockKey],
    excluded: Mapping[BlockKey, str],
) -> dict[BlockKey, str]:
    """Return why each missing key was not written; malformed input is ignored.

    ``excluded`` holds the reasons for keys left out of the request; they were
    never attempted, so the source's outcome does not change them.
    """
    if not missing:
        return {}
    sent = set(ordered_keys)
    unknown, miss = Reason.UNKNOWN.value, Reason.REMEMBERED_MISS.value
    unserved = {
        key: excluded.get(key, unknown if key in sent else miss)
        for key in chain(ordered_keys, excluded, missing)  # Stable ties.
        if key in missing
    }
    reported = payload.get("unserved")
    if not isinstance(reported, Mapping):
        return unserved
    for reason, indices in reported.items():
        if _known_reason(reason) is None or not isinstance(indices, list):
            continue
        for index in indices:
            if type(index) is int and 0 <= index < len(ordered_keys):
                key = ordered_keys[index]
                if key in unserved:
                    unserved[key] = reason
    return unserved


def _notification_completed_indices(
    payload: Mapping[str, Any], requested_count: int
) -> list[int]:
    indices = payload.get("completed_indices")
    if (
        not isinstance(indices, list)
        or len(indices) > requested_count
        or any(
            type(index) is not int or not 0 <= index < requested_count
            for index in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise TypeError("invalid completed indices")
    return indices


def _decode_notif(notif: bytes) -> dict[str, Any] | None:
    if not isinstance(notif, bytes) or not notif.startswith(_NOTIF_PREFIX):
        return None
    try:
        payload = msgspec.msgpack.decode(notif[len(_NOTIF_PREFIX) :])
    except msgspec.DecodeError:
        return None
    return payload if isinstance(payload, dict) else None
