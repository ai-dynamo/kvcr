# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Remote DRAM path used by KVCR.

This module owns the G2-specific control protocol and NIXL source writes.
Caller-side source acquisition and framework pins are owned by remote_sources.
Sources and destinations may be local KVCR DRAM or framework memory.
Progress owns accepted operations; KVCR owns block state.

Target: hint/query -> fetch/deliver -> start_write -> write_done.
Source: start_write -> local claim/framework pin -> write -> write_done.
"""

import logging
import math
import time
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import TYPE_CHECKING, Any, cast

import msgspec

from .. import _nvtx
from ..config import RemoteFWDramOptions
from ..runtime.core import (
    DURATION_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
    _validate_memory_regions,
    logger,
)
from ..runtime.progress import (
    _SUCCESS_RESULT,
    _KVCRProgress,
    _OpId,
    _RegionMaps,
    _TransferRef,
)
from ..types import (
    BlockKey,
    CacheTier,
    OpEntryResult,
    OpHandle,
    Reason,
)
from .dangling_ops import _DanglingOps, _SourceWriteStatus
from .remote_ops import (
    _CONTROL_DECODER,
    _ControlMessage,
    _decode_notif,
    _failed_result,
    _Invalidate,
    _KeysToFetch,
    _known_reason,
    _LayoutProbe,
    _LayoutProbeAck,
    _NvtxState,
    _outcome,
    _PeerMessage,
    _SourceWriteOp,
    _SourceWriteState,
    _StartWrite,
    _TargetLayoutProbeOp,
    _TargetMetadata,
    _TargetMetadataAck,
    _TargetPullOp,
    _TargetPullState,
    _unserved_result,
    _write_done_notif,
    _WriteAccepted,
    _WriteProbe,
    _WriteProbeAck,
    _WriteRefused,
)
from .remote_sources import _RemoteSources, _SourcePinOp

if TYPE_CHECKING:
    from ..runtime.core import _KVCRCore
    from .local_dram import _NamedSource


@dataclass(frozen=True)
class _RequestHint:
    source: str | None
    block_hashes: frozenset[int]
    submitted_at: float | None
    evict_on_finish: bool = False
    failed: bool = False
    missing_keys: frozenset[BlockKey] = frozenset()
    trace: _nvtx._LifecycleTrace | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class _TargetMetadataRequest:
    """Request eager peer metadata setup from progress."""

    endpoint: str


@dataclass
class _ProgressUpdate:
    """Bounded progress-only telemetry and gauges returned to main."""

    metrics: list[tuple[str, str, int | float, tuple[str, ...]]]
    connected_remote_count: int


class _RemoteFWDram:
    """G2 remote framework-memory implementation behind KVCR."""

    def __init__(
        self,
        kvcr: "_KVCRCore",
        options: RemoteFWDramOptions,
    ) -> None:
        if options.metadata_retry_interval_ms <= 0:
            raise ValueError("metadata_retry_interval_ms must be positive")
        if not options.backend:
            raise ValueError("remote framework DRAM NIXL backend must be non-empty")
        self._framework_pinning = kvcr._request_pin_callback is not None
        if (
            self._framework_pinning
            and (
                kvcr._poll_pin_results_callback is None
                or kvcr._release_pin_callback is None
            )
        ) or (
            not self._framework_pinning
            and (
                kvcr._poll_pin_results_callback is not None
                or kvcr._release_pin_callback is not None
                or kvcr._cancel_pin_request_callback is not None
            )
        ):
            raise ValueError(
                "framework pinning requires request_pin, poll_pin_results, "
                "and release_pin"
            )
        self._kvcr = kvcr
        self._options = options
        self._nvtx = _nvtx.create_tracer()

        # Main-thread state: request hints, source ownership, and progress state.
        self._closed = False
        self._request_hints: dict[str, _RequestHint] = {}
        self._pending_layout_probes_by_request: dict[
            str, dict[OpHandle, _TargetLayoutProbeOp]
        ] = {}
        self._connected_remote_count = 0
        self._sources = _RemoteSources(self, kvcr)

        # Progress-thread state: G2 control and outbound events.
        self._pending_local_sources: list[tuple[_SourceWriteOp, tuple[str, ...]]] = []
        self._progress_outbound: list[object] = []
        self._progress_metrics: list[tuple[str, str, int | float, tuple[str, ...]]] = []
        self._telemetry_enabled = kvcr.config.enable_telemetry
        self._remote_agents_by_target: dict[str, tuple[bytes, str, _RegionMaps]] = {}
        # Bumped whenever a name's route is replaced: NIXL hands the same
        # handle back for a reused name, so queued operations from the dead
        # generation must be fenced by number, not by handle.
        self._route_generation: dict[str, int] = {}
        self._published_remote_count = 0
        self._metadata_acked_sources: set[str] = set()
        self._metadata_retry_after: dict[str, float] = {}
        # When each source last answered this target, pruned once stale.
        self._source_answered_at: dict[str, float] = {}
        self._source_answers_pruned_at = 0.0
        self._refused_writes: dict[_OpId, dict[str, Any]] = {}
        self._active_layout_probes: dict[OpHandle, _TargetLayoutProbeOp] = {}
        self._source_incarnation_epoch: dict[str, int] = {}
        self._dangling_ops = _DanglingOps(self)
        self._next_source_op_id = 1
        self._control = kvcr.framework_control

    # -------------------------------------------------------------------------
    # Backend interface used by KVCR.
    # -------------------------------------------------------------------------

    def submit_hint(
        self,
        src: str | None,
        block_hashes: frozenset[int],
        request_id: str | None,
        *,
        evict_on_finish: bool = False,
    ) -> None:
        kvcr = self._kvcr
        if request_id is not None:
            previous = self._request_hints.get(request_id)
            if previous is not None and previous.source != src:
                self._request_hints[request_id] = replace(previous, failed=True)
                if previous.trace is not None:
                    previous.trace.mark(
                        "hint.rejected",
                        status=_nvtx.Status.REJECTED,
                        reason=Reason.HINT_CONFLICT,
                    )
                return
            if previous is not None and previous.evict_on_finish != evict_on_finish:
                logger.debug(
                    "KV hint eviction change ignored by existing operations; "
                    "request_id=%s evict_on_finish=%s; applies to new operations",
                    request_id,
                    evict_on_finish,
                )
            trace = None
            if self._nvtx is not None:
                trace = self._nvtx.lifecycle(
                    request_id=request_id, requested_blocks=len(block_hashes)
                )
                if previous is not None and previous.trace is not None:
                    previous.trace.mark("hint.replaced", once=True)
                if trace is not None:
                    trace.mark("hint.submitted")
            self._request_hints[request_id] = _RequestHint(
                source=src,
                block_hashes=block_hashes,
                evict_on_finish=evict_on_finish,
                submitted_at=(
                    previous.submitted_at
                    if previous is not None and previous.submitted_at is not None
                    else kvcr._timer()
                ),
                trace=trace,
            )
        if src is not None and self._options.eager_ctrl_connect:
            kvcr._progress.submit(_TargetMetadataRequest(src))

    def query(self, key: BlockKey, request_id: str) -> bool:
        """Return whether ``key`` matches the request's remote hint."""
        request_hint = self._request_hints.get(request_id)
        adapter = self._kvcr._key_adapter
        if (
            request_hint is None
            or request_hint.source is None
            or request_hint.failed
            or key in request_hint.missing_keys
            or adapter is None
        ):
            return False
        # Evict-on-fetch is limited to advertised keys.
        if (
            request_hint.evict_on_finish or not self._options.opportunistic_query
        ) and adapter.encode_to_router(key) not in request_hint.block_hashes:
            return False
        return True

    def evicts_on_finish(
        self, request_id: str | None, named: "_NamedSource | None"
    ) -> bool:
        if named is not None:
            return named.move_keys is not None
        hint = self._request_hints.get(request_id)
        return hint is not None and hint.evict_on_finish and not hint.failed

    def probe(
        self,
        op_handle: OpHandle,
        probe_keys: tuple[BlockKey, ...],
        key_layout: tuple[str, ...],
        initial_results: dict[BlockKey, OpEntryResult],
        request_id: str | None,
        *,
        deadline: float,
    ) -> dict[BlockKey, OpEntryResult] | None:
        """Start a metadata-only remote probe; return immediate results on fast-fail."""
        kvcr = self._kvcr
        started_at = kvcr._timer()
        hint = self._request_hints.get(request_id) if request_id is not None else None
        if (
            hint is None
            or hint.source is None
            or self._control is None
            or self._control.endpoint is None
        ):
            reason = Reason.HINT_UNAVAILABLE.value
            failed = _failed_result(reason)
            for key in probe_keys:
                initial_results[key] = failed
            kvcr._record_duration("remote_layout_probe", started_at, _outcome(reason))
            return initial_results
        op = _TargetLayoutProbeOp(
            op_handle=op_handle,
            request_id=request_id,
            remote_ctrl_ep=hint.source,
            probe_keys=probe_keys,
            key_layout=key_layout,
            initial_results=initial_results,
            deadline=deadline,
            started_at=started_at,
            probe_key_set=frozenset(probe_keys),
            submitted_hint=hint,
        )
        kvcr._progress.submit(op)
        kvcr._outstanding_operations += 1
        assert request_id is not None
        self._pending_layout_probes_by_request.setdefault(request_id, {})[op_handle] = (
            op
        )
        return None

    def _start_target_pull(
        self,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        request_id: str | None,
        deadline: float,
        op_handle: OpHandle,
        *,
        local_fill: bool,
        evict_on_finish: bool,
        named_source: "_NamedSource | None" = None,
        probe_routed_keys: Collection[BlockKey] = (),
        probe_route_epoch: int | None = None,
    ) -> str | None:
        """Start the pull, or return why it cannot start."""
        kvcr = self._kvcr
        started_at = kvcr._timer()
        scope = "remote_fetch" if local_fill else "remote_deliver"
        current_hint = None
        # Keys left out of the request, kept so a failed pull still reports why.
        unserved: dict[BlockKey, str] = {}
        if named_source is not None:
            source, keys = named_source.source, tuple(blocks)
        else:
            current_hint = self._request_hints.get(request_id)
            if current_hint is not None and (
                current_hint.failed or current_hint.missing_keys.issuperset(blocks)
            ):
                return self._reject_pull(
                    scope,
                    started_at,
                    blocks,
                    Reason.HINT_INVALIDATED
                    if current_hint.failed
                    else Reason.REMEMBERED_MISS,
                )
            if current_hint is None or current_hint.source is None:
                return self._reject_pull(
                    scope, started_at, blocks, Reason.HINT_UNAVAILABLE
                )
            source = current_hint.source
            keys = (
                tuple(key for key in blocks if key not in current_hint.missing_keys)
                if current_hint.missing_keys
                else tuple(blocks)
            )
            if evict_on_finish:
                keys = tuple(key for key in keys if self.query(key, request_id))
                if not keys:
                    # Keep remembered misses distinct from unadvertised keys.
                    return self._reject_pull(
                        scope,
                        started_at,
                        blocks,
                        Reason.HINT_UNAVAILABLE,
                        remembered=sum(
                            key in current_hint.missing_keys for key in blocks
                        ),
                    )
            if len(keys) != len(blocks):
                kept = set(keys)
                unserved = {
                    key: Reason.REMEMBERED_MISS.value
                    if key in current_hint.missing_keys
                    else Reason.HINT_UNAVAILABLE.value
                    for key in blocks
                    if key not in kept
                }
            if current_hint.submitted_at is not None:
                self._request_hints[request_id] = replace(
                    current_hint, submitted_at=None
                )
                kvcr._record_duration(
                    "hint_wait", current_hint.submitted_at, "complete"
                )

        has_probe_routed = (
            not local_fill
            and probe_route_epoch is not None
            and any(key in probe_routed_keys for key in keys)
        )
        op = _TargetPullOp(
            state=_TargetPullState.START_WRITE,
            local_fill=local_fill,
            keys=frozenset(blocks),
            started_at=started_at,
            deadline=deadline,
            op_id=("target", op_handle),
            remote_ctrl_ep=source,
            _backend=self,
            ordered_keys=keys,
            dst_descriptors=tuple(tuple(blocks[key]) for key in keys),
            # Explicit operations have no request advice to update on completion.
            request_id=request_id if current_hint is not None else None,
            move=evict_on_finish,
            g2_only=named_source is not None,
            handed_off=named_source.handed_off if named_source is not None else None,
            unserved=unserved,
            probe_route_epoch=probe_route_epoch if has_probe_routed else None,
            reroute_blocks=(
                {key: blocks[key] for key in keys} if has_probe_routed else None
            ),
            key_layout=(
                kvcr._block_record_map[keys[0]].local_dram.key_layout
                if local_fill
                else ()
            ),
        )
        if named_source is not None and named_source.move_keys is not None:
            named_source.move_keys.difference_update(keys)
        if self._nvtx is not None:
            op.trace = self._nvtx.operation(
                kvcr,
                op_handle,
                blocks,
                request_id,
                local_fill=local_fill,
                hint_trace_id=(
                    current_hint.trace.trace_id
                    if current_hint is not None and current_hint.trace is not None
                    else 0
                ),
                range_name="target.remote",
            )
            if current_hint is not None and current_hint.trace is not None:
                current_hint.trace.mark("hint.used", op_handle=op_handle)
            if op.trace is not None:
                op.trace.mark("target.queued")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVCR_EVENT target_transfer_started scope=%s request_id=%s op=%d "
                "source=%s blocks=%d bytes=%d",
                scope,
                request_id,
                op_handle,
                source,
                len(keys),
                kvcr._descriptor_bytes(chain.from_iterable(op.dst_descriptors)),
            )
        try:
            if local_fill:
                kvcr._add_block_dependencies(op, new_operation=True)
            else:
                # Nothing reads block records for keys that are only delivered.
                kvcr._outstanding_operations += 1
            kvcr._progress.submit(op)
        except Exception:
            if op.trace is not None:
                op.trace.reject("target.queued.rejected", Reason.SUBMIT_REJECTED)
                op.trace.end("target.remote")
            raise
        if not local_fill and request_id is not None:
            whole_keys = (
                [key for key in keys if key not in probe_routed_keys]
                if probe_routed_keys
                else keys
            )
            if whole_keys:
                kvcr._remote_delivery_keys.setdefault(request_id, set()).update(
                    whole_keys
                )
        return None

    def _reject_pull(
        self,
        scope: str,
        started_at: float | None,
        blocks: Collection[BlockKey],
        reason: Reason,
        remembered: int = 0,
    ) -> str:
        self._kvcr._record_duration(scope, started_at, _outcome(reason.value))
        stats = self._kvcr._stats
        if stats is not None:
            for count, why in (
                (remembered, Reason.REMEMBERED_MISS),
                (len(blocks) - remembered, reason),
            ):
                if count:
                    stats.increase_counter(
                        UNSERVED_BLOCKS_METRIC, count, (scope, why.value)
                    )
        return reason.value

    def deliver(
        self,
        op_handle: OpHandle,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        request_id: str | None,
        *,
        deadline: float,
        probe_routed_keys: Collection[BlockKey] = (),
        probe_route_epoch: int | None = None,
    ) -> None:
        kvcr = self._kvcr
        if not blocks:
            kvcr._complete(op_handle, {})
            return
        evict = self.evicts_on_finish(request_id, None)
        reason = self._start_target_pull(
            blocks,
            request_id,
            deadline,
            op_handle,
            local_fill=False,
            evict_on_finish=evict,
            probe_routed_keys=probe_routed_keys,
            probe_route_epoch=probe_route_epoch,
        )
        if reason is None:
            return
        trace = kvcr._nvtx_operations.get(op_handle)
        if trace is not None:
            trace.reject("target.rejected", _nvtx.reason_from_name(reason))
        kvcr._complete(
            op_handle,
            dict.fromkeys(blocks, _failed_result(reason)),
        )

    def fetch(
        self,
        blocks: Mapping[BlockKey, list[_TransferRef]],
        request_id: str | None,
        deadline: float,
        *,
        op_handle: OpHandle,
        evict_on_finish: bool,
        named_source: "_NamedSource | None" = None,
    ) -> OpEntryResult | None:
        """Start a local fill, or return the result for every key if it cannot."""
        reason = self._start_target_pull(
            blocks,
            request_id,
            deadline,
            op_handle,
            local_fill=True,
            evict_on_finish=evict_on_finish,
            named_source=named_source,
        )
        return None if reason is None else _failed_result(reason)

    def poll_main(self, items: Collection[object]) -> None:
        self._sources.retry_releases()
        for item in items:
            if isinstance(item, _SourcePinOp):
                self._sources.start_source_pin(item)
            elif isinstance(item, _SourceWriteOp):
                self._sources.finish_source_write(item)
            elif isinstance(item, _TargetPullOp):
                if item.state is _TargetPullState.WAITING_TERMINAL:
                    if not item.local_fill:
                        raise RuntimeError(
                            "non-local target pull is waiting for terminal state"
                        )
                    self._kvcr._discard_local_dram_fill(
                        item.keys, failures=item.key_results()
                    )
                elif item.state is _TargetPullState.QUARANTINED:
                    self._finish_target_pull(item)
                elif item.state is _TargetPullState.FINISHED and item.uncertain:
                    self._release_target_dependencies(item)
                    if item.local_fill:
                        self._kvcr._complete_local_dram_fill(item.keys, success=False)
                elif item.state is _TargetPullState.FINISHED:
                    self._finish_target_pull(item)
                else:
                    raise RuntimeError(
                        f"KVCR target operation {item.op_id!r} returned to main "
                        f"in state {item.state.name}"
                    )
            elif isinstance(item, _ProgressUpdate):
                self._apply_progress_update(item)
            elif isinstance(item, _Invalidate):
                # The destination holds these keys; drop eligible local copies.
                self._kvcr._invalidation_handler.submit(
                    item.keys, key_layout=item.key_layout
                )
            elif isinstance(item, _KeysToFetch):
                # A source resolved its hashes; fetch them once outside the lock.
                self._kvcr._independent_hint_handler.receive(item)
            elif isinstance(item, _TargetLayoutProbeOp):
                self._finish_layout_probe(item)
            else:
                raise TypeError(f"unsupported KVCR main item: {type(item)!r}")
        if not self._closed:
            self._sources.poll()

    def discard_hint(self, request_id: str) -> None:
        hint = self._request_hints.pop(request_id, None)
        if hint is not None and hint.trace is not None:
            hint.trace.mark("hint.discarded", once=True)
        probes = self._pending_layout_probes_by_request.pop(request_id, None)
        if probes:
            for probe in probes.values():
                probe.discarded = True

    def has_pending_layout_probes(self, request_id: str) -> bool:
        return bool(self._pending_layout_probes_by_request.get(request_id))

    def supersede_layout_probes(
        self, request_id: str | None, keys: Collection[BlockKey]
    ) -> None:
        if request_id is None:
            return
        probes = self._pending_layout_probes_by_request.get(request_id)
        if not probes:
            return
        key_set = keys if isinstance(keys, (set, frozenset)) else set(keys)
        for probe in probes.values():
            overlap = key_set.intersection(probe.probe_key_set)
            if overlap:
                probe.superseded_keys.update(overlap)

    def _fail_request_hint(self, request_id: str | None) -> None:
        if request_id is None:
            return
        request_hint = self._request_hints.get(request_id)
        if request_hint is not None:
            self._request_hints[request_id] = replace(request_hint, failed=True)

    def close_main(self) -> None:
        if self._closed:
            return
        self._closed = True
        for hint in self._request_hints.values():
            if hint.trace is not None:
                hint.trace.mark("hint.discarded", once=True, reason=Reason.SHUTDOWN)
        self._request_hints.clear()
        self._pending_layout_probes_by_request.clear()
        self._sources.close()

    # -------------------------------------------------------------------------
    # Target side: request and receive remote KV.
    # -------------------------------------------------------------------------

    def _finish_target_pull(self, op: _TargetPullOp) -> None:
        trace = op.trace
        pushed = trace.push("target.main.consume") if trace is not None else False
        try:
            kvcr = self._kvcr
            if op.reroute:
                self._release_target_dependencies(op)
                op_handle = cast(OpHandle, op.op_id[1])
                reroute_blocks = op.reroute_blocks or {}
                if op.unserved:
                    if op_handle not in kvcr._joined_completions:
                        kvcr._joined_completions[op_handle] = (
                            set(reroute_blocks) | set(op.unserved),
                            {},
                        )
                    kvcr._complete(
                        op_handle,
                        {
                            key: _unserved_result(reason)
                            for key, reason in op.unserved.items()
                        },
                    )
                kvcr._dispatch_deliver(
                    op_handle,
                    reroute_blocks,
                    op.request_id,
                    op.deadline,
                    isolate_errors=True,
                )
                return
            caller_trace = kvcr._nvtx_operations.get(op.op_id[1])
            if caller_trace is not None and op.trace is not None:
                caller_trace.failure_reason = op.trace.failure_reason
            if op.state is not _TargetPullState.QUARANTINED:
                self._release_target_dependencies(op)
            completed_keys = op.completed_keys if op.success else set()
            if kvcr._key_history_enabled:
                kvcr._log_key_history(
                    "remote_fetch_completed"
                    if op.local_fill
                    else "remote_deliver_completed",
                    (key for key in op.ordered_keys if key in completed_keys),
                    CacheTier.REMOTE_G2,
                    request_id=op.request_id,
                    op_handle=cast(OpHandle, op.op_id[1]),
                )
            if not op.success:
                self._fail_request_hint(op.request_id)
            elif (
                op.request_id is not None
                and (hint := self._request_hints.get(op.request_id)) is not None
            ):
                self._request_hints[op.request_id] = replace(
                    hint,
                    missing_keys=hint.missing_keys.union(op.ordered_keys)
                    - completed_keys,
                )
            if op.local_fill:
                if op.state is _TargetPullState.QUARANTINED:
                    # DISCARDING already failed callers, but still owns the slots.
                    return
                accepted_keys = []
                if completed_keys:
                    accepted_keys = kvcr._complete_local_dram_fill(
                        tuple(key for key in op.ordered_keys if key in completed_keys),
                        success=True,
                    )
                # A fully served fill has no failures, so build no results for it.
                if len(completed_keys) != len(op.keys):
                    failures = {
                        key: result
                        for key, result in op.key_results().items()
                        if not result.success
                    }
                    if failures:
                        kvcr._complete_local_dram_fill(
                            failures.keys(), success=False, failures=failures
                        )
                if op.move:
                    index = kvcr._local_dram._pools._source_state.index
                    accepted_keys = [k for k in accepted_keys if index.get(k)]
            else:
                accepted_keys = completed_keys
                kvcr._complete(cast(OpHandle, op.op_id[1]), op.key_results())
            if op.move:
                kvcr._progress.submit(
                    _WriteAccepted(
                        op_handle=op.op_id[1],
                        keys=tuple(accepted_keys),
                        source_incarnation=op.source_incarnation,
                        source_control_endpoint=op.remote_ctrl_ep,
                    )
                )
                if op.handed_off is not None:
                    op.handed_off.update(accepted_keys)
        finally:
            if trace is not None:
                trace.tracer.pop(pushed)

    def _finish_layout_probe(self, op: _TargetLayoutProbeOp) -> None:
        kvcr = self._kvcr
        kvcr._outstanding_operations -= 1
        if op.request_id is not None:
            by_request = self._pending_layout_probes_by_request.get(op.request_id)
            if by_request is not None:
                by_request.pop(op.op_handle, None)
                if not by_request:
                    del self._pending_layout_probes_by_request[op.request_id]
        results = op.initial_results
        if op.failure_reason is not None:
            failed = _failed_result(op.failure_reason.value)
            for key in op.probe_keys:
                results[key] = failed
            kvcr._record_duration(
                "remote_layout_probe", op.started_at, _outcome(op.failure_reason.value)
            )
        else:
            missing = _failed_result(Reason.NOT_RESIDENT.value)
            mismatch = _failed_result(Reason.LAYOUT_MISMATCH.value)
            has_miss = False
            has_mismatch = False
            for key in op.probe_keys:
                if key in op.present_keys:
                    results[key] = _SUCCESS_RESULT
                elif key in op.mismatched_keys:
                    results[key] = mismatch
                    has_mismatch = True
                elif key in results:
                    has_mismatch = True
                else:
                    results[key] = missing
                    has_miss = True
            if (
                op.present_keys
                and op.key_layout
                and op.request_id is not None
                and not op.discarded
                and not op.stale_incarnation
                and self.is_peer_generation_current(
                    op.remote_ctrl_ep, op.verified_incarnation_epoch
                )
                and (hint := self._request_hints.get(op.request_id)) is not None
                and hint.source == op.remote_ctrl_ep
                and not hint.failed
            ):
                candidates = [
                    key
                    for key in op.present_keys
                    if key not in op.superseded_keys and key not in hint.missing_keys
                ]
                submitted_hint = op.submitted_hint
                needs_revalidate = (
                    submitted_hint is None
                    or hint.block_hashes != submitted_hint.block_hashes
                    or hint.evict_on_finish != submitted_hint.evict_on_finish
                )
                if needs_revalidate:
                    try:
                        eligible = [
                            key for key in candidates if self.query(key, op.request_id)
                        ]
                    except Exception:
                        logger.warning(
                            "KVCR layout probe hint revalidation failed for %r",
                            op.request_id,
                            exc_info=True,
                        )
                        eligible = []
                else:
                    eligible = candidates
                if eligible:
                    probed = kvcr._probed_remote_layouts.setdefault(op.request_id, {})
                    for key in eligible:
                        existing = probed.get(key)
                        if (
                            existing is not None
                            and existing[0] == op.remote_ctrl_ep
                            and existing[1] == op.verified_incarnation_epoch
                        ):
                            existing[2].add(op.key_layout)
                        else:
                            probed[key] = (
                                op.remote_ctrl_ep,
                                op.verified_incarnation_epoch,
                                {op.key_layout},
                            )
            outcome = "miss" if has_miss else ("failed" if has_mismatch else "success")
            kvcr._record_duration("remote_layout_probe", op.started_at, outcome)
        kvcr._complete(op.op_handle, results)

    def _release_target_dependencies(self, op: _TargetPullOp) -> None:
        if op.local_fill:
            self._kvcr._remove_block_dependencies(op)
        else:
            self._kvcr._outstanding_operations -= 1

    # -------------------------------------------------------------------------
    # Progress-thread lifecycle and control transport.
    # -------------------------------------------------------------------------

    def initialize_progress(self, _progress: _KVCRProgress) -> None:
        if self._nvtx is not None:
            self._nvtx.name_progress_thread()
        initialize_control = getattr(self._control, "initialize", None)
        if initialize_control is not None:
            initialize_control()

    def poll_progress(
        self, progress: _KVCRProgress, submissions: list[object]
    ) -> tuple[dict[object, object], bool]:
        observed_work = bool(submissions)
        for item in submissions:
            if isinstance(item, _TargetMetadataRequest):
                if self._source_quiet(item.endpoint, self._kvcr._clock()):
                    # An old ack says nothing about whether the source still
                    # answers; ask again so the answer overlaps scheduling.
                    self._metadata_acked_sources.discard(item.endpoint)
                if (
                    item.endpoint in self._metadata_acked_sources
                    or self._kvcr._clock()
                    < self._metadata_retry_after.get(item.endpoint, 0)
                ):
                    continue
                self._send_control(progress, item.endpoint, _TargetMetadata())
            elif isinstance(item, (_Invalidate, _KeysToFetch, _WriteAccepted)):
                # One-way: no reply is awaited and no public result depends on it.
                if not self._send_control(progress, item.source_control_endpoint, item):
                    logger.warning(
                        "KVCR %s could not reach %s",
                        item.__struct_config__.tag,
                        item.source_control_endpoint,
                    )
            elif isinstance(item, _TargetLayoutProbeOp):
                if self._kvcr._clock() >= item.deadline:
                    item.failure_reason = Reason.DEADLINE
                    self._progress_outbound.append(item)
                else:
                    item.sent_incarnation_epoch = self._source_incarnation_epoch.get(
                        item.remote_ctrl_ep, 0
                    )
                    if not self._send_control(
                        progress,
                        item.remote_ctrl_ep,
                        _LayoutProbe(
                            op_handle=item.op_handle,
                            keys=item.probe_keys,
                            key_layout=item.key_layout,
                        ),
                    ):
                        item.failure_reason = Reason.CONTROL_ERROR
                        self._progress_outbound.append(item)
                    else:
                        self._active_layout_probes[item.op_handle] = item
            else:
                raise TypeError(f"unsupported KVCR progress item: {type(item)!r}")

        # Warning suppression can be added if persistent backend faults
        # cause excessive polling logs.
        observed_work |= self._process_control_messages(progress)
        if self._active_layout_probes:
            now = self._kvcr._clock()
            for handle, probe in list(self._active_layout_probes.items()):
                if now >= probe.deadline:
                    self._active_layout_probes.pop(handle, None)
                    probe.failure_reason = Reason.DEADLINE
                    self._progress_outbound.append(probe)
                    observed_work = True
        if self._pending_local_sources and not progress._stop_requested:
            observed_work |= self._retry_local_sources(progress)
        # Only terminal notifications outrank a refusal for the same operation.
        events = self._poll_notifications(progress)
        for op_id in events:
            op = progress._in_flight_ops.get(op_id)
            if isinstance(op, _TargetPullOp):
                self._source_answered(op.remote_ctrl_ep)
        self._prune_source_answers()
        for op_id, refusal in self._refused_writes.items():
            native = events.get(op_id, {})
            if not native.get("terminal") and not (
                refusal.get("retry_metadata") and native.get("cancelled")
            ):
                events[op_id] = refusal
        self._refused_writes.clear()
        observed_work |= bool(events)
        return events, observed_work

    def needs_progress_poll(self) -> bool:
        # A source waiting out reader contention retries only when polled: releasing
        # the reader lock does not wake the progress thread. Active metadata probes
        # also need timer polling to enforce deadlines if a peer goes silent.
        return bool(self._pending_local_sources or self._active_layout_probes)

    def flush_progress(self) -> list[object]:
        if self._kvcr._progress._stop_requested and self._active_layout_probes:
            for probe in self._active_layout_probes.values():
                probe.failure_reason = Reason.SHUTDOWN
                self._progress_outbound.append(probe)
            self._active_layout_probes.clear()
        remote_count = len(self._remote_agents_by_target)
        if self._progress_metrics or remote_count != self._published_remote_count:
            self._progress_outbound.insert(
                0,
                _ProgressUpdate(
                    self._progress_metrics,
                    remote_count,
                ),
            )
            self._progress_metrics = []
            self._published_remote_count = remote_count
        outbound = self._progress_outbound
        self._progress_outbound = []
        return outbound

    def close_progress(self) -> None:
        # Accepted writes may still be waiting for main-thread pin acquisition.
        for (target, handle), status in self._dangling_ops.source_writes.items():
            cached = self._remote_agents_by_target.get(target)
            if not status.submitted and cached is not None:
                self._send_write_done(
                    self._kvcr._progress,
                    cached[1],
                    handle,
                    False,
                    reason=Reason.SHUTDOWN.value,
                )
        self._pending_local_sources.clear()
        close_control = getattr(self._control, "close", None)
        if close_control is not None:
            close_control()

    def _process_control_messages(self, progress: _KVCRProgress) -> bool:
        if self._control is None:
            return False
        try:
            messages = self._control.recv()
        except Exception:
            logger.warning("KVCR control receive failed", exc_info=True)
            return False
        handled = False
        for message, received_at in messages:
            try:
                payload = _CONTROL_DECODER.decode(message)
            except msgspec.ValidationError as error:
                handled |= self._handle_malformed_start_write(progress, message, error)
                continue
            except (TypeError, msgspec.DecodeError):
                continue
            handled_at = self._kvcr._timer()
            if isinstance(payload, (_TargetMetadataAck, _WriteRefused, _WriteProbeAck)):
                # Replies name the endpoint this target addressed.
                self._source_answered(payload.sender_control_endpoint)
            if isinstance(payload, _StartWrite):
                self._handle_start_write(progress, payload, received_at)
            elif isinstance(payload, (_Invalidate, _KeysToFetch)):
                # Owner-thread work: the main poll applies or starts it.
                self._progress_outbound.append(payload)
            elif isinstance(payload, _WriteAccepted):
                status = self._dangling_ops.source_writes.get(
                    (payload.target_agent, payload.op_handle)
                )
                if (
                    status is not None
                    and status.accepted_keys is None
                    and payload.sender_incarnation
                    and payload.sender_incarnation == status.target_incarnation
                    and payload.source_incarnation == self._dangling_ops.incarnation
                ):
                    status.accepted_keys = set(payload.keys)
            elif isinstance(payload, _TargetMetadata):
                self._handle_target_metadata(progress, payload)
            elif isinstance(payload, _TargetMetadataAck):
                self._handle_target_metadata_ack(progress, payload)
            elif isinstance(payload, _WriteRefused):
                self._handle_write_refused(progress, payload)
            elif isinstance(payload, _WriteProbe):
                self._dangling_ops.handle_probe(progress, payload)
            elif isinstance(payload, _WriteProbeAck):
                self._dangling_ops.handle_probe_ack(progress, payload)
            elif isinstance(payload, _LayoutProbe):
                self._handle_layout_probe(progress, payload)
            elif isinstance(payload, _LayoutProbeAck):
                self._handle_layout_probe_ack(payload)
            handled = True
            if handled_at is not None:
                self._record_progress_duration(
                    f"control_{payload.__struct_config__.tag}", handled_at, "handled"
                )
        return handled

    def _send_control(
        self,
        progress: _KVCRProgress,
        endpoint: str,
        payload: _ControlMessage,
    ) -> bool:
        kvcr = self._kvcr
        started_at = kvcr._timer()
        if self._control is None or progress.nixl_agent_metadata is None:
            self._record_progress_duration("control_enqueue", started_at, "failed")
            return False
        payload.target_agent = kvcr.nixl_agent_name
        payload.sender_incarnation = self._dangling_ops.incarnation
        sender_endpoint = self._control.endpoint
        if sender_endpoint is not None and payload.sender_control_endpoint is None:
            payload.sender_control_endpoint = sender_endpoint
        if not isinstance(payload, (_TargetMetadataAck, _LayoutProbeAck)):
            payload.source_control_endpoint = endpoint
        includes_metadata = (
            not isinstance(
                payload,
                (
                    _TargetMetadataAck,
                    _WriteRefused,
                    _Invalidate,
                    _KeysToFetch,
                    _WriteAccepted,
                    _LayoutProbe,
                    _LayoutProbeAck,
                ),
            )
            and endpoint not in self._metadata_acked_sources
            and (
                isinstance(payload, (_TargetMetadata, _StartWrite))
                or kvcr._clock() >= self._metadata_retry_after.get(endpoint, 0)
            )
        )
        if includes_metadata:
            payload.target_agent_metadata = progress.nixl_agent_metadata
            payload.target_regions = progress._memory_regions
        try:
            sent = self._control.send(endpoint, msgspec.msgpack.encode(payload))
        except Exception:
            logger.warning("KVCR control send failed to %s", endpoint, exc_info=True)
            sent = False
        self._record_progress_duration(
            "control_enqueue", started_at, "success" if sent else "failed"
        )
        if not sent:
            self._invalidate_control_peer(endpoint)
            # A source we could not reach must answer again before a start_write.
            self._source_answered_at.pop(endpoint, None)
            return False
        if includes_metadata:
            self._metadata_retry_after[endpoint] = (
                kvcr._clock() + self._options.metadata_retry_interval_ms / 1000
            )
        return True

    def _invalidate_control_peer(self, endpoint: str) -> None:
        self._metadata_acked_sources.discard(endpoint)
        self._metadata_retry_after.pop(endpoint, None)

    def _source_answered(self, endpoint: str | None) -> None:
        if endpoint:
            self._source_answered_at[endpoint] = self._kvcr._clock()

    def _source_quiet(self, endpoint: str, now: float) -> bool:
        """Whether ``endpoint`` must answer before a start_write is sent to it."""
        if self._control is None or self._control.endpoint is None:
            # Without a return address of our own, no answer can arrive.
            return False
        # A metadata exchange counts as current for as long as it would go
        # without a resend.
        return (
            now - self._source_answered_at.get(endpoint, -math.inf)
            >= self._options.metadata_retry_interval_ms / 1000
        )

    def _prune_source_answers(self) -> None:
        if not self._source_answered_at:
            return
        # Past the window an entry no longer skips the handshake, so dropping it
        # changes nothing and keeps departed endpoints from accumulating.
        now = self._kvcr._clock()
        window = self._options.metadata_retry_interval_ms / 1000
        if 0 <= now - self._source_answers_pruned_at < window:
            return
        self._source_answers_pruned_at = now
        self._source_answered_at = {
            endpoint: answered
            for endpoint, answered in self._source_answered_at.items()
            if now - answered < window
        }

    def _handle_layout_probe(
        self, progress: _KVCRProgress, payload: _LayoutProbe
    ) -> None:
        reply_to = payload.sender_control_endpoint
        if not reply_to:
            return
        source_endpoint = payload.source_control_endpoint or (
            self._control.endpoint if self._control is not None else None
        )
        # TODO: Query framework-owned blocks through an optional read-only
        # probe_blocks() binding when G2 cannot satisfy the request.
        local = self._kvcr._local_dram
        present, mismatched = (
            local._pools.check_layouts(payload.keys, payload.key_layout)
            if local is not None
            else ((), ())
        )
        self._send_control(
            progress,
            reply_to,
            _LayoutProbeAck(
                sender_control_endpoint=source_endpoint,
                op_handle=payload.op_handle,
                present_keys=present,
                mismatched_keys=mismatched,
            ),
        )

    def is_peer_generation_current(self, endpoint: str, epoch: int) -> bool:
        return self._source_incarnation_epoch.get(endpoint, 0) == epoch

    def _update_source_incarnation(
        self, endpoint: str, incarnation: str | None
    ) -> None:
        if incarnation is None:
            self._dangling_ops.sources.pop(endpoint, None)
        else:
            self._dangling_ops.sources[endpoint] = incarnation
        self._source_incarnation_epoch[endpoint] = (
            self._source_incarnation_epoch.get(endpoint, 0) + 1
        )

    def _handle_layout_probe_ack(self, payload: _LayoutProbeAck) -> None:
        probe = self._active_layout_probes.get(payload.op_handle)
        if probe is None:
            return
        if payload.sender_control_endpoint != probe.remote_ctrl_ep:
            return
        if self._kvcr._clock() >= probe.deadline:
            return
        incarnation = payload.sender_incarnation
        current = self._dangling_ops.sources.get(probe.remote_ctrl_ep)
        same_epoch = (
            self._source_incarnation_epoch.get(probe.remote_ctrl_ep, 0)
            == probe.sent_incarnation_epoch
        )
        stale_incarnation = not same_epoch and (
            not incarnation or current != incarnation
        )
        if not stale_incarnation:
            self._source_answered(probe.remote_ctrl_ep)
        if incarnation and same_epoch and current != incarnation:
            if current is not None:
                self._invalidate_control_peer(probe.remote_ctrl_ep)
            self._update_source_incarnation(probe.remote_ctrl_ep, incarnation)
        self._active_layout_probes.pop(payload.op_handle, None)
        probe.stale_incarnation = stale_incarnation
        probe.verified_incarnation_epoch = self._source_incarnation_epoch.get(
            probe.remote_ctrl_ep, 0
        )
        probe.present_keys = probe.probe_key_set.intersection(payload.present_keys)
        probe.mismatched_keys = frozenset(payload.mismatched_keys)
        self._progress_outbound.append(probe)

    def _handle_target_metadata(
        self, progress: _KVCRProgress, payload: _TargetMetadata
    ) -> None:
        try:
            self._remote_agent(progress, payload)
            self._ack_target_metadata(progress, payload)
        except _RemoteAgentCleanupError:
            raise
        except Exception:
            return

    def _handle_write_refused(
        self, progress: _KVCRProgress, payload: _WriteRefused
    ) -> None:
        endpoint = payload.sender_control_endpoint
        op_handle = payload.op_handle
        if endpoint is None:
            return
        op = progress._in_flight_ops.get(("target", op_handle))
        if not isinstance(op, _TargetPullOp) or op.remote_ctrl_ep != endpoint:
            return
        # Whatever answered is not the process our metadata was loaded into, so
        # drop the snapshot and let the next request republish it.
        self._invalidate_control_peer(endpoint)
        # Refresh the generation for future writes, not already in-flight ones.
        # A delayed refusal must not evict a generation learned after this op,
        # and a same-incarnation metadata refresh does not indicate a restart.
        refused_incarnation = op.source_incarnation
        incarnation = payload.sender_incarnation
        same_incarnation_metadata = (
            payload.reason == Reason.METADATA_REQUIRED.value
            and bool(incarnation)
            and refused_incarnation == incarnation
        )
        if (
            not same_incarnation_metadata
            and self._dangling_ops.sources.get(endpoint) == refused_incarnation
        ):
            self._update_source_incarnation(endpoint, None)
        if (
            payload.reason
            in (Reason.METADATA_REQUIRED.value, Reason.SOURCE_RESTARTED.value)
            and incarnation
            and not op.retried
            and op.state is _TargetPullState.WAITING_WRITE_DONE
            and not progress._stop_requested
            and self._kvcr._clock() < op.deadline
        ):
            self._refused_writes[("target", op_handle)] = {
                "terminal": False,
                "retry_metadata": incarnation,
            }
            return
        # A refusal is only sent before a write is submitted, so it is as terminal as a
        # failed write_done and safe to act on even from WAITING_TERMINAL. Deliberately
        # unauthenticated: a "resend it" signal on a channel already trusted to let a
        # start_write make a source write.
        self._refused_writes[("target", op_handle)] = {
            "success": False,
            # Any refusal is an abort; an unrecognised reason is still a refusal.
            "reason": _known_reason(payload.reason) or Reason.REFUSED.value,
        }

    def _handle_target_metadata_ack(
        self, progress: _KVCRProgress, payload: _TargetMetadataAck
    ) -> None:
        source_endpoint = payload.sender_control_endpoint
        if not source_endpoint:
            return
        incarnation = payload.sender_incarnation
        if incarnation:
            if self._dangling_ops.sources.get(source_endpoint) != incarnation:
                self._update_source_incarnation(source_endpoint, incarnation)
            handle = payload.op_handle
            if handle is not None:
                op = progress._in_flight_ops.get(("target", handle))
                if (
                    isinstance(op, _TargetPullOp)
                    and op.remote_ctrl_ep == source_endpoint
                    and op.source_incarnation is None
                ):
                    op.source_incarnation = incarnation
        self._metadata_acked_sources.add(source_endpoint)
        self._metadata_retry_after.pop(source_endpoint, None)

    def _ack_target_metadata(
        self,
        progress: _KVCRProgress,
        payload: _TargetMetadata | _StartWrite,
    ) -> None:
        if payload.target_agent_metadata is None:
            return
        target_control_endpoint = payload.sender_control_endpoint
        if not target_control_endpoint:
            return
        source_control_endpoint = payload.source_control_endpoint
        if not source_control_endpoint:
            return
        response = _TargetMetadataAck(
            sender_control_endpoint=source_control_endpoint,
            op_handle=payload.op_handle if isinstance(payload, _StartWrite) else None,
        )
        if not self._send_control(progress, target_control_endpoint, response):
            # Kept, route and cache both: an operation this start_write queued
            # still transfers over this route, and the peer re-sends its
            # metadata until the ack lands -- matching bytes reuse the entry,
            # changed bytes replace it through the refresh path.
            return

    # -------------------------------------------------------------------------
    # Source side: progress claims ready local DRAM or queues source acquisition
    # to main; progress writes to the target.
    # -------------------------------------------------------------------------

    def _handle_start_write(
        self, progress: _KVCRProgress, payload: _StartWrite, received_at: float
    ) -> None:
        started_at = self._kvcr._timer()
        op_handle = payload.op_handle
        if (
            payload.move
            and payload.sender_incarnation == self._dangling_ops.incarnation
        ):
            self._refuse_start_write(progress, payload, op_handle, "self_source")
            return
        remaining_timeout_ms = payload.remaining_timeout_ms
        keys = payload.keys
        dst_descriptors = payload.dst_descriptors
        if (
            not math.isfinite(remaining_timeout_ms)
            or remaining_timeout_ms <= 0
            or not keys
            or len(key_set := frozenset(keys)) != len(keys)
            or len(keys) != len(dst_descriptors)
        ):
            logger.warning("KVCR malformed start_write op=%d", op_handle)
            self._notify_start_write_failure(
                progress, payload, op_handle, Reason.MALFORMED.value
            )
            return

        remaining_timeout_ms = min(
            remaining_timeout_ms,
            self._kvcr.config.operation_timeout_ms,
        )
        deadline = received_at + remaining_timeout_ms / 1000
        try:
            fallback_target = (
                dst_descriptors[0][0].end_point_name if dst_descriptors[0] else None
            )
            target_agent, remote_agent = self._remote_agent(
                progress, payload, fallback_target=fallback_target
            )
            if self._framework_pinning:
                self._validate_destinations(target_agent, dst_descriptors)
            self._ack_target_metadata(progress, payload)
        except _RemoteAgentCleanupError:
            raise
        except Exception:
            logger.warning(
                "KVCR start_write setup failed for op=%d", op_handle, exc_info=True
            )
            self._notify_start_write_failure(
                progress, payload, op_handle, Reason.SETUP_FAILED.value
            )
            return

        write_id = (target_agent, OpHandle(op_handle))
        if status := self._dangling_ops.source_writes.get(write_id):
            if status.cancel_requested and not status.submitted:
                self._send_write_done(
                    progress,
                    remote_agent,
                    op_handle,
                    False,
                    reason=Reason.CANCELLED.value,
                )
            return
        expected = payload.source_incarnation
        if expected is not None and expected != self._dangling_ops.incarnation:
            # Another process was quoted: refuse pre-submit so the target retries
            # once quoting us, instead of failing the request natively.
            self._refuse_start_write(
                progress, payload, op_handle, Reason.SOURCE_RESTARTED.value
            )
            return
        # Duplicate requests above must not terminate an already submitted write.
        # Refuse expiry before claiming sources or handing a move to the owner.
        if progress._stop_requested or self._kvcr._clock() >= deadline:
            reason = (
                Reason.STOPPING.value
                if progress._stop_requested
                else Reason.DEADLINE.value
            )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "KVCR_EVENT source_transfer_refused op=%d target=%s "
                    "blocks=%d reason=%s expected_incarnation=%s incarnation=%s",
                    op_handle,
                    target_agent,
                    len(keys),
                    reason,
                    expected,
                    self._dangling_ops.incarnation,
                )
            self._send_write_done(
                progress, remote_agent, op_handle, False, reason=reason
            )
            return
        self._dangling_ops.source_writes[write_id] = _SourceWriteStatus(
            target_incarnation=payload.sender_incarnation
        )
        op_id = ("source", self._next_source_op_id)
        self._next_source_op_id += 1

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVCR_EVENT source_transfer_requested op=%d source_op=%d target=%s "
                "blocks=%d bytes=%s",
                op_handle,
                op_id[1],
                target_agent,
                len(keys),
                # Pinless destinations are validated later; don't inspect them.
                (
                    self._kvcr._descriptor_bytes(chain.from_iterable(dst_descriptors))
                    if self._framework_pinning
                    else "unvalidated"
                ),
            )

        source_write = _SourceWriteOp(
            state=_SourceWriteState.READY_TO_WRITE,
            op_id=op_id,
            keys=key_set,
            started_at=started_at,
            deadline=deadline,
            remote_agent=remote_agent,
            op_handle=op_handle,
            source_keys=keys,
            dst_descriptors=dst_descriptors,
            local_sources=(),
            _backend=self,
            g2_only=payload.g2_only,
            route=(target_agent, self._route_generation.get(target_agent, 0)),
            nvtx_state=_NvtxState(
                requested_blocks=len(keys),
                target_incarnation=payload.sender_incarnation,
            )
            if self._nvtx is not None
            else None,
        )
        if payload.move and payload.g2_only:
            # A move closes owner-side admission for its keys, so the owner
            # thread admits it; the write itself still runs on progress.
            self._queue_source_pin(source_write, payload.key_layout, move=True)
            return
        source_write.evictions = {} if payload.move else None
        prepared = self._try_local_source_write(
            progress, source_write, payload.key_layout
        )
        if prepared is None:
            self._pending_local_sources.append((source_write, payload.key_layout))
        elif not prepared:
            self._queue_source_pin(source_write, payload.key_layout)

    def _queue_source_pin(
        self, op: _SourceWriteOp, key_layout: tuple[str, ...], *, move: bool = False
    ) -> None:
        self._progress_outbound.append(
            _SourcePinOp(
                op_id=op.op_id,
                keys=op.keys,
                started_at=op.started_at,
                deadline=op.deadline,
                remote_agent=op.remote_agent,
                op_handle=op.op_handle,
                ordered_keys=op.source_keys,
                dst_descriptors=op.dst_descriptors,
                key_layout=key_layout,
                g2_only=op.g2_only,
                route=op.route,
                nvtx_state=op.nvtx_state,
                move=move,
                evict_on_finish=op.evictions is not None,
            )
        )

    def _retry_local_sources(self, progress: _KVCRProgress) -> bool:
        pending, self._pending_local_sources = self._pending_local_sources, []
        observed_work = False
        for item in pending:
            op, key_layout = item
            status = self._dangling_ops.source_writes[(op.route[0], op.op_handle)]
            if (
                self._kvcr._clock() >= op.deadline
                or status.cancel_requested
                or self._route_generation.get(op.route[0], 0) != op.route[1]
            ):
                # No claims were acquired, so there is no caller-side cleanup.
                op.state = _SourceWriteState.NOTIFY_FAILURE
                op.source_keys = ()
                op.dst_descriptors = ()
                op.failure_reason = (
                    Reason.DEADLINE
                    if self._kvcr._clock() >= op.deadline
                    else Reason.ROUTE_CHANGED
                )
                op.progress(progress, None)
                observed_work = True
                continue
            prepared = self._try_local_source_write(progress, op, key_layout)
            if prepared is None:
                self._pending_local_sources.append(item)
            else:
                observed_work = True
                if not prepared:
                    self._queue_source_pin(op, key_layout)
        return observed_work

    def _validate_destinations(
        self, target_agent: str, dst_descriptors: Iterable[Any]
    ) -> None:
        regions = self._remote_agents_by_target[target_agent][2]
        for descriptors in dst_descriptors:
            self._kvcr._validate_descriptors(
                descriptors, regions=regions, agent_name=target_agent
            )

    def _pinless_destinations_valid(
        self, op_handle: int, target_agent: str, dst_descriptors: Iterable[Any]
    ) -> bool:
        """Validate deferred pinless destinations; a bad peer is refused."""
        if self._framework_pinning:
            return True
        try:
            self._validate_destinations(target_agent, dst_descriptors)
        except Exception:
            logger.warning(
                "KVCR start_write destination validation failed for op=%d",
                op_handle,
                exc_info=True,
            )
            return False
        return True

    def _try_local_source_write(
        self,
        progress: _KVCRProgress,
        source_write: _SourceWriteOp,
        key_layout: tuple[str, ...],
    ) -> bool | None:
        """Return None to retry contention, False when caller work is needed."""
        local = self._kvcr._local_dram
        framework_pinning = self._framework_pinning and not source_write.g2_only
        # Until prepared, the unregistered write retains the original request.
        ordered_keys = source_write.source_keys
        dst_descriptors = source_write.dst_descriptors
        unserved: dict[str, list[int]] = {}
        if local is None:
            if framework_pinning:
                return False
            selected = ()
            unserved[Reason.NOT_RESIDENT.value] = list(range(len(ordered_keys)))
        else:
            selected = local._pools.acquire_readers(
                ordered_keys,
                dst_descriptors,
                key_layout,
                allow_missing=not framework_pinning,
                unserved=unserved,
                op_id=source_write.op_id,
            )
        if selected is None:
            return None
        if selected is False:
            return False
        if source_write.evictions is not None:
            for i, r, _ in selected:
                if not r.is_partial_delivery(key_layout, len(dst_descriptors[i])):
                    source_write.evictions.setdefault(r.key_layout, []).append(
                        ordered_keys[i]
                    )
        source_write.unserved = unserved
        completed_indices = tuple(index for index, _, _ in selected)
        if len(selected) != len(ordered_keys):
            ordered_keys = tuple(ordered_keys[i] for i in completed_indices)
            dst_descriptors = tuple(dst_descriptors[i] for i in completed_indices)
            source_write.keys = frozenset(ordered_keys)
        # Pinless start_write defers validation until readers are claimed: check
        # the claimed subset, or the whole request when nothing was claimed so a
        # malformed peer is refused rather than told "success".
        invalid = not self._pinless_destinations_valid(
            source_write.op_handle,
            source_write.route[0],
            dst_descriptors if selected else source_write.dst_descriptors,
        )
        if invalid:
            # The claimed readers stay owned by the op; finish_source releases
            # them as failed once the failure notification is sent.
            source_write.keys = frozenset()
            source_write.state = _SourceWriteState.NOTIFY_FAILURE
            source_write.failure_reason = Reason.INVALID_RESULT
        sources = tuple(residency for _, residency, _ in selected)
        try:
            source_write.source_keys = ordered_keys
            source_write.src_descriptors = tuple(refs for _, _, refs in selected)
            source_write.dst_descriptors = dst_descriptors
            source_write.completed_indices = completed_indices
            source_write.local_sources = sources
            # Retain cleanup ownership before native submission can start.
            progress._in_flight_ops[source_write.op_id] = source_write
        except BaseException:
            if sources:
                local._pools.finish_partial_reads(source_write.op_id, success=False)
                local._pools.release_readers(ordered_keys, sources, success=False)
            raise
        done, _ = source_write.progress(progress, None)
        if done:
            progress._in_flight_ops.pop(source_write.op_id)
        return True

    def _handle_malformed_start_write(
        self,
        progress: _KVCRProgress,
        message: bytes,
        error: msgspec.ValidationError,
    ) -> bool:
        # Recover routing fields even when the request body fails typed decoding.
        try:
            payload = msgspec.msgpack.decode(message)
        except (TypeError, msgspec.DecodeError):
            return False
        if not isinstance(payload, dict) or payload.get("type") != "start_write":
            return False
        op_handle = payload.get("op_handle")
        if type(op_handle) is not int:
            logger.warning("KVCR malformed start_write: invalid op_handle: %s", error)
            return True
        logger.warning("KVCR malformed start_write op=%d: %s", op_handle, error)
        try:
            peer = msgspec.convert(payload, type=_PeerMessage)
        except msgspec.ValidationError:
            # Keep supplied metadata so malformed requests cannot invite a retry.
            metadata = payload.get("target_agent_metadata")
            peer = _PeerMessage(
                target_agent_metadata=metadata if isinstance(metadata, bytes) else None
            )
            # Reuse cached routes only when metadata is absent.
            if peer.target_agent_metadata is None:
                target_agent = payload.get("target_agent")
                if isinstance(target_agent, str):
                    peer.target_agent = target_agent
            for name in ("sender_control_endpoint", "source_control_endpoint"):
                value = payload.get(name)
                if isinstance(value, str):
                    setattr(peer, name, value)
        self._notify_start_write_failure(
            progress, peer, op_handle, Reason.MALFORMED.value
        )
        return True

    def _notify_start_write_failure(
        self,
        progress: _KVCRProgress,
        payload: _PeerMessage,
        op_handle: OpHandle,
        reason: str,
    ) -> None:
        # TODO: reuse this request's peer resolution; if it failed, refuse over
        # control instead of retrying setup.
        try:
            _, remote_agent = self._remote_agent(progress, payload)
        except _RemoteAgentCleanupError:
            raise
        except Exception:
            # A promoted Guard adopts the dead primary's control endpoint but
            # not its peer table, so there is no NIXL route home to report on.
            # Refusing over the control channel is the only way this operation
            # ever reaches a terminal.
            logger.warning("KVCR refusing unresolvable start_write op=%d", op_handle)
            # No retry invitation from a stopping source: resolution fails here
            # even with good cached metadata, and we will not be around to serve.
            retryable = (
                payload.target_agent_metadata is None and not progress._stop_requested
            )
            self._refuse_start_write(
                progress,
                payload,
                op_handle,
                Reason.METADATA_REQUIRED.value if retryable else None,
            )
            return
        self._send_write_done(progress, remote_agent, op_handle, False, reason=reason)

    def _refuse_start_write(
        self,
        progress: _KVCRProgress,
        payload: _PeerMessage,
        op_handle: OpHandle,
        reason: str | None,
    ) -> None:
        reply_to = payload.sender_control_endpoint
        reflected_self = payload.source_control_endpoint
        if reply_to is None or reflected_self is None:
            return
        self._send_control(
            progress,
            reply_to,
            _WriteRefused(
                sender_control_endpoint=reflected_self,
                op_handle=op_handle,
                reason=reason,
            ),
        )

    # NIXL peer and descriptor setup.

    def _remote_agent(
        self,
        progress: _KVCRProgress,
        payload: _PeerMessage,
        fallback_target: str | None = None,
    ) -> tuple[str, str]:
        if progress._stop_requested:
            raise RuntimeError("KVCR progress is stopping")
        kvcr = self._kvcr
        agent = progress.nixl_agent
        target_agent = payload.target_agent
        if target_agent is msgspec.UNSET:
            target_agent = fallback_target
        if not target_agent:
            raise TypeError("missing target agent")
        target_metadata = payload.target_agent_metadata
        regions = None
        if target_metadata is not None:
            regions = payload.target_regions
            if regions is msgspec.UNSET:
                regions = ({}, {})
        cached = self._remote_agents_by_target.get(target_agent)
        if cached is not None and cached[1] in progress._disconnected_remote_agents:
            # A disconnect may drop NIXL's native metadata; reload only if it did.
            if not agent.check_remote_metadata(cached[1]):
                progress.release_prepared(cached[1])
                self._remote_agents_by_target.pop(target_agent)
                self._route_generation[target_agent] = (
                    self._route_generation.get(target_agent, 0) + 1
                )
            progress._disconnected_remote_agents.discard(cached[1])
            cached = self._remote_agents_by_target.get(target_agent)
        if cached is not None:
            cached_metadata, remote_agent, cached_regions = cached
            if target_metadata is None or (
                target_metadata == cached_metadata and regions == cached_regions
            ):
                reused_at = kvcr._timer()
                self._record_progress_duration("peer_setup", reused_at, "reused")
                return target_agent, remote_agent
        if regions is not None:
            if any(
                name != region.label
                for catalog in regions
                for name, region in catalog.items()
            ):
                raise ValueError(
                    "registration dictionary names must match region label"
                )
            _validate_memory_regions([*regions[0].values(), *regions[1].values()])
        if cached is not None:
            # TODO: distinguish peer restarts from additive metadata updates;
            # load additions without disconnecting the existing peer. Changed
            # metadata alone does not establish a restart.
            # Refresh can stay refused indefinitely: operation timeouts do not
            # release the old peer's native transfers.
            _unload_remote_agent(progress, remote_agent)
            self._remote_agents_by_target.pop(target_agent, None)
            self._route_generation[target_agent] = (
                self._route_generation.get(target_agent, 0) + 1
            )
        started_at = kvcr._timer()
        try:
            if target_metadata is None:
                raise TypeError("missing target agent metadata")
            remote_agent = agent.add_remote_agent(target_metadata)
            if isinstance(remote_agent, bytes):
                remote_agent = remote_agent.decode()
            if not isinstance(remote_agent, str) or not remote_agent:
                raise RuntimeError("add_remote_agent returned no agent name")
            owned = (
                remote_agent == agent.name
                or remote_agent in progress._prepared
                or any(
                    cached[1] == remote_agent
                    for cached in self._remote_agents_by_target.values()
                )
            )
            if owned:
                raise RuntimeError("NIXL remote agent is already initialized")
            try:
                progress.prepare_memory(remote_agent, regions, owner_name=target_agent)
            except BaseException:
                _unload_remote_agent(progress, remote_agent)
                raise
            self._remote_agents_by_target[target_agent] = (
                target_metadata,
                remote_agent,
                regions,
            )
        except Exception:
            self._record_progress_duration("peer_setup", started_at, "failed")
            raise
        self._record_progress_duration("peer_setup", started_at, "connected")
        return target_agent, remote_agent

    # Progress notifications, telemetry, and resource cleanup.

    def _poll_notifications(
        self, progress: _KVCRProgress
    ) -> dict[_OpId, dict[str, Any]]:
        agent = progress.nixl_agent
        get_new_notifs = getattr(agent, "get_new_notifs", None)
        if get_new_notifs is None:
            return {}
        events: dict[_OpId, dict[str, Any]] = {}
        try:
            for notifs in get_new_notifs().values():
                for raw in notifs:
                    payload = _decode_notif(raw)
                    if payload is None or payload.get("type") != "write_done":
                        continue
                    # op_handle must be an integer.
                    op_handle = payload.get("op_handle")
                    if type(op_handle) is not int:
                        continue
                    op_id = ("target", op_handle)
                    previous = events.get(op_id, {})
                    terminal = payload.get("terminal", True) is True
                    cancelled = previous.get("cancelled", False) or not payload.get(
                        "success", False
                    )
                    terminal |= previous.get("terminal", False)
                    # The first failure's reason survives a later native success.
                    if "reason" in previous:
                        payload.setdefault("reason", previous["reason"])
                    payload.update(terminal=terminal, cancelled=cancelled)
                    events[op_id] = payload
        except Exception:
            logger.warning("KVCR notification receive failed", exc_info=True)
            return {}
        return events

    def _record_transfer_telemetry(self, telemetry: Any | None) -> None:
        if not self._telemetry_enabled or telemetry is None:
            return
        try:
            self._progress_metrics.append(
                (
                    "histogram",
                    DURATION_METRIC,
                    telemetry.postDuration / 1e6,
                    ("transfer_post", "success"),
                )
            )
            self._progress_metrics.append(
                (
                    "histogram",
                    DURATION_METRIC,
                    telemetry.xferDuration / 1e6,
                    ("transfer", "success"),
                )
            )
            self._record_progress_counter(
                TRANSFER_BYTES_METRIC,
                telemetry.totalBytes,
                ("source_write",),
            )
        except Exception:
            logger.debug("KVCR failed to collect NIXL telemetry", exc_info=True)

    def _record_progress_duration(
        self, scope: str, started_at: float | None, result: str
    ) -> None:
        if not self._telemetry_enabled or started_at is None:
            return
        self._progress_metrics.append(
            (
                "histogram",
                DURATION_METRIC,
                time.monotonic() - started_at,
                (scope, result),
            )
        )

    def _record_progress_counter(
        self,
        name: str,
        value: int | float,
        labels: tuple[str, ...],
    ) -> None:
        if self._telemetry_enabled:
            self._progress_metrics.append(("counter", name, value, labels))

    def _apply_progress_update(self, update: _ProgressUpdate) -> None:
        self._connected_remote_count = update.connected_remote_count
        stats = self._kvcr._stats
        if stats is None:
            return
        for kind, name, value, labels in update.metrics:
            if kind == "histogram":
                stats.observe_histogram(name, value, labels)
            else:
                stats.increase_counter(name, value, labels)

    def _send_write_done(
        self,
        progress: _KVCRProgress,
        remote_agent: str,
        op_handle: OpHandle,
        success: bool,
        *,
        terminal: bool = True,
        reason: str | None = None,
        unserved: Mapping[str, list[int]] | None = None,
    ) -> None:
        agent = progress.nixl_agent
        send_notif = getattr(agent, "send_notif", None)
        if send_notif is None:
            logger.warning(
                "KVCR write_done notification failed for op=%d: API unavailable",
                op_handle,
            )
            return
        try:
            result = send_notif(
                remote_agent,
                _write_done_notif(
                    op_handle,
                    success,
                    terminal=terminal,
                    reason=reason,
                    unserved=unserved,
                ),
            )
        except Exception:
            logger.warning(
                "KVCR write_done notification failed for op=%d",
                op_handle,
                exc_info=True,
            )
            return
        if result is False:
            logger.warning("KVCR write_done notification failed for op=%d", op_handle)


class _RemoteAgentCleanupError(RuntimeError):
    """Native peer cleanup failed; propagate to the progress-thread handler."""


def _unload_remote_agent(progress: _KVCRProgress, remote_agent: str) -> None:
    if any(
        state.remote_side_agent == remote_agent
        for state in progress._active_transfers.values()
    ):
        raise RuntimeError(f"NIXL remote agent {remote_agent!r} has active transfers")
    try:
        progress.release_prepared(remote_agent)
        progress.nixl_agent.remove_remote_agent(remote_agent)
    except Exception as error:
        raise _RemoteAgentCleanupError(
            f"NIXL remote agent {remote_agent!r} cleanup failed"
        ) from error
