# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Request advice, independent transfers, and local cache hints."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import msgspec

from .hint_types import (
    _Hint,
    _KVFetchHint,
    _KVInvalidateHint,
    _KVNoRetainHint,
    _KVPrefetchHint,
)
from .parser import reject_hint
from .results import HintResult, HintStatus

if TYPE_CHECKING:
    from ..backends.local_dram import _PendingResidencyOp
    from ..backends.remote_ops import _KeysToFetch
    from ..runtime.core import _KVCRCore
    from ..types import BlockKey, OpEntryResult, OpHandle
    from .dispatcher import HintDispatcher

    _CachedHit = tuple[BlockKey, tuple[str, ...]]

# Keys progress finalizes per hold of the state lock; an operation is never split.
# A destination admits a larger hint in slices of this size, one per hold.
_HOLD_KEYS = 256


class _HintHandler(ABC):
    """Base for handlers of one or more action types.

    Fetch advice runs on the caller. Independent actions run on progress;
    cache mutations, destination admission, and cleanup take the state lock.
    """

    @abstractmethod
    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None: ...

    def close(self) -> None:
        """Release handler state after the progress loop is quiescent."""


class _FetchHintHandler(_HintHandler):
    """Store request advice and apply any retention setting immediately."""

    def __init__(self, core: _KVCRCore, dispatcher: HintDispatcher) -> None:
        self._core = core  # backend access only
        self._dispatcher = dispatcher  # results

    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None:
        hint = cast(_KVFetchHint, hint)
        _NoRetainHintHandler.apply(self._core, hint)
        # One store call per hint; the store's own rules apply (a later hint
        # replaces the request's hashes, a different source fails the request).
        self._core._remote_fw_dram.submit_hint(
            hint.source_endpoint,
            hint.block_hashes,
            request_id,
            evict_on_finish=hint.ACTION_TYPE == "kv.evict_on_fetch",
        )
        self._dispatcher.report(
            HintResult(
                action_id=hint.action_id,
                action_type=hint.ACTION_TYPE,
                status=HintStatus.ACCEPTED,
                request_id=request_id,
                message_id=message_id,
            )
        )


class _NoRetainHintHandler(_HintHandler):
    """Set or clear retention advice on the receiving KVCR."""

    def __init__(self, core: _KVCRCore, dispatcher: HintDispatcher) -> None:
        self._core = core
        self._dispatcher = dispatcher

    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None:
        hint = cast(_KVNoRetainHint, hint)
        self.apply(self._core, hint)
        self._dispatcher.report(
            HintResult(
                action_id=hint.action_id,
                action_type=hint.ACTION_TYPE,
                status=HintStatus.COMPLETED,
                request_id=request_id,
                message_id=message_id,
            )
        )

    @staticmethod
    def apply(core: _KVCRCore, hint: _KVFetchHint | _KVNoRetainHint) -> None:
        """Record standalone or piggybacked advice; a rule is just a hash."""
        if hint.no_retain is None:
            return
        if hint.no_retain:
            core._no_retain.update(hint.block_hashes)
        else:
            core._no_retain.difference_update(hint.block_hashes)


@dataclass
class _PendingHint:
    receipt: HintResult
    remaining: int
    # Move keys for which the owner has queued the source handoff.
    handed_off: set[BlockKey] | None
    # A retry must exclude the whole hint, even after sibling claims end.
    protected: frozenset[BlockKey]
    queued: int = 0
    held: list[tuple[OpHandle, dict[BlockKey, OpEntryResult]]] = field(
        default_factory=list
    )


@dataclass
class _HintFetch:
    hint: _PendingHint
    targets: dict[int, BlockKey]
    results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    handle: OpHandle | None = None


class _IndependentHintHandler(_HintHandler):
    """Resolve independent hints for transfers or local invalidation."""

    def __init__(self, core: _KVCRCore) -> None:
        self._core = core
        self._completed: deque[tuple[OpHandle, dict[BlockKey, OpEntryResult]]] = deque()
        self._deferred: dict[tuple[OpHandle, BlockKey], _PendingResidencyOp] = {}
        # Layout fetches share one receipt and completion count per hint.
        self._pending_operations: dict[OpHandle, _HintFetch] = {}
        # The queue or current batch owns each slice until its lock hold ends.
        self._slices: dict[int, tuple[_PendingHint | None, tuple[_CachedHit, ...]]] = {}
        # Overlapping hints can reserve the same cached hit independently.
        self._reserved_hits: Counter[_CachedHit] = Counter()

    # Source: the hint's recipient.

    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None:
        """Resolve hashes for local invalidation or a destination fetch.

        Admission reports the hashes that did not resolve; the destination
        reports one combined outcome for all forwarded groups under the same
        action and message IDs.
        """
        from ..backends.remote_ops import _FetchGroup, _KeysToFetch

        hint = cast(_KVPrefetchHint | _KVInvalidateHint, hint)
        core = self._core
        if core._local_dram is None:
            reason = "source_has_no_managed_dram"
        elif isinstance(hint, _KVPrefetchHint) and hint.destination_endpoint == getattr(
            core.framework_control, "endpoint", None
        ):
            reason = "self_destination"
        else:
            reason = None
        if reason is not None:
            core._hints_dispatcher.report(
                reject_hint(
                    hint.action_id, hint.ACTION_TYPE, reason, message_id, request_id
                )
            )
            return
        groups, failures = core.resolve_hashes(hint.block_hashes)
        status = HintStatus.ACCEPTED if groups else HintStatus.FAILED
        if isinstance(hint, _KVInvalidateHint):
            by_hash = {h: k for group in groups.values() for k, h in group.items()}
            for fetch in self._pending_operations.values():
                handed_off = fetch.hint.handed_off
                if handed_off is None:
                    continue
                for h in hint.block_hashes & fetch.targets.keys():
                    key = fetch.targets[h]
                    # An indexed hash must identify this particular move target.
                    if core._block_hash_map.get(h, key) != key:
                        continue
                    result = fetch.results.get(key)
                    if key not in handed_off and (result is None or result.success):
                        failures[h] = "protected"
                        by_hash.pop(h, None)
            if self._reserved_hits:
                # A queued slice would fetch a dropped hit back.
                for (layout, _), keys in groups.items():
                    for key, h in keys.items():
                        if (key, layout) in self._reserved_hits:
                            failures[h] = "protected"
                            by_hash.pop(h, None)
            queued = set(core._invalidation_handler.submit(by_hash.values()))
            core._drain_invalidation()
            for h, key in by_hash.items():
                if key not in queued:
                    failures[h] = "protected"
            status = HintStatus.COMPLETED if queued else HintStatus.FAILED
        elif groups:
            core._progress.submit(
                _KeysToFetch(
                    action_id=hint.action_id,
                    message_id=message_id,
                    move=hint.ACTION_TYPE == "kv.move",
                    groups=tuple(
                        _FetchGroup(
                            keys=tuple(hashes_by_key),
                            block_hashes=tuple(hashes_by_key.values()),
                            key_layout=layout,
                            sizes=sizes,
                        )
                        for (layout, sizes), hashes_by_key in groups.items()
                    ),
                    source_control_endpoint=hint.destination_endpoint,
                )
            )
        core._hints_dispatcher.report(
            HintResult(
                action_id=hint.action_id,
                action_type=hint.ACTION_TYPE,
                status=status,
                request_id=request_id,
                message_id=message_id,
                failures=failures or None,
            )
        )

    def _admitted(self, pending: _PendingHint) -> None:
        pending.queued -= 1
        if not pending.queued:
            # Release finished groups first, even if a later transfer stalls.
            self._completed.extendleft(reversed(pending.held))
            pending.held.clear()

    def _finish_slices(self, batch: list[object]) -> None:
        core = self._core
        pools = core._local_dram._pools
        for item in batch:
            continuation = self._slices.pop(id(item), None)
            if continuation is None:
                continue
            lost, hits = continuation
            for hit in hits:
                users = self._reserved_hits.pop(hit)
                if users > 1:
                    self._reserved_hits[hit] = users - 1
                    continue
                # An admitted hit normally has a fetch claim. Restore only a
                # copy still eligible for the reservation that just ended.
                key, layout = hit
                record = core._block_record_map.get(key)
                if record is None or record.pending_invalidation:
                    continue
                copy = record.local_dram
                if (
                    copy is not None
                    and copy.key_layout == layout
                    and not copy.claim_count
                ):
                    try:
                        pools._make_evictable(key)
                    except Exception as error:
                        pools._unscored.add(key)
                        core._record_background_error(error)
            if lost is not None:
                # A backend error dropped this slice before its fetches ran.
                self._admitted(lost)
                for group in item.groups:
                    try:
                        self._complete(
                            _HintFetch(lost, dict(zip(group.block_hashes, group.keys))),
                            {},
                        )
                    except Exception as error:
                        core._record_background_error(error)

    # Destination: the request's recipient.

    def defer(self, key: BlockKey, op: _PendingResidencyOp) -> bool:
        """Hand off an independent waiter woken by a caller-side release/fill."""
        handle = op.op_id[1]
        if handle not in self._pending_operations or self._core._progress.on_thread():
            return False
        self._deferred[handle, key] = op
        return True

    def poll_locked(self) -> None:
        """On progress, under the state lock: continue the waiters a caller
        handed over, then complete hints whose fetch ended."""
        local = self._core._local_dram
        deferred, self._deferred = self._deferred, {}
        for (_, key), op in deferred.items():
            if (
                local._pending_residency_ops.get(op.op_id) is op
                and key not in op.results
                and key not in op.capacity_waiters
            ):
                local._prepare_fetch(op, key, retry=True)
                local._finish_residency_if_ready(op)
        if deferred:
            # A deferred capacity waiter paused the caller's pass; continue it.
            local._resume_capacity_waiters()
        # Returning all the claims in one pass would undo the admission bound.
        budget = _HOLD_KEYS
        while self._completed and budget > 0:
            handle, entries = self._completed.popleft()
            pending = self._pending_operations[handle].hint
            if pending.queued:
                # Keep early hits off the eviction queue while later slices allocate.
                pending.held.append((handle, entries))
                continue
            budget -= len(entries)
            self._complete(self._pending_operations.pop(handle), entries)

    def register_fetch(self, handle: OpHandle, fetch: _HintFetch) -> None:
        # Admission can publish evictions before core.fetch returns.
        fetch.handle = handle
        self._pending_operations[handle] = fetch

    def requested(self, request: _KeysToFetch) -> None:
        """Fetch the requested blocks through the existing copy/move path."""
        core = self._core
        failures: dict[int, str] = {}
        receipt = HintResult(
            action_id=request.action_id,
            action_type="kv.move" if request.move else "kv.prefetch",
            status=HintStatus.ACCEPTED,
            message_id=request.message_id,
            failures=failures,
        )
        source = request.sender_control_endpoint
        groups = request.groups
        key_count = sum(len(group.keys) for group in groups)
        if core._local_dram is None:
            reason = "destination_has_no_managed_dram"
        elif not source or not request.sender_incarnation:
            reason = "invalid_request"
        elif (
            request.sender_incarnation == core._remote_fw_dram._dangling_ops.incarnation
        ):
            # An alias of this node's own endpoint: a move must not drop its
            # own copies through a self-addressed invalidation.
            reason = "self_source"
        elif (
            not groups
            or any(
                not group.keys or len(group.keys) != len(group.block_hashes)
                for group in groups
            )
            or len(keys := frozenset(k for g in groups for k in g.keys)) != key_count
            or len({h for g in groups for h in g.block_hashes if h >= 0}) != key_count
        ):
            reason = "invalid_request"
        else:
            reason = None
        if reason is not None:
            hashes = (h for group in groups for h in group.block_hashes)
            core._hints_dispatcher.report(
                msgspec.structs.replace(
                    receipt,
                    status=HintStatus.FAILED,
                    reason=reason,
                    failures=dict.fromkeys(hashes, reason) or None,
                )
            )
            return

        handed_off: set[BlockKey] | None = set() if request.move else None
        pending, cached = self._slices.get(id(request), (None, ()))
        if pending is not None:
            self._slices[id(request)] = None, cached  # Admitted in this hold.
        elif key_count <= _HOLD_KEYS:
            pending = _PendingHint(receipt, len(groups), handed_off, keys)
        else:
            # Admit _HOLD_KEYS keys per hold of the state lock, splitting a layout
            # group if needed. Later slices queue behind work that arrived since.
            slices, room = [[]], _HOLD_KEYS
            for group in groups:
                start = 0
                while start < len(group.keys):
                    if not room:
                        slices.append([])
                        room = _HOLD_KEYS
                    end = min(start + room, len(group.keys))
                    slices[-1].append(
                        msgspec.structs.replace(
                            group,
                            keys=group.keys[start:end],
                            block_hashes=group.block_hashes[start:end],
                        )
                    )
                    room -= end - start
                    start = end
            pending = _PendingHint(
                receipt,
                sum(map(len, slices)),
                handed_off,
                protected=keys,
                queued=len(slices),
            )
            records, pools = core._block_record_map, core._local_dram._pools
            for part in slices[1:]:
                later = msgspec.structs.replace(request, groups=tuple(part))
                # Earlier fetches and callers between holds can both evict a hit
                # before its slice gets a fetch claim: keep it out of the queue.
                cached = []
                for group in part:
                    layout = group.key_layout
                    if self._layout_sizes(layout) != group.sizes:
                        continue
                    for key in group.keys:
                        record = records.get(key)
                        local = record.local_dram if record is not None else None
                        if local is not None and local.key_layout == layout:
                            cached.append((key, layout))
                            pools._remove_evictable(key, local, suspend=True)
                self._reserved_hits.update(cached)
                self._slices[id(later)] = pending, tuple(cached)
                core._background_items.append(later)
            groups = slices[0]
        for group in groups:
            operation = _HintFetch(pending, dict(zip(group.block_hashes, group.keys)))
            if self._layout_sizes(group.key_layout) != group.sizes:
                self._complete(operation, {}, reason="incompatible_layout")
                continue
            try:
                core.fetch(
                    group.keys,
                    expected_layout=list(group.key_layout),
                    source_endpoint=source,
                    source_hashes=dict(zip(group.keys, group.block_hashes)),
                    move=request.move,
                    hint_fetch=operation,
                )
            except Exception as error:
                if operation.handle is not None:
                    self._pending_operations.pop(operation.handle, None)
                # Fatal progress failures retain their ordinary API behavior.
                core._progress.raise_if_failed()
                # Fail this group without escaping progress. Layout
                # conflicts are expected; anything else warns once.
                if not isinstance(error, ValueError):
                    core._hints_dispatcher.warn_handler_error(
                        receipt.action_type, "admission"
                    )
                self._complete(operation, {})
        if pending.queued:
            self._admitted(pending)

    def _layout_sizes(self, layout: tuple[str, ...]) -> tuple[int, ...] | None:
        """Return piece sizes for a layout this destination can store."""
        core = self._core
        try:
            _, local = core._validate_expected_layout(layout)
        except ValueError:
            return None
        return tuple(core._block_sizes[label.partition(":")[0]] for label in local)

    def _complete(
        self,
        fetch: _HintFetch,
        results: dict[BlockKey, OpEntryResult],
        *,
        reason: str = "operation_failed",
    ) -> None:
        """Settle the group and report once the entire hint has finished."""
        core = self._core
        pending = fetch.hint
        claims = [
            result.release_handle
            for result in results.values()
            if result.release_handle is not None
        ]
        receipt = pending.receipt
        failures = receipt.failures
        assert failures is not None
        for block_hash, key in fetch.targets.items():
            result = results.get(key)
            if (
                result is None
                or not result.success
                or (pending.handed_off is not None and key not in pending.handed_off)
            ):
                failures[block_hash] = reason
        pending.remaining -= 1
        if claims:
            core.release(claims)
        if pending.remaining:
            return
        self._core._hints_dispatcher.report(
            msgspec.structs.replace(
                receipt,
                status=HintStatus.FAILED if failures else HintStatus.COMPLETED,
                failures=failures or None,
            )
        )

    def close(self) -> None:
        self._completed.clear()
        self._deferred.clear()
        self._pending_operations.clear()
        self._slices.clear()
        self._reserved_hits.clear()
