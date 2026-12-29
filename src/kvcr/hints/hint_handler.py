# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Request advice, independent transfers, and local cache hints."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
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
    from ..backends.remote_ops import _KeysToFetch
    from ..runtime.core import _KVCRCore
    from ..types import BlockKey, OpEntryResult, OpHandle
    from .dispatcher import HintDispatcher


class _HintHandler(ABC):
    """Base for handlers of one or more action types.

    ``submit`` runs on the caller's thread without the state lock and reports
    admission once. Handlers acquire the lock as needed for cache operations.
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
        self._received: deque[_KeysToFetch] = deque()
        # Layout fetches share one receipt and completion count per hint.
        self._pending_operations: dict[OpHandle, _HintFetch] = {}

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
        groups = None
        if isinstance(hint, _KVInvalidateHint):
            failures: dict[int, str] = {}
            by_hash = {
                h: key
                for h, key, _ in core.resolve_hint_keys(
                    hint.block_hashes, failures, include_g3=hint.include_g3
                )
            }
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
            with core._state_lock:
                queued = set(
                    core._invalidation_handler.submit(
                        by_hash.values(), include_g3=hint.include_g3
                    )
                )
                core._drain_invalidation()
            for h, key in by_hash.items():
                if key not in queued:
                    failures[h] = "protected"
            status = HintStatus.COMPLETED if queued else HintStatus.FAILED
        else:
            groups, failures = core.resolve_hashes(hint.block_hashes)
            status = HintStatus.ACCEPTED if groups else HintStatus.FAILED
        if groups:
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

    # Destination: the request's recipient.

    def receive(self, request: _KeysToFetch) -> None:
        """Queue a source's request; ``poll`` starts it outside the state lock."""
        self._received.append(request)

    def poll(self) -> None:
        while self._received:
            self.requested(self._received.popleft())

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
            or len({key for g in groups for key in g.keys}) != key_count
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

        pending = _PendingHint(receipt, len(groups), set() if request.move else None)
        # Move protection starts with each layout group's fetch. An inventory
        # callback that calls submit_hint() can still invalidate a key in a later group.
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
                # Fail this group without escaping the owner's poll. Layout
                # conflicts are expected; anything else warns once.
                if not isinstance(error, ValueError):
                    core._hints_dispatcher.warn_handler_error(
                        receipt.action_type, "admission"
                    )
                self._complete(operation, {})

    def _layout_sizes(self, layout: tuple[str, ...]) -> tuple[int, ...] | None:
        """Return piece sizes for a layout this destination can store."""
        core = self._core
        try:
            _, local = core._validate_expected_layout(layout)
        except ValueError:
            return None
        return tuple(core._block_sizes[label.partition(":")[0]] for label in local)

    def finish(self, completed, *, nested: bool):
        """Consume independent completions and return framework operations."""
        framework = []
        for handle, entries in completed:
            operation = self._pending_operations.get(handle)
            if operation is None:
                framework.append((handle, entries))
                continue
            # A nested poll can finish a sibling pull while the outer pull
            # is publishing its fill, before it has acknowledged the MOVE.
            # Keep the claims until the outer poll can judge the handoff.
            handed_off = operation.hint.handed_off
            if (
                nested
                and handed_off is not None
                and any(
                    result.success and key not in handed_off
                    for key, result in entries.items()
                )
            ):
                self._core._completion_queue.append((handle, entries))
                continue
            del self._pending_operations[handle]
            self._complete(operation, entries)
        return framework

    def _complete(
        self,
        fetch: _HintFetch,
        results: dict[BlockKey, OpEntryResult],
        *,
        reason: str = "operation_failed",
    ) -> None:
        """Release this group's claims; report once all groups have settled."""
        handles = tuple(
            result.release_handle
            for result in results.values()
            if result.release_handle is not None
        )
        if handles:
            self._core.release(handles)
        pending = fetch.hint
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
        self._received.clear()
        self._pending_operations.clear()
