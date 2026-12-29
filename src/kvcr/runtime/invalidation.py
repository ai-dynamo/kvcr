# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Invalidate local cache copies after readers and transfers drain."""

from collections.abc import Collection
from enum import Enum, auto
from typing import TYPE_CHECKING

from ..backends.local_dram_pools import _LocalDramState
from ..types import BlockKey, CacheTier, OpEntryResult
from .progress import _FAILED_RESULT

if TYPE_CHECKING:
    from ..backends.local_dram import _PendingResidencyOp
    from .core import _BlockRecord, _KVCRCore


class _InvalidationScope(Enum):
    DRAM = auto()
    DRAM_AND_G3 = auto()


class _InvalidationHandler:
    """Remove sources under the owner lock after existing readers drain.
    Submission rejects new reads and deposits; a failed move reopens its keys.
    """

    def __init__(self, core: "_KVCRCore") -> None:
        self._core = core
        # The layout the destination holds; None means unrestricted removal.
        self._pending: dict[
            BlockKey, tuple["_BlockRecord", tuple[str, ...] | None]
        ] = {}
        # Recheck only on submission or release, not every idle poll.
        self._dirty: dict[BlockKey, None] = {}

    def has_pending(self) -> bool:
        return bool(self._pending)

    def rejected_entries(
        self, keys: Collection[BlockKey]
    ) -> dict[BlockKey, OpEntryResult]:
        """Check new requests once; admitted operations may resume during removal."""
        if not self._pending:
            return {}
        return {key: _FAILED_RESULT for key in keys if key in self._pending}

    def close(self) -> None:
        """Abandon pending removals after progress stops."""
        # G3 teardown and a closed-core handback must still exclude withdrawn G2.
        for record, _ in self._pending.values():
            if record.pending_invalidation is _InvalidationScope.DRAM:
                record.pending_invalidation = None
        self._core._outstanding_operations -= len(self._pending)
        self._pending.clear()
        self._dirty.clear()

    def _active_requests(
        self, key: BlockKey, record: "_BlockRecord"
    ) -> list["_PendingResidencyOp"]:
        # A batch dependency can outlive this key's terminal result.
        ops = self._core._local_dram._pending_residency_ops
        return [
            op
            for op_id in record.active_op_ids
            if (op := ops.get(op_id)) is not None and key not in op.results
        ]

    @staticmethod
    def _needs_producer(
        key: BlockKey, record: "_BlockRecord", active: Collection["_PendingResidencyOp"]
    ) -> bool:
        """Only reopen for pieces no admitted writer can still supply."""
        local = record.local_dram
        missing = None
        if local is not None:
            if not local.pending_labels or local.state is _LocalDramState.DISCARDING:
                return False
            if (
                local.state is _LocalDramState.FILLING
                and not local.pending_deposits
                and (
                    local.remote_indices is not None
                    or any(
                        key in op.claimed_keys and key in op.fill_sources
                        for op in active
                    )
                )
            ):
                # A fetch claims its destination before installing any writers.
                return False
            layout = local.key_layout
            missing = {
                label
                for i, (label, _) in enumerate(local.slots)
                if label in local.pending_labels and not local.writers[i]
            }
        # Capacity waiters may supply the remaining pieces even after the
        # first deposit has reserved its slots and installed its own writers.
        for op in active:
            if op.sources is None:
                continue
            if missing is None:
                layout = op.key_layout
                missing = set(op.requested_layout or ())
            if op.key_layout is None or op.key_layout == layout:
                missing.difference_update(ref.label for ref in op.sources[key])
        return bool(missing)

    def submit(
        self,
        keys: Collection[BlockKey],
        *,
        key_layout: tuple[str, ...] | None = None,
        include_g3: bool = False,
    ) -> tuple[BlockKey, ...]:
        """Return keys admitted for all requested tiers that hold a copy.

        Retain G2 copies protected by no_evict, partial reads, or a different
        complete layout. A pending deposit or fetch can still create a G2 copy.
        G3 is opt-in and drains independently of protected DRAM copies.
        """
        core = self._core
        local_dram = core._local_dram
        if local_dram is None:
            return ()
        pools = local_dram._pools
        state = pools._source_state
        candidates: dict[BlockKey, "_BlockRecord"] = {}
        g3 = core._g3 if include_g3 else None
        additional = []
        waiters = []
        for key in keys:
            record = core._block_record_map.get(key)
            if record is None:
                continue
            pending = self._pending.get(key)
            if pending is not None and (g3 is None or pending[1] is not None):
                continue  # Layout-bound moves may still reopen.
            local = record.local_dram
            if local is not None and (
                local.retention_claims
                or (key_layout is not None and local.key_layout != key_layout)
            ):
                continue
            active = (
                self._active_requests(key, record)
                if record.in_flight_ops and (local is None or g3 is not None)
                else ()
            )
            if local is None and not active and pending is None:
                if g3 is not None and record.readable_g3 is not None:
                    additional.append(key)
                continue
            if g3 is not None and active:
                waiters.extend(
                    (op, key)
                    for op in active
                    if key in op.capacity_waiters
                    and op.fill_sources.get(key) is CacheTier.G3
                )
            if g3 is not None and (
                # A duplicate deposit can join a fill without owning a writer.
                any(op.sources is not None and op.claim_on_ready for op in active)
                or self._needs_producer(key, record, active)
            ):
                continue
            if pending is not None:
                # A no_evict claim can be acquired while a DRAM-only hint drains.
                # Widen only after checking existing and pending protection.
                additional.append(key)
            else:
                candidates[key] = record
        marked = []
        if candidates:
            # Close admission atomically with progress acquiring readers, once
            # per batch. No slot reclamation or callbacks run under this lock.
            with state.lock:
                for key, record in candidates.items():
                    if pools.retains_partial_read(key):
                        continue
                    self._pending[key] = record, key_layout
                    self._dirty[key] = None
                    record.pending_invalidation = _InvalidationScope.DRAM
                    state.withdraw(key)
                    marked.append(key)
            # A batch can keep an unclaimed copy pending across allocations.
            for key in marked:
                local = candidates[key].local_dram
                if local is not None:
                    pools._remove_evictable(key, local)
            core._outstanding_operations += len(marked)
        if g3 is not None:
            # Disk-only keys and widened requests need no new DRAM operation.
            marked.extend(additional)
            for key in marked:
                record = core._block_record_map[key]
                if record.pending_invalidation is _InvalidationScope.DRAM:
                    record.pending_invalidation = _InvalidationScope.DRAM_AND_G3
                    # No disk withdrawal will notify recovery during a spill
                    # or while an earlier invalidated reader is draining.
                    if record.readable_g3 is None and not self._is_ready(record):
                        pools._residency_observer(key, record)
            # A successful disk removal must not mask a protected DRAM copy.
            g3.invalidate(keys)
            local_dram.resolve_invalidated_g3_waiters(waiters)
        return tuple(marked)

    def reopen(self, keys: Collection[BlockKey]) -> None:
        """Cancel a failed move's own pending keys; their copies stay readable."""
        for key in keys:
            pending = self._pending.get(key)
            if pending is not None:
                self._settle(key, pending[0], drop=False)

    def _settle(self, key: BlockKey, record: "_BlockRecord", *, drop: bool) -> bool:
        """Clear the pending mark, then drop or republish the copy; True if
        capacity changed."""
        core = self._core
        pools = core._local_dram._pools
        # Clear intent before callbacks can redeposit this key or poll again.
        del self._pending[key]
        self._dirty.pop(key, None)
        record.pending_invalidation = None
        core._outstanding_operations -= 1
        local = record.local_dram
        if local is None:
            core._prune_block_record(key)
            return False
        if drop:
            pools._drop(key)
            return True
        pools._publish_source(key, local)
        if local.retention_claims or local.source_readers:
            return False
        pools._make_evictable(key)
        return True

    def notify(self, key: BlockKey) -> None:
        if key in self._pending:
            self._dirty[key] = None

    @staticmethod
    def _is_ready(record: "_BlockRecord") -> bool:
        # Submission withdrew the source under the reader lock; its reader count
        # can now only decrease during owner-side completion processing.
        local = record.local_dram
        return not (
            record.in_flight_ops
            or local is not None
            and (local.claim_count > local.retention_claims or local.source_readers)
        )

    def drain(self) -> None:
        pools = self._core._local_dram._pools
        dirty, self._dirty = self._dirty, {}
        capacity_changed = False
        for key in dirty:
            # A preceding callback may have removed this key.
            pending = self._pending.get(key)
            if pending is None:
                continue
            record, layout = pending
            local = record.local_dram
            # A reader may be waiting for the very piece whose writer failed.
            # Reopen DRAM for the retry before waiting for that reader to drain.
            retry = (
                record.pending_invalidation is _InvalidationScope.DRAM_AND_G3
                and local is not None
                and local.pending_labels
                and self._needs_producer(
                    key, record, self._active_requests(key, record)
                )
            )
            if not retry and not self._is_ready(record):
                continue
            keep = local is not None and (
                retry
                or local.retention_claims
                or (layout is not None and local.key_layout != layout)
            )
            capacity_changed |= self._settle(key, record, drop=not keep)
        if capacity_changed:
            pools._resume_capacity_waiters()
