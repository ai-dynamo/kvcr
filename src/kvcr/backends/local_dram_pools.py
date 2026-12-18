# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local DRAM pool allocation, residency, claims, and eviction."""

import heapq
import logging
import queue
import threading
from array import array
from collections import Counter, deque
from collections.abc import Callable, Collection, Mapping
from contextlib import closing
from enum import Enum, auto
from math import isfinite, ulp
from typing import TYPE_CHECKING, Literal, cast

import msgspec
import numpy as np

from ..config import LocalDramOptions
from ..runtime.policy_runtime import _EvictionHeap, _EvictionQueue
from ..runtime.progress import _OpId, _TransferRef
from ..types import (
    BlockKey,
    CacheTier,
    MemoryRef,
    OpEntryResult,
    OpEntryStatus,
    PlacementAction,
    Reason,
    RegionDescriptor,
    ReleaseHandle,
    ReleaseResult,
)

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)


def _layout_indices(
    layout: tuple[str, ...],
    requested: list[str],
    *,
    indices_by_label: dict[str, int | None] | None = None,
) -> list[int] | None:
    """Match full layouts or unambiguous pieces in the requested order."""
    if len(layout) == len(requested) and layout == tuple(requested):
        return list(range(len(layout)))
    if not requested:
        return None
    labels = set(requested)
    if len(labels) != len(requested):
        # Repeated pools are positional: require every occurrence in layout order.
        indices = [index for index, label in enumerate(layout) if label in labels]
        return indices if [layout[index] for index in indices] == requested else None
    if indices_by_label is not None:
        indices = [indices_by_label.get(label) for label in requested]
        return None if None in indices else cast(list[int], indices)
    if any(layout.count(label) != 1 for label in requested):
        return None
    return [layout.index(label) for label in requested]


class _LocalDramState(Enum):
    FILLING = auto()
    READY = auto()
    DISCARDING = auto()


class _LocalDramResidency(msgspec.Struct, gc=False, eq=False):
    """Cycle-free per-block DRAM slots; skip cyclic GC to avoid full-GC stalls.

    Reserved pieces become readable only after successful copies. Once all
    pieces are readable, pending_labels is None; writers is also None when
    no copies are in flight. refs is sparse until a completed residency is
    published for remote reads, then holds its immutable descriptor tuple.
    """

    slots: tuple[tuple[str, int], ...]  # Full descriptor label and parent-pool slot.
    state: _LocalDramState
    claim_count: int = 0
    retire_on_release: bool = False
    key_layout: tuple[str, ...] | None = None
    pending_labels: set[str] | None = None
    pending_deposits: int = 0
    writers: list[int] | None = None
    remote_indices: tuple[int, ...] | None = None
    remote_cancelled: bool = False
    refs: dict[int, _TransferRef] | tuple[_TransferRef, ...] = msgspec.field(
        default_factory=dict
    )
    # no_evict deposit claims, included in claim_count. Invalidation honours
    # these guarantees but waits for the other, temporary claims to drain.
    retention_claims: int = 0
    indices_by_label: dict[str, int | None] | None = None
    _layout: tuple[str, ...] | None = None
    _pool_counts: tuple[tuple[str, int], ...] | None = None
    _cached_size: int | None = None
    _slot_bytes: bytes | None = None
    source_readers: int = 0  # Includes completed reads awaiting access accounting.

    def __post_init__(self) -> None:
        self.slots = tuple(self.slots)
        if self.key_layout is None:
            self.key_layout = tuple(label for label, _ in self.slots)
        if self.state is _LocalDramState.FILLING:
            self.pending_labels = {label for label, _ in self.slots}
        if self.pending_labels and not self.writers:
            self.writers = [0] * len(self.slots)

    def ensure_slot_bytes(self) -> bytes:
        sb = self._slot_bytes
        if sb is None:
            sb = array("Q", (slot for _, slot in self.slots)).tobytes()
            self._slot_bytes = sb
        return sb

    def __eq__(self, other: object) -> bool:
        # The cached fields (refs onward) do not take part in equality.
        if not isinstance(other, _LocalDramResidency):
            return NotImplemented
        return (
            self.slots == other.slots
            and self.state is other.state
            and self.claim_count == other.claim_count
            and self.retire_on_release == other.retire_on_release
            and self.key_layout == other.key_layout
            and self.pending_labels == other.pending_labels
            and self.pending_deposits == other.pending_deposits
            and self.writers == other.writers
            and self.remote_indices == other.remote_indices
            and self.remote_cancelled == other.remote_cancelled
        )

    # The Struct's own __ne__ compares identity (eq=False); derive it from __eq__.
    __ne__ = object.__ne__

    def settle(self) -> None:
        """Drop the fill bookkeeping once nothing is pending or in flight."""
        if not self.pending_labels:
            self.pending_labels = None
            # Writer counts are held only by pending deposits and a remote fill.
            if not self.pending_deposits and self.remote_indices is None:
                self.writers = None

    @property
    def layout(self) -> tuple[str, ...]:
        if self._layout is None:
            self._layout = tuple(name for name, _ in self.slots)
        return self._layout

    @property
    def pool_counts(self) -> tuple[tuple[str, int], ...]:
        """(pool, slot count) pairs; a tuple so it stays out of the GC."""
        if self._pool_counts is None:
            slots = self.slots
            if len(slots) == 1:
                self._pool_counts = ((slots[0][0].partition(":")[0], 1),)
            else:
                self._pool_counts = tuple(
                    Counter(label.partition(":")[0] for label, _ in slots).items()
                )
        return self._pool_counts

    def prepare_label_index(self) -> None:
        # The reservation and its indices stay fixed for this residency.
        if self.indices_by_label is None:
            indices: dict[str, int | None] = {}
            for index, label in enumerate(self.layout):
                indices[label] = None if label in indices else index
            self.indices_by_label = indices

    def ready_indices(self, requested: list[str]) -> list[int] | None:
        if self.pending_labels and not self.pending_labels.isdisjoint(requested):
            return None
        return _layout_indices(
            self.layout, requested, indices_by_label=self.indices_by_label
        )

    def can_wait_for_pieces(self, requested: list[str]) -> bool:
        return (
            _layout_indices(
                self.layout, requested, indices_by_label=self.indices_by_label
            )
            is not None
        )


class _SourceState:
    """Reader state shared with progress; completions return work to the caller."""

    def __init__(self) -> None:
        # Owner paths take _state_lock before this lock; progress takes only this.
        self.lock = threading.Lock()
        # None keeps allocated, unpublished keys on the caller's preparation path.
        self.index: dict[BlockKey, _LocalDramResidency | None] = {}
        self.active: dict[BlockKey, _LocalDramResidency] = {}
        self.operations = 0
        self.completions: queue.SimpleQueue[
            tuple[tuple[BlockKey, ...], tuple[_LocalDramResidency, ...], bool]
        ] = queue.SimpleQueue()


class _LocalDramPools:
    """Own pool slots and claims independently of pending operations."""

    def __init__(
        self,
        kvcr: "_KVCRCore",
        region: LocalDramOptions,
        *,
        resume_capacity_waiters: Callable[[], None],
    ) -> None:
        if [pool[0] for pool in region.pools] != [
            pool[0] for pool in kvcr.pool_layouts
        ]:
            raise ValueError("local DRAM pools must match pool_layouts")
        if not region.backend:
            raise ValueError("local DRAM NIXL backend must be non-empty")

        self._kvcr = kvcr
        self._source_state = _SourceState()
        self._draining_source_completions = False
        self._regions: dict[str, tuple[int, int, int]] = {}
        self._free_slots: dict[str, deque[int]] = {}
        for (pool_name, address, length), (_, slot_size) in zip(
            region.pools, kvcr.pool_layouts
        ):
            if address <= 0:
                raise ValueError("local DRAM address must be positive")
            if type(length) is not int or length <= 0:
                raise ValueError("local DRAM pool size must be a positive integer")
            slot_count = length // slot_size
            if not slot_count:
                raise ValueError("local DRAM pool must hold at least one block")
            self._regions[pool_name] = (address, length, slot_size)
            self._free_slots[pool_name] = deque(range(slot_count))
        ranges = sorted(
            (address, address + length) for address, length, _ in self._regions.values()
        )
        if any(
            left_end > right_start
            for (_, left_end), (right_start, _) in zip(ranges, ranges[1:])
        ):
            raise ValueError("local DRAM pools must not overlap")
        self._evictable = _EvictionQueue()
        self._evictable_slots: Counter[str] = Counter()
        self._unscored: set[BlockKey] = set()
        self._capacity_eviction_key: BlockKey | None = None
        self._layout_index_cache: dict[
            tuple[tuple[str, ...], tuple[str, ...]], slice | tuple[int, ...] | None
        ] = {}
        self._dram_pool_array_cache: dict[
            tuple[str, ...],
            tuple[np.ndarray, np.ndarray, tuple[str, ...], Counter[str], tuple[tuple[str, int], ...], int],
        ] = {}
        self._pool_frozensets: dict[
            tuple[tuple[str, int], ...], frozenset[str]
        ] = {}
        # Handle -> (key, residency, retention); retention marks a no_evict claim.
        self._public_claims: dict[
            ReleaseHandle, tuple[BlockKey, _LocalDramResidency, bool]
        ] = {}
        self._next_release_handle = 1
        # A no-op until something attaches: the tiers publish residency
        # changes unconditionally, and only recovery cares to hear them.
        self._residency_observer: Callable[[BlockKey, "_BlockRecord"], None] = (
            lambda key, record: None
        )
        # Final claim release must wake waiters before returning to the caller.
        self._resume_capacity_waiters = resume_capacity_waiters

    @property
    def memory_regions(self) -> tuple[RegionDescriptor, ...]:
        return tuple(
            RegionDescriptor(addr=address, count=length // size, size=size, label=name)
            for name, (address, length, size) in self._regions.items()
        )

    @property
    def source_operations(self) -> int:
        state = self._source_state
        with state.lock:
            return state.operations

    def _mark_source_pending(self, key: BlockKey) -> None:
        with self._source_state.lock:
            self._source_state.index[key] = None

    def _publish_source(
        self,
        key: BlockKey,
        residency: _LocalDramResidency,
        refs: tuple[_TransferRef, ...] | None = None,
    ) -> None:
        if (
            residency.pending_labels
            or residency.state is not _LocalDramState.READY
            or residency.retire_on_release
            or self._kvcr._block_record_map[key].pending_invalidation
        ):
            return
        if refs is None and self._kvcr.framework_control is not None:
            refs = (
                self.source_refs(residency, range(len(residency.slots)))
                if residency.refs
                else tuple(self._descriptors(residency.slots))
            )
        state = self._source_state
        with state.lock:
            if refs is not None:
                residency.refs = refs
            state.index[key] = residency

    def has_complete_layouts(
        self,
        keys: tuple[BlockKey, ...],
        expected_layout: tuple[str, ...],
    ) -> tuple[BlockKey, ...]:
        """Return keys resident in local G2 that hold complete ``expected_layout``."""
        requested = list(expected_layout)
        state = self._source_state
        with state.lock:
            present = []
            for key in keys:
                residency = state.index.get(key)
                if residency is None:
                    continue
                if (
                    expected_layout
                    and residency.layout != expected_layout
                    and _layout_indices(
                        residency.layout,
                        requested,
                        indices_by_label=residency.indices_by_label,
                    )
                    is None
                ):
                    continue
                present.append(key)
            return tuple(present)

    def acquire_readers(
        self,
        keys: tuple[BlockKey, ...],
        destinations: tuple[tuple[_TransferRef, ...], ...],
        key_layout: tuple[str, ...],
        *,
        allow_missing: bool = False,
        unserved: dict[str, list[int]] | None = None,
    ) -> (
        tuple[tuple[int, _LocalDramResidency, tuple[_TransferRef, ...]], ...]
        | Literal[False]
        | None
    ):
        """Return indexed claims; None retries contention, False uses the caller.

        With ``allow_missing``, skipped indices are recorded in ``unserved`` by
        reason.
        """
        skipped = {} if unserved is None else unserved
        state = self._source_state
        if not state.lock.acquire(blocking=False):
            return None
        try:
            claims = []
            for index, (key, destination) in enumerate(zip(keys, destinations)):
                residency = state.index.get(key)
                if residency is None:
                    if allow_missing and key not in state.index:
                        skipped.setdefault(Reason.NOT_RESIDENT.value, []).append(index)
                        continue
                    return False
                available = cast(tuple[_TransferRef, ...], residency.refs)
                if key_layout and key_layout != residency.key_layout:
                    if allow_missing:
                        logger.debug("KVCR start_write layout mismatch key=%r", key)
                        skipped.setdefault(Reason.LAYOUT_MISMATCH.value, []).append(
                            index
                        )
                        continue
                    return False
                requested = [ref.label for ref in destination]
                if residency.layout == tuple(requested):
                    refs = available
                else:
                    indices = _layout_indices(
                        residency.layout,
                        requested,
                        indices_by_label=residency.indices_by_label,
                    )
                    if indices is None:
                        if allow_missing:
                            logger.debug("KVCR start_write layout mismatch key=%r", key)
                            skipped.setdefault(Reason.LAYOUT_MISMATCH.value, []).append(
                                index
                            )
                            continue
                        return False
                    refs = tuple(available[index] for index in indices)
                claims.append((index, residency, refs))
            result = tuple(claims)
            for index, residency, _ in result:
                residency.source_readers += 1
                state.active[keys[index]] = residency
            if result:
                state.operations += 1
            return result
        finally:
            state.lock.release()

    def release_readers(
        self,
        keys: tuple[BlockKey, ...],
        sources: tuple[_LocalDramResidency, ...],
        *,
        success: bool,
    ) -> None:
        """Queue reader release; retain eviction protection until access accounting."""
        state = self._source_state
        with state.lock:
            state.operations -= 1
            state.completions.put((keys, sources, success))

    def _drain_source_completions(self) -> None:
        if self._draining_source_completions:
            return
        self._draining_source_completions = True
        state = self._source_state
        completions = state.completions
        freed = False
        try:
            while True:
                try:
                    keys, sources, success = completions.get_nowait()
                except queue.Empty:
                    break
                if success:
                    self._kvcr._record_access(keys)
                with state.lock:
                    for key, residency in zip(keys, sources):
                        if residency.source_readers <= 0:
                            raise RuntimeError(
                                "local DRAM source reader ownership lost"
                            )
                        residency.source_readers -= 1
                        if not residency.source_readers:
                            state.active.pop(key)
                for key, residency in zip(keys, sources):
                    record = self._kvcr._block_record_map.get(key)
                    if record is not None and record.pending_invalidation:
                        self._kvcr._invalidation_handler.notify(key)
                    if (
                        record is not None
                        and record.local_dram is residency
                        and not residency.claim_count
                    ):
                        freed |= self._after_last_claim(key, residency)
        finally:
            self._draining_source_completions = False
        if freed and not self._kvcr._closed:
            self._resume_capacity_waiters()

    def _reclaimable_slots(self) -> dict[str, int]:
        slots = {
            name: len(free) + self._evictable_slots[name]
            for name, free in self._free_slots.items()
        }
        state = self._source_state
        with state.lock:
            for key, residency in state.active.items():
                if self._evictable.score(key) is not None:
                    for pool, count in residency.pool_counts:
                        slots[pool] -= count
        return slots

    def observe_residency(
        self, observer: Callable[[BlockKey, "_BlockRecord"], None]
    ) -> None:
        self._residency_observer = observer

    def adopt_recovery_slots(self, records: Mapping[BlockKey, "_BlockRecord"]) -> None:
        """Take the rows already-recovered records name, before the core starts.

        The records carry the residencies; this only makes the allocator agree
        with them. Ranking them is rank_recovered, which needs the policy to have
        seen every block first.
        """
        occupied = {pool_name: set() for pool_name in self._regions}
        for key, record in records.items():
            residency = record.local_dram
            if residency is None:
                continue
            if (
                residency.state is not _LocalDramState.READY
                or not residency.slots
                or residency.pending_labels
            ):
                raise ValueError("invalid local DRAM recovery slots")
            labels: set[str] = set()
            for label, slot in residency.slots:
                pool_name, separator, part = label.partition(":")
                pool = self._regions.get(pool_name)
                if (
                    pool is None
                    or (separator and (part in ("", "*") or label in labels))
                    or type(slot) is not int
                    or not 0 <= slot < pool[1] // pool[2]
                    or slot in occupied[pool_name]
                ):
                    raise ValueError("invalid local DRAM recovery slots")
                labels.add(label)
                occupied[pool_name].add(slot)
            declaration = self._kvcr._validate_expected_layout(
                list(residency.key_layout)
            )
            if tuple(declaration) != residency.layout:
                raise ValueError("invalid local DRAM recovery layout")
            # Byte counts depend on the receiving core's pool geometry.
            residency._cached_size = None
            residency.refs = {}
            residency.prepare_label_index()
            self._publish_source(key, residency)
        self._free_slots = {
            pool_name: deque(
                slot
                for slot in range(length // slot_size)
                if slot not in occupied[pool_name]
            )
            for pool_name, (_, length, slot_size) in self._regions.items()
        }

    def rank_recovered(self, records: Mapping[BlockKey, "_BlockRecord"]) -> None:
        """Make complete recovered rows evictable once the policy can score them.

        Separate from adopt_recovery_slots because a score is asked of the policy,
        and the policy only knows a block once it has been admitted. Without this a
        pool recovered full has no free row and no victim, so it refuses every
        deposit until a reader happens to release one of the recovered rows.
        """
        for key, record in records.items():
            if record.local_dram is not None:
                self._make_evictable(key)

    def telemetry_state(self) -> dict[str, int]:
        total_slots = sum(
            length // slot_size for _, length, slot_size in self._regions.values()
        )
        free_slots = sum(map(len, self._free_slots.values()))
        return {
            "local_g2_total_slots": total_slots,
            "local_g2_free_slots": free_slots,
            "local_g2_allocated_slots": total_slots - free_slots,
            "local_g2_evictable_slots": sum(self._reclaimable_slots().values())
            - free_slots,
        }

    def release(self, handles: Collection[ReleaseHandle]) -> list[ReleaseResult]:
        results: list[ReleaseResult] = []
        for handle in handles:
            claim = self._public_claims.pop(handle, None)
            if claim is None:
                results.append((handle, False))
                continue
            key, residency, retention = claim
            if retention:
                residency.retention_claims -= 1
            self._release_claim(key, residency)
            results.append((handle, True))
        self._update_capacity_pressure()
        return results

    def acquire_sources(
        self,
        keys: Collection[BlockKey],
        *,
        allow_filling: bool = False,
        op_id: _OpId | None = None,
    ) -> dict[BlockKey, _LocalDramResidency]:
        sources: dict[BlockKey, _LocalDramResidency] = {}
        for key in keys:
            if key in sources:
                continue
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if (
                residency is None
                or record.pending_invalidation
                and op_id not in (record.in_flight_ops or ())
                or residency.state is not _LocalDramState.READY
                and not (allow_filling and residency.state is _LocalDramState.FILLING)
            ):
                continue
            self._acquire_claim(key, residency)
            sources[key] = residency
        self._update_capacity_pressure()
        return sources

    def resolve_dram_pool_arrays(
        self, labels: tuple[str, ...]
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        tuple[str, ...],
        Counter[str],
        tuple[tuple[str, int], ...],
        int,
    ]:
        """Resolve and cache DRAM base addresses, slot sizes, and pool counts for labels."""
        cached = self._dram_pool_array_cache.get(labels)
        if cached is not None:
            return cached
        regions = self._regions
        bases = []
        sizes = []
        pool_names = []
        required: Counter[str] = Counter()
        total_bytes = 0
        for label in labels:
            pool = label.partition(":")[0]
            addr, _, slot_size = regions[pool]
            bases.append(addr)
            sizes.append(slot_size)
            pool_names.append(pool)
            required[pool] += 1
            total_bytes += slot_size
        entry = (
            np.array(bases, dtype=np.uint64),
            np.array(sizes, dtype=np.uint64),
            tuple(pool_names),
            required,
            tuple(required.items()),
            total_bytes,
        )
        if len(self._dram_pool_array_cache) < 4096:
            self._dram_pool_array_cache[labels] = entry
        return entry

    def _allocate_slots_fast(
        self,
        layout: tuple[str, ...],
        pool_names: tuple[str, ...],
        required: Counter[str],
        protected: frozenset[BlockKey],
        deadline: float,
    ) -> tuple[list[tuple[str, int]] | None, array | None, list[BlockKey], bool]:
        """Fast slot allocation using precomputed pool names and Counter."""
        free_slots = self._free_slots
        if all(len(free_slots[name]) >= count for name, count in required.items()):
            slot_idxs = array("Q")
            slots: list[tuple[str, int]] = []
            for label, pool in zip(layout, pool_names):
                idx = free_slots[pool].popleft()
                slots.append((label, idx))
                slot_idxs.append(idx)
            return slots, slot_idxs, [], False
        slots_slow, evicted, pending = self._allocate_slots(
            list(layout), protected, deadline
        )
        if slots_slow is None:
            return None, None, evicted, pending
        return (
            slots_slow,
            array("Q", (idx for _, idx in slots_slow)),
            evicted,
            pending,
        )

    def resolve_layout_indices(
        self,
        residency: _LocalDramResidency,
        requested: tuple[str, ...],
    ) -> slice | tuple[int, ...] | None:
        layout = residency.layout
        cache_key = (layout, requested)
        cached = self._layout_index_cache.get(cache_key)
        if cached is not None or cache_key in self._layout_index_cache:
            return cached
        residency.prepare_label_index()
        indices = _layout_indices(
            layout, list(requested), indices_by_label=residency.indices_by_label
        )
        if indices is None:
            resolved: slice | tuple[int, ...] | None = None
        elif (
            indices
            and indices[-1] - indices[0] + 1 == len(indices)
            and indices == list(range(indices[0], indices[-1] + 1))
        ):
            resolved = slice(indices[0], indices[-1] + 1)
        else:
            resolved = tuple(indices)
        if len(self._layout_index_cache) < 4096:
            self._layout_index_cache[cache_key] = resolved
        return resolved

    def extend_source_refs(
        self,
        residency: _LocalDramResidency,
        indices: slice | tuple[int, ...],
        out: list[_TransferRef],
    ) -> None:
        cached = residency.refs
        if type(cached) is tuple:
            if type(indices) is slice:
                out.extend(cached[indices])
            else:
                for index in indices:
                    out.append(cached[index])
            return
        slots = residency.slots
        descriptor = self._descriptor
        it = (
            range(indices.start, indices.stop)
            if type(indices) is slice
            else indices
        )
        for index in it:
            ref = cached.get(index)
            if ref is None:
                label, slot = slots[index]
                ref = cached[index] = descriptor(label, slot)
            out.append(ref)

    def source_refs(
        self, residency: _LocalDramResidency, indices: Collection[int]
    ) -> tuple[_TransferRef, ...]:
        cached = residency.refs
        if isinstance(cached, tuple):
            return tuple(cached[index] for index in indices)
        refs = []
        for index in indices:
            ref = cached.get(index)
            if ref is None:
                ref = cached[index] = self._descriptor(*residency.slots[index])
            refs.append(ref)
        return tuple(refs)

    def release_sources(self, keys: Collection[BlockKey]) -> None:
        for key in keys:
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if residency is None:
                raise RuntimeError(f"local DRAM source state lost for {key!r}")
            self._release_claim(key, residency)
        self._update_capacity_pressure()

    def retire_sources(self, keys: Collection[BlockKey]) -> None:
        """Retire claimed sources when their final internal claim is released."""
        state = self._source_state
        for key in dict.fromkeys(keys):
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if (
                residency is None
                or residency.state is not _LocalDramState.READY
                or residency.claim_count <= 0
            ):
                raise RuntimeError(f"local DRAM source cannot retire {key!r}")
            with state.lock:
                residency.retire_on_release = True
                if key in state.index:
                    state.index[key] = None

    def abandon_capacity_eviction(self, key: BlockKey) -> None:
        """Stop blocking local admission on an eviction that will not land.

        Waiters queue behind the slot a MOVE_TO eviction is about to free. When the
        move is abandoned, that reservation has to be dropped or every later admission
        is refused for the life of the process.
        """
        if self._capacity_eviction_key == key:
            self._capacity_eviction_key = None

    def close(self) -> None:
        # Drain pending source cleanup before dropping public claims.
        self._drain_source_completions()
        self._public_claims.clear()

    def _new_public_claim(
        self,
        key: BlockKey,
        residency: _LocalDramResidency,
        *,
        slots: Collection[tuple[str, int]] | None = None,
    ) -> OpEntryResult:
        self._acquire_claim(key, residency)
        handle = ReleaseHandle(self._next_release_handle)
        self._next_release_handle += 1
        # Fetch passes readable slots; a protected deposit claims only retention.
        retention = slots is None
        self._public_claims[handle] = (key, residency, retention)
        if retention:
            residency.retention_claims += 1
        return OpEntryResult(
            OpEntryStatus.SUCCESS,
            [
                MemoryRef(
                    end_point_name=self._kvcr.nixl_agent_name,
                    label=pool_name,
                    element_index=slot,
                )
                for pool_name, slot in slots
            ]
            if slots is not None
            else None,
            handle,
        )

    def _acquire_claim(self, key: BlockKey, residency: _LocalDramResidency) -> None:
        if residency.state is _LocalDramState.DISCARDING:
            raise RuntimeError(f"cannot claim discarded local DRAM entry {key!r}")
        self._remove_evictable(key, residency)
        residency.claim_count += 1

    def _acquire_claims_batch(
        self,
        items: list[tuple[BlockKey, _LocalDramResidency]],
    ) -> None:
        """Claim a batch of non-discarding residencies, amortizing eviction-queue removal."""
        if not items:
            return
        discarding = _LocalDramState.DISCARDING
        unscored = self._unscored
        has_unscored = bool(unscored)
        part_map = self._evictable._partition
        heaps = self._evictable._heaps
        evictable_slots = self._evictable_slots
        emptied_pools: set[frozenset[str]] | None = None
        first_pool_counts = items[0][1].pool_counts
        uniform_removed = 0
        for key, residency in items:
            if residency.state is discarding:
                raise RuntimeError(f"cannot claim discarded local DRAM entry {key!r}")
            residency.claim_count += 1
            if has_unscored:
                unscored.discard(key)
            partition = part_map.pop(key, None)
            if partition is not None:
                pools, heap = partition
                heap._live.pop(key, None)
                if not heap._live:
                    if emptied_pools is None:
                        emptied_pools = {pools}
                    else:
                        emptied_pools.add(pools)
                pc = residency.pool_counts
                if pc == first_pool_counts:
                    uniform_removed += 1
                else:
                    for pool, count in pc:
                        evictable_slots[pool] -= count
        if uniform_removed:
            for pool, count in first_pool_counts:
                evictable_slots[pool] -= count * uniform_removed
        if emptied_pools is not None:
            for pools in emptied_pools:
                part = heaps.get(pools)
                if part is not None and not part[1]._live:
                    del heaps[pools]

    def _release_delivery_claims(
        self,
        ordered_keys: tuple[BlockKey, ...],
        claimed_keys: set[BlockKey],
        *,
        all_claimed: bool = False,
    ) -> None:
        """Release delivery claims in batch, amortizing lock and eviction-queue work."""
        records = self._kvcr._block_record_map
        fast_mode = (
            self._kvcr._fast_eviction_mode
            if "eviction_score" not in self._kvcr._policy.__dict__
            else 0
        )
        ready_state = _LocalDramState.READY
        has_remote_control = self._kvcr.framework_control is not None
        if all_claimed:
            if len(claimed_keys) == len(ordered_keys):
                claimed_keys.clear()
            else:
                claimed_keys.difference_update(ordered_keys)

        # Single pass: decrement claim_count, separate fast-path queueable items from slow cases.
        fast_records: list[tuple[BlockKey, _BlockRecord, _LocalDramResidency]] = []
        slow_items: list[tuple[BlockKey, _BlockRecord, _LocalDramResidency]] = []
        for key in ordered_keys:
            if not all_claimed:
                if key not in claimed_keys:
                    continue
                claimed_keys.remove(key)
            record = records.get(key)
            residency = record.local_dram if record is not None else None
            if record is None or residency is None or residency.claim_count <= 0:
                continue
            residency.claim_count -= 1
            if record.pending_invalidation:
                self._kvcr._invalidation_handler.notify(key)
                if residency.claim_count == 0:
                    slow_items.append((key, record, residency))
            elif residency.claim_count == 0:
                if (
                    fast_mode
                    and residency.state is ready_state
                    and not residency.retire_on_release
                    and not residency.pending_labels
                ):
                    fast_records.append((key, record, residency))
                else:
                    slow_items.append((key, record, residency))

        if fast_records or slow_items:
            self._finish_released_claims(
                fast_records, slow_items, fast_mode, has_remote_control
            )

    def _release_delivery_claims_fast(
        self,
        ordered_keys: tuple[BlockKey, ...],
        ordered_records: tuple["_BlockRecord", ...],
        op_id: _OpId,
        *,
        success: bool,
        now: float,
    ) -> None:
        """Single-pass delivery completion: verify state, record access, release claims, clear op_id."""
        fast_mode = (
            self._kvcr._fast_eviction_mode
            if "eviction_score" not in self._kvcr._policy.__dict__
            else 0
        )
        ready_state = _LocalDramState.READY
        has_remote_control = self._kvcr.framework_control is not None
        prune = self._kvcr._prune_block_record
        notify_invalidation = self._kvcr._invalidation_handler.notify
        fast_records: list[tuple[BlockKey, _BlockRecord, _LocalDramResidency]] = []
        slow_items: list[tuple[BlockKey, _BlockRecord, _LocalDramResidency]] = []

        # Validate first before mutating so an inconsistent residency raises cleanly.
        for key, record in zip(ordered_keys, ordered_records):
            residency = record.local_dram
            if residency is None or residency.state is not ready_state:
                raise RuntimeError(f"local DRAM delivery state lost for {key!r}")

        for key, record in zip(ordered_keys, ordered_records):
            residency = record.local_dram
            assert residency is not None
            if success:
                record.access_count += 1
                record.last_access = now
            ops = record.in_flight_ops
            if ops is not None:
                ops.discard(op_id)
                if not ops:
                    record.in_flight_ops = None
            if residency.claim_count > 0:
                residency.claim_count -= 1
                if record.pending_invalidation:
                    notify_invalidation(key)
                    if residency.claim_count == 0:
                        slow_items.append((key, record, residency))
                elif residency.claim_count == 0:
                    if (
                        fast_mode
                        and not residency.retire_on_release
                        and not residency.pending_labels
                    ):
                        fast_records.append((key, record, residency))
                    else:
                        slow_items.append((key, record, residency))
            elif record.pending_invalidation:
                prune(key)

        if fast_records or slow_items:
            self._finish_released_claims(
                fast_records, slow_items, fast_mode, has_remote_control
            )

    def _finish_released_claims(
        self,
        fast_records: list[tuple[BlockKey, "_BlockRecord", _LocalDramResidency]],
        slow_items: list[tuple[BlockKey, "_BlockRecord", _LocalDramResidency]],
        fast_mode: int,
        has_remote_control: bool,
    ) -> None:
        if fast_records:
            if has_remote_control:
                state = self._source_state
                with state.lock:
                    to_queue = [
                        item for item in fast_records if not item[2].source_readers
                    ]
            else:
                to_queue = fast_records
            if to_queue:
                unscored = self._unscored
                has_unscored = bool(unscored)
                pool_frozensets = self._pool_frozensets
                evictable = self._evictable
                evictable_slots = self._evictable_slots
                first_pc = to_queue[0][2]._pool_counts or to_queue[0][2].pool_counts
                first_pools = pool_frozensets.get(first_pc)
                if first_pools is None:
                    first_pools = pool_frozensets[first_pc] = frozenset(
                        pool for pool, _ in first_pc
                    )
                partition = evictable._heaps.get(first_pools)
                if partition is None:
                    partition = evictable._heaps[first_pools] = (
                        first_pools,
                        _EvictionHeap(evictable._sequence),
                    )
                heap = partition[1]
                heap_list = heap._heap
                live = heap._live
                next_seq = heap._sequence.__next__
                heappush = heapq.heappush
                part_map = evictable._partition
                added = 0
                if fast_mode == 2:
                    prev_ts = float("nan")
                    prev_ulp = 0.0
                    for key, record, residency in to_queue:
                        ts = record.last_access
                        if ts is None:
                            ts = -1.0
                        pos = record.position
                        if pos <= 0:
                            score: float | None = float(ts)
                        else:
                            if ts != prev_ts:
                                prev_ts = ts
                                prev_ulp = ulp(ts)
                            score = float(ts - pos * prev_ulp)
                        if not isfinite(score):
                            score = evictable.score(key)
                            if score is None:
                                unscored.add(key)
                                has_unscored = True
                                continue
                        if has_unscored:
                            unscored.discard(key)
                        pc = residency._pool_counts
                        if pc is None:
                            pc = residency.pool_counts
                        if pc == first_pc:
                            if key in part_map:
                                prev_part = part_map[key]
                                if prev_part[0] != first_pools:
                                    raise RuntimeError(
                                        f"evictable key {key!r} cannot move to pools {sorted(first_pools)}"
                                    )
                                previous = live.get(key)
                                if previous is not None and previous[0] == score:
                                    continue
                                entry = (score, next_seq(), key)
                                live[key] = entry
                                heappush(heap_list, entry)
                                if previous is None:
                                    added += 1
                            else:
                                part_map[key] = partition
                                entry = (score, next_seq(), key)
                                live[key] = entry
                                heappush(heap_list, entry)
                                added += 1
                        else:
                            pools = pool_frozensets.get(pc)
                            if pools is None:
                                pools = pool_frozensets[pc] = frozenset(
                                    pool for pool, _ in pc
                                )
                            if evictable.insert(key, score, pools):
                                for pool, count in pc:
                                    evictable_slots[pool] += count
                else:
                    for key, record, residency in to_queue:
                        if has_unscored:
                            unscored.discard(key)
                        pc = residency._pool_counts
                        if pc is None:
                            pc = residency.pool_counts
                        if pc == first_pc:
                            if key in part_map:
                                prev_part = part_map[key]
                                if prev_part[0] != first_pools:
                                    raise RuntimeError(
                                        f"evictable key {key!r} cannot move to pools {sorted(first_pools)}"
                                    )
                                previous = live.get(key)
                                if previous is not None and previous[0] == 0.0:
                                    continue
                                entry = (0.0, next_seq(), key)
                                live[key] = entry
                                heappush(heap_list, entry)
                                if previous is None:
                                    added += 1
                            else:
                                part_map[key] = partition
                                entry = (0.0, next_seq(), key)
                                live[key] = entry
                                heappush(heap_list, entry)
                                added += 1
                        else:
                            pools = pool_frozensets.get(pc)
                            if pools is None:
                                pools = pool_frozensets[pc] = frozenset(
                                    pool for pool, _ in pc
                                )
                            if evictable.insert(key, 0.0, pools):
                                for pool, count in pc:
                                    evictable_slots[pool] += count
                if added:
                    if len(heap_list) > 2 * len(live):
                        heap._heap = [
                            item for item in heap_list if live.get(item[2]) is item
                        ]
                        heapq.heapify(heap._heap)
                    for pool, count in first_pc:
                        evictable_slots[pool] += count * added
                elif not live:
                    evictable._heaps.pop(first_pools, None)

        for key, record, residency in slow_items:
            self._after_last_claim(key, residency, record=record)

    def _release_claim(self, key: BlockKey, residency: _LocalDramResidency) -> None:
        record = self._kvcr._block_record_map.get(key)
        if (
            record is None
            or record.local_dram is not residency
            or residency.claim_count <= 0
        ):
            raise RuntimeError(f"invalid local DRAM claim for {key!r}")
        self._release_claim_record(key, record, residency)

    def _release_claim_record(
        self,
        key: BlockKey,
        record: "_BlockRecord",
        residency: _LocalDramResidency,
    ) -> None:
        residency.claim_count -= 1
        if record.pending_invalidation:
            self._kvcr._invalidation_handler.notify(key)
        if residency.claim_count == 0:
            self._after_last_claim(key, residency, record=record)

    def _after_last_claim(
        self,
        key: BlockKey,
        residency: _LocalDramResidency,
        *,
        record: "_BlockRecord | None" = None,
    ) -> bool:
        state = self._source_state
        if record is None:
            record = self._kvcr._block_record_map[key]
        retiring = (
            residency.state is not _LocalDramState.READY or residency.retire_on_release
        )
        with state.lock:
            if residency.source_readers:
                return False
            if retiring:
                # Withdraw the source before its slots can be reused.
                state.index.pop(key, None)
                record.local_dram = None
        if not retiring:
            if not record.pending_invalidation:
                self._make_evictable_record(key, record, residency)
            # Pending removal owns cleanup; avoid scoring a copy about to drop.
            return False
        if residency.state is _LocalDramState.READY:
            self._reclaim_withdrawn(key, record, residency, "retire_on_release")
        else:
            self._free(residency.slots)
            self._kvcr._prune_block_record(key)
        if not self._kvcr._closed and not self._draining_source_completions:
            self._resume_capacity_waiters()
        return True

    def _drop(self, key: BlockKey) -> None:
        """Reclaim G2 slots after source withdrawal and all readers/operations drain.
        Unlike reader release, this removes the copy rather than retaining it.
        """
        core = self._kvcr
        record = core._block_record_map[key]
        residency = record.local_dram
        if residency is None or residency.claim_count or record.in_flight_ops:
            raise RuntimeError(f"local DRAM entry is not ready to drop {key!r}")
        self._remove_evictable(key, residency)
        state = self._source_state
        # The owner lock excludes index writers; an admitted fill may reinsert None.
        if key in state.index:
            with state.lock:
                state.index.pop(key, None)
        record.local_dram = None
        self._reclaim_withdrawn(key, record, residency, "invalidate")

    def _reclaim_withdrawn(
        self,
        key: BlockKey,
        record: "_BlockRecord",
        residency: _LocalDramResidency,
        reason: str,
    ) -> None:
        """Free a READY copy already withdrawn from the source index and report
        its removal."""
        core = self._kvcr
        if core._key_history_enabled:
            core._log_key_history("remove", (key,), CacheTier.LOCAL_G2, reason)
        self._residency_observer(key, record)
        self._free(residency.slots)
        self.abandon_capacity_eviction(key)
        core._prune_block_record(key)
        core._on_remove(core._block_meta(key, record, self._size_bytes(residency)))
        # A callback's redeposit must not be followed by a stale removal event.
        current = core._block_record_map.get(key)
        replacement = current.local_dram if current is not None else None
        if not residency.pending_labels and not (
            replacement is not None
            and replacement.state is _LocalDramState.READY
            and not replacement.pending_labels
        ):
            core._publish_inventory((key,), CacheTier.LOCAL_G2, removed=True)

    def _allocate_slots(
        self, layout: list[str], protected: frozenset[BlockKey], deadline: float
    ) -> tuple[list[tuple[str, int]] | None, list[BlockKey], bool]:
        required = Counter(label.partition(":")[0] for label in layout)
        if all(
            len(self._free_slots[name]) >= count for name, count in required.items()
        ):
            return (
                [
                    (label, self._free_slots[label.partition(":")[0]].popleft())
                    for label in layout
                ],
                [],
                False,
            )
        if self._capacity_eviction_key is not None:
            return None, [], True
        self._retry_unscored()
        victims: list[tuple[BlockKey, "_BlockRecord", _LocalDramResidency, int]] = []
        # Victims the policy approved after a callback gave their pools room. The
        # scan does not offer a key twice, so if a later callback takes that room
        # back, they are taken, oldest first, before any newer candidate.
        approved: list[tuple[BlockKey, "_BlockRecord", _LocalDramResidency, int]] = []
        freed: Counter[str] = Counter()
        deficient: set[str] = set()

        def refresh_deficient() -> None:
            # In place: the scan below reads this set at every step, so a pool a
            # policy callback leaves short mid-scan joins the scan.
            deficient.clear()
            deficient.update(
                name
                for name, count in required.items()
                if len(self._free_slots[name]) + freed[name] < count
            )

        def take(
            victim: tuple[BlockKey, "_BlockRecord", _LocalDramResidency, int],
        ) -> None:
            victims.append(victim)
            for pool, count in victim[2].pool_counts:
                freed[pool] += count
            refresh_deficient()

        def take_approved() -> None:
            kept = []
            for victim in approved:
                key, record, residency, _ = victim
                if (
                    self._kvcr._block_record_map.get(key) is record
                    and record.local_dram is residency
                    and self._queueable(residency)
                    and self._evictable.score(key) is not None
                    and not deficient.isdisjoint(
                        pool for pool, _ in residency.pool_counts
                    )
                ):
                    take(victim)
                else:
                    kept.append(victim)
            approved[:] = kept

        refresh_deficient()
        state = self._source_state
        with closing(self._evictable.candidates(protected, deficient)) as candidates:
            while deficient:
                key = next(candidates, None)
                if key is None:
                    return None, [], False
                record = self._kvcr._block_record_map.get(key)
                residency = record.local_dram if record is not None else None
                if (
                    record is None
                    or residency is None
                    or residency.state is not _LocalDramState.READY
                    or residency.claim_count
                ):
                    raise RuntimeError(f"invalid evictable local DRAM entry {key!r}")
                with state.lock:
                    if residency.source_readers:
                        continue
                size_bytes = self._size_bytes(residency)
                decision, eviction_pending = self._kvcr._decide_eviction(
                    self._kvcr._block_meta(key, record, size_bytes),
                    CacheTier.LOCAL_G2,
                    deadline,
                )
                refresh_deficient()
                # Approved victims first: if they cover the shortage, the deposit
                # need not wait for a G3 spill this decision started.
                if deficient and approved:
                    take_approved()
                if not deficient:
                    break
                if eviction_pending:
                    self._capacity_eviction_key = key
                    return None, [], True
                if decision[0] is PlacementAction.KEEP:
                    continue
                # The scan offered this block for a short pool, but the policy
                # callback may have given that pool room since.
                if deficient.isdisjoint(pool for pool, _ in residency.pool_counts):
                    approved.append((key, record, residency, size_bytes))
                    continue
                take((key, record, residency, size_bytes))

        with state.lock:
            # Policy runs unlocked; a source can claim a selected victim meanwhile.
            if any(residency.source_readers for _, _, residency, _ in victims):
                # Accept transient admission failure to avoid another policy scan.
                return None, [], False
            for key, _, _, _ in victims:
                state.index.pop(key, None)
        for key, record, residency, size_bytes in victims:
            self._remove_evictable(key, residency)
            if self._kvcr._key_history_enabled:
                self._kvcr._log_key_history(
                    "remove", (key,), CacheTier.LOCAL_G2, "capacity_eviction"
                )
            record.local_dram = None
            self._residency_observer(key, record)
            self._kvcr._on_remove(self._kvcr._block_meta(key, record, size_bytes))
            self._kvcr._prune_block_record(key)
            self._free(residency.slots)
        return (
            [
                (label, self._free_slots[label.partition(":")[0]].popleft())
                for label in layout
            ],
            [victim[0] for victim in victims],
            False,
        )

    @staticmethod
    def _queueable(residency: _LocalDramResidency | None) -> bool:
        """Whether a copy may wait in the eviction queue: ready and unclaimed."""
        return not (
            residency is None
            or residency.state is not _LocalDramState.READY
            or residency.claim_count
            or residency.retire_on_release
            or residency.pending_labels
        )

    def _make_evictable(self, key: BlockKey) -> None:
        record = self._kvcr._block_record_map.get(key)
        if record is None:
            raise RuntimeError(f"missing block record for {key!r}")
        residency = record.local_dram
        if residency is None:
            return
        self._make_evictable_record(key, record, residency)

    def _make_evictable_record(
        self,
        key: BlockKey,
        record: "_BlockRecord",
        residency: _LocalDramResidency,
    ) -> None:
        if (
            residency.state is not _LocalDramState.READY
            or residency.claim_count
            or residency.retire_on_release
            or residency.pending_labels
        ):
            return
        fast_mode = (
            self._kvcr._fast_eviction_mode
            if "eviction_score" not in self._kvcr._policy.__dict__
            else 0
        )
        if fast_mode == 2:
            ts = record.last_access if record.last_access is not None else -1.0
            pos = record.position
            score: float | None = float(ts - (pos if pos > 0 else 0) * ulp(ts))
            if not isfinite(score):
                score = self._evictable.score(key)
        elif fast_mode == 1:
            score = 0.0
        else:
            score = self._kvcr._policy.eviction_score(
                self._kvcr._block_meta(key, record, self._size_bytes(residency)),
                CacheTier.LOCAL_G2,
                previous_score=self._evictable.score(key),
            )
            # eviction_score may call back into KVCR and drop, replace or claim this
            # copy. Queue the score only if it still describes the key's copy.
            current = self._kvcr._block_record_map.get(key)
            if (
                current is None
                or current.local_dram is not residency
                or not self._queueable(residency)
            ):
                return
        if score is None:
            self._unscored.add(key)
            return
        if self._unscored:
            self._unscored.discard(key)
        pool_counts = residency.pool_counts
        pools = self._pool_frozensets.get(pool_counts)
        if pools is None:
            pools = self._pool_frozensets[pool_counts] = frozenset(
                pool for pool, _ in pool_counts
            )
        if self._evictable.insert(key, score, pools):
            evictable_slots = self._evictable_slots
            for pool, count in pool_counts:
                evictable_slots[pool] += count

    def _remove_evictable(self, key: BlockKey, residency: _LocalDramResidency) -> None:
        self._unscored.discard(key)
        if self._evictable.remove(key):
            evictable_slots = self._evictable_slots
            for pool, count in residency.pool_counts:
                evictable_slots[pool] -= count

    def _retry_unscored(self) -> None:
        for key in tuple(self._unscored):
            self._make_evictable(key)

    def _descriptors(
        self, locations: Collection[tuple[str, int]]
    ) -> list[_TransferRef]:
        return [self._descriptor(label, slot) for label, slot in locations]

    def _descriptor(self, label: str, slot: int) -> _TransferRef:
        return _TransferRef(
            self._kvcr.nixl_agent_name,
            slot,
            label,
            framework=False,
        )

    def _free(self, locations: Collection[tuple[str, int]]) -> None:
        for label, slot in locations:
            self._free_slots[label.partition(":")[0]].append(slot)

    def _size_bytes(self, residency: _LocalDramResidency) -> int:
        if residency._cached_size is None:
            residency._cached_size = sum(
                self._regions[pool][2] * count for pool, count in residency.pool_counts
            )
        return residency._cached_size

    def _update_capacity_pressure(self) -> None:
        if self._kvcr._capacity_needed_callback is None:
            return
        self._kvcr._update_capacity_pressure(self._reclaimable_slots())
