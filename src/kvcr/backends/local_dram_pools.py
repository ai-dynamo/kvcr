# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local DRAM pool allocation, residency, claims, and eviction."""

import logging
import queue
import threading
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import closing
from enum import Enum, auto
from typing import TYPE_CHECKING, Literal, cast

import msgspec

from ..config import LocalDramOptions
from ..runtime.policy_runtime import _EvictionQueue
from ..runtime.progress import _DeliveryBatch, _Destinations, _OpId, _TransferRef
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
    from .local_dram import _PendingResidencyOp

logger = logging.getLogger(__name__)


def _validate_key_layout(
    layout: tuple[str, ...], pools: Collection[str]
) -> tuple[str, ...]:
    """Validate the declaration and return its local pieces in order."""
    local = []
    seen: dict[str, bool] = {}
    invalid_message = "expected layout must include configured local pools"
    for entry in layout:
        if not isinstance(entry, str):
            raise ValueError("expected layout labels must be strings")
        pool, separator, part = entry.partition(":")
        if pool in pools:
            excluded = False
            label = entry
            local.append(label)
        elif entry.startswith("!"):
            excluded = True
            label = entry[1:]
            if not label or label[0] == "!":
                raise ValueError("invalid expected layout label")
        else:
            raise ValueError(invalid_message)
        if separator and part in ("", "*"):
            raise ValueError("invalid expected layout label")
        if label in seen:
            if separator:
                raise ValueError("expected layout part labels must be unique")
            if excluded or seen[label]:
                raise ValueError("excluded repeated pools require named pieces")
        seen[label] = excluded
    if not local:
        raise ValueError(invalid_message)
    return layout if len(local) == len(layout) else tuple(local)


def _layout_indices(
    layout: tuple[str, ...],
    requested: Sequence[str],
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
        return (
            indices
            if tuple(layout[index] for index in indices) == tuple(requested)
            else None
        )
    if indices_by_label is not None:
        indices = [indices_by_label.get(label) for label in requested]
        return None if None in indices else cast(list[int], indices)
    if any(layout.count(label) != 1 for label in requested):
        return None
    return [layout.index(label) for label in requested]


def _label_index(layout: tuple[str, ...]) -> dict[str, int | None]:
    indices: dict[str, int | None] = {}
    for index, label in enumerate(layout):
        indices[label] = None if label in indices else index
    return indices


class _SlotLayout(msgspec.Struct, frozen=True):
    """Shared reservation metadata for keys with the same local pieces."""

    labels: tuple[str, ...]
    pool_names: tuple[str, ...]
    pool_set: frozenset[str]
    pool_counts: tuple[tuple[str, int], ...]
    size_bytes: int
    indices_by_label: dict[str, int | None]


class _CapacityEviction(msgspec.Struct):
    deadline: float
    owner: tuple[_OpId, BlockKey] | None


class _LocalDramState(Enum):
    FILLING = auto()
    READY = auto()
    DISCARDING = auto()


class _LocalDramResidency(msgspec.Struct, gc=False, eq=False):
    """Cycle-free per-block DRAM slots; skip cyclic GC to avoid full-GC stalls.

    Reserved pieces become readable only after successful copies. Once all
    pieces are readable, pending_labels is None; writers is also None when
    no copies are in flight. refs caches individual pieces or an immutable
    descriptor tuple for the full layout.
    """

    slots: tuple[tuple[str, int], ...]  # Full descriptor label and parent-pool slot.
    state: _LocalDramState
    claim_count: int = 0
    retire_on_release: bool = False
    key_layout: tuple[str, ...] | None = None
    pending_labels: set[str] | None = None
    retain_partial: bool = False  # A successful deposit can be continued later.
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
    # Reservation or recovery adoption supplies the receiving pool's metadata.
    indices_by_label: dict[str, int | None] | None = None
    _layout: tuple[str, ...] | None = None
    pool_set: frozenset[str] = frozenset()
    pool_counts: tuple[tuple[str, int], ...] = ()
    size_bytes: int = 0
    source_readers: int = 0  # Includes completed reads awaiting access accounting.

    def __post_init__(self) -> None:
        self.slots = tuple(self.slots)
        if self.key_layout is None:
            self.key_layout = self.layout
        if self.state is _LocalDramState.FILLING:
            self.pending_labels = set(self.layout)
        if self.pending_labels and not self.writers:
            self.writers = [0] * len(self.slots)

    @classmethod
    def reserve(
        cls,
        slots: list[tuple[str, int]],
        layout: _SlotLayout,
        key_layout: tuple[str, ...] | None,
        *,
        full_deposit: bool = False,
    ) -> "_LocalDramResidency":
        return cls(
            tuple(slots),
            _LocalDramState.FILLING,
            key_layout=key_layout or layout.labels,
            writers=[1 if full_deposit else 0] * len(slots),
            indices_by_label=layout.indices_by_label,
            _layout=layout.labels,
            pool_set=layout.pool_set,
            pool_counts=layout.pool_counts,
            size_bytes=layout.size_bytes,
        )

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
            and self.retain_partial == other.retain_partial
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
            self.retain_partial = False
            # Writer counts are held only by pending deposits and a remote fill.
            if not self.pending_deposits and self.remote_indices is None:
                self.writers = None

    def pending_pieces(self, indices: tuple[int, ...]) -> set[str]:
        """A concurrent deposit may already have committed some of this fill."""
        labels = {self.slots[index][0] for index in indices}
        labels.intersection_update(self.pending_labels or ())
        return labels

    @property
    def full_layout(self) -> tuple[str, ...]:
        """The logical layout shared by peers with different local pieces."""
        if len(self.key_layout) == len(self.slots):
            return self.key_layout
        return tuple(label.removeprefix("!") for label in self.key_layout)

    @property
    def layout(self) -> tuple[str, ...]:
        if self._layout is None:
            self._layout = tuple(name for name, _ in self.slots)
        return self._layout

    def ready_indices(self, requested: Sequence[str]) -> list[int] | None:
        if self.pending_labels and not self.pending_labels.isdisjoint(requested):
            return None
        return _layout_indices(
            self.layout, requested, indices_by_label=self.indices_by_label
        )

    def delivery_indices(self, requested: Sequence[str]) -> slice | list[int] | None:
        """Select a run of cached descriptors directly when pieces are consecutive."""
        if self.layout == tuple(requested):
            return slice(None)
        indices = _layout_indices(
            self.layout, requested, indices_by_label=self.indices_by_label
        )
        if indices and indices == list(range(indices[0], indices[0] + len(indices))):
            return slice(indices[0], indices[0] + len(indices))
        return indices

    def is_partial_delivery(self, key_layout: tuple[str, ...], pieces: int) -> bool:
        # A fetch supplies the whole key layout even when filling only missing pieces.
        return not key_layout and pieces < len(self.key_layout)

    def accepts_deposit(self, key_layout: tuple[str, ...] | None) -> bool:
        return (
            self.state is not _LocalDramState.DISCARDING
            and not self.retire_on_release
            and (key_layout is None or self.key_layout == key_layout)
        )

    def can_wait_for_pieces(self, requested: Sequence[str]) -> bool:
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
        # Active partial reads protect MOVE admission. Successful completions
        # share one idle deadline per key, independent of the number of peers.
        self.partials_by_op: dict[_OpId, dict[BlockKey, None]] = {}
        self.partial_readers: Counter[BlockKey] = Counter()
        self.read_grace: OrderedDict[BlockKey, float] = OrderedDict()
        self.operations = 0
        self.completions: queue.SimpleQueue[
            tuple[tuple[BlockKey, ...], tuple[_LocalDramResidency, ...], bool]
        ] = queue.SimpleQueue()

    def add_partial_readers(self, op_id: _OpId, new: dict[BlockKey, None]) -> None:
        """Record newly claimed keys under the source lock, once per operation."""
        if op_id in self.partials_by_op:
            self.partials_by_op[op_id].update(new)
        else:
            self.partials_by_op[op_id] = new
        self.partial_readers.update(new.keys())

    def withdraw(self, key: BlockKey) -> None:
        """Close admission and discard this copy's deadline before replacement."""
        self.index.pop(key, None)
        self.read_grace.pop(key, None)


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
        self._read_grace_seconds = kvcr.config.partial_delivery_grace_ms / 1000
        self._next_grace_check = float("-inf")
        self._draining_source_completions = False
        self._regions: dict[str, tuple[int, int, int]] = {}
        self._free_slots: dict[str, deque[int]] = {}
        self._last_layout: _SlotLayout | None = None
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
        self._evictable_slots = dict.fromkeys(self._free_slots, 0)
        self._unscored: set[BlockKey] = set()
        # A store blocks a second eviction until its I/O completes. Only
        # the request still short of a slot can also wait on its readers.
        self._capacity_evictions: dict[BlockKey, _CapacityEviction] = {}
        self._background_evictions: set[BlockKey] = set()
        self._retry_capacity = False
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
            refs = self.source_refs(residency, slice(None))
        state = self._source_state
        with state.lock:
            if refs is not None:
                residency.refs = refs
            state.index[key] = residency

    def check_layouts(
        self,
        keys: tuple[BlockKey, ...],
        expected_layout: tuple[str, ...],
    ) -> tuple[tuple[BlockKey, ...], tuple[BlockKey, ...]]:
        """Classify published G2 keys independently, without claiming slots."""
        # TODO: Also inspect partially deposited blocks with ready pieces;
        # _source_state.index only publishes complete keys, so probing a ready
        # piece of a partial remote block conservatively reports a miss.
        # On CPython an unlocked bytes-key dict lookup holds a strong reference
        # even after withdrawal. Read only the immutable layout metadata;
        # transfers still acquire a reader claim under the lock.
        index = self._source_state.index
        present, mismatched = [], []
        for key in keys:
            residency = index.get(key)
            if residency is None:
                continue
            if not expected_layout:
                if len(residency.slots) == len(residency.key_layout):
                    present.append(key)
            elif residency.layout == expected_layout or residency.can_wait_for_pieces(
                expected_layout
            ):
                present.append(key)
            else:
                mismatched.append(key)
        return tuple(present), tuple(mismatched)

    def acquire_readers(
        self,
        keys: tuple[BlockKey, ...],
        destinations: _Destinations,
        key_layout: tuple[str, ...],
        *,
        allow_missing: bool = False,
        unserved: dict[str, list[int]] | None = None,
        op_id: _OpId | None = None,
    ) -> (
        tuple[tuple[int, _LocalDramResidency, tuple[_TransferRef, ...]], ...]
        | Literal[False]
        | None
    ):
        """Return indexed claims; None retries contention, False uses the caller.

        With ``allow_missing``, skipped indices are recorded in ``unserved`` by
        reason.
        """
        if isinstance(destinations, _DeliveryBatch):
            shared_labels, rows = destinations.labels, ()
        else:
            shared_labels, rows = (), destinations
        skipped = {} if unserved is None else unserved
        state = self._source_state
        if not state.lock.acquire(blocking=False):
            return None
        try:
            claims = []
            matched_layout = None
            previous = None
            indices = None
            for index, key in enumerate(keys):
                residency = state.index.get(key)
                if residency is None:
                    if allow_missing and key not in state.index:
                        skipped.setdefault(Reason.NOT_RESIDENT.value, []).append(index)
                        continue
                    return False
                if key_layout and residency.key_layout != matched_layout:
                    if key_layout != residency.full_layout:
                        if not allow_missing:
                            return False
                        logger.debug("KVCR start_write layout mismatch key=%r", key)
                        skipped.setdefault(Reason.LAYOUT_MISMATCH.value, []).append(
                            index
                        )
                        continue
                    matched_layout = residency.key_layout
                requested = shared_labels or [ref.label for ref in rows[index]]
                if len(requested) == 1 and residency.indices_by_label is not None:
                    position = residency.indices_by_label.get(requested[0])
                    refs = None if position is None else (residency.refs[position],)
                else:
                    match = residency.layout, requested
                    if match != previous:
                        previous = match
                        indices = residency.delivery_indices(requested)
                    refs = (
                        None
                        if indices is None
                        else self.source_refs(residency, indices)
                    )
                if refs is None:
                    if not allow_missing:
                        return False
                    logger.debug("KVCR start_write layout mismatch key=%r", key)
                    skipped.setdefault(Reason.LAYOUT_MISMATCH.value, []).append(index)
                    continue
                claims.append((index, residency, refs))
            result = tuple(claims)
            for index, residency, _ in result:
                residency.source_readers += 1
                state.active[keys[index]] = residency
            if self._read_grace_seconds and op_id is not None and not key_layout:
                partials = {
                    keys[i]: None
                    for i, r, refs in result
                    if len(refs) < len(r.key_layout)
                }
                if partials:
                    state.add_partial_readers(op_id, partials)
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

    def finish_partial_reads(
        self,
        op_id: _OpId,
        *,
        success: bool,
        omitted: Collection[BlockKey] | None = None,
    ) -> None:
        """Refresh only the partials this write actually served, once at completion."""
        state = self._source_state
        if op_id not in state.partials_by_op:
            return
        with state.lock:
            if omitted is None:
                finished = state.partials_by_op.pop(op_id)
            else:
                partials = state.partials_by_op[op_id]
                finished = {
                    key: partials.pop(key) for key in omitted if key in partials
                }
                if not partials:
                    del state.partials_by_op[op_id]
            if success:
                deadline = self._kvcr._clock() + self._read_grace_seconds
            for key in finished:
                readers = state.partial_readers[key]
                if readers == 1:
                    del state.partial_readers[key]
                else:
                    state.partial_readers[key] = readers - 1
                if success:
                    state.read_grace[key] = deadline
                    state.read_grace.move_to_end(key)

    def retains_partial_read(self, key: BlockKey) -> bool:
        """Check under the source lock, together with victim selection or withdrawal."""
        state = self._source_state
        if key in state.partial_readers:
            return True
        deadline = state.read_grace.get(key)
        return deadline is not None and self._kvcr._clock() < deadline

    def _expire_read_grace(self) -> bool:
        """Settle unclaimed copies after grace expires and report freed slots."""
        state = self._source_state
        if not state.read_grace:
            return False
        now = self._kvcr._clock()
        if now < self._next_grace_check:
            return False
        expired = []
        with state.lock:
            while state.read_grace:
                deadline = next(iter(state.read_grace.values()))
                if now < deadline:
                    # A later completion can only extend this lower bound.
                    self._next_grace_check = deadline
                    break
                key, _ = state.read_grace.popitem(last=False)
                expired.append(key)
        freed = False
        for key in expired:
            record = self._kvcr._block_record_map.get(key)
            if record is None:
                continue
            residency = record.local_dram
            if residency is not None and not residency.claim_count:
                freed |= self._after_last_claim(key, record, residency)
        return freed

    def _drain_source_completions(self) -> None:
        if self._draining_source_completions:
            return
        self._draining_source_completions = True
        state = self._source_state
        completions = state.completions
        try:
            freed = self._expire_read_grace()
            while True:
                try:
                    keys, sources, success = completions.get_nowait()
                except queue.Empty:
                    break
                if success:
                    self._kvcr._record_access(keys)
                grace_protected = []
                with state.lock:
                    for key, residency in zip(keys, sources):
                        if residency.source_readers <= 0:
                            raise RuntimeError(
                                "local DRAM source reader ownership lost"
                            )
                        residency.source_readers -= 1
                        if not residency.source_readers:
                            state.active.pop(key)
                            if key in state.read_grace:
                                grace_protected.append((key, residency))
                # Update the whole batch's eviction accounting before release callbacks.
                for key, residency in grace_protected:
                    self._remove_evictable(key, residency)
                for key, residency in zip(keys, sources):
                    record = self._kvcr._block_record_map.get(key)
                    if record is not None and record.pending_invalidation:
                        self._kvcr._invalidation_handler.notify(key)
                    if (
                        record is not None
                        and record.local_dram is residency
                        and not residency.claim_count
                    ):
                        freed |= self._after_last_claim(key, record, residency)
        finally:
            self._draining_source_completions = False
        if freed:
            self._resume_capacity_waiters()

    def _reclaimable_slots(self) -> dict[str, int]:
        self._expire_read_grace()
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
            layout = residency.layout
            if (
                residency.key_layout != layout
                and _validate_key_layout(residency.key_layout, self._regions) != layout
            ):
                raise ValueError("invalid local DRAM recovery layout")
            local = self.slot_layout(layout)
            residency._layout = local.labels
            residency.indices_by_label = local.indices_by_label
            residency.pool_set = local.pool_set
            residency.pool_counts = local.pool_counts
            residency.size_bytes = local.size_bytes
            residency.refs = {}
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
        reclaimable_slots = sum(self._reclaimable_slots().values())
        total_slots = sum(
            length // slot_size for _, length, slot_size in self._regions.values()
        )
        free_slots = sum(map(len, self._free_slots.values()))
        return {
            "local_g2_total_slots": total_slots,
            "local_g2_free_slots": free_slots,
            "local_g2_allocated_slots": total_slots - free_slots,
            "local_g2_evictable_slots": reclaimable_slots - free_slots,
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
            record = self._kvcr._block_record_map.get(key)
            self._release_claim(key, record, residency)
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
        return sources

    def source_refs(
        self, residency: _LocalDramResidency, indices: Collection[int] | slice
    ) -> tuple[_TransferRef, ...]:
        cached = residency.refs
        if isinstance(cached, tuple):
            if isinstance(indices, slice):
                return cached[indices]
            return tuple(cached[index] for index in indices)
        full_layout = False
        if isinstance(indices, slice):
            full_layout = indices == slice(None)
            if full_layout and not cached:
                residency.refs = tuple(self._descriptors(residency.slots))
                return residency.refs
            indices = range(len(residency.slots))[indices]
        refs = []
        for index in indices:
            ref = cached.get(index)
            if ref is None:
                ref = cached[index] = self._descriptor(*residency.slots[index])
            refs.append(ref)
        result = tuple(refs)
        if full_layout:
            residency.refs = result
        return result

    def release_sources(self, keys: Collection[BlockKey]) -> None:
        for key in keys:
            record = self._kvcr._block_record_map.get(key)
            residency = record.local_dram if record is not None else None
            if residency is None:
                raise RuntimeError(f"local DRAM source state lost for {key!r}")
            self._release_claim(key, record, residency)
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
                # A retention claim or partial delivery can begin during the spill.
                if residency.retention_claims or self.retains_partial_read(key):
                    if (
                        key in self._capacity_evictions
                        or key in self._background_evictions
                    ):
                        self.abandon_capacity_eviction(key)
                        self._retry_capacity = True
                    continue
                residency.retire_on_release = True
                self._check_retirement(key, residency)
                if key in state.index:
                    state.index[key] = None

    def g3_copies_removed(self, keys: Iterable[BlockKey]) -> None:
        """A new DRAM copy can spill once its withdrawn disk copy is gone."""
        if self._kvcr._close_started or not self._background_evictions:
            return
        # Recheck after inventory callbacks. A replacement already in the
        # eviction queue will not generate another insertion to wake waiters.
        for key in keys:
            record = self._kvcr._block_record_map.get(key)
            if record is not None and self._queueable(key, record):
                self._retry_capacity = True
                return

    def capacity_satisfied(self, op_id: _OpId, key: BlockKey) -> None:
        for victim, spill in self._capacity_evictions.items():
            if spill.owner == (op_id, key):
                spill.owner = None
                self._check_retirement(
                    victim, self._kvcr._block_record_map[victim].local_dram
                )
                return

    def _check_retirement(self, key: BlockKey, residency: _LocalDramResidency) -> None:
        # A callback can retire the source before we register the spill.
        # Once both the I/O and the request are done, only readers remain.
        spill = self._capacity_evictions.get(key)
        if spill is not None and spill.owner is None and residency.retire_on_release:
            self._unblock(key)
            self._retry_capacity = True

    def expire_capacity_evictions(self, now: float) -> bool:
        # I/O can outlive even a requester that took a different slot.
        # Stop throttling new admissions without releasing the physical claim.
        if not self._capacity_evictions:
            return False
        expired = [
            k for k, spill in self._capacity_evictions.items() if now >= spill.deadline
        ]
        for key in expired:
            self._unblock(key)
        return bool(expired)

    def _unblock(self, key: BlockKey) -> None:
        del self._capacity_evictions[key]
        self._background_evictions.add(key)

    def abandon_capacity_eviction(self, key: BlockKey) -> None:
        """The source retired or the spill was abandoned."""
        self._capacity_evictions.pop(key, None)
        self._background_evictions.discard(key)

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
        if not residency.claim_count:
            self._remove_evictable(key, residency)
        residency.claim_count += 1

    def _release_claim(
        self,
        key: BlockKey,
        record: "_BlockRecord | None",
        residency: _LocalDramResidency,
    ) -> None:
        if (
            record is None
            or record.local_dram is not residency
            or residency.claim_count <= 0
        ):
            raise RuntimeError(f"invalid local DRAM claim for {key!r}")
        residency.claim_count -= 1
        if record.pending_invalidation:
            self._kvcr._invalidation_handler.notify(key)
        if not residency.claim_count and self._after_last_claim(key, record, residency):
            if not self._kvcr._closed and not self._draining_source_completions:
                self._resume_capacity_waiters()

    def _after_last_claim(
        self, key: BlockKey, record: "_BlockRecord", residency: _LocalDramResidency
    ) -> bool:
        state = self._source_state
        if residency.state is _LocalDramState.READY and not residency.retire_on_release:
            if key in state.read_grace:
                return False
            if not residency.pending_labels:
                self._make_evictable(key, record)
                return False
            # A narrower fetch may succeed after the original fill failed.
            # Only a deposit promises to supply the remaining pieces.
            if residency.retain_partial:
                return False
        with state.lock:
            if residency.source_readers:
                return False
            # Withdraw the source before its slots can be reused.
            state.withdraw(key)
            record.local_dram = None
        if residency.state is _LocalDramState.READY:
            self._reclaim_withdrawn(key, record, residency, "retire_on_release")
        else:
            self._free(residency.slots)
            self._kvcr._prune_block_record(key)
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
        if key in state.index or key in state.read_grace:
            with state.lock:
                state.withdraw(key)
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
        core._on_remove(core._block_meta(key, record, residency.size_bytes))
        if not residency.pending_labels:
            core._publish_dram_removals((key,))

    def slot_layout(self, labels: tuple[str, ...]) -> _SlotLayout:
        layout = self._last_layout
        if layout is not None and layout.labels == labels:
            return layout
        pools = tuple(label.partition(":")[0] for label in labels)
        indices = _label_index(labels)
        if layout is not None and layout.pool_names == pools:
            layout = msgspec.structs.replace(
                layout, labels=labels, indices_by_label=indices
            )
        else:
            counts = tuple(Counter(pools).items())
            size = sum(self._regions[pool][2] * count for pool, count in counts)
            layout = _SlotLayout(labels, pools, frozenset(pools), counts, size, indices)
        self._last_layout = layout
        return layout

    def _take_slots(self, layout: _SlotLayout) -> list[tuple[str, int]]:
        return [
            (label, self._free_slots[pool].popleft())
            for label, pool in zip(layout.labels, layout.pool_names)
        ]

    def _allocate_slots(
        self, layout: _SlotLayout, request_key: BlockKey, op: "_PendingResidencyOp"
    ) -> tuple[list[tuple[str, int]] | None, list[BlockKey], bool]:
        # Expiry may call the scoring policy, which can change capacity.
        self._expire_read_grace()
        if all(
            len(self._free_slots[name]) >= count for name, count in layout.pool_counts
        ):
            return self._take_slots(layout), [], False
        if self._capacity_evictions:
            return None, [], True
        self._retry_unscored()
        victims: list[tuple[BlockKey, "_BlockRecord", _LocalDramResidency, int]] = []
        # Victims the policy approved after a callback gave their pools room. The
        # scan does not offer a key twice, so if a later callback takes that room
        # back, they are taken, oldest first, before any newer candidate.
        approved: list[tuple[BlockKey, "_BlockRecord", _LocalDramResidency, int]] = []
        freed: dict[str, int] = {}
        deficient: set[str] = set()

        def refresh_deficient() -> None:
            # In place: the scan below reads this set at every step, so a pool a
            # policy callback leaves short mid-scan joins the scan.
            deficient.clear()
            for name, count in layout.pool_counts:
                if len(self._free_slots[name]) + freed.get(name, 0) < count:
                    deficient.add(name)

        def take(
            victim: tuple[BlockKey, "_BlockRecord", _LocalDramResidency, int],
        ) -> None:
            victims.append(victim)
            for pool, count in victim[2].pool_counts:
                freed[pool] = freed.get(pool, 0) + count
            refresh_deficient()

        def take_approved() -> None:
            kept = []
            for victim in approved:
                key, record, residency, _ = victim
                if (
                    self._kvcr._block_record_map.get(key) is record
                    and record.local_dram is residency
                    and self._queueable(key, record)
                    and self._evictable.score(key) is not None
                    and not deficient.isdisjoint(residency.pool_set)
                ):
                    take(victim)
                else:
                    kept.append(victim)
            approved[:] = kept

        refresh_deficient()
        state = self._source_state
        with closing(self._evictable.candidates(op.keys, deficient)) as candidates:
            while deficient:
                key = next(candidates, None)
                if key is None:
                    return (
                        None,
                        [],
                        bool(self._capacity_evictions or self._background_evictions),
                    )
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
                    if self.retains_partial_read(key):
                        # A partial read can start after the owner begins admission.
                        # Its last release or grace expiry will restore this entry.
                        self._remove_evictable(key, residency)
                        continue
                    if residency.source_readers:
                        continue
                size_bytes = residency.size_bytes
                decision, eviction_pending = self._kvcr._decide_eviction(
                    self._kvcr._block_meta(key, record, size_bytes),
                    CacheTier.LOCAL_G2,
                    op.deadline,
                )
                refresh_deficient()
                # Approved victims first: if they cover the shortage, the deposit
                # need not wait for a G3 spill this decision started.
                if deficient and approved:
                    take_approved()
                # A nested request may have taken over this destination.
                joined = (
                    not op.can_start(request_key)
                    or self._kvcr._block_record_map[request_key].local_dram is not None
                )
                if eviction_pending:
                    waiting = bool(deficient) and not joined
                    # A callback may have supplied a slot or started another
                    # spill. The first waiter gets the next available slot.
                    owner = (
                        (op.op_id, request_key)
                        if waiting and not self._capacity_evictions
                        else None
                    )
                    self._capacity_evictions[key] = _CapacityEviction(
                        op.deadline, owner
                    )
                    self._check_retirement(key, residency)
                    if waiting:
                        return None, [], True
                if joined:
                    return None, [], False
                if not deficient:
                    break
                if decision[0] is PlacementAction.KEEP:
                    continue
                # The scan offered this block for a short pool, but the policy
                # callback may have given that pool room since.
                if deficient.isdisjoint(residency.pool_set):
                    approved.append((key, record, residency, size_bytes))
                    continue
                take((key, record, residency, size_bytes))

        with state.lock:
            # Policy runs unlocked; a source can claim a selected victim meanwhile.
            if any(
                record.local_dram is not residency or not self._queueable(key, record)
                for key, record, residency, _ in victims
            ):
                # Accept transient admission failure to avoid another policy scan.
                return None, [], False
            for key, _, _, _ in victims:
                state.withdraw(key)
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
        return self._take_slots(layout), [victim[0] for victim in victims], False

    def _queueable(self, key: BlockKey, record: "_BlockRecord") -> bool:
        """Whether this copy is eligible for capacity eviction."""
        residency = record.local_dram
        return not (
            record.pending_invalidation
            or residency is None
            or residency.state is not _LocalDramState.READY
            or residency.claim_count
            or residency.source_readers
            or residency.retire_on_release
            or residency.pending_labels
            or key in self._source_state.read_grace
        )

    def _make_evictable(
        self,
        key: BlockKey,
        record: "_BlockRecord | None" = None,
        refresh: bool = False,
    ) -> None:
        if record is None:
            record = self._kvcr._block_record_map.get(key)
            if record is None:
                raise RuntimeError(f"missing block record for {key!r}")
        if not self._queueable(key, record):
            return
        residency = record.local_dram
        score = self._kvcr._policy.eviction_score(
            self._kvcr._block_meta(key, record, residency.size_bytes),
            CacheTier.LOCAL_G2,
        )
        current = self._kvcr._block_record_map.get(key)
        if current is None or current.local_dram is not residency:
            return
        # With a background spill, even a score refresh must retry capacity.
        if refresh and score is not None and not self._background_evictions:
            # The progress thread can protect a queued copy during scoring.
            if residency.source_readers or key in self._source_state.read_grace:
                return
            if self._evictable.refresh(key, score):
                return
        if not self._queueable(key, current):
            return
        if score is None:
            score = self._evictable.score(key)
            if score is None:
                self._unscored.add(key)
                return
        self._unscored.discard(key)
        if self._background_evictions:
            self._retry_capacity = True
        if self._evictable.insert(key, score, residency.pool_set):
            evictable_slots = self._evictable_slots
            for pool, count in residency.pool_counts:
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

    def _update_capacity_pressure(self) -> None:
        # Shutdown can release claims or roll back a spill.
        if self._kvcr._close_started:
            return
        # A waiter may need a newly evictable source, even without a free slot.
        if self._retry_capacity:
            # Let the outer pass consume returned slots before reporting pressure.
            self._resume_capacity_waiters()
            return
        if self._kvcr._capacity_needed_callback is None:
            return
        self._kvcr._update_capacity_pressure(self._reclaimable_slots())
