# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Internal machinery for invoking policies and ordering eviction candidates."""

import heapq
import itertools
import logging
import math
from collections.abc import Collection, Generator, Iterator

from ..policy import KVCachePolicy
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    PlacementAction,
    PlacementDecision,
    PlacementFailure,
)

logger = logging.getLogger(__name__)


class _PolicyInvoker:
    def __init__(
        self,
        policy: KVCachePolicy,
        allowed_eviction_moves: Collection[tuple[CacheTier, CacheTier]] = (),
    ) -> None:
        self._policy = policy
        self._allowed_eviction_moves = frozenset(allowed_eviction_moves)

    def eviction_score(
        self,
        meta: BlockMeta,
        source: CacheTier,
        previous_score: float | None = None,
    ) -> float | None:
        try:
            score = self._policy.eviction_score(meta, source)
        except Exception:
            logger.warning("KVCR eviction_score failed", exc_info=True)
            return previous_score
        if type(score) not in (int, float) or not math.isfinite(score):
            logger.warning("KVCR eviction_score returned invalid score %r", score)
            return previous_score
        return float(score)

    def decide_ingest(
        self,
        meta: BlockMeta,
        source: CacheTier,
        required_local: bool,
        router_hints: object | None = None,
        framework_hints: object | None = None,
    ) -> PlacementDecision:
        try:
            decision = self._policy.decide_ingest(
                meta,
                source,
                required_local,
                router_hints,
                framework_hints,
            )
        except Exception:
            logger.warning("KVCR decide_ingest failed", exc_info=True)
            return (PlacementAction.KEEP, None)
        # TODO(kvcr-g3): Wire ingest-time COPY_TO and MOVE_TO placement.
        if decision not in (
            (PlacementAction.KEEP, None),
            (PlacementAction.DROP, None),
        ):
            logger.warning(
                "KVCR decide_ingest returned invalid decision %r",
                decision,
            )
            return (PlacementAction.KEEP, None)
        if required_local and decision[0] is PlacementAction.DROP:
            logger.warning("KVCR decide_ingest cannot drop required-local work")
            return (PlacementAction.KEEP, None)
        return decision

    def decide_eviction(
        self,
        meta: BlockMeta,
        source: CacheTier,
    ) -> PlacementDecision:
        try:
            decision = self._policy.decide_eviction(meta, source)
        except Exception:
            logger.warning("KVCR decide_eviction failed", exc_info=True)
            return (PlacementAction.KEEP, None)
        if decision in (
            (PlacementAction.KEEP, None),
            (PlacementAction.DROP, None),
        ):
            return decision
        if (
            isinstance(decision, tuple)
            and len(decision) == 2
            and decision[0] is PlacementAction.MOVE_TO
            and isinstance(decision[1], CacheTier)
            and (source, decision[1]) in self._allowed_eviction_moves
        ):
            return decision
        logger.warning(
            "KVCR decide_eviction returned invalid decision %r",
            decision,
        )
        return (PlacementAction.KEEP, None)

    def decide_recovery(
        self,
        meta: BlockMeta,
        failure: PlacementFailure,
    ) -> PlacementDecision:
        try:
            decision = self._policy.decide_recovery(meta, failure)
        except Exception:
            logger.warning("KVCR decide_recovery failed", exc_info=True)
            return (PlacementAction.DROP, None)
        if decision != (PlacementAction.DROP, None):
            logger.warning(
                "KVCR decide_recovery returned unsupported decision %r",
                decision,
            )
            return (PlacementAction.DROP, None)
        return decision

    def on_ingest(
        self,
        meta: BlockMeta,
        source: CacheTier,
    ) -> None:
        try:
            self._policy.on_ingest(meta, source)
        except Exception:
            logger.warning("KVCR on_ingest failed", exc_info=True)

    def on_remove(self, meta: BlockMeta) -> None:
        try:
            self._policy.on_remove(meta)
        except Exception:
            logger.warning("KVCR on_remove failed", exc_info=True)

    def on_align_sequence(
        self, blocks: list[BlockMeta], use_current_time: bool
    ) -> None:
        try:
            self._policy.on_align_sequence(blocks, use_current_time)
        except Exception:
            logger.warning("KVCR on_align_sequence failed", exc_info=True)


class _EvictionHeap:
    """One heap of evictable blocks: lowest score first, then insertion order."""

    def __init__(self, sequence: Iterator[int]) -> None:
        self._heap: list[tuple[float, int, BlockKey]] = []
        self._live: dict[BlockKey, tuple[float, int, BlockKey]] = {}
        self._sequence = sequence

    def __len__(self) -> int:
        return len(self._live)

    def score(self, key: BlockKey) -> float | None:
        entry = self._live.get(key)
        return entry[0] if entry is not None else None

    def insert(self, key: BlockKey, score: float) -> bool:
        """Refresh a score, returning whether the key newly became evictable."""
        previous = self._live.get(key)
        if previous is not None and previous[0] == score:
            return False
        entry = (score, next(self._sequence), key)
        self._live[key] = entry
        heapq.heappush(self._heap, entry)
        if len(self._heap) > 2 * len(self._live):
            # Accumulated stale entries amortize this O(n) pass. Reusing tuples
            # limits overhead, but this insert still pays the synchronous cost.
            # If profiling shows significant pauses, use incremental compaction.
            # Compact queued entries only; a scan restores those it holds.
            self._heap = [
                item for item in self._heap if self._live.get(item[2]) is item
            ]
            heapq.heapify(self._heap)
        return previous is None

    def remove(self, key: BlockKey) -> bool:
        return self._live.pop(key, None) is not None

    def peek(self) -> tuple[float, int, BlockKey] | None:
        """The lowest-scored live entry, dropping the stale entries above it."""
        heap, live = self._heap, self._live
        while heap and live.get(heap[0][2]) is not heap[0]:
            heapq.heappop(heap)
        return heap[0] if heap else None

    def pop(self) -> tuple[float, int, BlockKey]:
        """Pop the entry peek() returned; a scan restores it when it closes."""
        return heapq.heappop(self._heap)

    def restore(self, item: tuple[float, int, BlockKey]) -> None:
        """Requeue a popped entry if it is still its key's live entry."""
        if self._live.get(item[2]) is item:
            heapq.heappush(self._heap, item)


_Partition = tuple[frozenset[str], _EvictionHeap]


class _EvictionQueue:
    """Evictable blocks, in one heap per set of pools they occupy.

    G3 passes no pools, so its blocks share one heap.
    """

    def __init__(self) -> None:
        # Both maps share each partition's (pools, heap) entry. A partition
        # exists only while it holds a key.
        self._heaps: dict[frozenset[str], _Partition] = {}
        self._partition: dict[BlockKey, _Partition] = {}
        # One sequence across heaps breaks equal scores in insertion order.
        self._sequence = itertools.count()

    def __len__(self) -> int:
        return len(self._partition)

    def score(self, key: BlockKey) -> float | None:
        partition = self._partition.get(key)
        return None if partition is None else partition[1].score(key)

    def insert(
        self, key: BlockKey, score: float, pools: frozenset[str] = frozenset()
    ) -> bool:
        """Refresh a score, returning whether the key newly became evictable.

        The caller counts a key's pools once, when it becomes evictable, so a
        key cannot move to other pools until it is removed.
        """
        previous = self._partition.get(key)
        if previous is not None:
            if previous[0] != pools:
                raise RuntimeError(
                    f"evictable key {key!r} cannot move to pools {sorted(pools)}"
                )
            return previous[1].insert(key, score)
        partition = self._heaps.get(pools)
        if partition is None:
            partition = self._heaps[pools] = (pools, _EvictionHeap(self._sequence))
        self._partition[key] = partition
        return partition[1].insert(key, score)

    def insert_uniform_batch(
        self,
        items: list[tuple[BlockKey, float]],
        pools: frozenset[str],
    ) -> int:
        """Insert a batch of keys sharing the same ``pools``, returning newly added count."""
        if not items:
            return 0
        partition = self._heaps.get(pools)
        if partition is None:
            partition = self._heaps[pools] = (pools, _EvictionHeap(self._sequence))
        heap = partition[1]
        heap_list = heap._heap
        live = heap._live
        next_seq = heap._sequence.__next__
        heappush = heapq.heappush
        part_map = self._partition
        added = 0
        for key, score in items:
            prev_part = part_map.get(key)
            if prev_part is not None:
                if prev_part[0] != pools:
                    raise RuntimeError(
                        f"evictable key {key!r} cannot move to pools {sorted(pools)}"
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
        if len(heap_list) > 2 * len(live):
            heap._heap = [item for item in heap_list if live.get(item[2]) is item]
            heapq.heapify(heap._heap)
        return added

    def remove(self, key: BlockKey) -> bool:
        partition = self._partition.pop(key, None)
        if partition is None:
            return False
        pools, heap = partition
        heap.remove(key)
        if not heap:
            # Drop the emptied heap. An open scan restores only entries still
            # live in the heap it popped them from, so it loses nothing.
            del self._heaps[pools]
        return True

    def candidates(
        self, excluded: frozenset[BlockKey], needed_pools: set[str] | None = None
    ) -> Generator[BlockKey, None, None]:
        """Visit each key once in score order; close to restore live entries.

        Given needed_pools, only keys holding one of them are visited. It is
        re-read at every step, so local DRAM updates it in place as pool
        shortages change mid-scan; G3 omits it.
        """
        # Reuse the immutable exclusion set to avoid copying it for each allocation.
        seen: set[BlockKey] = set()
        skipped: list[tuple[_EvictionHeap, tuple[float, int, BlockKey]]] = []
        try:
            while True:
                best = best_item = None
                for held, heap in self._heaps.values():
                    if needed_pools is not None and needed_pools.isdisjoint(held):
                        continue
                    item = heap.peek()
                    if item is not None and (best_item is None or item < best_item):
                        best, best_item = heap, item
                if best is None:
                    return
                item = best.pop()
                skipped.append((best, item))
                key = item[2]
                if key not in excluded and key not in seen:
                    seen.add(key)
                    yield key
        finally:
            for heap, item in skipped:
                heap.restore(item)
