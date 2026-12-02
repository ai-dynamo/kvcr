# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Internal machinery for invoking policies and ordering eviction candidates."""

import heapq
import itertools
import logging
import math
from collections.abc import Callable, Collection, Generator, Iterable, Iterator
from collections.abc import Set as AbstractSet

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


class _EvictionQueue:
    def __init__(self, sequence: Iterator[int] | None = None) -> None:
        self._heap: list[tuple[float, int, BlockKey]] = []
        self._live: dict[BlockKey, tuple[float, int, BlockKey]] = {}
        # Queues sharing a sequence order equal scores by insertion across them.
        self._sequence = itertools.count() if sequence is None else sequence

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
            # Compact queued entries only; candidates() restores those it holds.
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

    def candidates(
        self, excluded: frozenset[BlockKey]
    ) -> Generator[BlockKey, None, None]:
        """Visit each key once in score order; close to restore live entries."""
        # Reuse the immutable exclusion set to avoid copying it for each allocation.
        return _scan_in_score_order(lambda: (self,), excluded)


def _scan_in_score_order(
    queues: Callable[[], Iterable[_EvictionQueue]], excluded: frozenset[BlockKey]
) -> Generator[BlockKey, None, None]:
    """Merge queues in score order, visiting each key once; close to restore.

    queues is called at every step, so the merged set can change mid-scan. Each
    step pops one live entry, so a key removed during the scan is skipped, and a
    key rescored after it was visited is not visited again.
    """
    seen: set[BlockKey] = set()
    skipped: list[tuple[_EvictionQueue, tuple[float, int, BlockKey]]] = []
    try:
        while True:
            best = best_item = None
            for queue in queues():
                item = queue.peek()
                if item is not None and (best_item is None or item < best_item):
                    best, best_item = queue, item
            if best is None:
                return
            item = best.pop()
            skipped.append((best, item))
            key = item[2]
            if key not in excluded and key not in seen:
                seen.add(key)
                yield key
    finally:
        for queue, item in skipped:
            queue.restore(item)


_Partition = tuple[frozenset[str], _EvictionQueue]


class _PoolPartitionedEvictionQueue:
    """Evictable blocks partitioned by the set of pools they occupy.

    A capacity scan merges, in score order, only the partitions whose blocks
    hold a short pool. With one shared queue, a scan short of one pool popped
    and restored every lower-scored block that held none of the short pools.
    """

    def __init__(self) -> None:
        # One (pools, queue) entry per partition, shared by both maps, so a key
        # costs a reference instead of its own pool set. Only partitions holding
        # at least one key exist, so a scan visits no empty partitions however
        # many pool combinations have come and gone.
        self._queues: dict[frozenset[str], _Partition] = {}
        self._partition: dict[BlockKey, _Partition] = {}
        # One sequence across partitions keeps (score, sequence) globally
        # unique, so ties break in insertion order as with a single queue.
        self._sequence = itertools.count()

    def __len__(self) -> int:
        return len(self._partition)

    def score(self, key: BlockKey) -> float | None:
        partition = self._partition.get(key)
        return None if partition is None else partition[1].score(key)

    def insert(self, key: BlockKey, score: float, pools: frozenset[str]) -> bool:
        """Refresh a score, returning whether the key newly became evictable.

        A key keeps its partition until it is removed: local DRAM takes a key
        out of the queue before it gets a new residency, and the caller counts a
        key's pools once, when it becomes evictable. Moving it would leave those
        counts on the old pools, so a move raises.
        """
        previous = self._partition.get(key)
        if previous is not None and previous[0] != pools:
            raise RuntimeError(
                f"evictable key {key!r} cannot move to pools {sorted(pools)}"
            )
        partition = self._queues.get(pools)
        if partition is None:
            partition = self._queues[pools] = (pools, _EvictionQueue(self._sequence))
        self._partition[key] = partition
        return partition[1].insert(key, score)

    def remove(self, key: BlockKey) -> bool:
        partition = self._partition.pop(key, None)
        if partition is None:
            return False
        pools, queue = partition
        queue.remove(key)
        if not queue:
            # Drop the emptied partition. An open scan restores only entries
            # still live in the queue it popped them from, so it loses nothing.
            del self._queues[pools]
        return True

    def candidates(
        self, excluded: frozenset[BlockKey], pools: AbstractSet[str]
    ) -> Generator[BlockKey, None, None]:
        """Visit keys holding any of pools once, in score order; close to restore.

        It merges the matching partitions with the same scan as
        _EvictionQueue.candidates. pools is read at every step, so the caller can
        change it in place mid-scan: a pool that becomes short joins the merge,
        and one that has room leaves it.
        """
        return _scan_in_score_order(
            lambda: (
                queue
                for held, queue in self._queues.values()
                if not pools.isdisjoint(held)
            ),
            excluded,
        )
