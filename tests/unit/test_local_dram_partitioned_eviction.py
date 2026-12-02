# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Local-DRAM eviction scans partitioned by the pools a block occupies."""

import ctypes
import random
from collections import Counter
from contextlib import closing

import pytest
from _kvcr_test_utils import (
    FakeNixlAgent,
    FakePrimaryPinning,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
)

from kvcr.config import KVCRConfig, LocalDramOptions
from kvcr.policy import FIFOPolicy
from kvcr.runtime.policy_runtime import _EvictionQueue, _PoolPartitionedEvictionQueue
from kvcr.types import BlockKey, CacheTier, QueryStatus, RegionDescriptor

FULL = frozenset({"full"})
SWA = frozenset({"swa"})
GROUP = frozenset({"full", "swa"})
DRAFT = frozenset({"draft"})
PARTITIONS = (FULL, SWA, GROUP, DRAFT)


def _key(name: str) -> BlockKey:
    return BlockKey(name.encode())


def _heap_holds_every_live_entry(queue) -> bool:
    for partition in queue._queues.values():
        heap_ids = {id(item) for item in partition._heap}
        if any(id(entry) not in heap_ids for entry in partition._live.values()):
            return False
    return True


# --- _PoolPartitionedEvictionQueue ---------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_candidates_follow_score_order_restricted_to_matching_partitions(seed):
    rng = random.Random(seed)
    queue = _PoolPartitionedEvictionQueue()
    scores = rng.sample(range(10_000), 200)  # Distinct scores: no tie-breaking.
    placed = {}
    for index, score in enumerate(scores):
        key = _key(f"k{index}")
        pools = rng.choice(PARTITIONS)
        assert queue.insert(key, float(score), pools)
        placed[key] = (float(score), pools)
    excluded = frozenset(rng.sample(sorted(placed), 20))

    for wanted in ({"swa"}, {"full"}, {"draft"}, {"full", "swa"}, {"swa", "draft"}):
        expected = [
            key
            for key, (_, pools) in sorted(placed.items(), key=lambda item: item[1][0])
            if key not in excluded and not pools.isdisjoint(wanted)
        ]
        assert list(queue.candidates(excluded, wanted)) == expected
    assert list(queue.candidates(frozenset(), {"missing"})) == []
    assert list(queue.candidates(frozenset(), set())) == []
    assert len(queue) == len(placed)
    assert _heap_holds_every_live_entry(queue)


@pytest.mark.parametrize("seed", range(5))
def test_candidates_break_score_ties_in_global_insertion_order(seed):
    """FIFOPolicy scores every block 0.0, so eviction order is insertion order.

    The single shared queue broke ties by one global sequence; the partitioned
    queue must order equal scores across partitions the same way.
    """
    rng = random.Random(seed)
    queue = _PoolPartitionedEvictionQueue()
    reference = _EvictionQueue()
    placed = {}
    for index in range(60):
        key = _key(f"k{index}")
        pools = rng.choice(PARTITIONS)
        score = float(rng.choice((0, 0, 0, 1)))
        queue.insert(key, score, pools)
        reference.insert(key, score)
        placed[key] = pools

    for wanted in ({"swa"}, {"full"}, {"full", "swa"}, {"swa", "draft"}):
        expected = [
            key
            for key in reference.candidates(frozenset())
            if not placed[key].isdisjoint(wanted)
        ]
        assert list(queue.candidates(frozenset(), wanted)) == expected


def test_insert_refresh_move_remove_semantics():
    queue = _PoolPartitionedEvictionQueue()
    key, other = _key("key"), _key("other")

    assert queue.insert(key, 1.0, FULL) is True
    assert len(queue) == 1 and queue.score(key) == 1.0
    assert queue.insert(key, 1.0, FULL) is False  # Same score: no-op.
    assert queue.insert(key, 2.0, FULL) is False  # Refresh is not newly evictable.
    assert queue.score(key) == 2.0 and len(queue) == 1

    assert queue.insert(key, 3.0, SWA) is False  # Move between partitions.
    assert queue.score(key) == 3.0 and len(queue) == 1
    assert list(queue.candidates(frozenset(), {"full"})) == []
    assert list(queue.candidates(frozenset(), {"swa"})) == [key]
    assert key not in queue._queues[FULL]._live
    assert queue.insert(key, 3.0, FULL) is False  # Move back, same score.
    assert list(queue.candidates(frozenset(), {"swa"})) == []
    assert list(queue.candidates(frozenset(), {"full"})) == [key]

    assert queue.insert(other, 0.5, GROUP) is True
    assert len(queue) == 2
    assert list(queue.candidates(frozenset(), {"full"})) == [other, key]
    assert list(queue.candidates(frozenset({other}), {"full"})) == [key]

    assert queue.remove(key) is True
    assert queue.remove(key) is False
    assert queue.score(key) is None and len(queue) == 1
    assert list(queue.candidates(frozenset(), {"full", "swa"})) == [other]
    assert queue.insert(key, 9.0, SWA) is True  # Evictable again after removal.
    assert len(queue) == 2
    assert queue.score(_key("never")) is None
    assert queue.remove(_key("never")) is False


def test_candidates_follow_pools_changed_mid_scan():
    """The scan reads pools at every step: a pool added mid-scan joins the merge
    in score order, and a pool removed mid-scan leaves it."""
    queue = _PoolPartitionedEvictionQueue()
    s1, f1, s2, f2, d1 = (_key(name) for name in ("s1", "f1", "s2", "f2", "d1"))
    for key, score, pools in (
        (s1, 0.0, SWA),
        (f1, 1.0, FULL),
        (s2, 2.0, SWA),
        (f2, 3.0, FULL),
        (d1, 4.0, DRAFT),
    ):
        queue.insert(key, score, pools)

    wanted = {"swa"}
    with closing(queue.candidates(frozenset(), wanted)) as candidates:
        assert next(candidates) == s1
        wanted.add("full")  # f1 scores below s2, so it comes next.
        assert next(candidates) == f1
        wanted.discard("swa")  # s2 leaves the merge.
        assert list(candidates) == [f2]
    assert len(queue) == 5
    assert _heap_holds_every_live_entry(queue)


def test_removed_unvisited_key_is_not_yielded_like_the_shared_queue():
    """_EvictionQueue tolerates mutation while a scan is open; compare both."""

    def scan(queue, args):
        candidates = queue.candidates(*args)
        with closing(candidates):
            first = next(candidates)
            queue.remove(_key("s0"))  # Lowest swa-only key, not yet yielded.
            return [first, *candidates]

    partitioned = _PoolPartitionedEvictionQueue()
    shared = _EvictionQueue()
    for name, score, pools in (
        ("g0", 0.0, GROUP),
        ("s0", 1.0, SWA),
        ("g1", 2.0, GROUP),
        ("s1", 3.0, SWA),
    ):
        partitioned.insert(_key(name), score, pools)
        shared.insert(_key(name), score)
    expected = scan(shared, (frozenset(),))
    assert expected == [_key("g0"), _key("g1"), _key("s1")]
    assert scan(partitioned, (frozenset(), {"swa"})) == expected


def test_rescored_visited_key_is_not_yielded_again():
    """A block rescored after it was offered stays out of the rest of the scan."""
    queue = _PoolPartitionedEvictionQueue()
    first, second = _key("first"), _key("second")
    queue.insert(first, 0.0, SWA)
    queue.insert(second, 1.0, GROUP)
    candidates = queue.candidates(frozenset(), {"swa"})
    with closing(candidates):
        assert next(candidates) == first
        queue.insert(first, 2.0, SWA)  # Now scores above every other swa holder.
        assert list(candidates) == [second]
    assert list(queue.candidates(frozenset(), {"swa"})) == [second, first]


# --- _allocate_slots ----------------------------------------------------------


class _ScoredPolicy(FIFOPolicy):
    """Drop-on-evict policy with an explicit, distinct score per key."""

    def __init__(self, scores: dict[BlockKey, float]):
        self.scores = scores

    def eviction_score(self, meta, source):
        return self.scores[meta.block_key]


def _pools_kvcr(agent, full_slots: int, swa_slots: int, policy):
    pools = (
        ctypes.create_string_buffer(full_slots * 8),
        ctypes.create_string_buffer(swa_slots * 8),
    )
    source = ctypes.create_string_buffer(16)
    config = KVCRConfig(
        nixl_agent_name="target", pool_layouts=[("full", 8), ("swa", 8)]
    )
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        None,
        config,
        local_dram=LocalDramOptions(
            [("full", ctypes.addressof(pools[0]), len(pools[0]))]
            + [("swa", ctypes.addressof(pools[1]), len(pools[1]))]
        ),
        framework_regions=[
            RegionDescriptor(addr=ctypes.addressof(source), size=8, label="full"),
            RegionDescriptor(
                addr=ctypes.addressof(source) + 8, size=8, label="swa", count=1
            ),
        ],
        policy=policy,
    )
    return kvcr, (pools, source)  # Callers keep the backing memory alive.


FULL_DESC = _mem_descriptor(0, "full")
SWA_DESC = _mem_descriptor(0, "swa")


def _deposit(kvcr, blocks) -> None:
    operation = kvcr.deposit(blocks)
    result = dict(_poll_until(kvcr, lambda done: operation in dict(done)))[operation]
    assert all(entry.success for entry in result.values()), result


def _assert_accounting(dram_pools, kvcr) -> None:
    expected: Counter = Counter()
    for key, record in kvcr._core._block_record_map.items():
        residency = record.local_dram
        if residency is not None and dram_pools._evictable.score(key) is not None:
            for pool, count in residency.pool_counts:
                expected[pool] += count
    assert +dram_pools._evictable_slots == +expected
    reclaimable = dram_pools._reclaimable_slots()
    for pool, free in dram_pools._free_slots.items():
        assert reclaimable[pool] == len(free) + expected[pool]


def test_fifo_ties_evict_oldest_swa_holder_across_partitions(monkeypatch):
    """With FIFOPolicy (score 0.0 for all), capacity eviction is insertion order."""
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _pools_kvcr(agent, 8, 3, FIFOPolicy())
    g1, g2, s1, x, y = (_key(name) for name in ("g1", "g2", "s1", "x", "y"))
    for key, layout in (
        (g1, [FULL_DESC, SWA_DESC]),
        (g2, [FULL_DESC, SWA_DESC]),
        (s1, [SWA_DESC]),
    ):
        _deposit(kvcr, {key: layout})

    _deposit(kvcr, {x: [SWA_DESC]})  # Evicts g1, the oldest.
    assert kvcr.query((g1,)) == [(QueryStatus.MISS, None)]
    _deposit(kvcr, {y: [SWA_DESC]})  # Must evict g2 (older than s1).
    assert kvcr.query((g2, s1, x, y)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]


def test_pool_short_only_mid_scan_joins_the_scan(monkeypatch):
    """A pool that becomes short mid-scan joins the scan, as with the shared heap.

    grouped needs one full and one swa slot, and only swa is short at first.
    The decision to evict s1 also takes full's last free slot, standing in for a
    policy callback that allocates again. f1 holds only full, so it was not a
    candidate when the scan started; once full is short the scan offers it, and
    grouped is admitted by evicting s1 and f1.
    """
    agent = FakeNixlAgent()
    agent.state = "DONE"
    f1, s1, grouped = _key("f1"), _key("s1"), _key("grouped")
    scores = {s1: 0.0, f1: 1.0, grouped: 2.0}
    kvcr, _buffers = _pools_kvcr(agent, 2, 1, _ScoredPolicy(scores))
    dram_pools = kvcr._core._local_dram._pools
    _deposit(kvcr, {f1: [FULL_DESC]})
    _deposit(kvcr, {s1: [SWA_DESC]})
    assert len(dram_pools._free_slots["full"]) == 1
    assert not dram_pools._free_slots["swa"]

    core = kvcr._core
    decide = core._decide_eviction
    visited: list[BlockKey] = []
    taken: list[int] = []

    def decide_and_take_full_slot(meta, source, deadline):
        visited.append(meta.block_key)
        if not taken:
            taken.append(dram_pools._free_slots["full"].popleft())
        return decide(meta, source, deadline)

    with monkeypatch.context() as patch:
        patch.setattr(core, "_decide_eviction", decide_and_take_full_slot)
        operation = kvcr.deposit({grouped: [FULL_DESC, SWA_DESC]})
        result = dict(_poll_until(kvcr, lambda done: operation in dict(done)))
    assert result[operation][grouped].success
    assert visited == [s1, f1]
    assert kvcr.query((f1, s1, grouped)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    dram_pools._free_slots["full"].extend(taken)
    _assert_accounting(dram_pools, kvcr)
