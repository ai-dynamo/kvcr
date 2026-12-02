# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The eviction queue's heaps per set of pools, as local DRAM uses them."""

from contextlib import closing

import pytest

from kvcr.runtime.policy_runtime import _EvictionQueue
from kvcr.types import BlockKey

FULL = frozenset({"full"})
SWA = frozenset({"swa"})
GROUP = frozenset({"full", "swa"})
DRAFT = frozenset({"draft"})


def _key(name: str) -> BlockKey:
    return BlockKey(name.encode())


def _scan(queue, pools, excluded=frozenset()) -> list[str]:
    return [key.decode() for key in queue.candidates(excluded, pools)]


def test_candidates_merge_matching_partitions_by_score_then_insertion():
    """Lower scores come first. Equal scores, such as FIFOPolicy's 0.0, keep
    insertion order across heaps, as in one shared heap."""
    queue = _EvictionQueue()
    for name, score, pools in (
        ("s_late", 2.0, SWA),  # Inserted first, but scores highest.
        ("f_a", 0.0, FULL),
        ("s_a", 0.0, SWA),
        ("g_a", 0.0, GROUP),
        ("d_a", 0.0, DRAFT),
        ("f_b", 1.0, FULL),
        ("g_b", 1.0, GROUP),
        ("s_x", 0.0, SWA),
    ):
        # A fresh set per call, as _make_evictable builds one for every insert.
        assert queue.insert(_key(name), score, frozenset(list(pools)))
    # Keys in one partition share its entry rather than each keeping a set.
    assert queue._partition[_key("f_a")] is queue._partition[_key("f_b")]
    excluded = frozenset({_key("s_x")})

    swa_order = ["s_a", "g_a", "g_b", "s_late"]
    assert _scan(queue, {"swa"}, excluded) == swa_order
    assert _scan(queue, {"full"}, excluded) == ["f_a", "g_a", "f_b", "g_b"]
    assert _scan(queue, {"full", "swa"}, excluded) == [
        "f_a",
        "s_a",
        "g_a",
        "f_b",
        "g_b",
        "s_late",
    ]
    assert _scan(queue, {"draft"}) == ["d_a"]
    assert _scan(queue, set()) == []
    # Without pools, as G3 scans, every heap is merged.
    assert _scan(queue, None, excluded) == [
        "f_a",
        "s_a",
        "g_a",
        "d_a",
        "f_b",
        "g_b",
        "s_late",
    ]
    # Every finished scan restored the entries it popped.
    assert _scan(queue, {"swa"}, excluded) == swa_order
    assert len(queue) == 8


def test_candidates_follow_changes_made_while_a_scan_is_open():
    """The scan re-reads pools at every step, skips a key removed before it is
    reached, and does not revisit a key rescored after it was visited."""
    queue = _EvictionQueue()
    for name, score, pools in (
        ("s1", 0.0, SWA),
        ("f1", 1.0, FULL),
        ("s2", 2.0, SWA),
        ("f2", 3.0, FULL),
        ("s3", 4.0, SWA),
        ("d1", 5.0, DRAFT),
    ):
        queue.insert(_key(name), score, pools)

    pools = {"swa"}
    with closing(queue.candidates(frozenset(), pools)) as candidates:
        assert next(candidates) == _key("s1")
        pools.add("full")  # f1 joins and scores below s2.
        assert next(candidates) == _key("f1")
        queue.remove(_key("s2"))  # Removed before the scan reached it.
        queue.insert(_key("s1"), 6.0, SWA)  # Rescored after it was visited.
        pools.discard("full")  # f2 leaves.
        assert [key.decode() for key in candidates] == ["s3"]
    assert _scan(queue, {"full", "swa"}) == ["f1", "f2", "s3", "s1"]
    assert len(queue) == 5


def test_a_key_changes_partition_only_after_removal():
    """The caller counts a key's pools once, so a queued key cannot move."""
    queue = _EvictionQueue()
    key = _key("key")
    assert queue.insert(key, 1.0, FULL) is True
    assert queue.insert(key, 1.0, FULL) is False  # Same score: nothing changes.
    assert queue.insert(key, 2.0, FULL) is False  # A refresh is not newly queued.
    with pytest.raises(RuntimeError, match="cannot move"):
        queue.insert(key, 3.0, SWA)
    assert queue.score(key) == 2.0 and SWA not in queue._heaps

    assert queue.remove(key) is True
    assert queue.remove(key) is False and queue.score(key) is None
    assert queue.insert(key, 3.0, SWA) is True
    assert _scan(queue, {"swa"}) == ["key"]
    assert _scan(queue, {"full"}) == []


def test_an_emptied_partition_is_dropped_even_while_a_scan_is_open():
    """Scans visit only heaps that hold keys, so pool combinations that come and
    go do not slow later scans."""
    queue = _EvictionQueue()
    for index in range(50):
        queue.insert(_key(f"k{index}"), float(index), frozenset({f"p{index}", "swa"}))
        queue.remove(_key(f"k{index}"))
    assert queue._heaps == {} and len(queue) == 0

    queue.insert(_key("s1"), 0.0, SWA)
    queue.insert(_key("s2"), 1.0, SWA)
    with closing(queue.candidates(frozenset(), {"swa"})) as candidates:
        assert next(candidates) == _key("s1")
        queue.remove(_key("s1"))
        queue.remove(_key("s2"))
        assert SWA not in queue._heaps
        queue.insert(_key("s1"), 2.0, SWA)  # A new partition for the same pools.
        assert list(candidates) == []  # s1 was visited already.
    assert _scan(queue, {"swa"}) == ["s1"]
    assert len(queue) == 1 and list(queue._heaps) == [SWA]
