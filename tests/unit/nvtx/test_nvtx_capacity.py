# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""KVCR DRAM capacity outcomes are marked: eviction, waiting for room, and no
room. Allocation from free slots emits nothing."""

from _kvcr_test_utils import FakeNixlAgent, _mem_descriptor, _poll_until
from _nvtx_test_utils import payloads
from test_nvtx_local_copy import _BLOCK, _local_kvcr

from kvcr import _nvtx
from kvcr.types import BlockKey


def _deposit(kvcr, names, **kwargs):
    blocks = {BlockKey(name): [_mem_descriptor(i)] for i, name in enumerate(names)}
    handle = kvcr.deposit(blocks, **kwargs)
    _poll_until(kvcr, lambda done: handle in dict(done))


def _capacity_marks(recording):
    names = ("dram.evict", "dram.alloc.waiting", "dram.alloc.failed")
    return {name: payloads(recording, name) for name in names}


def test_free_slots_emit_nothing(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    _deposit(kvcr, (b"a", b"b"))
    assert not any(_capacity_marks(recording).values())


def test_full_dram_evicts_and_marks_blocks_and_bytes(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    _deposit(kvcr, (b"a", b"b"))
    _deposit(kvcr, (b"c", b"d"))
    evicted = _capacity_marks(recording)["dram.evict"]
    assert sum(int(p["completed_blocks"]) for p in evicted) == 2
    assert sum(int(p["completed_bytes"]) for p in evicted) == 2 * _BLOCK
    assert all(int(p["status"]) == _nvtx.Status.SUCCESS for p in evicted)


def test_no_evictable_block_marks_failed(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    _deposit(kvcr, (b"a", b"b"), no_evict=True)
    _deposit(kvcr, (b"c",))
    marks = _capacity_marks(recording)
    assert not marks["dram.evict"]
    assert marks["dram.alloc.failed"]
    assert int(marks["dram.alloc.failed"][0]["status"]) == _nvtx.Status.FAILED


def test_pending_eviction_marks_waiting(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    _deposit(kvcr, (b"a", b"b"))
    pools = kvcr._core._local_dram._pools
    # Another allocation's eviction is still pending, as during a G3 spill.
    pools._capacity_eviction_key = BlockKey(b"a")
    try:
        locations, evicted, waiting = pools._allocate_slots(
            [""], frozenset(), float("inf")
        )
    finally:
        pools._capacity_eviction_key = None
    assert (locations, evicted, waiting) == (None, [], True)
    [mark] = _capacity_marks(recording)["dram.alloc.waiting"]
    assert int(mark["status"]) == _nvtx.Status.PENDING
