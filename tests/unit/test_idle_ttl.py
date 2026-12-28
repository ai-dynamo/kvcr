# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Idle deadlines and safe reclamation with a controlled clock."""

import ctypes
import os
import threading
import time

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _decode_notif,
    _has_outstanding_operations,
    _invalidate,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
    _PrefixAdapter,
    _recovered_record,
    _start_write_message,
    _wait_until,
)
from test_g3 import (
    _FakeG3Agent,
    _hybrid_refs,
    _multi_pool_g3,
    _new_g3_kvcr,
    _RecordingG3LRUPolicy,
)
from test_kvcr_local_dram import _two_pool_kvcr

from kvcr import KVCR, KVCRBindings
from kvcr.backends.local_disk import _G3Residency
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    LocalDramOptions,
)
from kvcr.runtime.idle_ttl import _IdleStamp, _IdleSweepWorker, _IdleTTL
from kvcr.runtime.progress import _TransferRef
from kvcr.service.recovery_journal import _RecoveryMirror
from kvcr.types import BlockKey, CacheTier, InventoryEvent, OpEntryStatus, QueryStatus

A, B, C = map(BlockKey, (b"a", b"b", b"c"))


@pytest.fixture
def client():
    local = ctypes.create_string_buffer(32)
    primary = ctypes.create_string_buffer(b"a" * 16 + b"b" * 16 + b"c" * 16, 48)
    now = [0.0]
    agent = FakeNixlAgent()
    agent.state = "DONE"

    def make(*, capacity_needed_callback=None, **options):
        kvcr = _new_kvcr(
            agent,
            FakePrimaryPinning(),
            FakeBytesControl(),
            config=KVCRConfig("target", [("", 16)], **options),
            capacity_needed_callback=capacity_needed_callback,
            local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
            framework_regions=[_buffer_region(primary, 16)],
        )
        kvcr._core._clock = lambda: now[0]
        return kvcr, agent, now

    return make


def _result(kvcr, handle, key=A):
    return dict(_poll_until(kvcr, bool))[handle][key]


def _store(kvcr, key=A, **kwargs):
    handle = kvcr.deposit({key: [_mem_descriptor(0)]}, **kwargs)
    return _result(kvcr, handle, key)


def test_index_bounded_drain_protected_head_and_changed_deadlines():
    index = _IdleTTL(1000)
    index.touch(A, 0.0)
    index.touch(B, 0.5)
    index.touch(C, 0.75, 500)
    assert index.take_due(0.999, 3) == []
    assert index.take_due(1.0, 1) == [A]
    # A is still protected. The next two deadlines must still be visible.
    assert index.take_due(1.5, 1) == [C]
    assert index.take_due(1.5, 1) == [B]
    index.resume(A)
    assert index.take_due(1.5, 3) == [A]
    index.touch(C, 2.0)
    index.resume(C)
    assert index.take_due(2.49, 1) == []
    assert index.take_due(2.5, 1) == [C]
    index.discard(C)
    index.touch(C, 3.0, 2000)
    index.touch(C, 4.0, 3000)
    assert index.take_due(5.0, 1) == []
    assert index.take_due(7.0, 1) == [C]


def test_interleaved_renewals_preserve_both_queue_heads_and_effective_ttls():
    index = _IdleTTL(1000)
    events = []
    index.on_access = lambda *args: events.append(args)
    index.touch(A, 0.0)
    index.touch(B, 0.0, 500)
    index.touch(C, 0.125, 500)
    index.touch(B, 0.375)
    index.touch(A, 0.5)
    index.touch(B, 0.25)  # Late completion must not shorten B.
    assert events[-3:] == [(B, 0.375, 500), (A, 0.5, 1000), (B, 0.375, 500)]
    assert index.take_due(0.625, 3) == [C]
    assert index.take_due(0.875, 3) == [B]
    assert index.take_due(1.5, 3) == [A]


def test_late_completion_preserves_deadline_order_and_latest_access():
    index = _IdleTTL(1000)
    index.touch(A, 4.0)
    index.touch(B, 2.0)
    index.touch(A, 1.0)
    assert index.take_due(3.0, 4) == [B]
    assert index.take_due(5.0, 4) == [A]

    # A late completion can move back to the ordered queue before it is due.
    index.touch(A, 7.0)
    index.touch(B, 6.0)
    index.touch(B, 8.0)
    assert not index._heap
    assert index.take_due(9.0, 4) == [A, B]


def test_sweep_distinguishes_released_and_replaced_candidates():
    index = _IdleTTL(500, 100)
    for key in (A, B, C):
        index.touch(key, 0.0)
    assert len(index) == len(index._ordered.times) == 3
    assert not index.deferred
    removed = []

    def reclaim(key):
        if key == A:
            index.resume(B)
            index.touch(C, 0.5)
        removed.append(key)
        index.discard(key)
        return True

    assert index.sweep(0.5, reclaim)
    assert removed == [A, B]
    assert len(index) == 1 and index.deadline(C) == 1.0
    assert not index.deferred and not index._heap
    assert index.sweep(1.0, reclaim)
    assert removed == [A, B, C]
    assert len(index) == 0 and index.next_sweep is None


def test_bulk_renewal_needs_no_stale_cleanup():
    index = _IdleTTL(None, 1000)
    keys = [BlockKey(i.to_bytes(2, "big")) for i in range(2 * index._BATCH_SIZE)]
    for key in keys:
        index.touch(key, 0.0, 1000)
    for key in keys:
        index.touch(key, 0.5)
    reclaimed = []

    def reclaim(key):
        reclaimed.append(key)
        index.discard(key)
        return True

    assert not index.sweep(1.0, reclaim)
    assert index.next_sweep == 2.0 and not reclaimed
    for _ in range(2):
        assert index.sweep(2.0, reclaim)
    assert reclaimed == keys
    assert not index._overrides


def test_mixed_deadlines_after_renewal_and_removal():
    index = _IdleTTL(1000)
    # Fill the ordered queues, then exceed their limit with distinct durations.
    keys = [BlockKey(i.to_bytes(2, "big")) for i in range(3 * index._MAX_OVERRIDES)]
    expected = {}
    for i, key in enumerate(keys):
        index.touch(key, 0.0, 2000 + i)
        expected[key] = (2000 + i) / 1000

    # Reorder the exceptional deadlines in both directions and discard some
    # before they are due. New durations must not allocate a queue per key.
    for i, key in enumerate(keys[index._MAX_OVERRIDES :]):
        if i % 3 == 0:
            index.discard(key)
            del expected[key]
        else:
            ttl_ms = 100 + i if i % 3 == 1 else 3000 + i
            index.touch(key, 0.5, ttl_ms)
            expected[key] = 0.5 + ttl_ms / 1000
    index.touch(A, 0.0)
    index.touch(B, 0.25, 2000)
    index.touch(C, 0.125, 2000)  # late completion
    expected.update({A: 1.0, B: 2.25, C: 2.125})
    assert len(index._overrides) == index._MAX_OVERRIDES
    assert len(index._heap) == len(expected) - index._MAX_OVERRIDES - 2
    for key in sorted(expected, key=expected.get):
        assert index.take_due(expected[key], 1) == [key]
        index.discard(key)
    assert not index and not index._heap and not index._overrides


def test_hot_override_can_resume_and_shorten():
    index = _IdleTTL(None)
    for tick in range(1000):
        index.touch(A, float(tick), 1000)
    assert not index._heap
    assert index.take_due(999.99, 1) == []
    assert index.take_due(1000.0, 1) == [A]
    # A held entry resumes at its original deadline. Renewing it into a
    # different duration must unlink the old deadline, even if shortened.
    index.resume(A)
    index.touch(A, 1001.0, 60000)
    index.touch(A, 1001.5, 100)
    assert index.take_due(1001.6, 1) == [A]
    assert index.take_due(1100.0, 1) == []


@pytest.mark.parametrize("field", ["idle_ttl_ms", "ttl_sweep_interval_ms"])
@pytest.mark.parametrize("bad", [False, -1, 0, 0.5, 1 << 64])
def test_reject_invalid_config(client, field, bad):
    with pytest.raises(ValueError, match=field):
        client(**{field: bad})


def test_guard_ttl_still_requires_shareable_control(tmp_path):
    with pytest.raises(ValueError, match="share its control"):
        KVCR(
            KVCRConfig("target", [("", 16)], idle_ttl_ms=1000),
            KVCRBindings(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(),
            KVCRGuardConfig(str(tmp_path / "unused.sock"), 0, "00" * 32),
        )


def test_failed_last_writer_does_not_constrain_later_deposits():
    index = _IdleTTL(None)
    index.finish_deposit(A, 0.0, 250, writers_left=1)
    index.finish_deposit(A, None, 100, writers_left=0)
    assert index.deadline(A) == 0.25
    index.finish_deposit(A, 1.0, 3000, writers_left=0)
    assert index.deadline(A) == 4.0


def test_default_path_and_rejected_overrides_do_not_allocate(client):
    kvcr, agent, now = client()
    assert kvcr.config.idle_ttl_ms is None
    assert kvcr.config.ttl_sweep_interval_ms == 5000
    for bad in (True, -1, 1.5, 1 << 64):
        with pytest.raises(ValueError, match="ttl_ms"):
            kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=bad)
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    assert _store(kvcr).success
    assert _store(kvcr).success
    assert kvcr._core._idle_ttl is None
    assert kvcr._core._idle_worker is None
    # The same resident hit can be the first operation to enable TTL.
    record = kvcr._core._block_record_map[A]
    assert record.idle is None
    now[0] = 0.25
    assert _store(kvcr, ttl_ms=500).success
    assert kvcr._core._block_record_map[A] is record
    assert kvcr._core._idle_ttl.deadline(A) == 0.75
    assert record.idle is None  # No journal attached.
    assert len(agent.transfers) == 1


def test_global_idle_clock_ignores_policy_order_and_metadata(client, make_blocks):
    kvcr, _, now = client(idle_ttl_ms=1000)
    blocks = make_blocks([A], [""], [0])
    assert _result(kvcr, kvcr.deposit(blocks)).success
    index = kvcr._core._idle_ttl
    now[0] = 0.25
    assert _result(kvcr, kvcr.deposit(blocks)).success
    assert kvcr._core._block_record_map[A].last_access == 0.0
    now[0] = 0.75
    kvcr.align_sequence([A], use_current_time=True)
    assert kvcr._core._block_record_map[A].last_access == 0.75
    assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert _result(kvcr, kvcr.probe([A])).success
    assert index.take_due(1.24, 2) == []
    assert index.take_due(1.25, 2) == [A]


@pytest.mark.parametrize("values", [(500, 2000), (2000, 500), (None, 500), (500, None)])
def test_duplicate_deposits_take_minimum_explicit_ttl_per_key(client, values):
    kvcr, agent, now = client(idle_ttl_ms=200)
    agent.state = "PROC"
    first = kvcr.deposit(
        {A: [_mem_descriptor(0)], B: [_mem_descriptor(1)]}, ttl_ms=values[0]
    )
    _wait_until(lambda: len(agent.transfers) == 1)
    second = kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=values[1])
    agent.state = "DONE"
    results = dict(_poll_until(kvcr, lambda entries: len(entries) == 2))
    assert results[first][A].success and results[second][A].success
    assert len(agent.transfers) == 1
    index = kvcr._core._idle_ttl
    assert index.deadline(A) == 0.5
    assert index.deadline(B) == (values[0] or 200) / 1000
    now[0] = 1.0
    assert _store(kvcr, ttl_ms=3000).success
    assert index.deadline(A) == 4.0
    assert _store(kvcr, ttl_ms=200).success
    assert index.deadline(A) == 1.2
    assert A not in index.deferred


def test_stored_callback_can_replace_the_ttl_after_duplicate_deposits(client):
    kvcr, _, now = client()
    submitted = []

    def on_store(event):
        now[0] = 0.25
        submitted.append(kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=5000))

    kvcr._core._inventory_sink_callback = on_store
    first = kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=1000)
    second = kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=500)
    results = dict(_poll_until(kvcr, lambda entries: len(entries) == 3))
    assert all(results[op][A].success for op in (first, second, *submitted))
    assert kvcr._core._idle_ttl.deadline(A) == 5.25


def test_zero_is_request_local_no_retain(client):
    kvcr, agent, _ = client()
    assert _store(kvcr, ttl_ms=0).status is OpEntryStatus.DROPPED
    assert not agent.transfers
    assert _store(kvcr, ttl_ms=500).success
    assert _store(kvcr, ttl_ms=0).status is OpEntryStatus.DROPPED
    assert kvcr._core._idle_ttl.deadline(A) == 0.5
    protected = _store(kvcr, B, ttl_ms=0, no_evict=True)
    assert protected.success and protected.release_handle is not None
    kvcr.release([protected.release_handle])
    assert kvcr.query([A, B]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * 2


def test_explicit_override_survives_access_but_not_removal(client):
    kvcr, _, now = client()
    assert _store(kvcr, ttl_ms=2000).success
    index = kvcr._core._idle_ttl
    now[0] = 0.5
    assert _store(kvcr).success
    assert index.deadline(A) == 2.5
    now[0] = 1.0
    claim = _result(kvcr, kvcr.fetch([A]))
    assert claim.success and index.deadline(A) == 3.0
    now[0] = 1.5
    kvcr.release([claim.release_handle])
    assert index.deadline(A) == 3.0
    assert _result(kvcr, kvcr.deliver({A: [_mem_descriptor(2)]})).success
    assert index.deadline(A) == 3.5
    assert _invalidate(kvcr, [A]) == (A,)
    kvcr.poll_completed()
    assert index.deadline(A) is None
    assert _store(kvcr).success
    assert index.deadline(A) is None


def test_peer_completion_uses_success_time_even_when_owner_polls_late(client):
    kvcr, _, now = client(idle_ttl_ms=1000)
    assert _store(kvcr).success
    pools = kvcr._core._local_dram._pools
    for success, at in ((True, 0.5), (False, 0.75)):
        claims = pools.acquire_readers((A,), ((_TransferRef("peer", 0),),), ())
        assert claims
        now[0] = at
        pools.release_readers((A,), (claims[0][1],), success=success)
    now[0] = 4.0
    kvcr.poll_completed()
    assert kvcr._core._idle_ttl.deadline(A) == 1.5


def test_spill_preserves_override_and_disk_read_renews_it(disk_client):
    kvcr, _, now, _, _ = disk_client
    index = kvcr._core._idle_ttl
    assert index.deadline(A) == 0.5 and index.deadline(B) is None
    now[0] = 0.125
    assert _result(kvcr, kvcr.deliver({A: [_mem_descriptor(1)]})).success
    assert index.deadline(A) == 0.625
    now[0] = 0.25
    fetched = _result(kvcr, kvcr.fetch([A]))
    assert fetched.success and fetched.release_handle is not None
    assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    kvcr.release([fetched.release_handle])
    assert index.deadline(A) == 0.75
    # Invalidation removes only G2. The remaining G3 copy shares its deadline.
    assert _invalidate(kvcr, [A]) == (A,)
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert index.deadline(A) == 0.75


@pytest.mark.parametrize("short_first", [True, False])
@pytest.mark.parametrize("other_ttl", [2000, None])
def test_overlapping_partial_writes_use_shortest_successful_ttl(
    monkeypatch, short_first, other_ttl
):
    pools = [ctypes.create_string_buffer(8), ctypes.create_string_buffer(16)]
    source = ctypes.create_string_buffer(b"_" * 8 + b"a" * 8 + b"b" * 8)
    agent = FakeNixlAgent()
    states = {}
    monkeypatch.setattr(agent, "check_xfer_state", lambda h: states.get(h, "PROC"))
    kvcr = _two_pool_kvcr(agent, pools, source, labeled=True)
    now = 0.0
    kvcr._core._clock = lambda: now
    short = kvcr.deposit(
        {A: [_mem_descriptor(0, "swa:a")]},
        expected_layout=["swa:a", "swa:b"],
        ttl_ms=250,
    )
    other = kvcr.deposit({A: [_mem_descriptor(1, "swa:b")]}, ttl_ms=other_ttl)
    _wait_until(lambda: len(agent.transfers) == 2)
    first, second = (short, other) if short_first else (other, short)
    states[agent.transfers[0 if short_first else 1]] = "DONE"
    assert _result(kvcr, first).success
    now = 0.125
    states[agent.transfers[1 if short_first else 0]] = "DONE"
    assert _result(kvcr, second).success
    index = kvcr._core._idle_ttl
    assert index.deadline(A) == 0.375
    # No longer joined to the writers above. An explicit new TTL can be longer.
    again = kvcr.deposit({A: [_mem_descriptor(0, "swa:a")]}, ttl_ms=3000)
    assert _result(kvcr, again).success
    assert index.deadline(A) == 3.125


def test_failed_copy_does_not_set_or_refresh_a_deadline(client, monkeypatch):
    kvcr, agent, now = client(idle_ttl_ms=1000)
    assert _store(kvcr).success
    index = kvcr._core._idle_ttl
    now[0] = 0.5

    def fail(*args, **kwargs):
        raise RuntimeError("copy submission failed")

    monkeypatch.setattr(agent, "make_prepped_xfer", fail)
    assert not _store(kvcr, B, ttl_ms=500).success
    assert not _result(kvcr, kvcr.deliver({A: [_mem_descriptor(2)]})).success
    assert index.deadline(B) is None
    assert index.deadline(A) == 1.0


def test_native_completion_precedes_owner_poll(client):
    kvcr, _, now = client(idle_ttl_ms=1000)
    index = kvcr._core._idle_ttl
    handle = kvcr.deposit({A: [_mem_descriptor(0)]})
    _wait_until(kvcr._core._progress.has_poll_work)
    now[0] = 2.0
    assert _result(kvcr, handle).success
    assert index.deadline(A) == 1.0
    handle = kvcr.deliver({A: [_mem_descriptor(2)]})
    _wait_until(kvcr._core._progress.has_poll_work)
    now[0] = 3.5
    assert _result(kvcr, handle).success
    assert index.deadline(A) == 3.0
    # Policy metadata still uses the owner observation time.
    assert kvcr._core._block_record_map[A].last_access == 3.5


@pytest.mark.parametrize("waiter", ["deposit", "fetch", "first_override"])
def test_waiter_joins_after_native_completion(client, waiter):
    kvcr, agent, now = client(
        idle_ttl_ms=None if waiter == "first_override" else 375,
        ttl_sweep_interval_ms=125,
    )
    blocks = {A: [_mem_descriptor(0)]}
    first = kvcr.deposit(blocks)
    _wait_until(kvcr._core._progress.has_poll_work)
    now[0] = 0.5
    second = kvcr.fetch([A]) if waiter == "fetch" else kvcr.deposit(blocks, ttl_ms=375)
    now[0] = 0.625
    results = dict(kvcr.poll_completed())
    assert results[first][A].success and results[second][A].success
    assert len(agent.transfers) == 1
    if waiter == "fetch":
        kvcr.release([results[second][A].release_handle])
    now[0] = 0.75
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    now[0] = 0.875
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


def test_old_delivery_cannot_renew_a_later_override(client):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    assert _store(kvcr).success
    delivery = kvcr.deliver({A: [_mem_descriptor(1)]})
    _wait_until(kvcr._core._progress.has_poll_work)
    now[0] = 0.5
    update = kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=250)
    now[0] = 0.75
    results = dict(kvcr.poll_completed())
    assert results[delivery][A].success and results[update][A].success
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


def test_last_copy_eviction_forgets_old_override(client):
    kvcr, _, now = client(idle_ttl_ms=1000)
    assert _store(kvcr, ttl_ms=500).success
    now[0] = 0.25
    assert _store(kvcr, B).success
    now[0] = 0.5
    assert _store(kvcr, C).success
    index = kvcr._core._idle_ttl
    assert index.deadline(A) is None
    now[0] = 0.75
    assert _store(kvcr).success
    assert index.deadline(A) == 1.75
    assert index.take_due(1.5, 10) == [C]


def test_expire_g2_at_sweep_boundary_and_reuse_capacity(client):
    kvcr, agent, now = client(idle_ttl_ms=125, ttl_sweep_interval_ms=500)
    core = kvcr._core
    pools = core._local_dram._pools
    events = []
    core._inventory_sink_callback = events.append
    assert _store(kvcr).success
    assert _store(kvcr, B, ttl_ms=1000).success
    events.clear()
    block_hash = core._block_record_map[A].block_hash
    now[0] = 0.25
    assert kvcr.poll_completed() == []
    assert kvcr.query([A])[0][0] is QueryStatus.HIT
    now[0] = 0.5
    assert kvcr.poll_completed() == []
    assert kvcr.query([A, B]) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert core.resolve_hashes([block_hash]) == ({}, {block_hash: "not_found"})
    assert A not in core._block_record_map and core._idle_ttl.deadline(A) is None
    assert pools.telemetry_state()["local_g2_free_slots"] == 1
    assert pools.telemetry_state()["local_g2_evictable_slots"] == 1
    assert not pools.acquire_readers((A,), ((_TransferRef("peer", 0),),), ())
    assert events == [InventoryEvent((A,), CacheTier.LOCAL_G2, True)]
    assert not _result(kvcr, kvcr.fetch([A])).success
    assert _store(kvcr, C).success
    assert kvcr.query([B, C]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * 2
    assert len(agent.transfers) == 3


@pytest.mark.parametrize("claim", ["fetch", "no_evict"])
def test_due_claim_does_not_starve_next_key_or_extend_ttl(client, claim):
    kvcr, _, now = client(idle_ttl_ms=250, ttl_sweep_interval_ms=125)
    handle = _store(kvcr, no_evict=claim == "no_evict").release_handle
    if claim == "fetch":
        handle = _result(kvcr, kvcr.fetch([A])).release_handle
    assert handle is not None
    assert _store(kvcr, B).success
    now[0] = 0.25
    kvcr.poll_completed()
    assert kvcr.query([A, B]) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
    ]
    assert kvcr.release([handle]) == [(handle, True)]
    now[0] = 0.375
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


@pytest.mark.parametrize("success", [False, True])
def test_expiry_waits_for_peer_accounting_before_reclaim(client, success):
    kvcr, _, now = client(idle_ttl_ms=500, ttl_sweep_interval_ms=125)
    pools = kvcr._core._local_dram._pools
    assert _store(kvcr).success
    claims = pools.acquire_readers((A,), ((_TransferRef("peer", 0),),), ())
    assert claims
    now[0] = 0.5
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    pools.release_readers((A,), (claims[0][1],), success=success)
    now[0] = 0.625
    kvcr.poll_completed()
    if success:
        assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        now[0] = 1.0
        kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


@pytest.fixture
def disk_client(tmp_path):
    size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(size * 3)
    primary.raw = b"a" * size + b"b" * size + b"c" * size
    local = ctypes.create_string_buffer(size)
    now = [0.0]
    agent = _FakeG3Agent()
    events = []
    policy = _RecordingG3LRUPolicy()
    removed = []
    policy.on_remove = removed.append
    kvcr = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        policy=policy,
        inventory_sink=events.append,
        framework_regions=[_buffer_region(primary, size)],
    )
    kvcr._core._clock = lambda: now[0]
    assert _store(kvcr, ttl_ms=500).success
    assert _result(kvcr, kvcr.deposit({B: [_mem_descriptor(1)]}), B).success
    assert kvcr.query([A]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    events.clear()
    removed.clear()
    yield kvcr, agent, now, events, removed


@pytest.mark.parametrize("ttls", [(None, 2000), (2000, None)])
def test_duplicate_deposits_replace_an_older_disk_override(disk_client, ttls):
    kvcr, agent, now, _, _ = disk_client
    assert _invalidate(kvcr, [B]) == (B,)
    kvcr.poll_completed()
    transfers = len(agent.transfers)
    now[0] = 0.125
    first, second = [kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=ms) for ms in ttls]
    results = dict(_poll_until(kvcr, lambda entries: len(entries) == 2))
    assert results[first][A].success and results[second][A].success
    assert len(agent.transfers) == transfers + 1
    assert kvcr._core._idle_ttl.deadline(A) == 2.125


@pytest.mark.parametrize("both", [False, True])
def test_expire_disk_and_dual_copies_without_spill_or_resurrection(disk_client, both):
    kvcr, agent, now, events, removed = disk_client
    core = kvcr._core
    pools = core._local_dram._pools
    disk = core._g3
    if both:
        held = _result(kvcr, kvcr.fetch([A])).release_handle
        assert held is not None
        assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        assert disk.is_ready(A)
        now[0] = 5.0
        kvcr.poll_completed()
        assert disk.is_ready(A)
        assert kvcr.release([held]) == [(held, True)]
    events.clear()
    removed.clear()
    before = len(agent.transfers)
    free = disk.telemetry_state()["g3_free_slots"]
    snapshots = []

    def observe(key, record):
        snapshots.append(
            (
                key,
                record.local_dram,
                record.g3,
                pools.telemetry_state()["local_g2_free_slots"],
                disk.telemetry_state()["g3_free_slots"],
            )
        )

    pools.observe_residency(observe)
    disk.observe_residency(observe)
    now[0] += 5.0
    kvcr.poll_completed()
    assert snapshots == [(A, None, None, 0, free)]
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    assert not disk.is_ready(A) and A not in core._block_record_map
    assert len(agent.transfers) == before
    assert disk.telemetry_state()["g3_free_slots"] == free + 1
    assert disk.telemetry_state()["g3_evictable_slots"] == int(both)
    assert pools.telemetry_state()["local_g2_free_slots"] == int(both)
    expected = {CacheTier.G3, CacheTier.LOCAL_G2} if both else {CacheTier.G3}
    assert len(events) == len(expected)
    assert {e.tier for e in events if e.keys == (A,) and e.removed} == expected
    assert [meta.block_key for meta in removed] == [A]
    assert not _result(kvcr, kvcr.fetch([A])).success
    assert _result(kvcr, kvcr.deposit({C: [_mem_descriptor(2)]}), C).success
    assert kvcr.query([B]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


def test_disk_expiry_resumes_after_source_layout_mismatch(disk_client, monkeypatch):
    kvcr, agent, now, _, _ = disk_client
    core = kvcr._core
    request = msgspec.msgpack.decode(_start_write_message(12, A, target_agent="peer"))
    request["key_layout"] = ["", ":other"]
    request["target_regions"][0][""]["size"] = os.sysconf("SC_PAGE_SIZE")
    now[0] = 4.75
    with monkeypatch.context() as held:
        held.setattr(core, "_poll_pin_results_callback", lambda: [])
        core.framework_control.incoming.append(msgspec.msgpack.encode(request))
        _poll_until(kvcr, lambda _: _has_outstanding_operations(kvcr))
        now[0] = 5.0
        kvcr.poll_completed()
        assert kvcr.query([A]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    _poll_until(
        kvcr, lambda _: agent.sent_notifs and not _has_outstanding_operations(kvcr)
    )
    assert _decode_notif(agent.sent_notifs[0][1])["unserved"] == {
        "layout_mismatch": [0]
    }
    now[0] = 10.0
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


def test_reopened_key_ignores_rejected_ttl_during_dynamic_enable(client):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    assert _store(kvcr).success
    held = _result(kvcr, kvcr.fetch([A])).release_handle
    assert _invalidate(kvcr, [A]) == (A,)
    assert not _store(kvcr, ttl_ms=125).success
    assert _store(kvcr, B, ttl_ms=250).success
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    kvcr._core._invalidation_handler.reopen([A])
    assert kvcr.release([held]) == [(held, True)]
    now[0] = 0.25
    kvcr.poll_completed()
    assert kvcr.query([A, B]) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
    ]
    assert kvcr._core._idle_ttl.deadline(A) is None


def test_explicit_invalidation_and_ttl_each_remove_one_tier(disk_client):
    kvcr, _, now, events, removed = disk_client
    held = _result(kvcr, kvcr.fetch([A])).release_handle
    events.clear()
    assert _invalidate(kvcr, [A]) == (A,)
    now[0] = 5.0
    kvcr.poll_completed()
    assert not events
    assert kvcr.release([held]) == [(held, True)]
    assert kvcr.query([A]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    now[0] = 10.0
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    assert events == [
        InventoryEvent((A,), tier, True) for tier in (CacheTier.LOCAL_G2, CacheTier.G3)
    ]
    assert [meta.block_key for meta in removed] == [A]


@pytest.mark.parametrize("excluded", [False, True])
def test_incomplete_key_and_partial_read_grace_delay_expiry(tmp_path, excluded):
    kvcr, primary, local, (key, _, _) = _multi_pool_g3(
        tmp_path, deposits=0, partial_delivery_grace_ms=500, ttl_sweep_interval_ms=125
    )
    core = kvcr._core
    now = 0.0
    core._clock = lambda: now
    pools = core._local_dram._pools
    pieces = _hybrid_refs(0)
    layout = ["full", "swa:a", "swa:b"]
    if excluded:
        layout.insert(1, "!peer:other")
    store = kvcr.deposit({key: pieces[:1]}, expected_layout=layout, ttl_ms=125)
    assert _result(kvcr, store, key).success
    now = 0.25
    kvcr.poll_completed()
    assert pools.telemetry_state()["local_g2_allocated_slots"] == 3
    assert _result(kvcr, kvcr.deposit({key: pieces[1:]}), key).success
    op = ("source", 7)
    claims = pools.acquire_readers(
        (key,), ((_TransferRef("peer", 0, "full"),),), (), op_id=op
    )
    assert claims
    now = 0.375
    pools.finish_partial_reads(op, success=True)
    pools.release_readers((key,), (claims[0][1],), success=True)
    kvcr.poll_completed()
    now = 0.5
    kvcr.poll_completed()
    assert kvcr.query([key]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert local["full"].raw == primary["full"].raw[: len(local["full"])]
    now = 0.875
    kvcr.poll_completed()
    assert kvcr.query([key]) == [(QueryStatus.MISS, None)]
    assert pools.telemetry_state()["local_g2_allocated_slots"] == 0


def test_due_key_survives_spill_then_expires_on_disk(tmp_path):
    agent = _FakeG3Agent()
    kvcr, primary, local, (a, b, _) = _multi_pool_g3(
        tmp_path, agent=agent, deposits=0, ttl_sweep_interval_ms=125
    )
    now = 0.0
    kvcr._core._clock = lambda: now
    disk = kvcr._core._g3
    assert _result(kvcr, kvcr.deposit({a: _hybrid_refs(0)}, ttl_ms=125), a).success
    agent.state = "PROC"
    handle = kvcr.deposit({b: _hybrid_refs(1)})
    try:
        _wait_until(lambda: len(agent.transfers) == 2)
        now = 0.25
        kvcr.poll_completed()
        assert disk.telemetry_state()["g3_pending_stores"] == 1
        assert kvcr.query([a]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    finally:
        agent.state = "DONE"
    assert _result(kvcr, handle, b).success
    assert disk.is_ready(a)
    now = 0.375
    kvcr.poll_completed()
    assert kvcr.query([a, b]) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert disk.telemetry_state()["g3_allocated_slots"] == 0
    assert (
        local["full"].raw
        == primary["full"].raw[len(local["full"]) : 2 * len(local["full"])]
    )


def test_g3_timeout_keeps_slot_until_native_access_finishes(disk_client):
    kvcr, agent, now, events, _ = disk_client
    disk = kvcr._core._g3
    agent.state = "PEND"
    handle = kvcr.deliver({A: [_mem_descriptor(2)]})
    op = disk._active[("g3_deliver", handle)]
    try:
        _poll_until(kvcr, lambda _: op.transfer_id is not None)
        transfer = agent.transfers[-1]
        now[0] = 2.0
        _poll_until(kvcr, lambda _: op.failure_latched)
        now[0] = 5.0
        assert not _result(kvcr, handle).success
        assert transfer not in agent.released_xfers and not events
        assert disk.telemetry_state()["g3_allocated_slots"] == 1
    finally:
        agent.state = "DONE"
    _poll_until(kvcr, lambda _: op.op_id not in disk._active)
    now[0] = 10.0
    kvcr.poll_completed()
    assert agent.released_xfers.count(transfer) == 1
    assert events == [InventoryEvent((A,), CacheTier.G3, True)]
    assert disk.telemetry_state()["g3_allocated_slots"] == 0


def test_inventory_callback_renews_another_candidate_in_the_same_batch(client):
    kvcr, _, now = client(idle_ttl_ms=250, ttl_sweep_interval_ms=250)
    assert _store(kvcr).success
    assert _store(kvcr, B).success
    events = []
    handles = []

    def sink(event):
        events.append(event)
        if event.keys == (A,):
            handles.append(kvcr.deposit({B: [_mem_descriptor(0)]}))

    kvcr._core._inventory_sink_callback = sink
    now[0] = 0.25
    results = dict(kvcr.poll_completed())
    assert results[handles[0]][B].success
    assert events == [InventoryEvent((A,), CacheTier.LOCAL_G2, True)]
    assert kvcr.query([B]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    now[0] = 0.5
    kvcr.poll_completed()
    assert kvcr.query([B]) == [(QueryStatus.MISS, None)]


def test_dual_expiry_is_visible_before_reentrant_redeposit(disk_client):
    kvcr, _, now, events, removed = disk_client
    held = _result(kvcr, kvcr.fetch([A])).release_handle
    kvcr.release([held])
    events.clear()
    observed = []

    def sink(event):
        events.append(event)
        if event.removed and event.tier is CacheTier.LOCAL_G2:
            observed.extend(kvcr.query([A]))
            observed.append(_store(kvcr, ttl_ms=10000).success)

    kvcr._core._inventory_sink_callback = sink
    now[0] = 5.0
    kvcr.poll_completed()
    assert observed == [(QueryStatus.MISS, None), True]
    assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr._core._idle_ttl.deadline(A) == 15.0
    assert [e.removed for e in events if e.tier is CacheTier.LOCAL_G2] == [True, False]
    assert [e.removed for e in events if e.tier is CacheTier.G3] == [True]
    assert [meta.block_key for meta in removed] == [A]


def test_full_sweep_batch_does_not_advance_the_next_sweep(client, monkeypatch):
    kvcr, _, now = client(ttl_sweep_interval_ms=500)
    monkeypatch.setattr(_IdleTTL, "_BATCH_SIZE", 1)
    assert _store(kvcr, ttl_ms=500).success
    assert _store(kvcr, B, ttl_ms=625).success
    now[0] = 0.5
    kvcr.poll_completed()
    now[0] = 0.625
    kvcr.poll_completed()
    assert kvcr.query([A, B]) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    now[0] = 1.0
    kvcr.poll_completed()
    assert kvcr.query([B]) == [(QueryStatus.MISS, None)]


def test_continue_only_the_original_due_set_after_a_full_batch(client, monkeypatch):
    kvcr, _, now = client(idle_ttl_ms=250, ttl_sweep_interval_ms=250)
    monkeypatch.setattr(_IdleTTL, "_BATCH_SIZE", 1)
    # Step exactly one batch at a time without a racing background tick.
    kvcr._core._idle_ttl.wake = None
    handle = _store(kvcr, no_evict=True).release_handle
    assert handle is not None
    assert _store(kvcr, B).success
    now[0] = 0.25
    kvcr.poll_completed()
    assert kvcr.query([B]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    kvcr.poll_completed()
    assert kvcr.query([B]) == [(QueryStatus.MISS, None)]
    assert kvcr.release([handle]) == [(handle, True)]
    now[0] = 0.5
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


def test_in_flight_g2_delivery_renews_ttl_on_completion(client):
    kvcr, agent, now = client(idle_ttl_ms=250, ttl_sweep_interval_ms=125)
    assert _store(kvcr).success
    now[0] = 0.125
    agent.state = "PROC"
    handle = kvcr.deliver({A: [_mem_descriptor(2)]})
    try:
        _wait_until(lambda: len(agent.transfers) == 2)
        now[0] = 0.375
        assert kvcr.poll_completed() == []
        assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    finally:
        agent.state = "DONE"
    assert _result(kvcr, handle).success
    now[0] = 0.5
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    now[0] = 0.625
    kvcr.poll_completed()
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


@pytest.mark.parametrize("per_deposit", [False, True])
def test_background_expiry_without_owner_poll(client, per_deposit):
    kvcr, _, _ = client(
        idle_ttl_ms=None if per_deposit else 40, ttl_sweep_interval_ms=10
    )
    core = kvcr._core
    core._clock = time.monotonic
    events = []
    removed = threading.Event()

    def sink(event):
        events.append((event, threading.current_thread()))
        if event.removed:
            removed.set()

    core._inventory_sink_callback = sink
    assert _store(kvcr, ttl_ms=40 if per_deposit else None).success
    # No poll, query, schedule_poll hook or further submission drives expiry.
    assert removed.wait(2)
    stored, expired = events
    assert stored[0] == InventoryEvent((A,), CacheTier.LOCAL_G2, False)
    assert expired[0] == InventoryEvent((A,), CacheTier.LOCAL_G2, True)
    assert expired[1] not in (threading.current_thread(), core._progress._thread)
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    assert kvcr.poll_completed() == []


@pytest.mark.parametrize("dual", [False, True])
def test_background_expiry_reclaims_disk_without_poll(disk_client, dual):
    kvcr, _, now, events, _ = disk_client
    if dual:
        held = _result(kvcr, kvcr.fetch([A])).release_handle
        assert kvcr.release([held]) == [(held, True)]
    events.clear()
    removed = threading.Event()

    def sink(event):
        events.append(event)
        if event.tier is CacheTier.G3:
            removed.set()

    kvcr._core._inventory_sink_callback = sink
    now[0] = 5.0
    kvcr._core._idle_worker._wake.set()
    assert removed.wait(2)
    assert [e.tier for e in events if e.removed and e.keys == (A,)] == (
        [CacheTier.LOCAL_G2, CacheTier.G3] if dual else [CacheTier.G3]
    )
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    assert not _result(kvcr, kvcr.fetch([A])).success


def test_background_expiry_preserves_unpolled_results(client):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    assert _store(kvcr, ttl_ms=125).success
    assert _store(kvcr, B).success
    core = kvcr._core
    # Leave one owner-side result and one native completion in their queues.
    hit = kvcr.fetch([B])
    copy = kvcr.deliver({B: [_mem_descriptor(2)]})
    _wait_until(core._progress.has_poll_work)
    removed = threading.Event()
    core._inventory_sink_callback = lambda event: removed.set()
    now[0] = 0.125
    assert removed.wait(2)
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    results = dict(_poll_until(kvcr, lambda items: len(items) == 2))
    assert results[hit][B].success and results[copy][B].success
    assert kvcr.poll_completed() == []
    kvcr.release([results[hit][B].release_handle])


@pytest.mark.parametrize("success", [True, False])
def test_background_drains_peer_reader_without_poll(client, success):
    kvcr, _, now = client(idle_ttl_ms=500, ttl_sweep_interval_ms=125)
    assert _store(kvcr).success
    pools = kvcr._core._local_dram._pools
    claims = pools.acquire_readers((A,), ((_TransferRef("peer", 0),),), ())
    assert claims
    removed = threading.Event()
    kvcr._core._inventory_sink_callback = lambda event: removed.set()
    now[0] = 0.5
    _wait_until(lambda: kvcr._core._idle_ttl._next_sweep == 0.625)
    assert not removed.is_set()
    pools.release_readers((A,), (claims[0][1],), success=success)
    now[0] = 0.625
    if success:
        _wait_until(lambda: kvcr._core._idle_ttl._next_sweep == 0.75)
        assert not removed.is_set()
        assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        now[0] = 1.0
    assert removed.wait(2)
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]


def test_background_release_rearms_capacity_notification(client):
    requests = []
    kvcr, _, now = client(
        ttl_sweep_interval_ms=125,
        capacity_low_watermark_percent=100,
        capacity_needed_callback=requests.append,
    )
    assert _store(kvcr, ttl_ms=500).success
    core = kvcr._core
    pools = core._local_dram._pools
    removed = threading.Event()
    core._inventory_sink_callback = lambda event: (
        removed.set() if event.removed else None
    )
    claims = pools.acquire_readers((A,), ((_TransferRef("peer", 0),),), ())
    assert claims
    requests.clear()
    kvcr.poll_completed()
    assert len(requests) == 1
    pools.release_readers((A,), (claims[0][1],), success=False)
    now[0] = 0.5
    core._idle_worker._wake.set()
    assert removed.wait(2)
    assert len(requests) == 1
    # No owner poll between recovery of capacity and the next reservation.
    held = _store(kvcr, B, no_evict=True)
    assert held.success and len(requests) == 2
    kvcr.release([held.release_handle])


def test_slow_background_sink_serializes_redeposit_and_survives_exception(client):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    core = kvcr._core
    assert _store(kvcr, ttl_ms=125).success
    entered = threading.Event()
    resume = threading.Event()
    stored = threading.Event()
    expired_again = threading.Event()
    events = []
    observed = []

    def sink(event):
        events.append(event)
        if len(events) == 1:
            observed.extend(kvcr.query([A]))
            entered.set()
            observed.append(resume.wait(3))
            raise RuntimeError("intentional sink failure")
        if event.removed:
            expired_again.set()
        else:
            stored.set()

    core._inventory_sink_callback = sink
    now[0] = 0.125
    try:
        assert entered.wait(2)
        # A blocked sink must hold neither the metadata lock nor the progress loop.
        assert core._state_lock.acquire(timeout=1)
        core._state_lock.release()
        assert _store(kvcr, ttl_ms=250).success
        assert not stored.is_set()
    finally:
        resume.set()
    assert stored.wait(2)
    assert observed == [(QueryStatus.MISS, None), True]
    now[0] = 0.375
    assert expired_again.wait(2)
    assert events == [
        InventoryEvent((A,), CacheTier.LOCAL_G2, removed)
        for removed in (True, False, True)
    ]


def test_background_batch_continues_past_claim_and_rechecks_after_release(
    client, monkeypatch
):
    monkeypatch.setattr(_IdleTTL, "_BATCH_SIZE", 1)
    kvcr, _, now = client(idle_ttl_ms=250, ttl_sweep_interval_ms=250)
    held = _store(kvcr, no_evict=True).release_handle
    assert held is not None
    assert _store(kvcr, B).success
    removed = {key: threading.Event() for key in (A, B)}
    kvcr._core._inventory_sink_callback = lambda e: removed[e.keys[0]].set()
    now[0] = 0.25
    assert removed[B].wait(2)
    assert not removed[A].is_set()
    assert kvcr.release([held]) == [(held, True)]
    now[0] = 0.5
    assert removed[A].wait(2)
    assert kvcr.query([A, B]) == [(QueryStatus.MISS, None)] * 2


def _observe_sweep(worker):
    entered = threading.Event()
    sweep = worker._sweep

    def observed():
        entered.set()
        sweep()

    worker._sweep = observed
    return entered


def test_contended_sweep_rechecks_deadline_and_does_not_stall_progress(client):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    assert _store(kvcr, ttl_ms=125).success
    core = kvcr._core
    removed = threading.Event()
    core._inventory_sink_callback = lambda event: removed.set()
    entered = _observe_sweep(core._idle_worker)
    with core._state_lock:
        now[0] = 0.125
        assert entered.wait(2)
        # The owner renews A while the worker is waiting to enter.
        assert _store(kvcr, ttl_ms=500).success
        op = kvcr.deliver({A: [_mem_descriptor(1)]})
        _wait_until(core._progress.has_poll_work)
    assert _result(kvcr, op).success
    assert not removed.is_set()
    assert kvcr.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    now[0] = 0.625
    assert removed.wait(2)


def test_close_drains_pending_notifications_before_teardown(client):
    kvcr, _, now = client(idle_ttl_ms=250, ttl_sweep_interval_ms=250)
    assert _store(kvcr).success
    assert _store(kvcr, B).success
    worker = kvcr._core._idle_worker
    started = threading.Event()
    seen = []

    def sink(event):
        if not seen:
            started.set()
            _wait_until(lambda: worker.stopping, timeout=2)
        seen.append((event.keys, kvcr._core._closed, kvcr.query(event.keys)))

    kvcr._core._inventory_sink_callback = sink
    now[0] = 0.25
    assert started.wait(2)
    # An owner callback may already hold the state lock while joining the worker.
    with kvcr._core._state_lock:
        kvcr.close()
    assert seen == [((key,), False, [(QueryStatus.MISS, None)]) for key in (A, B)]
    assert not worker._thread.is_alive()
    kvcr.close()


def test_close_prevents_late_ttl_activation(client):
    kvcr, _, _ = client()
    assert _store(kvcr).success

    def late_deposit(*_):
        with pytest.raises(RuntimeError, match="closed"):
            kvcr.deposit({A: [_mem_descriptor(0)]}, ttl_ms=125)

    # A final resilience callback runs before the core is fully closed.
    kvcr._core._on_resilience_event_callback = late_deposit
    kvcr._core._resilience_errors.append(RuntimeError("shutdown"))
    kvcr.close()
    late_deposit()
    assert kvcr._core.is_quiescent()


def test_close_cancels_worker_waiting_for_state_lock(client):
    kvcr, _, now = client(idle_ttl_ms=250, ttl_sweep_interval_ms=250)
    assert _store(kvcr).success
    events = []
    core = kvcr._core
    core._inventory_sink_callback = events.append
    entered = _observe_sweep(core._idle_worker)
    with core._state_lock:
        now[0] = 0.25
        assert entered.wait(2)
        kvcr.close()
    assert not events and not core._idle_worker._thread.is_alive()


def test_background_reclaims_without_sink_while_progress_is_busy(client, monkeypatch):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    assert _store(kvcr, ttl_ms=125).success
    core = kvcr._core
    block_hash = core._block_record_map[A].block_hash
    busy = threading.Event()
    poll = core._progress._poll

    def always_busy(progress, items):
        events, _ = poll(progress, items)
        busy.set()
        return events, True

    monkeypatch.setattr(core._progress, "_poll", always_busy)
    assert busy.wait(2)
    now[0] = 0.125
    _wait_until(
        lambda: core.resolve_hashes([block_hash]) == ({}, {block_hash: "not_found"})
    )
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
    assert _store(kvcr, B).success


@pytest.mark.parametrize("invalidate_first", [False, True])
def test_guard_drops_retained_disk_mapping_and_hash(client, invalidate_first):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    core = kvcr._core
    retained = {A: _G3Residency(("",), (0,))}
    core.serve_guard(retained, 250)
    record = _recovered_record(g2=[("", 0)])
    record.block_hash = 11
    record.idle = _IdleStamp(0.0, 250, 7)
    core.adopt_recovery_records({A: record})
    events = []
    core._inventory_sink_callback = events.append
    if invalidate_first:
        assert _invalidate(kvcr, [A]) == (A,)
        kvcr.poll_completed()
        assert A in retained and core._idle_ttl.deadline(A) == 0.25
    now[0] = 0.25
    kvcr.poll_completed()
    assert not retained and A not in core._block_record_map
    assert core.resolve_hashes([11]) == ({}, {11: "not_found"})
    assert events == [
        InventoryEvent((A,), tier, True) for tier in (CacheTier.LOCAL_G2, CacheTier.G3)
    ]


def test_recover_mixed_overrides_without_default_then_enable_on_hit(client):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    core = kvcr._core
    core.serve_guard({}, None)
    plain = _recovered_record(g2=[("", 0)])
    timed = _recovered_record(g2=[("", 1)])
    timed.idle = _IdleStamp(0.0, 250, 17)
    core.adopt_recovery_records({A: plain, B: timed})
    assert core._idle_ttl.deadline(A) is None
    now[0] = 0.25
    kvcr.poll_completed()
    assert kvcr.query([A, B]) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
    ]
    assert _store(kvcr, ttl_ms=500).success
    assert plain.idle.generation > 17
    assert plain.idle.deadline == core._idle_ttl.deadline(A) == 0.75


@pytest.mark.parametrize("move", [False, True])
def test_guard_handback_drops_pending_invalidation_but_keeps_deadline(client, move):
    guard, agent, now = client(ttl_sweep_interval_ms=125)
    core = guard._core
    core.serve_guard({}, None)
    record = _recovered_record(g2=[("", 0)])
    record.idle = _IdleStamp(0.0, 250, 7)
    core.adopt_recovery_records({A: record})
    if move:
        # The read succeeds at 125 ms, but handback precedes the MOVE ack.
        now[0] = 0.125
        request = msgspec.msgpack.decode(
            _start_write_message(12, A, target_agent="peer")
        )
        request.update(move=True, g2_only=True, key_layout=[""])
        core.framework_control.incoming.append(msgspec.msgpack.encode(request))
        _poll_until(guard, lambda _: agent.released_xfers)
        assert _decode_notif(agent.xfers[-1][5])["completed_indices"] == [0]
    else:
        assert _result(guard, guard.fetch([A])).release_handle is not None
        assert _invalidate(guard, [A]) == (A,)
    assert guard.query([A]) == [(QueryStatus.MISS, None)]
    # The owner stops before the last claim drains.
    guard.close()
    assert not core._invalidation_handler.has_pending()
    mirror = _RecoveryMirror(("",))
    mirror.adopt(core._block_record_map)
    deadline = 0.375 if move else 0.25
    now[0] = deadline - 0.125
    replacement, _, _ = client(ttl_sweep_interval_ms=125)
    replacement._core.adopt_recovery_records(mirror.take_records())
    assert replacement.query([A]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert replacement._core._idle_ttl.deadline(A) == deadline
    now[0] = deadline
    replacement.poll_completed()
    assert replacement.query([A]) == [(QueryStatus.MISS, None)]


def test_recovered_ttl_order_and_late_installation(client):
    kvcr, _, now = client(ttl_sweep_interval_ms=125)
    core = kvcr._core
    core.serve_guard({}, 1000)
    records = {}
    for key, at, slot in ((A, 1.25, 0), (B, 1.0, 1), (C, 0.5, 0)):
        record = _recovered_record(g2=[("", slot)])
        record.idle = _IdleStamp(at, 1000, slot + 1)
        records[key] = record
    now[0] = 1.5
    core.adopt_recovery_records(records)
    assert C not in records
    assert list(core._idle_ttl._ordered.times) == [B, A]
    now[0] = 2.0
    kvcr.poll_completed()
    assert kvcr.query([A, B, C]) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
        (QueryStatus.MISS, None),
    ]


def test_idle_worker_interrupts_long_wait_for_earlier_restored_deadline():
    index = _IdleTTL(1000, 10000)
    due = threading.Event()
    failures = []
    now = 50.0

    def sweep():
        index.discard(B)
        due.set()

    worker = _IdleSweepWorker(
        index, lambda: now, sweep, failures.append, threading.RLock()
    )
    worker.activate()
    try:
        index.touch(A, now)
        _wait_until(lambda: index.sleep_until == 60.0)
        index.discard(A)
        index.restore(B, _IdleStamp(40.0, 1000, 1))
        assert due.wait(2)
        assert not failures
    finally:
        worker.close()


@pytest.mark.parametrize("default", [None, 1000])
def test_recovery_waits_for_install_and_start_before_sweeping(
    client, monkeypatch, default
):
    from kvcr.runtime.core import _KVCRCore

    start = _KVCRCore.start
    removed = threading.Event()

    def recover_then_start(core):
        now = 0.5
        core._clock = lambda: now
        record = _recovered_record(g2=[("", 0)])
        record.idle = _IdleStamp(0.0, 1000, 1)
        core._inventory_sink_callback = lambda event: (
            removed.set() if event.removed else None
        )
        core.adopt_recovery_records({A: record})
        assert core._idle_worker._thread.ident is None
        now = 1.0
        start(core)
        assert removed.wait(2)

    monkeypatch.setattr(_KVCRCore, "start", recover_then_start)
    kvcr, _, _ = client(idle_ttl_ms=default, ttl_sweep_interval_ms=125)
    assert kvcr.query([A]) == [(QueryStatus.MISS, None)]
