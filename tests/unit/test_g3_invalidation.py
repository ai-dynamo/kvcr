# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from unittest.mock import patch

import pytest
from _kvcr_test_utils import (
    _allow_transfers,
    _has_outstanding_operations,
    _hold_transfers,
    _mem_descriptor,
    _poll_until,
    _record_hint_results,
    _router_hint,
    _start_write_sent,
    _wait_until,
    _write_done_notification,
)
from test_g3 import (
    _deposit,
    _FakeG3Agent,
    _filled_g3,
    _hold_spill_source,
    _hybrid_refs,
    _invalidate_g3,
    _LifecyclePolicy,
    _MoveLocalToG3Policy,
    _multi_pool_g3,
    _poll_result,
    _release_claims,
    _retain_pages,
    _transfer_batches,
)
from test_recovery_journal import journal_and_mapping as journal_and_mapping

from kvcr.hints.results import HintStatus
from kvcr.policy import G3FIFOPolicy
from kvcr.service.recovery_journal import (
    _attach_journal,
    _project_recovery_record,
    _recovery_frames,
    _RecoveryMirror,
)
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    OpEntryStatus,
    PlacementAction,
    QueryStatus,
)

_HYBRID_LAYOUT = ["full", "swa:a", "swa:b"]


def _disk_only_hybrid(tmp_path, **kwargs):
    kvcr, primary, local, (key, other, _) = _multi_pool_g3(tmp_path, **kwargs)
    _invalidate_g3(kvcr, other)
    return kvcr, primary, local, key, other


def test_invalidate_g3_only_reuses_slots_in_removal_callback(tmp_path, monkeypatch):
    kvcr, primary, local, (first, second, third) = _multi_pool_g3(
        tmp_path, disk_units=4, file_count=2
    )
    reports = _record_hint_results(monkeypatch, kvcr)
    deposits = []

    def reuse(event):
        if event == InventoryEvent((first,), CacheTier.G3, True):
            deposits.append(kvcr.deposit({third: _hybrid_refs(2)}))

    kvcr._core._inventory_sink_callback = reuse
    assert not kvcr._core._g3._free_slots
    _invalidate_g3(kvcr, first, BlockKey(b"missing"))
    assert reports[-1].status is HintStatus.COMPLETED
    assert reports[-1].failures == {int.from_bytes(b"missing", "big"): "not_found"}
    assert kvcr.query((first,)) == [(QueryStatus.MISS, None)]
    _invalidate_g3(kvcr, first)
    assert reports[-1].failures == {int.from_bytes(first, "big"): "not_found"}
    (deposit,) = deposits
    assert _poll_result(kvcr, deposit, third).success
    assert kvcr.query((second,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert not kvcr._core._g3._free_slots


@pytest.mark.parametrize("include_g3", [None, True])
def test_invalidate_g3_with_dram_copy(tmp_path, include_g3):
    kvcr, primary, local, key, _ = _disk_only_hybrid(tmp_path)
    handle = kvcr.deposit({key: _hybrid_refs(0)})
    assert _poll_result(kvcr, handle, key).success
    events = []
    kvcr._core._inventory_sink_callback = events.append
    _invalidate_g3(kvcr, key, include_g3=include_g3)
    expected = (
        (QueryStatus.MISS, None)
        if include_g3
        else (QueryStatus.FETCHABLE, CacheTier.G3)
    )
    assert kvcr.query((key,)) == [expected]
    assert events.count(InventoryEvent((key,), CacheTier.LOCAL_G2, True)) == 1
    assert events.count(InventoryEvent((key,), CacheTier.G3, True)) == int(
        bool(include_g3)
    )


@pytest.mark.parametrize("stage", ["writing", "ready", "joined_fill"])
def test_invalidate_g3_reports_protected_deposit(tmp_path, monkeypatch, stage):
    policy = _LifecyclePolicy()
    kvcr, primary, local, key, _ = _disk_only_hybrid(tmp_path, policy=policy)
    reports = _record_hint_results(monkeypatch, kvcr)
    events = []
    kvcr._core._inventory_sink_callback = events.append
    if stage == "joined_fill":
        fetch = kvcr.fetch((key,), expected_layout=_HYBRID_LAYOUT)
    h = kvcr.deposit({key: _hybrid_refs(0)}, no_evict=True)
    if stage != "ready":
        _invalidate_g3(kvcr, key)
    count = 2 if stage == "joined_fill" else 1
    done = dict(_poll_until(kvcr, lambda results: len(results) == count))
    if stage == "joined_fill":
        _release_claims(kvcr, done[fetch][key].release_handle)
    if stage == "ready":
        _invalidate_g3(kvcr, key)
    assert InventoryEvent((key,), CacheTier.LOCAL_G2, False) in events
    assert reports[-1].status is HintStatus.FAILED
    assert reports[-1].failures == {int.from_bytes(key, "big"): "protected"}
    assert not kvcr._core._g3.is_ready(key)
    assert kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    _release_claims(kvcr, done[h][key].release_handle)
    _invalidate_g3(kvcr, key)
    assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
    # Only an unclaimed disk copy removed before the write completes leaves
    # a gap with no ready residency. A joined fill keeps its disk claim.
    cycles = 2 if stage == "writing" else 1
    assert policy.events_for(key) == ["ingest", "remove"] * cycles


@pytest.mark.parametrize("when", ["joining", "retained"])
def test_widen_invalidation_preserves_joined_deposit(
    tmp_path, monkeypatch, request, when
):
    kvcr, primary, local, key, _ = _disk_only_hybrid(tmp_path)
    journal, _ = request.getfixturevalue("journal_and_mapping")
    core = kvcr._core
    _attach_journal(core._local_dram._pools, journal, core._g3)
    reports = _record_hint_results(monkeypatch, kvcr)

    def withdraw(event):
        if event == InventoryEvent((key,), CacheTier.LOCAL_G2, False):
            # The duplicate deposit has joined the fill but has no claim yet.
            _invalidate_g3(kvcr, key, include_g3=False)
            if when == "joining":
                _invalidate_g3(kvcr, key)

    core._inventory_sink_callback = withdraw
    fetch = kvcr.fetch((key,), expected_layout=_HYBRID_LAYOUT)
    deposit = kvcr.deposit({key: _hybrid_refs(0)}, no_evict=True)
    done = dict(_poll_until(kvcr, lambda rows: len(rows) == 2))
    reader = done[fetch][key].release_handle
    retained = done[deposit][key].release_handle
    assert reader is not None and retained is not None
    if when == "retained":
        _invalidate_g3(kvcr, key)
    first, widened = reports
    assert first.status is HintStatus.COMPLETED
    assert widened.failures == {int.from_bytes(key, "big"): "protected"}
    _release_claims(kvcr, reader)
    assert kvcr.query([key]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert not core._g3.is_ready(key)

    mirror = _RecoveryMirror(("full", "swa"))
    while (frame := journal.read_next()) is not None:
        mirror.apply(*frame)
    saved = mirror.take_records()[key]
    assert saved.local_dram is not None and saved.g3 is None
    _release_claims(kvcr, retained)


@pytest.mark.parametrize(
    "pieces",
    ["whole", "last", "partial", "queued_partial", "queued_whole", "queued_share"],
)
def test_invalidate_g3_during_deposit(tmp_path, pieces):
    share = [*_HYBRID_LAYOUT, "!peer:c"] if pieces == "queued_share" else None
    kvcr, primary, local, (key, second, _) = _multi_pool_g3(
        tmp_path, expected_layout=share
    )
    if not pieces.startswith("queued"):
        _invalidate_g3(kvcr, second)

    def write(refs):
        return kvcr.deposit({key: refs}, expected_layout=share or _HYBRID_LAYOUT)

    refs = _hybrid_refs(0)
    if pieces == "last":
        handle = write(refs[:1])
        assert _poll_result(kvcr, handle, key).success
        refs = refs[1:]
    partial = pieces.endswith("partial")
    h = write(refs[:1] if partial else refs)
    _invalidate_g3(kvcr, key)
    assert _poll_result(kvcr, h, key).success
    assert not kvcr._core._g3.is_ready(key)
    if partial:
        assert kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        # Do not block the producer of pieces that haven't been submitted.
        h = write(refs[1:])
        assert _poll_result(kvcr, h, key).success
        probe = kvcr.probe((key,))
        assert _poll_result(kvcr, probe, key).success
    else:
        assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]


def _split_g3_victims(tmp_path, agent, pieces):
    kvcr, primary, local, (a, b, c) = _multi_pool_g3(
        tmp_path, agent=agent, policy=G3FIFOPolicy(), deposits=0
    )
    for key, refs in (
        (a, _hybrid_refs(0)[:pieces]),
        (b, _hybrid_refs(1)[:2]),
        (c, _hybrid_refs(1)[2:]),
    ):
        h = kvcr.deposit({key: refs})
        assert _poll_result(kvcr, h, key).success
    assert kvcr.query([a]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    return kvcr, primary, local, (a, b, c)


def test_invalidate_g3_waits_for_queued_piece(tmp_path, monkeypatch):
    agent = _FakeG3Agent()
    kvcr, primary, local, (a, b, _) = _split_g3_victims(tmp_path, agent, 2)
    reports = _record_hint_results(monkeypatch, kvcr)
    events = []
    kvcr._core._inventory_sink_callback = events.append
    layout = ["full", "swa:a"]
    with patch.object(agent, "state", "PROC"):
        count = len(agent.transfers)
        read = kvcr.deliver({a: _hybrid_refs(2)[:2]})
        _wait_until(lambda: len(agent.transfers) == count + 1)
        kvcr.deposit({a: _hybrid_refs(0)[:1]}, expected_layout=layout)
        # A different key must spill C before the second piece can run.
        kvcr.deposit({BlockKey(b"other"): _hybrid_refs(2)[2:]})
        kvcr.deposit({a: _hybrid_refs(0)[1:2]}, expected_layout=layout)
        _wait_until(lambda: len(agent.transfers) == count + 2)
        _invalidate_g3(kvcr, a)
        assert reports[-1].status is HintStatus.COMPLETED and not reports[-1].failures
        # Drain the old disk reader after B frees room for A's first writer.
        ready = {agent.transfers[-1]}
        with _allow_transfers(agent, ready):
            assert not _poll_until(kvcr, lambda _: kvcr._core._g3.is_ready(b))
            ready.add(agent.transfers[count])
            assert _poll_result(kvcr, read, a).success
    done = _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr))
    assert len(done) == 3 and all(
        r.success for _, entries in done for r in entries.values()
    )
    assert kvcr.query([a]) == [(QueryStatus.MISS, None)]
    assert InventoryEvent((a,), CacheTier.LOCAL_G2, False) not in events


def test_invalidate_g3_cancels_queued_fetch_before_reader_releases(tmp_path):
    kvcr, primary, local, (a, _, c, *_) = _filled_g3(tmp_path, 2)
    kvcr._core._clock = lambda: 10.0
    waiting = kvcr.fetch([a])
    claim = _hold_spill_source(kvcr, c).release_handle

    # C still owns its slot. A no longer needs it or blocks a new deposit.
    _invalidate_g3(kvcr, a)
    assert dict(kvcr.poll_completed())[waiting][a].status is OpEntryStatus.FAILED
    assert _deposit(kvcr, a, 0).success
    _release_claims(kvcr, claim)
    assert not _has_outstanding_operations(kvcr)


def test_invalidate_g3_cancels_second_spill(tmp_path):
    agent = _FakeG3Agent()
    kvcr, primary, local, (a, _, c) = _split_g3_victims(tmp_path, agent, 3)
    with patch.object(agent, "state", "PROC"):
        count = len(agent.transfers)
        fetch = kvcr.fetch([a], expected_layout=_HYBRID_LAYOUT)
        _wait_until(lambda: len(agent.transfers) == count + 1)
        _invalidate_g3(kvcr, a)
        assert not dict(kvcr.poll_completed())[fetch][a].success
        # Only the already submitted spill remains. Its slot cannot be reused.
        assert _has_outstanding_operations(kvcr)
        assert not kvcr._core._local_dram._capacity_waiters
    assert not _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr))
    assert len(agent.transfers) == count + 1
    assert kvcr.query([c]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]


@pytest.mark.parametrize("failure", ["last", "last_with_reader", "deposit", "fetch"])
def test_invalidate_g3_retries_failed_fill(tmp_path, failure):
    agent = _FakeG3Agent()
    kvcr, primary, local, key, _ = _disk_only_hybrid(tmp_path, agent=agent)
    refs = _hybrid_refs(0)
    read = None
    if failure.startswith("last"):
        first = kvcr.deposit({key: refs[:1]}, expected_layout=_HYBRID_LAYOUT)
        assert _poll_result(kvcr, first, key).success
        refs = refs[1:]
        if failure == "last_with_reader":
            read = kvcr.deliver({key: _hybrid_refs(2)})
            assert not kvcr.poll_completed()
    with patch.object(agent, "initialize_xfer", side_effect=RuntimeError("failed")):
        fill = (
            kvcr.fetch([key], expected_layout=_HYBRID_LAYOUT)
            if failure == "fetch"
            else kvcr.deposit({key: refs}, expected_layout=_HYBRID_LAYOUT)
        )
        if failure in ("deposit", "fetch"):
            read = kvcr.deliver({key: _hybrid_refs(2)})
        _invalidate_g3(kvcr, key)
        assert not _poll_result(kvcr, fill, key).success
    assert not kvcr._core._g3.is_ready(key)
    retry = kvcr.deposit({key: refs}, expected_layout=_HYBRID_LAYOUT)
    count = 2 if read is not None else 1
    completed = dict(_poll_until(kvcr, lambda rows: len(rows) == count))
    assert completed[retry][key].success
    if read is not None:
        assert completed[read][key].success
        page = os.sysconf("SC_PAGE_SIZE")
        for buf in primary.values():
            assert buf.raw[4 * page :] == buf.raw[: 2 * page]
    probe = kvcr.probe((key,))
    assert _poll_result(kvcr, probe, key).success
    assert not _has_outstanding_operations(kvcr)


def test_invalidate_g3_waits_for_last_reader(tmp_path):
    agent = _FakeG3Agent()
    kvcr, primary, local, (key, _, _) = _multi_pool_g3(
        tmp_path, agent=agent, disk_units=4
    )
    events = []
    kvcr._core._inventory_sink_callback = events.append
    disk = kvcr._core._g3
    with patch.object(agent, "state", "PROC"):
        count = len(agent.transfers)
        reads = [
            kvcr.deliver({key: [_mem_descriptor(i, label)]})
            for i, label in [(4, "swa:a"), (5, "swa:b")]
        ]
        _wait_until(lambda: len(agent.transfers) == count + 2)
        _invalidate_g3(kvcr, key)
        assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
        rejected = [
            kvcr.probe((key,)),
            kvcr.fetch((key,), expected_layout=_HYBRID_LAYOUT),
            kvcr.deliver({key: _hybrid_refs(2)}),
        ]
        results = dict(_poll_until(kvcr, lambda done: len(done) == len(rejected)))
        assert all(not results[h][key].success for h in rejected)
        # Without a preceding query the peer must still be reachable.
        with patch.object(kvcr._core._policy, "on_align_sequence") as align:
            kvcr.align_sequence([key])
            align.assert_not_called()
        hint = _router_hint("tcp://source:1", [int.from_bytes(key, "big")])
        kvcr.submit_hint(hint, request_id="peer")
        peer = kvcr.deliver({key: _hybrid_refs(1)}, request_id="peer")
        write = _start_write_sent(kvcr._core.framework_control)
        agent.notifs["source"] = [_write_done_notification(write["op_handle"])]
        assert _poll_result(kvcr, peer, key).success
        assert len(agent.transfers) == count + 2
        with _allow_transfers(agent, {agent.transfers[-1]}):
            [(finished, result)] = _poll_until(kvcr, bool)
        assert result[key].success
        reads.remove(finished)
        assert not disk._free_slots and not events
    assert _poll_result(kvcr, reads[0], key).success
    page = os.sysconf("SC_PAGE_SIZE")
    assert primary["swa"].raw[4 * page :] == b"a" * page + b"b" * page
    assert events == [InventoryEvent((key,), CacheTier.G3, True)]
    assert sorted(disk._free_slots) == list(range(4))
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize("extra_read", [False, True])
def test_invalidate_g3_poll_does_not_nest_removals(tmp_path, extra_read):
    kvcr, primary, local, (a, b, c, _, e, *_) = _filled_g3(tmp_path, 2, g3_slot_count=3)
    assert _deposit(kvcr, e, 4).success  # Spill C for an independent disk read.
    wait_for = _transfer_batches(kvcr)
    reads = {
        kvcr.deliver({k: [_mem_descriptor(i)]}): k for i, k in enumerate((a, b), 5)
    }
    _invalidate_g3(kvcr, a, b)
    wait_for(2)
    events, nested = [], []

    def on_remove(event):
        events.append(event)
        if extra_read and len(events) == 1:
            reads[kvcr.deliver({c: [_mem_descriptor(7)]})] = c
            wait_for(1)
        nested.extend(kvcr.poll_completed())
        events.append(event)

    with patch.object(kvcr._core, "_inventory_sink_callback", on_remove):
        outer = kvcr.poll_completed()
    # Each callback must return before the next one in the same batch starts.
    assert len(events) == 4 and events[::2] == events[1::2]
    assert set(events[::2]) == {
        InventoryEvent((k,), CacheTier.G3, True) for k in (a, b)
    }
    if extra_read:
        assert any(c in row for _, row in nested)
    done = dict(nested + outer)
    assert len(nested) + len(outer) == len(reads)
    assert all(done[h][k].success for h, k in reads.items())
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize("operation", ["fill", "deliver", "local_deliver"])
def test_invalidate_g3_drain_preserves_timeout_order(tmp_path, operation):
    agent = _FakeG3Agent()
    kvcr, primary, local, (a, b, c, d, *_) = _filled_g3(tmp_path, 2, agent=agent)
    core = kvcr._core
    wait_for = _transfer_batches(kvcr)
    _invalidate_g3(kvcr, d, include_g3=False)
    progress = core._progress
    # A completes before the other transfer times out. Deliveries also
    # report uncertain and quiesced, whether they read from disk or DRAM.
    deliver = operation != "fill"
    key = c if operation == "local_deliver" else b
    first_batch, total = (3, 5) if deliver else (2, 3)
    count = len(agent.transfers)
    with patch.object(agent, "state", "PROC"):
        waiter = (
            kvcr.deliver({key: [_mem_descriptor(5)]}) if deliver else kvcr.fetch([key])
        )
        _wait_until(lambda: len(agent.transfers) == count + 1)
        held = agent.transfers[-1:]
        read = kvcr.deliver({a: [_mem_descriptor(6)]})
        _wait_until(lambda: len(agent.transfers) == count + 2)
        _invalidate_g3(kvcr, a)
        with _hold_transfers(agent, held):
            wait_for(1)
            wait_for(first_batch, abandon=True)
    wait_for(total)

    # A's removal callback takes the terminal report while its timeout is
    # still in the outer batch. Both operations must complete exactly once.
    nested, errors = [], []

    def drain(event):
        if event == InventoryEvent((a,), CacheTier.G3, True):
            nested.append(kvcr.poll_completed())

    with (
        patch.object(progress, "_batch_size", first_batch),
        patch.object(core, "_inventory_sink_callback", drain),
        patch.object(core, "_on_resilience_event_callback", errors.append),
    ):
        outer = kvcr.poll_completed()
    [inner] = nested
    rows = inner + outer
    assert len(rows) == 2
    assert dict(rows)[read][a].success and not dict(rows)[waiter][key].success
    assert [error.state for error in errors] == (
        ["uncertain", "quiesced"] if deliver else []
    )
    record = core._block_record_map[key]
    source = record.local_dram if key == c else record.g3
    assert source.claim_count == 0
    assert not _has_outstanding_operations(kvcr)


def test_g3_fill_nested_deposit_preserves_local_deliveries(tmp_path):
    agent = _FakeG3Agent()
    kvcr, primary, local, (a, _, c, d, e, f, _) = _filled_g3(tmp_path, 3, agent=agent)
    core = kvcr._core
    wait_for = _transfer_batches(kvcr)
    _invalidate_g3(kvcr, d, e, include_g3=None)
    fetch = kvcr.fetch([a])
    wait_for(1)
    put = kvcr.deposit({f: [_mem_descriptor(5)]})
    wait_for(2)
    nested, tail, errors = [], [], []

    def on_store(event):
        if event == InventoryEvent((a,), CacheTier.LOCAL_G2, False):
            # Queue C's timeout and a successful delivery behind F's deposit.
            wait_for(2, abandon=True)
            with _hold_transfers(agent, held):
                tail.append(kvcr.deliver({c: [_mem_descriptor(7)]}))
                wait_for(3)
        elif event == InventoryEvent((f,), CacheTier.LOCAL_G2, False):
            # The late terminal report must not overtake C's timeout.
            agent.state = "DONE"
            wait_for(2)
        else:
            return
        nested.append(kvcr.poll_completed())

    core._inventory_sink_callback = on_store
    core._on_resilience_event_callback = errors.append
    count = len(agent.transfers)
    with patch.object(agent, "state", "PROC"):
        slow = kvcr.deliver({c: [_mem_descriptor(6)]})
        _wait_until(lambda: len(agent.transfers) == count + 1)
        held = agent.transfers[-1:]
        outer = kvcr.poll_completed()
    inner, middle = nested
    rows = inner + middle + outer
    assert len(rows) == 4
    done = dict(rows)
    assert done[fetch][a].success and done[put][f].success
    assert not done[slow][c].success
    [last] = tail
    assert done[last][c].success
    page = os.sysconf("SC_PAGE_SIZE")
    assert primary.raw[7 * page : 8 * page] == c * page
    assert [error.state for error in errors] == ["uncertain", "quiesced"]
    assert core._block_record_map[c].local_dram.claim_count == 0
    _release_claims(kvcr, done[fetch][a].release_handle)
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize("tier", [CacheTier.G3, CacheTier.LOCAL_G2])
def test_g3_fill_nested_notification_failure(tmp_path, tier):
    agent = _FakeG3Agent()
    kvcr, primary, local, (a, b, c, d, *_) = _filled_g3(tmp_path, 2, agent=agent)
    core = kvcr._core
    wait_for = _transfer_batches(kvcr)
    _invalidate_g3(kvcr, d, include_g3=None)
    fetch = kvcr.fetch([a])
    wait_for(1)
    key, targets = (b, (5,)) if tier is CacheTier.G3 else (c, (5, 6))
    notices = {i: [] for i in targets}
    caught, rows = [], []

    def notify(error):
        notices[error.destination_regions[0].element_index].append(error.state)
        if not caught:
            raise ValueError("framework callback failed")

    def on_store(event):
        if event == InventoryEvent((a,), CacheTier.LOCAL_G2, False):
            wait_for(2 * len(targets), abandon=True)
            try:
                kvcr.poll_completed()
            except ValueError as exc:
                caught.append(str(exc))

    core._inventory_sink_callback = on_store
    core._on_resilience_event_callback = notify
    count = len(agent.transfers)
    with patch.object(agent, "state", "PROC"):
        slow = {kvcr.deliver({key: [_mem_descriptor(i)]}): i for i in targets}
        _wait_until(lambda: len(agent.transfers) == count + len(slow))
        # Check each return before a later poll can notify the second target.
        for _ in range(2):
            batch = kvcr.poll_completed()
            for handle, _ in batch:
                if handle in slow:
                    assert notices[slow[handle]] == ["uncertain"]
            rows.extend(batch)
        assert caught == ["framework callback failed"]
        assert len(rows) == 1 + len(slow)
        done = dict(rows)
        assert done[fetch][a].success
        assert all(not done[h][key].success for h in slow)
        record = core._block_record_map[key]
        source = record.g3 if tier is CacheTier.G3 else record.local_dram
        assert source.claim_count == len(slow)
    wait_for(2 * len(slow))
    assert not kvcr.poll_completed()
    assert all(states == ["uncertain", "quiesced"] for states in notices.values())
    assert source.claim_count == 0
    _release_claims(kvcr, done[fetch][a].release_handle)
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize(
    "withdraw",
    ["only_slot", "first", "second", "timeout", "spill_timeout", "batch_timeout"],
)
def test_invalidate_g3_during_fetch_reservation(tmp_path, monkeypatch, withdraw):
    """Reserving the last slot calls the sink before the native read starts."""
    page = os.sysconf("SC_PAGE_SIZE")
    policy = _LifecyclePolicy()
    agent = _FakeG3Agent()
    slots = 1 if withdraw == "only_slot" else 2
    kvcr, primary, local, (a, b, c, d, e, f, _) = _filled_g3(
        tmp_path, slots, policy, agent=agent
    )
    policy.move = withdraw == "spill_timeout"
    timeout = withdraw.endswith("timeout")
    batch = withdraw not in ("timeout", "spill_timeout")
    evicted = c
    if batch and slots == 2:
        _invalidate_g3(kvcr, c)
        evicted = d
    victim = b if withdraw in ("second", "batch_timeout") else a
    reports = _record_hint_results(monkeypatch, kvcr)
    nested = []
    now = 10.0
    kvcr._core._clock = lambda: now

    trigger = (
        InventoryEvent((b,), CacheTier.G3, True)
        if policy.move
        else InventoryEvent((evicted,), CacheTier.LOCAL_G2, True)
    )

    def observe(event):
        nonlocal now
        if event == trigger:
            if policy.move:
                _invalidate_g3(kvcr, victim, d)
            else:
                _invalidate_g3(kvcr, victim)
            if timeout:
                now += kvcr.config.operation_timeout_ms / 1000 + 1
                nested.extend(kvcr.poll_completed())

    kvcr._core._inventory_sink_callback = observe
    with patch.object(agent, "state", "PROC"):
        handle = kvcr.fetch([a, b] if batch else [a])
        kvcr._core._inventory_sink_callback = None
        if batch and timeout:
            # A's prepared writer has a separate claim. B timed out before I/O.
            record = kvcr._core._block_record_map.get(b)
            assert record is None or record.local_dram is None
        elif batch:
            # The failed reservation must not look like a live writer while
            # the sibling read runs, even if both keys need the same slot.
            retry = kvcr.fetch([victim])
            [(completed, entries)] = kvcr.poll_completed()
            assert completed == retry and not entries[victim].success
            assert kvcr.query([victim]) == [(QueryStatus.MISS, None)]
    [(done, result)] = nested if not batch else _poll_until(kvcr, bool)
    assert done == handle
    assert len(reports) == 1 and not reports[0].failures
    assert not result[victim].success
    assert kvcr.query([victim]) == [(QueryStatus.MISS, None)]
    if timeout:
        assert result[victim].status is OpEntryStatus.TIMEOUT
    else:
        other = b if victim == a else a
        assert result[other].success
        slot = result[other].descriptors[0].element_index
        assert local.raw[slot * page : (slot + 1) * page] == bytes(other) * page
        _release_claims(kvcr, result[other].release_handle)
    if policy.move:
        assert not _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr))
        _retain_pages(kvcr, e, f)
    assert policy.events_for(victim) == ["ingest", "remove"]
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize("case", ["writing", "dram_withdrawn", "failed"])
def test_invalidate_g3_during_spill(tmp_path, case, monkeypatch):
    agent = _FakeG3Agent()
    kvcr, primary, local, (first, second, _) = _multi_pool_g3(
        tmp_path, agent=agent, deposits=1, disk_units=4
    )
    events = []
    kvcr._core._inventory_sink_callback = events.append
    disk = kvcr._core._g3
    reports = _record_hint_results(monkeypatch, kvcr)
    agent._fail_file_writes = case == "failed"
    with patch.object(agent, "state", "PROC"):
        deposit = kvcr.deposit({second: _hybrid_refs(1)})
        _wait_until(lambda: len(agent.transfers) == 2)
        if case == "dram_withdrawn":
            _invalidate_g3(kvcr, first, include_g3=False)
        _invalidate_g3(kvcr, first)
        assert reports[-1].status is HintStatus.COMPLETED and not reports[-1].failures
        assert kvcr.query((first,)) == [(QueryStatus.MISS, None)]
        assert not disk._free_slots and not events
    assert _poll_result(kvcr, deposit, second).success
    assert kvcr.query((first,)) == [(QueryStatus.MISS, None)]
    expected = (
        [] if case == "failed" else [InventoryEvent((first,), CacheTier.G3, True)]
    )
    assert [e for e in events if e.tier is CacheTier.G3] == expected
    assert sorted(disk._free_slots) == list(range(4))
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize("callback", ["pressure", "removal", "reader"])
def test_invalidate_g3_from_spill_callback(tmp_path, callback):
    agent, policy = _FakeG3Agent(), _MoveLocalToG3Policy()
    kvcr, primary, local, (a, b, c) = _multi_pool_g3(
        tmp_path,
        agent=agent,
        policy=policy,
        disk_units=4,
        deposits=0,
        capacity_low_watermark_percent=100,
    )
    # Spilling C would have to evict both A and B.
    for key, refs in (
        (a, _hybrid_refs(0)[:1]),
        (b, _hybrid_refs(0)[1:]),
        (c, _hybrid_refs(1)),
    ):
        handle = kvcr.deposit({key: refs})
        assert _poll_result(kvcr, handle, key).success
    reads = []

    def observe(event):
        if event == InventoryEvent((a,), CacheTier.G3, True):
            if callback == "reader":
                reads.append(kvcr.fetch([c], expected_layout=_HYBRID_LAYOUT))
            _invalidate_g3(kvcr, c)

    if callback == "pressure":
        kvcr._core._capacity_needed_callback = lambda _: _invalidate_g3(kvcr, c)
    else:
        kvcr._core._inventory_sink_callback = observe
    count = len(agent.transfers)
    d = BlockKey(b"key-3")
    deposit = kvcr.deposit({d: _hybrid_refs(2)})
    if callback == "reader":
        [read] = reads
        result = _poll_result(kvcr, read, c)
        assert result.success
        _release_claims(kvcr, result.release_handle)
    assert _poll_result(kvcr, deposit, d).success
    assert len(agent.transfers) == count + 1  # Only D's deposit.
    assert not policy.failures
    backed = (QueryStatus.FETCHABLE, CacheTier.G3)
    miss = (QueryStatus.MISS, None)
    assert kvcr.query([a, b, c]) == [
        backed if callback == "pressure" else miss,
        backed,
        miss,
    ]
    assert len(kvcr._core._g3._free_slots) == (0 if callback == "pressure" else 2)
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize("action", ["pressure", "invalidate", "close"])
def test_invalidate_g3_redeposit_while_read_drains(tmp_path, action):
    class DropIfBacked(G3FIFOPolicy):
        def decide_eviction(self, meta, source):
            if source is CacheTier.LOCAL_G2 and CacheTier.G3 in meta.resident_tiers:
                return PlacementAction.DROP, None
            return super().decide_eviction(meta, source)

    agent = _FakeG3Agent()
    kvcr, primary, local, key, other = _disk_only_hybrid(
        tmp_path, agent=agent, policy=DropIfBacked()
    )
    projections = _observe_recovery(kvcr)
    with patch.object(agent, "state", "PROC"):
        read = kvcr.deliver({key: _hybrid_refs(2)})
        _wait_until(lambda: len(agent.transfers) == 4)
        held = agent.transfers[-1:]
        if action != "close":
            _invalidate_g3(kvcr, key)
        with _hold_transfers(agent, held):
            h = kvcr.deposit({key: _hybrid_refs(0)})
            assert _poll_result(kvcr, h, key).success
            assert projections[-1].g2
            if action == "pressure":
                # No spill can free the only slot while the old reader holds A.
                pressure = kvcr.deposit({other: _hybrid_refs(1)})
                result = _poll_result(kvcr, pressure, other)
                assert result.status is OpEntryStatus.FAILED
            else:
                _invalidate_g3(kvcr, key)
                assert projections[-1].g2 is None
    if action == "close":
        kvcr.close()
        assert projections[-1].g2 is None
        assert not list(_recovery_frames(kvcr._core._block_record_map))
        return
    done = dict(_poll_until(kvcr, lambda done: read in dict(done)))
    assert done[read][key].success
    expected = (
        (QueryStatus.HIT, CacheTier.LOCAL_G2)
        if action == "pressure"
        else (QueryStatus.MISS, None)
    )
    assert kvcr.query([key]) == [expected]


@pytest.mark.parametrize(
    "case",
    ["deposit", "no_evict", "fetch", "capacity_callback", "invalidate_in_callback"],
)
def test_invalidate_g3_last_reader_unblocks_waiter(tmp_path, case):
    agent = _FakeG3Agent()
    kvcr, primary, local, (a, b, c, d, e, *_) = _filled_g3(
        tmp_path, 2, agent=agent, g3_slot_count=3
    )
    core = kvcr._core
    core._clock = lambda: 10.0
    target = b if case == "fetch" else e
    page = os.sysconf("SC_PAGE_SIZE")
    with patch.object(agent, "state", "PROC"):
        count = len(agent.transfers)
        reads = [kvcr.deliver({a: [_mem_descriptor(i)]}) for i in (5, 6)]
        _wait_until(lambda: len(agent.transfers) == count + 2)
        held = agent.transfers[count:]
        _invalidate_g3(kvcr, a)
        with _hold_transfers(agent, held):
            # C spills but its reader keeps the slot. Give D's slot to fresh A.
            put = kvcr.deposit({a: [_mem_descriptor(7)]})
            reader = _hold_spill_source(kvcr, c)
            claim = reader.release_handle
            start = reader.descriptors[0].element_index * page
            _invalidate_g3(kvcr, d, include_g3=False)
            assert _poll_result(kvcr, put, a).success

            waiting = (
                kvcr.fetch([b])
                if case == "fetch"
                else kvcr.deposit(
                    {e: [_mem_descriptor(4)]}, no_evict=case == "no_evict"
                )
            )
            held.pop()
            [(done, entries)] = _poll_until(kvcr, bool)
            assert entries[a].success
            reads.remove(done)
            assert len(core._local_dram._capacity_waiters) == 1

    # The final read can finish inside a capacity retry that already tried E.
    results = {}
    if case in ("capacity_callback", "invalidate_in_callback"):
        _wait_until(core._progress.has_poll_work)
        seen = []

        def poll_from_pressure(_):
            seen.append(core._local_dram._resuming_capacity_waiters)
            if case == "invalidate_in_callback":
                # G2 removal frees E's slot during this poll.
                _invalidate_g3(kvcr, a)
            results.update(kvcr.poll_completed())

        with (
            patch.dict(core._capacity_low_watermarks, {"": 2}),
            patch.object(core, "_capacity_needed_callback", poll_from_pressure),
        ):
            kvcr.align_sequence([a])
        assert seen == [True] and reads[0] in results
    results.update(_poll_until(kvcr, lambda rows: len(rows) + len(results) == 2))
    result = results[waiting][target]
    assert results[reads[0]][a].success and result.success
    assert primary.raw[5 * page : 7 * page] == a * (2 * page)
    assert local.raw[start : start + page] == c * page
    assert target * page in local.raw
    expected = (
        (QueryStatus.MISS, None)
        if case == "invalidate_in_callback"
        else (QueryStatus.FETCHABLE, CacheTier.G3)
    )
    assert kvcr.query([a]) == [expected]
    if case in ("no_evict", "fetch"):
        _release_claims(kvcr, result.release_handle)
    _release_claims(kvcr, claim)

    if case != "invalidate_in_callback":
        fetch = kvcr.fetch([a])
        restored = _poll_result(kvcr, fetch, a)
        assert restored.success and a * page in local.raw
        _release_claims(kvcr, restored.release_handle)
    assert not _has_outstanding_operations(kvcr)


@pytest.mark.parametrize("withdraw_source", [False, True])
def test_g3_fetch_registers_waiter_before_pressure_callback(tmp_path, withdraw_source):
    kvcr, primary, local, (a, b, c, d, e, f, _) = _filled_g3(
        tmp_path, 3, g3_slot_count=3
    )
    assert _deposit(kvcr, f, 5).success
    core = kvcr._core
    core._clock = lambda: 0.0
    held, early = [], []

    def observe(event):
        if event == InventoryEvent((b,), CacheTier.G3, True):
            # Spilling D for A evicts B. Pin E to cross the low watermark.
            held.append(kvcr.fetch([e]))
            if withdraw_source:
                _invalidate_g3(kvcr, a)
        elif event == InventoryEvent((c,), CacheTier.G3, True):
            early.extend(kvcr.poll_completed())

    def pressure(_):
        # C's removal callback consumes D's completion before fetch(A) returns.
        _wait_until(core._progress.has_poll_work)
        _invalidate_g3(kvcr, c)

    with (
        patch.object(core, "_inventory_sink_callback", observe),
        patch.dict(core._capacity_low_watermarks, {"": 2}),
        patch.object(core, "_capacity_needed_callback", pressure),
    ):
        fetch = kvcr.fetch([a])
    assert early and core._g3.is_ready(d)
    assert kvcr.query([c]) == [(QueryStatus.MISS, None)]
    rows = early + _poll_until(kvcr, lambda _: not _has_outstanding_operations(kvcr))
    assert len(rows) == 2
    assert not core._local_dram._capacity_waiters
    done = dict(rows)
    [reader] = held
    assert done[reader][e].success
    claims = [done[reader][e].release_handle]
    result = done[fetch][a]
    if withdraw_source:
        assert result.status is OpEntryStatus.FAILED
        assert kvcr.query([a]) == [(QueryStatus.MISS, None)]
    else:
        assert result.success
        page = os.sysconf("SC_PAGE_SIZE")
        start = result.descriptors[0].element_index * page
        assert local.raw[start : start + page] == a * page
        claims.append(result.release_handle)
    _release_claims(kvcr, *claims)


def test_invalidate_g3_batch_removal_unblocks_deposit(tmp_path):
    kvcr, primary, local, (a, b, c, d, e, *_) = _filled_g3(tmp_path, 2, g3_slot_count=3)
    core = kvcr._core
    core._clock = lambda: 10.0
    put = kvcr.deposit({a: [_mem_descriptor(7)]}, no_evict=True)
    reader = _hold_spill_source(kvcr, c).release_handle
    _invalidate_g3(kvcr, d, include_g3=False)
    protected = _poll_result(kvcr, put, a)
    assert protected.success

    # B's callback makes A evictable while A's old disk slots are still held.
    writes = []

    def on_remove(event):
        if event == InventoryEvent((b,), CacheTier.G3, True):
            _release_claims(kvcr, protected.release_handle)
            writes.append(kvcr.deposit({e: [_mem_descriptor(4)]}))

    with patch.object(core, "_inventory_sink_callback", on_remove):
        # Fix the removal order independently of hint hash iteration.
        core._invalidation_handler.submit([b, a], include_g3=True)
    [write] = writes
    assert _poll_result(kvcr, write, e).success
    assert kvcr.query([a]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    _release_claims(kvcr, reader)
    assert not _has_outstanding_operations(kvcr)


def _observe_recovery(kvcr):
    projections = []

    def observe(k, record):
        projections.append(_project_recovery_record(record))

    kvcr._core._g3.observe_residency(observe)
    kvcr._core._local_dram._pools.observe_residency(observe)
    return projections


def test_invalidate_g3_fill_keeps_claim_without_republishing(tmp_path):
    kvcr, primary, local, key, _ = _disk_only_hybrid(tmp_path)
    projections = _observe_recovery(kvcr)
    events = []
    kvcr._core._inventory_sink_callback = events.append
    h = kvcr.fetch((key,), expected_layout=_HYBRID_LAYOUT)
    _invalidate_g3(kvcr, key)
    assert projections and not events
    result = _poll_result(kvcr, h, key)
    assert result.success and result.release_handle is not None
    assert local["full"].raw == primary["full"].raw[: len(local["full"])]
    assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
    assert all(p.g2 is None and p.g3 is None for p in projections)
    assert events == [InventoryEvent((key,), CacheTier.G3, True)]
    _release_claims(kvcr, result.release_handle)
    assert events[-1] == InventoryEvent((key,), CacheTier.LOCAL_G2, True)
    assert not _has_outstanding_operations(kvcr)
