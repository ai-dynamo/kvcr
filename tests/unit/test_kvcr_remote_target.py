# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""KVCR remote framework-DRAM target-side tests."""

import ctypes
import hashlib
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    FakeTelemetryStats,
    _block_op_ids,
    _buffer_region,
    _ConstantHashAdapter,
    _decode_control_message,
    _decode_notif,
    _has_outstanding_operations,
    _invalidate,
    _key_history,
    _mem_descriptor,
    _new_kvcr,
    _op_entries,
    _poll_until,
    _RecordingFIFOPolicy,
    _router_hint,
    _start_write_sent,
    _wait_until,
    _write_done_notification,
)

from kvcr import (
    DURATION_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    UNSERVED_BLOCKS_METRIC,
)
from kvcr.backends.dangling_ops import _DanglingOps
from kvcr.backends.remote_fw_dram import _RemoteFWDram, _TargetPullState
from kvcr.backends.remote_ops import (
    _known_reason,
    _LayoutProbe,
    _LayoutProbeAck,
    _write_done_notif,
    _WriteProbeAck,
)
from kvcr.config import KVCRConfig, LocalDramOptions, RemoteFWDramOptions
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    OpEntryResult,
    OpEntryStatus,
    PlacementAction,
    QueryStatus,
    Reason,
)


def _make_block_key(block_hash: bytes, group_idx: int) -> BlockKey:
    return BlockKey(block_hash + group_idx.to_bytes(4, "big", signed=False))


def _layout_probe_ack_message(
    handle: int,
    sender: str,
    present: tuple[BlockKey, ...] = (),
    *,
    incarnation: str | None = None,
) -> bytes:
    return msgspec.msgpack.encode(
        _LayoutProbeAck(
            sender_control_endpoint=sender,
            sender_incarnation=incarnation,
            op_handle=handle,
            present_keys=present,
        )
    )


class _CopyingWriteAgent(FakeNixlAgent):
    def transfer(self, handle):
        self.transfers.append(handle)
        _, sources, _, destinations, _, _ = self.xfers[handle - 1]
        for (src, src_size, _), (dst, dst_size, _) in zip(
            sources, destinations, strict=True
        ):
            ctypes.memmove(dst, src, min(src_size, dst_size))
        return "PROC"


def test_submit_hint_filters_unlisted_hash():
    target = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl("tcp://target:1"),
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
    )
    target.submit_hint(_router_hint("tcp://source:1", (999,)), request_id="req")

    assert target.query((BlockKey(b"k"),), "req") == [(QueryStatus.MISS, None)]


def test_kvcr_opportunistic_query_accepts_key_outside_hint(monkeypatch, caplog):
    monkeypatch.setenv("KVCR_DIAGNOSTICS", "1")
    caplog.set_level(logging.DEBUG, logger="kvcr.runtime.core")
    agent = FakeNixlAgent()
    control = FakeBytesControl("tcp://target:1")
    target = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(
            eager_ctrl_connect=False,
            opportunistic_query=True,
        ),
    )
    requested_key = BlockKey(b"k1")
    target.submit_hint(_router_hint("tcp://source:1", (999,)), request_id="req")

    assert target.query((requested_key,), "req") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]
    for _ in range(5):
        target.query((requested_key,), "req")

    def decisions():
        return [m for m in caplog.messages if "query_decision " in m]

    assert len(decisions()) == 4  # sampled at most four times per request
    assert "remote_fetchable=1 misses=0 opportunistic=True" in decisions()[0]
    for index in range(128):
        target.query((requested_key,), str(index))
    caplog.clear()
    target.query((requested_key,), "req")
    assert "query_ordinal=1" in decisions()[0]  # evicted, so sampled afresh
    op_handle = target.deliver({requested_key: [_mem_descriptor()]}, request_id="req")

    assert list(target.poll_completed()) == []
    assert _start_write_sent(control)["keys"] == [requested_key]
    target.discard_hint("req")
    assert target.query((requested_key,), "req") == [(QueryStatus.MISS, None)]
    agent.notifs["source"] = [_write_done_notification(op_handle)]
    _poll_until(target, bool)


@pytest.mark.parametrize("action_type", ["kv.fetch", "kv.evict_on_fetch"])
def test_remote_fetch_uses_local_then_framework_sources(action_type) -> None:
    block_size = 16
    source_primary = ctypes.create_string_buffer(b"b" * block_size)
    source_local = ctypes.create_string_buffer(block_size * 2)
    target_local = ctypes.create_string_buffer(block_size * 2)
    source_agent = FakeNixlAgent(metadata=b"source-md")
    target_agent = FakeNixlAgent(metadata=b"target-md")
    source_pinning = FakePrimaryPinning()
    source_control = FakeBytesControl("tcp://source:1")
    target_control = FakeBytesControl("tcp://target:1")
    events: list[InventoryEvent] = []
    keys = (BlockKey(b"k0"), BlockKey(b"k1"))
    source_policy = _RecordingFIFOPolicy()
    policy = _RecordingFIFOPolicy()
    policy.decide_ingest = Mock(return_value=(PlacementAction.DROP, None))
    source = _new_kvcr(
        source_agent,
        source_pinning,
        source_control,
        name="source",
        local_dram=LocalDramOptions(
            [("", ctypes.addressof(source_local), len(source_local))]
        ),
        policy=source_policy,
        framework_regions=[_buffer_region(source_primary, block_size)],
    )
    source_now = 0.0
    source._core._clock = lambda: source_now
    target = _new_kvcr(
        target_agent,
        FakePrimaryPinning(),
        target_control,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(
            eager_ctrl_connect=False,
        ),
        local_dram=LocalDramOptions(
            [("", ctypes.addressof(target_local), len(target_local))]
        ),
        inventory_sink=events.append,
        policy=policy,
    )

    source_deposit = source.deposit(
        {keys[0]: [_mem_descriptor(end_point_name="source")]}
    )
    _wait_until(lambda: bool(source_agent.transfers))
    source_agent.state = "DONE"
    assert _poll_until(source, lambda completed: bool(completed)) == [
        (source_deposit, _op_entries({keys[0]: True}))
    ]
    source_agent.state = "PROC"

    hint = _router_hint("tcp://source:1", action_type=action_type)
    target.submit_hint(hint, request_id="req")
    assert target.query(keys, "req") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
    ]
    assert target_control.sent == []
    policy.decide_ingest.assert_not_called()
    fetch = target.fetch(keys, request_id="req", hints={"source": "framework"})
    assert target.query(keys, "req") == [
        (QueryStatus.FETCHING, CacheTier.LOCAL_G2),
        (QueryStatus.FETCHING, CacheTier.LOCAL_G2),
    ]

    _wait_until(
        lambda: any(
            _decode_control_message(message)["type"] == "start_write"
            for _, message in target_control.sent
        )
    )
    source_control.incoming.extend(message for _, message in target_control.sent)
    assert _poll_until(source, lambda _: len(source_agent.xfers) == 2) == []
    assert source_pinning.searches == [(keys[1],)]
    source_xfer = source_agent.xfers[1]
    assert source_xfer[1] == [
        (ctypes.addressof(source_local), block_size, 0),
        (ctypes.addressof(source_primary), block_size, 0),
    ]
    assert source._core._block_record_map[keys[0]].local_dram.claim_count == 1

    notification = source_xfer[5]
    assert notification is not None
    source_now = 0.25
    source_agent.state = "DONE"
    assert _poll_until(source, lambda _: bool(source_pinning.unpins)) == []
    assert source.query((keys[0],)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert source_pinning.unpins == ["pin"]
    assert [
        (meta.access_count, meta.last_access)
        for meta, _ in source_policy.scored
        if meta.block_key == keys[0]
    ] == ([(0, 0.0)] if action_type == "kv.evict_on_fetch" else [(0, 0.0), (1, 0.25)])

    target_agent.notifs["source"] = [notification]
    completed = dict(_poll_until(target, lambda results: bool(results)))
    if action_type == "kv.evict_on_fetch":
        _wait_until(
            lambda: (
                _decode_control_message(target_control.sent[-1][1])["type"]
                == "write_accepted"
            )
        )
        source_control.incoming.append(target_control.sent[-1][1])
    _poll_until(source, lambda _: not _has_outstanding_operations(source))
    assert source.query((keys[0],)) == [
        (QueryStatus.MISS, None)
        if action_type == "kv.evict_on_fetch"
        else (QueryStatus.HIT, CacheTier.LOCAL_G2)
    ]
    assert set(completed) == {fetch}
    assert all(result.success for result in completed[fetch].values())
    assert all(
        result.release_handle is not None for result in completed[fetch].values()
    )
    assert target.query(keys, "req") == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert [
        (args[0].block_key, *args[1:])
        for args, _ in policy.decide_ingest.call_args_list
    ] == [
        (key, CacheTier.REMOTE_G2, True, None, {"source": "framework"}) for key in keys
    ]
    assert [(meta.block_key, source) for meta, source in policy.ingested] == [
        (key, CacheTier.REMOTE_G2) for key in keys
    ]
    assert events == [InventoryEvent(keys, CacheTier.LOCAL_G2, False)]
    assert all(
        success
        for _, success in target.release(
            tuple(
                result.release_handle
                for result in completed[fetch].values()
                if result.release_handle is not None
            )
        )
    )


@pytest.mark.parametrize(
    ("layout", "expected_layout", "success", "partial"),
    [
        ([("full", 16), ("swa", 8)], ["swa", "full"], False, False),
        ([("full", 16), ("swa", 8)], ["full", "swa:missing"], False, False),
        ([("full", 16), ("swa", 8)], ["full", "swa"], True, False),
        ([("", 16), ("", 16)], ["", ""], True, False),
        ([("full", 16), ("swa", 8)], ["full", "swa"], True, True),
        ([("full", 16), ("swa", 8), ("swa", 8)], ["full", "swa", "swa"], True, True),
    ],
)
@pytest.mark.parametrize("action_type", ["kv.fetch", "kv.evict_on_fetch"])
def test_remote_fetch_preserves_block_layout_and_bytes(
    layout: list[tuple[str, int]],
    expected_layout: list[str],
    success: bool,
    partial: bool,
    action_type: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    evict = action_type == "kv.evict_on_fetch"
    payloads = [bytes([index + 1]) * size for index, (_, size) in enumerate(layout)]
    pool_data = dict.fromkeys(dict(layout), b"")
    for (name, _), data in zip(layout, payloads, strict=True):
        pool_data[name] += data
    source_primary = {
        name: ctypes.create_string_buffer(data, len(data))
        for name, data in pool_data.items()
    }
    source_local = {
        name: ctypes.create_string_buffer(len(data)) for name, data in pool_data.items()
    }
    target_local = {
        name: ctypes.create_string_buffer(len(data)) for name, data in pool_data.items()
    }
    source_agent = _CopyingWriteAgent(metadata=b"source-md")
    target_agent = _CopyingWriteAgent(metadata=b"target-md")
    source_control = FakeBytesControl("tcp://source:1")
    target_control = FakeBytesControl("tcp://target:1")
    config = KVCRConfig(
        nixl_agent_name="unused", pool_layouts=list(dict(layout).items())
    )

    def dram(memories: dict[str, ctypes.Array]) -> LocalDramOptions:
        return LocalDramOptions(
            [
                (name, ctypes.addressof(memory), len(memory))
                for name, memory in memories.items()
            ]
        )

    source = _new_kvcr(
        source_agent,
        FakePrimaryPinning(),
        source_control,
        config,
        name="source",
        local_dram=dram(source_local),
        framework_regions=[
            _buffer_region(source_primary[name], size, name)
            for name, size in dict(layout).items()
        ],
    )
    source._core._clock = lambda: 0.0  # A layout mismatch must not wait for timeout.
    target = _new_kvcr(
        target_agent,
        FakePrimaryPinning(),
        target_control,
        config,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
        local_dram=dram(target_local),
        framework_regions=[
            _buffer_region(source_primary[name], size, name)
            for name, size in dict(layout).items()
        ],
    )
    key = BlockKey(b"multi-pool")
    descriptors = [
        _mem_descriptor(
            sum(previous == name for previous, _ in layout[:index]),
            label=name,
            end_point_name="source",
        )
        for index, (name, _) in enumerate(layout)
    ]
    source_agent.state = "DONE"
    deposit = source.deposit({key: descriptors})
    assert dict(_poll_until(source, bool))[deposit][key].success
    source_agent.state = "PROC"

    if partial:
        target_agent.state = "PROC" if evict else "DONE"
        deposit = target.deposit(
            {key: [_mem_descriptor(0, label=layout[0][0])]},
            expected_layout=expected_layout,
        )
        if not evict:
            assert dict(_poll_until(target, bool))[deposit][key].success

    hint = _router_hint("tcp://source:1", action_type=action_type)
    target.submit_hint(hint, request_id="req")
    fetch = target.fetch((key,), "req", expected_layout=expected_layout)
    if partial and evict:
        assert not target._core._local_dram._pending_residency_ops[
            ("fetch", fetch)
        ].remote_fill_keys
        target_agent.state = "DONE"
        assert dict(_poll_until(target, bool))[deposit][key].success
    assert _start_write_sent(target_control)["key_layout"] == (expected_layout)
    source_control.incoming.extend(message for _, message in target_control.sent)
    if success:
        _wait_until(lambda: len(source_agent.xfers) == 2)
        source_xfer = source_agent.xfers[1]
        assert len(source_xfer[1]) == len(source_xfer[3]) == len(layout) - partial
        notification = source_xfer[5]
        source_agent.state = "DONE"
        _poll_until(source, lambda _: not _has_outstanding_operations(source))
    else:
        _poll_until(source, lambda _: bool(source_agent.sent_notifs))
        notification = source_agent.sent_notifs[0][1]
        assert "start_write layout mismatch" in caplog.text
    target_agent.notifs["source"] = [notification]
    result = dict(_poll_until(target, bool))[fetch][key]
    assert result.success is success
    if evict:
        _wait_until(
            lambda: (
                _decode_control_message(target_control.sent[-1][1])["type"]
                == "write_accepted"
            )
        )
        source_control.incoming.append(target_control.sent[-1][1])
    if success:
        assert {name: memory.raw for name, memory in target_local.items()} == pool_data
    gone = success and evict
    _poll_until(source, lambda _: (key not in source._core._block_record_map) is gone)


@pytest.mark.parametrize("queued_success", [False, True])
def test_remote_fetch_timeout_preserves_committed_local_piece(queued_success) -> None:
    primary = ctypes.create_string_buffer(b"a" * 16 + b"b" * 16, 32)
    local = ctypes.create_string_buffer(32)
    agent, control, events = FakeNixlAgent(), FakeBytesControl(), []
    target = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("p", 16)]),
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
        framework_regions=[_buffer_region(primary, 16, "p:*")],
        local_dram=LocalDramOptions([("p", ctypes.addressof(local), 32)]),
        inventory_sink=events.append,
    )
    now = 0.0
    target._core._clock = lambda: now
    agent.state = "DONE"
    key = BlockKey(b"partial")
    first = target.deposit(
        {key: [_mem_descriptor(0, label="p:a")]}, expected_layout=["p:a", "p:b"]
    )
    assert dict(_poll_until(target, bool))[first][key].success
    residency = target._core._block_record_map[key].local_dram
    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    fetch = target.fetch([key], "req", expected_layout=["p:a", "p:b"])
    message = _start_write_sent(control)
    if queued_success:
        local[16:] = primary[16:]
        agent.notifs["source"] = [_write_done_notification(message["op_handle"])]
        _wait_until(lambda: not target._core._progress._completed.empty())
    now = 1.5
    fetched = dict(_poll_until(target, bool))[fetch][key]
    assert fetched.success is queued_success
    if queued_success:
        claim = fetched.release_handle
        assert claim is not None
        assert target.release([claim]) == [(claim, True)]
    assert target._core._block_record_map[key].local_dram is residency
    assert (residency.remote_indices is not None) is not queued_success
    assert ("p:b" in (residency.pending_labels or ())) is not queued_success
    primary[:16] = b"\0" * 16
    cached = target.deliver({key: [_mem_descriptor(0, label="p:a")]})
    result = dict(_poll_until(target, bool))[cached][key]
    assert result.success and primary.raw[:16] == b"a" * 16
    assert events == (
        [InventoryEvent((key,), CacheTier.LOCAL_G2, False)] if queued_success else []
    )
    if not queued_success:
        agent.notifs["source"] = [
            _write_done_notification(message["op_handle"], success=False)
        ]
        _poll_until(target, lambda _: not _has_outstanding_operations(target))
        retry = target.deposit({key: [_mem_descriptor(1, label="p:b")]})
        assert dict(_poll_until(target, bool))[retry][key].success
    assert local.raw == primary.raw
    assert events == [InventoryEvent((key,), CacheTier.LOCAL_G2, False)]


@pytest.fixture
def peer():
    peer = _Peer("target", slots=4, key_adapter=_ConstantHashAdapter())
    peer.control.answers = True
    return peer


def test_remote_failure_preserves_a_claimed_fetch_result(peer):
    key, other = BlockKey(b"filled"), BlockKey(b"waiting")
    kvcr = peer.kvcr
    layout = [":a", ":b"]
    refs = [peer.ref(0, ":a"), peer.ref(1, ":b")]
    kvcr.submit_hint(_router_hint("tcp://source:1"), "req")
    first = kvcr.deposit({key: refs[:1]}, expected_layout=layout)
    peer.now = 0.5
    fetch = kvcr.fetch([key, other], "req", expected_layout=layout)
    peer.now = 1.0  # Only the first deposit expires.
    peer.agent.state = "DONE"
    assert not dict(_poll_until(kvcr, bool))[first][key].success
    remote = _start_write_sent(peer.control)["op_handle"]
    full = kvcr.deposit({key: refs}, expected_layout=layout)
    assert dict(_poll_until(kvcr, bool))[full][key].success
    peer.agent.notifs["source"] = [_write_done_notification(remote, success=False)]
    results = dict(_poll_until(kvcr, bool))[fetch]
    assert results[other].status is OpEntryStatus.FAILED
    assert results[key].success and results[key].descriptors == refs
    handle = results[key].release_handle
    assert kvcr.release([handle]) == [(handle, True)]
    assert not kvcr._core._local_dram._pools._public_claims


def test_inline_retry_finishes_a_waiting_delivery_once(peer, monkeypatch):
    kvcr = peer.kvcr
    key = BlockKey(b"k")
    deposit = kvcr.deposit({key: [_mem_descriptor()]})
    delivery = kvcr.deliver({key: [_mem_descriptor()]})
    _wait_until(lambda: peer.agent.transfers)
    peer.now = 0.5
    kvcr.submit_hint(_router_hint("tcp://source:1"), "req")
    fetch = kvcr.fetch([key], "req")
    kvcr.discard_hint("req")  # A retry after the failed copy is rejected inline.

    # Visit the delivery before the fetch, independently of the hash seed.
    record = kvcr._core._block_record_map[key]
    monkeypatch.setattr(
        type(record),
        "active_op_ids",
        property(lambda r: sorted(r.in_flight_ops or (), reverse=True)),
    )
    peer.now = 1.25  # Only the later fetch can still retry.
    peer.agent.state = "DONE"
    _wait_until(lambda: peer.agent.released_xfers)
    completed = _poll_until(kvcr, lambda done: len(done) >= 3)
    assert Counter(handle for handle, _ in completed) == Counter(
        [deposit, fetch, delivery]
    )
    assert all(not entries[key].success for _, entries in completed)
    assert kvcr.poll_completed() == [] and key not in kvcr._core._block_record_map


def test_remote_staging_commits_available_keys(monkeypatch, caplog) -> None:
    monkeypatch.setenv("KVCR_KEY_HISTORY", "1")
    caplog.set_level(logging.DEBUG, logger="kvcr.runtime.core")
    block_size = 16
    local = ctypes.create_string_buffer(block_size * 5)
    agent = FakeNixlAgent()
    control = FakeBytesControl()
    events: list[InventoryEvent] = []
    keys = tuple(BlockKey(f"k{i}".encode()) for i in range(5))
    target = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        inventory_sink=events.append,
    )
    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    assert (
        target.query(keys, "req") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)] * 5
    )
    fetch = target.fetch(keys, request_id="req")
    # A second fetch of the same request shares the fill and its failures.
    second = target.fetch(keys, request_id="req")
    message = _start_write_sent(control)
    assert message["key_layout"] == [""]  # One declaration for the whole batch.
    # Malformed handles must not fail the fill or discard its valid completion.
    agent.notifs["source"] = [
        b"KVCR:"
        + msgspec.msgpack.encode(
            {"type": "write_done", "op_handle": handle, "success": False}
        )
        for handle in (str(message["op_handle"]), float("inf"))
    ] + [
        _write_done_notif(
            message["op_handle"],
            True,
            (0, 2),
            # Unreported, "none", unknown-name and out-of-range entries leave
            # the block with an unspecified miss.
            unserved={
                "not_resident": [1],
                "pin_failed": [3, 9],
                "none": [4],
                "bad": [4],
            },
        )
    ]

    completed = _poll_until(target, lambda results: bool(results))
    assert [handle for handle, _ in completed] == [fetch, second]
    available = (keys[0], keys[2])
    release_handles = []
    for _, results in completed:
        for key in keys:
            if key in available:
                assert results[key].success
                assert results[key].release_handle is not None
                release_handles.append(results[key].release_handle)
        # Both callers get the source's per-key reason, as deliver does.
        assert results[keys[1]] == OpEntryResult(
            OpEntryStatus.UNAVAILABLE, reason="not_resident"
        )
        assert results[keys[3]] == OpEntryResult(
            OpEntryStatus.FAILED, reason="pin_failed"
        )
        assert (
            results[keys[4]]
            == _op_entries({keys[4]: OpEntryStatus.UNAVAILABLE})[keys[4]]
        )
    assert target.query(keys, "req") == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
        (QueryStatus.MISS, None),
    ]
    assert events == [InventoryEvent(available, CacheTier.LOCAL_G2, False)]
    (fetched,) = [
        r for r in _key_history(caplog) if r["event"] == "remote_fetch_completed"
    ]
    assert fetched["key_sha256"] == ",".join(
        hashlib.sha256(key).hexdigest() for key in available
    )
    assert fetched["request_id"] == "req"  # op is the shared fill, not this fetch
    assert target.release(release_handles) == [
        (handle, True) for handle in release_handles
    ]


@pytest.mark.parametrize(
    ("completed_indices", "success"),
    [((-1,), True), ((2,), True), ((True,), True), ((0, 0), True), ((0, 1), "false")],
)
def test_remote_completion_rejects_invalid_notification(
    completed_indices, success, monkeypatch, caplog
) -> None:
    monkeypatch.setenv("KVCR_KEY_HISTORY", "1")
    caplog.set_level(logging.DEBUG, logger="kvcr.runtime.core")
    agent = FakeNixlAgent()
    control = FakeBytesControl()
    target = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
    )
    keys = (BlockKey(b"k0"), BlockKey(b"k1"))
    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    op_handle = target.deliver(
        {key: [_mem_descriptor()] for key in keys}, request_id="req"
    )
    _wait_until(lambda: bool(control.sent))
    agent.notifs["source"] = [
        _write_done_notification(
            op_handle, completed_indices=completed_indices, success=success
        )
    ]
    completed = _poll_until(target, bool)
    assert completed == [
        (
            op_handle,
            _op_entries(
                dict.fromkeys(keys, (OpEntryStatus.FAILED, "invalid_notification"))
            ),
        )
    ]
    assert not _has_outstanding_operations(target)
    assert not [r for r in _key_history(caplog) if r["event"].startswith("remote_")]


@pytest.mark.parametrize(
    "resolution", ["queued", "late", "notification", "probe", "guard", "unknown"]
)
def test_remote_fetch_timeout_keeps_slot_until_source_is_terminal(
    resolution,
) -> None:
    errors = []
    now = 0.0
    block_size = 16
    local = ctypes.create_string_buffer(block_size)
    primary = ctypes.create_string_buffer(b"a" * block_size, block_size)
    agent = FakeNixlAgent()
    control = FakeBytesControl()
    key, replacement = BlockKey(b"k0"), BlockKey(b"k1")
    target = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 16)],
            operation_timeout_ms=1000,
            abandon_timeout_ms=2000,
        ),
        on_resilience_event=errors.append,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(primary, block_size)],
    )
    target._core._clock = lambda: now
    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    fetch = target.fetch((key,), request_id="req")
    # Both callers share the pending fill and must each complete once.
    second_fetch = target.fetch((key,), request_id="req")
    message = _start_write_sent(control)

    progress = target._core._progress
    _wait_until(lambda: ("target", message["op_handle"]) in progress._in_flight_ops)
    operation = progress._in_flight_ops[("target", message["op_handle"])]
    deadline = 1.0
    assert operation.deadline == deadline
    assert not operation.close(progress)
    with pytest.raises(RuntimeError, match="unresolved operations"):
        progress._close_nixl()
    assert agent.deregistered == []
    if resolution != "unknown":
        control.incoming.append(
            msgspec.msgpack.encode(
                {
                    "type": "target_metadata_ack",
                    "sender_control_endpoint": "tcp://source:1",
                    "sender_incarnation": "source",
                    "op_handle": message["op_handle"],
                }
            )
        )
        _wait_until(lambda: operation.source_incarnation == "source")
    now = deadline - 0.01
    assert list(target.poll_completed()) == []
    if resolution == "queued":
        # Progress accepts success before expiry; main consumes it after expiry.
        agent.notifs["source"] = [_write_done_notification(message["op_handle"])]
        _wait_until(lambda: not target._core._progress._completed.empty())

    now = deadline  # Expired, but still before abandonment.
    completed = dict(_poll_until(target, lambda completed: len(completed) == 2))
    if resolution == "queued":
        assert set(completed) == {fetch, second_fetch}
        for result in completed.values():
            assert result[key].success
            claim = result[key].release_handle
            assert claim is not None
            assert target.release([claim]) == [(claim, True)]
        assert target.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        assert not errors
    else:
        # Both waiters learn that the shared fill timed out, whichever side noticed.
        assert completed == {
            fetch: _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}),
            second_fetch: _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}),
        }
        assert target.query((key,), "req") == [
            (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
        ]
        assert _has_outstanding_operations(target)
        assert not operation.close(progress)
        assert not errors
        if resolution != "late":
            now = 2.0
            assert _poll_until(target, lambda _: bool(errors)) == []
            assert [error.state for error in errors] == ["uncertain"]
            control.incoming.append(
                _probe_ack(
                    message["op_handle"],
                    sender_incarnation="new",
                    terminal=True,
                    dead_incarnation="source" if resolution == "unknown" else None,
                )
            )
            _wait_until(lambda: not control.incoming)
            now = 100.0  # Time and a replacement incarnation cannot free the slot.
            assert list(target.poll_completed()) == []
        blocked = target.deposit({replacement: [_mem_descriptor()]})
        assert list(target.poll_completed()) == [
            (blocked, _op_entries({replacement: False}))
        ]

        if resolution in ("probe", "guard"):
            fields = {"terminal": True}
            if resolution == "guard":
                fields.update(sender_incarnation="guard", dead_incarnation="source")
            control.incoming.append(_probe_ack(message["op_handle"], **fields))
        else:
            agent.notifs["source"] = [_write_done_notification(message["op_handle"])]
        assert (
            _poll_until(target, lambda _: not _has_outstanding_operations(target)) == []
        )
    if resolution not in ("queued", "late"):
        assert [error.state for error in errors] == ["uncertain", "quiesced"]
        assert all(error.op_handle == message["op_handle"] for error in errors)
        for error in errors:
            assert error.destination_regions == [_mem_descriptor()]
            assert error.destination_owner == "kvcr"
            assert error.source_blocks is error.source_owners is None
    assert not _has_outstanding_operations(target)
    assert (key in target._core._block_record_map) is (resolution == "queued")
    assert operation.close(progress)

    # The terminal completion makes the single slot reusable.
    agent.state = "DONE"
    deposit = target.deposit({replacement: [_mem_descriptor()]})
    assert _poll_until(target, bool) == [(deposit, _op_entries({replacement: True}))]
    assert local.raw == primary.raw


def test_remote_fetch_reports_a_nonterminal_source_cancellation_as_aborted():
    now, errors = 0.0, []
    local = ctypes.create_string_buffer(16)
    agent, control = FakeNixlAgent(), FakeBytesControl()
    target = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 16)],
            operation_timeout_ms=1000,
            abandon_timeout_ms=2000,
            enable_telemetry=True,
        ),
        on_resilience_event=errors.append,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
    )
    target._core._clock = lambda: now
    key = BlockKey(b"k0")
    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    fetch = target.fetch((key,), request_id="req")
    handle = _start_write_sent(control)["op_handle"]
    # A delivery of the same key waits for that fill.
    delivery = target.deliver({key: [_mem_descriptor()]})

    # The source gives up before its transfer is known to be quiescent.
    agent.notifs["source"] = [
        _write_done_notif(handle, False, terminal=False, reason="cancelled")
    ]
    results = dict(_poll_until(target, bool))
    assert results[fetch][key].status is OpEntryStatus.ABORTED
    assert results[delivery][key] == results[fetch][key]
    # The destination stays quarantined until the source proves quiescence.
    now = 2.5
    _poll_until(target, lambda _: bool(errors))
    agent.notifs["source"] = [_write_done_notif(handle, False, reason="cancelled")]
    _poll_until(target, lambda _: not _has_outstanding_operations(target))
    assert [error.state for error in errors] == ["uncertain", "quiesced"]
    # The block is counted once, when the pull is quarantined.
    assert _unserved_counts(target.get_stats().records) == {
        ("remote_fetch", "cancelled"): 1
    }


@pytest.mark.parametrize("failure_first", [True, False])
def test_merged_notifications_keep_the_first_failure_reason(failure_first):
    failed = _write_done_notif(7, False, terminal=False, reason="deadline")
    finished = _write_done_notification(7)
    batch = [failed, finished] if failure_first else [finished, failed]
    progress = SimpleNamespace(
        nixl_agent=SimpleNamespace(get_new_notifs=lambda: {"source": batch})
    )
    event = _RemoteFWDram._poll_notifications(Mock(), progress)[("target", 7)]
    assert event["cancelled"] and event["terminal"]
    assert event["reason"] == "deadline"


def test_kvcr_deliver_propagates_source_pin_miss():
    target_agent = FakeNixlAgent(metadata=b"target-md")
    source_agent = FakeNixlAgent(metadata=b"source-md")
    target_control = FakeBytesControl("tcp://target:1")
    source_control = FakeBytesControl("tcp://source:1")
    source_pinning = FakePrimaryPinning(prefix_length=0)
    target = _new_kvcr(
        target_agent,
        FakePrimaryPinning(),
        target_control,
        KVCRConfig(
            nixl_agent_name="target", pool_layouts=[("", 16)], enable_telemetry=True
        ),
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
    )
    source = _new_kvcr(
        source_agent,
        source_pinning,
        source_control,
        KVCRConfig(
            nixl_agent_name="source", pool_layouts=[("", 16)], enable_telemetry=True
        ),
        name="source",
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
    )
    key = _make_block_key(b"k0", 0)
    other_group = _make_block_key(b"k0", 1)

    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    op_handle = target.deliver(
        {key: [_mem_descriptor()]},
        request_id="req",
    )
    _start_write_sent(target_control)
    source_control.incoming.extend(message for _, message in target_control.sent)

    assert _poll_until(source, lambda _: bool(source_agent.sent_notifs)) == []
    assert source_pinning.searches == [(key,)]
    assert source_agent.xfers == []
    assert not any(
        _decode_control_message(message).get("type") == "write_done"
        for _, message in source_control.sent
    )
    assert len(source_agent.sent_notifs) == 1
    assert source_agent.sent_notifs[0][0] == "remote-1"
    assert _decode_notif(source_agent.sent_notifs[0][1]) == {
        "type": "write_done",
        "op_handle": op_handle,
        "success": True,
        "completed_indices": [],
        "unserved": {"not_resident": [0]},
    }

    target_agent.notifs["source"] = [source_agent.sent_notifs[0][1]]
    completed = _poll_until(target, lambda completed: bool(completed))
    assert completed == [
        (op_handle, _op_entries({key: (OpEntryStatus.UNAVAILABLE, "not_resident")}))
    ]
    assert target.query((key, other_group), "req") == [
        (QueryStatus.MISS, None),
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
    ]

    assert _poll_until(source, lambda _: not _has_outstanding_operations(source)) == []
    assert not source._core._remote_fw_dram._dangling_ops.source_writes

    target_control.sent = []
    retry_handle = target.deliver(
        {key: [_mem_descriptor()]},
        request_id="req",
    )
    assert list(target.poll_completed()) == [
        (
            retry_handle,
            _op_entries({key: (OpEntryStatus.UNAVAILABLE, "remembered_miss")}),
        )
    ]
    assert target_control.sent == []

    probe = target.probe((key, other_group), request_id="req")
    _wait_until(lambda: bool(target_control.sent))
    frame = _decode_control_message(target_control.sent[0][1])
    assert frame["type"] == "layout_probe" and frame["keys"] == [other_group]
    target_control.incoming.append(
        _layout_probe_ack_message(
            probe, "tcp://source:1", (other_group,), incarnation="source"
        )
    )
    expected = _op_entries(
        {key: (OpEntryStatus.UNAVAILABLE, "remembered_miss"), other_group: True}
    )
    assert _poll_until(target, bool) == [(probe, expected)]
    target_control.sent.clear()

    other_destination = [_mem_descriptor(8)]
    mixed_handle = target.deliver(
        {key: [_mem_descriptor()], other_group: other_destination}, request_id="req"
    )
    _wait_until(lambda: bool(target_control.sent))
    message = _decode_control_message(target_control.sent[0][1])
    assert message["keys"] == [other_group]
    assert message["dst_descriptors"] == [
        [
            {
                "end_point_name": "target",
                "element_index": 8,
                "label": "",
                "framework": True,
            }
        ]
    ]
    target_agent.notifs["source"] = [_write_done_notification(mixed_handle)]
    assert _poll_until(target, bool) == [(mixed_handle, expected)]
    assert target.query((key,), "req") == [(QueryStatus.MISS, None)]
    assert not _has_outstanding_operations(target)

    # The source then fails a pull of the other key; the miss is still remembered.
    failed_handle = target.deliver(
        {key: [_mem_descriptor()], other_group: [_mem_descriptor()]}, request_id="req"
    )
    _wait_until(lambda: len(target_control.sent) == 2)
    assert _decode_control_message(target_control.sent[1][1])["keys"] == [other_group]
    target_agent.notifs["source"] = [
        _write_done_notif(failed_handle, False, reason="deadline")
    ]
    assert _poll_until(target, bool) == [
        (
            failed_handle,
            _op_entries(
                {
                    key: (OpEntryStatus.UNAVAILABLE, "remembered_miss"),
                    other_group: (OpEntryStatus.TIMEOUT, "deadline"),
                }
            ),
        )
    ]
    # Rejections before a pull starts are counted too.
    target.deliver({key: [_mem_descriptor()]}, "req")
    target.deliver({key: [_mem_descriptor()]}, "no-hint")
    _poll_until(target, lambda done: len(done) == 2)

    target.submit_hint(_router_hint("tcp://source:1"), request_id="other")
    assert target.query((key,), "other") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]
    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    assert target.query((key,), "req") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
    # A source that holds none of the blocks is a miss, not a failure.
    source_records = source.get_stats().records
    target_records = target.get_stats().records
    assert ("source_write", "miss") in _duration_labels(source_records)
    assert ("remote_deliver", "miss") in _duration_labels(target_records)
    assert ("remote_deliver", "failed") not in _duration_labels(target_records)
    # Only the target counts undelivered blocks; the source has its result label.
    assert not any(name == UNSERVED_BLOCKS_METRIC for _, name, _, _ in source_records)
    # A source timeout is labelled as one; every block is counted once, by reason.
    assert ("remote_deliver", "timeout") in _duration_labels(target_records)
    assert ("remote_deliver", "unavailable") in _duration_labels(target_records)
    assert _unserved_counts(target_records) == {
        ("remote_deliver", "not_resident"): 1,
        ("remote_deliver", "remembered_miss"): 3,
        ("remote_deliver", "deadline"): 1,
        ("remote_deliver", "hint_invalidated"): 1,
        ("remote_deliver", "hint_unavailable"): 1,
    }


def test_reject_pull_splits_remembered_misses_from_unadvertised_keys():
    stats = Mock()
    backend = SimpleNamespace(
        _kvcr=SimpleNamespace(_record_duration=Mock(), _stats=stats)
    )
    reason = _RemoteFWDram._reject_pull(
        backend, "remote_deliver", 0.0, (b"a", b"b", b"c"), Reason.HINT_UNAVAILABLE, 1
    )
    assert reason == "hint_unavailable"
    assert [c.args for c in stats.increase_counter.call_args_list] == [
        (UNSERVED_BLOCKS_METRIC, 1, ("remote_deliver", "remembered_miss")),
        (UNSERVED_BLOCKS_METRIC, 2, ("remote_deliver", "hint_unavailable")),
    ]


def _duration_labels(records) -> set[tuple[str, ...]]:
    return {
        labels
        for kind, name, _, labels in records
        if kind == "histogram" and name == DURATION_METRIC
    }


def _probe_ack(handle, source="tcp://source:1", **fields):
    return msgspec.msgpack.encode(
        {
            "type": "write_probe_ack",
            "sender_control_endpoint": source,
            "sender_incarnation": "source",
            "op_handle": handle,
            "terminal": False,
            **fields,
        }
    )


def _acked_deliver(control, kvcr, source, key, destination=None):
    """Drive a deliver whose start_write carries no metadata, and return it."""
    # Each wait below expects exactly the message it triggered, so start clean:
    # a leftover would satisfy the wait before this request is even sent.
    control.sent.clear()
    kvcr.submit_hint(_router_hint(source), request_id="metadata")
    _wait_until(lambda: len(control.sent) == 1)
    ack = {
        "type": "target_metadata_ack",
        "sender_control_endpoint": source,
        "target_agent": "source",
        "sender_incarnation": "source",
    }
    control.incoming.append(msgspec.msgpack.encode(ack))
    _wait_until(lambda: not control.incoming)
    control.sent = []

    kvcr.submit_hint(_router_hint(source), request_id="load")
    op_handle = kvcr.deliver(
        {key: [destination or _mem_descriptor()]}, request_id="load"
    )
    _wait_until(lambda: len(control.sent) == 1)
    sent = _decode_control_message(control.sent[-1][1])
    assert sent["type"] == "start_write"
    assert "key_layout" not in sent
    assert "target_agent_metadata" not in sent
    return op_handle, sent["op_handle"]


def test_only_a_refusal_from_this_operation_s_source_finishes_it():
    """A deliver has no other way out, and no other sender may take it."""
    control = FakeBytesControl()
    kvcr = _new_kvcr(
        FakeNixlAgent(metadata=b"target-md"),
        FakePrimaryPinning(),
        control,
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 16)]),
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]
    source = "tcp://source:1"
    key = BlockKey(b"k0")
    handle, op_handle = _acked_deliver(control, kvcr, source, key)
    sources = kvcr._core._remote_fw_dram._dangling_ops.sources
    assert sources[source] == "source"

    def refuse(sender: str, refused_handle: int = op_handle, **fields) -> None:
        control.incoming.append(
            msgspec.msgpack.encode(
                {
                    "type": "write_refused",
                    "sender_control_endpoint": sender,
                    "op_handle": refused_handle,
                    **fields,
                }
            )
        )
        _wait_until(lambda: not control.incoming)

    refuse("tcp://stranger:9999")
    completed = []
    for _ in range(50):
        completed.extend(kvcr.poll_completed())
        time.sleep(0.002)
    assert completed == []

    refuse(source, op_handle + 10)
    assert sources[source] == "source"

    # A refusal proving the peer replaced ours re-sends this same operation
    # once, with metadata, on its original deadline and pins.
    op = kvcr._core._progress._in_flight_ops[("target", op_handle)]
    deadline = op.deadline
    control.sent.clear()
    refuse(source, **_metadata_refusal(source, op_handle))
    _wait_until(lambda: bool(control.sent))
    retry = _decode_control_message(control.sent[-1][1])
    assert (retry["type"], retry["op_handle"]) == ("start_write", op_handle)
    assert retry["source_incarnation"] == "guard"
    assert retry["target_agent_metadata"] == b"target-md"
    assert op.deadline == deadline
    assert list(kvcr.poll_completed()) == []
    assert source not in kvcr._core._remote_fw_dram._metadata_acked_sources

    # A second refusal of the same operation is terminal.
    refuse(source, **_metadata_refusal(source, op_handle))
    assert _poll_until(kvcr, lambda done: bool(done)) == [
        (handle, _op_entries({key: (OpEntryStatus.ABORTED, "metadata_required")}))
    ]
    assert len(control.sent) == 1
    # The refusing peer replaced the one we cached, so the next write re-learns
    # its generation instead of quoting the dead one and being refused again.
    assert source not in sources

    # A delayed refusal only reports on the generation its own operation quoted,
    # so it must not evict one learned after that operation started.
    _, later_handle = _acked_deliver(control, kvcr, source, BlockKey(b"k1"))
    sources[source] = "replacement"
    refuse(source, later_handle)
    assert sources[source] == "replacement"


def test_kvcr_metadata_ack_retry_lifecycle():
    agent = FakeNixlAgent(metadata=b"target-md")
    pinning = FakePrimaryPinning()
    control = FakeBytesControl(answers=False)
    kvcr = _new_kvcr(
        agent,
        pinning,
        control,
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 16)]),
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]
    source = "tcp://source:1"

    kvcr.submit_hint(_router_hint(source), request_id="metadata")
    _wait_until(lambda: len(control.sent) == 1)
    kvcr.submit_hint(_router_hint(source), request_id="duplicate")
    time.sleep(0.005)
    assert [
        _decode_control_message(message)["type"] for _, message in control.sent
    ] == ["target_metadata"]
    now[0] = 0.1
    kvcr.submit_hint(_router_hint(source), request_id="retry")
    _wait_until(lambda: len(control.sent) == 2)
    assert len(control.sent) == 2
    control.sent = []
    control.incoming.append(
        msgspec.msgpack.encode(
            {"type": "target_metadata_ack", "sender_control_endpoint": source}
        )
    )
    _wait_until(lambda: not control.incoming)

    kvcr.submit_hint(_router_hint(source), request_id="acked")
    time.sleep(0.005)
    assert control.sent == []

    key = BlockKey(b"k0")
    kvcr.submit_hint(_router_hint(source), request_id="load")
    control.send_result = False
    op_handle = kvcr.deliver({key: [_mem_descriptor()]}, request_id="load")
    assert _poll_until(kvcr, lambda completed: bool(completed)) == [
        (op_handle, _op_entries({key: (OpEntryStatus.FAILED, "control_error")}))
    ]
    acked_start_write = _decode_control_message(control.sent[-1][1])
    assert acked_start_write["type"] == "start_write"
    assert "target_agent_metadata" not in acked_start_write

    control.send_result = True
    control.sent = []
    kvcr.submit_hint(_router_hint(source), request_id="reconnect")
    _wait_until(lambda: bool(control.sent))
    assert [
        _decode_control_message(message)["type"] for _, message in control.sent
    ] == ["target_metadata"]

    # The failed send dropped the source's answer, so a delivery waits for a new one.
    control.recv = Mock(wraps=control.recv)
    reconnected = kvcr.deliver({key: [_mem_descriptor()]}, request_id="reconnect")
    received = control.recv.call_count
    # A receive is counted when it starts, and the pass that picks up the delivery
    # receives before progressing it; the third receive follows that whole pass.
    _wait_until(lambda: control.recv.call_count >= received + 3)
    assert [
        _decode_control_message(message)["type"] for _, message in control.sent
    ] == ["target_metadata"]
    control.incoming.append(
        msgspec.msgpack.encode(
            {"type": "target_metadata_ack", "sender_control_endpoint": source}
        )
    )
    start_write = _start_write_sent(control)
    agent.notifs["source"] = [_write_done_notification(start_write["op_handle"])]
    assert _poll_until(kvcr, bool) == [(reconnected, _op_entries({key: True}))]


@pytest.mark.parametrize("terminal,success", [(True, True), (False, False)])
def test_native_terminal_or_cancellation_outranks_metadata_retry(terminal, success):

    control, agent = FakeBytesControl(), FakeNixlAgent(metadata=b"target-md")
    kvcr = _new_kvcr(agent, FakePrimaryPinning(), control)
    source, key = "tcp://source:1", BlockKey(b"k0")
    handle, wire_handle = _acked_deliver(control, kvcr, source, key)
    op = kvcr._core._progress._in_flight_ops[("target", wire_handle)]
    control.sent.clear()
    sent = []

    def recv():  # One poll sees the refusal and the native reply together.
        if sent:
            return []
        sent.append(True)
        agent.notifs["source"] = [
            _write_done_notification(wire_handle, success=success, terminal=terminal)
        ]
        refusal = msgspec.msgpack.encode(_metadata_refusal(source, wire_handle))
        return [(refusal, control._clock())]

    control.recv = recv
    if terminal:
        assert _poll_until(kvcr, bool) == [(handle, _op_entries({key: success}))]
    else:
        _wait_until(lambda: op.state is _TargetPullState.WAITING_TERMINAL)
        assert list(kvcr.poll_completed()) == []
        agent.notifs["source"] = [_write_done_notification(wire_handle, success=False)]
        assert _poll_until(kvcr, bool) == [
            (handle, _op_entries({key: (OpEntryStatus.FAILED, "remote_failure")}))
        ]
    assert not op.retried
    assert not any(
        _decode_control_message(raw)["type"] == "start_write" for _, raw in control.sent
    )


def _metadata_refusal(source: str, wire_handle: int, **fields) -> dict:
    return {
        "type": "write_refused",
        "reason": "metadata_required",
        "sender_control_endpoint": source,
        "sender_incarnation": "guard",
        "op_handle": wire_handle,
        **fields,
    }


def test_retries_keep_metadata_despite_a_stale_ack_in_the_same_batch():
    control, agent = FakeBytesControl(), FakeNixlAgent(metadata=b"target-md")
    target = _new_kvcr(agent, FakePrimaryPinning(), control)
    endpoint, keys = "tcp://source:1", [BlockKey(b"k0"), BlockKey(b"k1")]
    first, wire = _acked_deliver(control, target, endpoint, keys[0])
    target.submit_hint(_router_hint(endpoint), request_id="load-1")
    second = target.deliver({keys[1]: [_mem_descriptor()]}, request_id="load-1")
    _wait_until(lambda: len(control.sent) == 2)
    active = {("target", wire), ("target", second)}
    assert active <= set(target._core._progress._in_flight_ops)
    control.sent.clear()

    # The Guard refuses the first request for lack of metadata and, once it has
    # learned the peer, the second as a known restart; an old ACK rides along.
    batch = [
        msgspec.msgpack.encode(message)
        for message in (
            _metadata_refusal(endpoint, wire),
            _metadata_refusal(endpoint, second, reason="source_restarted"),
            {
                "type": "target_metadata_ack",
                "sender_control_endpoint": endpoint,
                "sender_incarnation": "source",
            },
        )
    ]
    delivered = []

    def recv():  # One poll sees both refusals and the stale ACK together.
        if delivered:
            return []
        delivered.append(True)
        return [(message, control._clock()) for message in batch]

    control.recv = recv
    _wait_until(lambda: len(control.sent) == 2)
    retries = [_decode_control_message(raw) for _, raw in control.sent]
    assert {r["op_handle"] for r in retries} == {wire, second}
    assert all(
        (r["type"], r["source_incarnation"], r["target_agent_metadata"])
        == ("start_write", "guard", b"target-md")
        for r in retries
    )
    assert active <= set(target._core._progress._in_flight_ops)
    assert list(target.poll_completed()) == []
    agent.notifs["guard"] = [_write_done_notification(h) for h in (wire, second)]
    assert dict(_poll_until(target, lambda done: len(done) == 2)) == {
        first: _op_entries({keys[0]: True}),
        second: _op_entries({keys[1]: True}),
    }


@pytest.mark.parametrize(
    "case,retries",
    [
        ("matching_incarnation", True),
        ("no_prior_incarnation", True),
        ("generic", False),
        ("unknown_reason", False),
        ("expired", False),
        ("expired_in_flight", False),
        ("shutdown", False),
    ],
)
def test_refusal_resends_only_with_reason(case, retries):
    """A reasoned refusal from whichever process now answers the endpoint
    resends once; a refusal without a reason, or one that lands past the
    deadline or during shutdown, is terminal."""
    control, agent = FakeBytesControl(), FakeNixlAgent(metadata=b"target-md")
    target = _new_kvcr(agent, FakePrimaryPinning(), control)
    target._core._clock = lambda: 0.0
    endpoint, key = "tcp://source:1", BlockKey(b"k0")
    handle, wire_handle = _acked_deliver(control, target, endpoint, key)
    backend = target._core._remote_fw_dram
    op = target._core._progress._in_flight_ops[("target", wire_handle)]
    payload = _metadata_refusal(endpoint, wire_handle)
    if case == "matching_incarnation":
        payload["sender_incarnation"] = "source"
    elif case == "no_prior_incarnation":
        op.source_incarnation = None
    elif case == "generic":
        del payload["reason"]
    elif case == "unknown_reason":
        payload["reason"] = "other"
    control.sent.clear()
    delivered = []

    def recv():  # Expiry and the refusal land in one poll, on the progress thread.
        if delivered:
            return []
        delivered.append(True)
        if case == "expired":
            op.deadline = -1
        elif case == "shutdown":
            target._core._progress._stop_requested = True
        elif case == "expired_in_flight":
            classify = backend._handle_write_refused

            def classify_then_expire(progress, message):
                # Inside the deadline when classified, past it when applied.
                classify(progress, message)
                target._core._clock = lambda: op.deadline + 1

            backend._handle_write_refused = classify_then_expire
        return [(msgspec.msgpack.encode(payload), control._clock())]

    control.recv = recv
    _wait_until(lambda: bool(delivered))
    if retries:
        _wait_until(lambda: bool(control.sent))
        resent = _decode_control_message(control.sent[-1][1])
        assert resent["type"] == "start_write"
        assert resent["target_agent_metadata"] == b"target-md"
        assert resent["source_incarnation"] == payload["sender_incarnation"]
        assert list(target.poll_completed()) == []
        agent.notifs[payload["sender_incarnation"]] = [
            _write_done_notification(wire_handle)
        ]
        assert _poll_until(target, bool) == [(handle, _op_entries({key: True}))]
    else:
        # A refusal that lands past the deadline still reports the refusal.
        outcome = {
            "generic": (OpEntryStatus.ABORTED, "refused"),
            "unknown_reason": (OpEntryStatus.ABORTED, "refused"),
            "expired": (OpEntryStatus.ABORTED, "metadata_required"),
            "expired_in_flight": (OpEntryStatus.TIMEOUT, "deadline"),
            "shutdown": (OpEntryStatus.ABORTED, "metadata_required"),
        }[case]
        assert _poll_until(target, bool) == [(handle, _op_entries({key: outcome}))]
    assert op.retried is (retries or case == "expired_in_flight")
    assert (
        not any(
            _decode_control_message(raw)["type"] in ("start_write", "write_probe")
            for _, raw in control.sent
        )
        or retries
    )


@pytest.mark.parametrize("source_responsive", [False, True])
def test_kvcr_deliver_timeout_probes_source_before_finishing(source_responsive):
    errors = []
    now = 0.0
    agent = FakeNixlAgent(metadata=b"target-md")
    control = FakeBytesControl()
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("framework", 16)],
            operation_timeout_ms=1000,
            abandon_timeout_ms=7000,
        ),
        on_resilience_event=errors.append,
    )
    kvcr._core._clock = lambda: now
    key, source = BlockKey(b"k0"), "tcp://source:1"
    destination = _mem_descriptor(3, label="framework")
    handle, _ = _acked_deliver(control, kvcr, source, key, destination)
    control.sent.clear()
    control.send = Mock(wraps=control.send, side_effect=[False, DEFAULT])
    control.recv = Mock(wraps=control.recv)
    now = 1.0
    _wait_until(lambda: control.send.call_count == 2)
    control.send.side_effect = None
    assert list(kvcr.poll_completed()) == []
    if source_responsive:
        agent.notifs["source"] = [
            _write_done_notification(handle, success=False, terminal=False)
        ]
        control.incoming.append(_probe_ack(handle, source))
        _wait_until(lambda: not control.incoming and not agent.notifs)
        assert list(kvcr.poll_completed()) == []
    now = 6.0
    time.sleep(0.01)
    assert list(kvcr.poll_completed()) == []
    now = 7.0
    assert _poll_until(kvcr, bool) == [
        (handle, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
    ]
    assert control.send.call_count == 3  # Retry at T, then cleanup at abandonment.
    assert [error.state for error in errors] == ["uncertain"]
    assert errors[0].op_handle == handle

    # An abandoned operation must not blacklist the endpoint for fresh work. Let the
    # metadata retry interval that the last probe started run out first.
    now += 0.2
    kvcr.submit_hint(_router_hint(source), request_id="retry")
    retry = kvcr.deliver(
        {key: [_mem_descriptor(label="framework")]}, request_id="retry"
    )
    _wait_until(
        lambda: any(
            _decode_control_message(raw).get("op_handle") == retry
            for _, raw in control.sent
        )
    )
    agent.notifs["source"] = [_write_done_notification(retry)]
    assert _poll_until(kvcr, bool) == [(retry, _op_entries({key: True}))]

    control.incoming.append(
        _probe_ack(handle, source, sender_incarnation="guard", terminal=True)
    )
    _wait_until(lambda: not control.incoming)
    now = 100.0
    received = control.recv.call_count
    # Two receives ensure a full progress pass has observed the advanced clock.
    _wait_until(lambda: control.recv.call_count >= received + 2)
    assert list(kvcr.poll_completed()) == []
    assert kvcr._core._outstanding_operations == 1
    assert len(errors) == 1
    control.incoming.append(
        _probe_ack(
            handle, source, sender_incarnation="guard", dead_incarnation="source"
        )
    )
    assert _poll_until(kvcr, lambda _: len(errors) == 2) == []
    assert kvcr._core._outstanding_operations == 0
    assert [error.state for error in errors] == ["uncertain", "quiesced"]
    assert (
        errors[0].destination_regions == errors[1].destination_regions == [destination]
    )
    for error in errors:
        assert error.destination_owner == "framework"
        assert error.source_blocks is error.source_owners is None
    assert [
        message["op_handle"]
        for _, raw in control.sent
        if (message := _decode_control_message(raw))["type"] == "write_probe"
    ] == [handle, handle]


@pytest.mark.parametrize("source", ["answers", "answers_late", "silent", "unreachable"])
@pytest.mark.parametrize("acked_long_ago", [False, True])
def test_quiet_source_must_answer_before_start_write(source, acked_long_ago, caplog):
    """A dead source costs a miss by the deadline, not uncertain destinations."""
    caplog.set_level(logging.WARNING, logger="kvcr.runtime.core")
    errors = []
    now = [0.0]
    agent = FakeNixlAgent(metadata=b"target-md")
    control = FakeBytesControl(answers=False)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 16)],
            operation_timeout_ms=1000,
            abandon_timeout_ms=7000,
        ),
        on_resilience_event=errors.append,
    )
    kvcr._core._clock = lambda: now[0]
    endpoint, key = "tcp://source:1", BlockKey(b"k1")
    if acked_long_ago:
        # A source that just answered gets its start_write without a round trip.
        primed, wire = _acked_deliver(control, kvcr, endpoint, BlockKey(b"k0"))
        agent.notifs["source"] = [_write_done_notification(wire)]
        assert _poll_until(kvcr, bool) == [
            (primed, _op_entries({BlockKey(b"k0"): True}))
        ]
        now[0] = 1.0
    control.sent.clear()
    control.send_result = source != "unreachable"

    def sent_types():
        return [_decode_control_message(raw)["type"] for _, raw in control.sent]

    control.recv = Mock(wraps=control.recv)
    kvcr.submit_hint(_router_hint(endpoint), request_id="load")
    handle = kvcr.deliver({key: [_mem_descriptor()]}, request_id="load")
    received = control.recv.call_count
    # A receive is counted when it starts, and the pass that picks up the delivery
    # receives before progressing it; the third receive follows that whole pass.
    _wait_until(lambda: control.recv.call_count >= received + 3)
    # Nothing that exposes a destination goes out before the source answers.
    assert set(sent_types()) == {"target_metadata"}
    if source != "unreachable":
        # The hint and the operation share one exchange.
        assert sent_types() == ["target_metadata"]
    assert _decode_control_message(control.sent[0][1])["target_agent_metadata"] == (
        b"target-md"
    )

    if source in ("answers", "answers_late"):
        ack = {
            "type": "target_metadata_ack",
            "sender_control_endpoint": endpoint,
            "sender_incarnation": "restarted" if acked_long_ago else "source",
        }
        if source == "answers_late":
            # Progress stalls past the freshness window after handling the ack and
            # before the waiting operation resumes, so the ack has gone stale.
            backend = kvcr._core._remote_fw_dram
            handle_ack, stalled = backend._handle_target_metadata_ack, []

            def handle_then_stall(progress, payload):
                handle_ack(progress, payload)
                if not stalled:
                    stalled.append(True)
                    now[0] += 0.2
                    control.answers = True

            backend._handle_target_metadata_ack = handle_then_stall
        control.incoming.append(msgspec.msgpack.encode(ack))
        start_write = _start_write_sent(control)
        assert start_write["source_incarnation"] == ack["sender_incarnation"]
        asks = [
            message
            for message in map(
                _decode_control_message, (raw for _, raw in control.sent)
            )
            if message["type"] == "target_metadata"
        ]
        # A stale ack costs one more full handshake, not a stream of empty ones.
        assert len(asks) == (2 if source == "answers_late" else 1)
        assert all(ask["target_agent_metadata"] == b"target-md" for ask in asks)
        agent.notifs["source"] = [_write_done_notification(start_write["op_handle"])]
        assert _poll_until(kvcr, bool) == [(handle, _op_entries({key: True}))]
    elif source == "silent":
        # The wait is bounded by the operation's own deadline, not another timeout.
        now[0] += 1.0
        assert _poll_until(kvcr, bool) == [
            (handle, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
        ]
        assert "did not answer before the deadline" in caplog.text
    else:
        # A handshake that cannot be sent fails at once, as a control error.
        assert _poll_until(kvcr, bool) == [
            (handle, _op_entries({key: (OpEntryStatus.FAILED, "control_error")}))
        ]
        assert "did not answer" not in caplog.text
    if source in ("silent", "unreachable"):
        assert "start_write" not in sent_types()
        assert kvcr._core._remote_fw_dram._request_hints["load"].failed
    assert errors == []
    assert not _has_outstanding_operations(kvcr)


def test_source_answer_times_are_pruned_once_stale():
    """Endpoints that stop answering, such as a restarted worker's old port,
    must not accumulate."""
    kvcr = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
    now = [0.0]
    kvcr._core._clock = lambda: now[0]
    backend = kvcr._core._remote_fw_dram
    for port in range(4):
        kvcr.submit_hint(_router_hint(f"tcp://source:{port}"), request_id=str(port))
    _wait_until(lambda: len(backend._source_answered_at) == 4)
    now[0] = 1.0
    _wait_until(lambda: not backend._source_answered_at)


def test_target_without_a_return_address_sends_start_write_directly():
    """A source cannot answer a target without an endpoint, so it skips the
    handshake and fails layout probes fast."""
    agent = FakeNixlAgent(metadata=b"target-md")
    control = FakeBytesControl(answers=False)
    control.endpoint = None
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        key_adapter=_ConstantHashAdapter(),
    )
    key = BlockKey(b"k0")
    kvcr.submit_hint(_router_hint("tcp://source:1"), request_id="load")
    no_reply = kvcr.probe((key,), request_id="load", expected_layout=[""])
    assert list(kvcr.poll_completed()) == [
        (no_reply, _op_entries({key: (OpEntryStatus.UNAVAILABLE, "hint_unavailable")}))
    ]
    assert not any(
        _decode_control_message(raw)["type"] == "layout_probe"
        for _, raw in control.sent
    )
    handle = kvcr.deliver({key: [_mem_descriptor()]}, request_id="load")
    start_write = _start_write_sent(control)
    agent.notifs["source"] = [_write_done_notification(start_write["op_handle"])]
    assert _poll_until(kvcr, bool) == [(handle, _op_entries({key: True}))]


@pytest.mark.parametrize(
    "outcome",
    [
        "cancelled",
        "cancelled_same_poll",
        "failed_first",
        "failed_last",
        "terminal",
        "log",
        "raise",
        "shutdown",
        "shutdown_probe_reply",
    ],
)
def test_remote_write_cancellation_and_late_completion(
    outcome,
    caplog,
):
    caplog.set_level(logging.INFO, logger="kvcr.runtime.core")
    shutting_down = outcome.startswith("shutdown")
    errors = []

    def on_resilience_event(error):
        errors.append(error)
        raise error

    now = 0.0
    agent, control = FakeNixlAgent(), FakeBytesControl()
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(
            nixl_agent_name="target", pool_layouts=[("", 16)], operation_timeout_ms=1000
        ),
        on_resilience_event=on_resilience_event if outcome == "raise" else None,
    )
    kvcr._core._clock = lambda: now
    key, source = BlockKey(b"k0"), "tcp://source:1"
    handle, _ = _acked_deliver(control, kvcr, source, key)
    if outcome in ("cancelled", "cancelled_same_poll", "failed_first", "failed_last"):
        # The source can cancel before the target's own timeout.
        now = 0.5
        cancelled = _write_done_notification(
            handle, success=False, terminal=outcome in ("failed_first", "failed_last")
        )
        notifications = [_write_done_notification(handle)]
        if outcome == "cancelled":
            agent.notifs["source"] = [cancelled]
            _wait_until(lambda: len(control.sent) == 2)
            assert _decode_control_message(control.sent[-1][1])["type"] == "write_probe"
            op = kvcr._core._progress._in_flight_ops[("target", handle)]
            assert op.deadline == 5.0  # Early cancellation keeps the original cutoff.
            assert list(kvcr.poll_completed()) == []
        elif outcome == "failed_first":
            notifications.insert(0, cancelled)
        else:
            notifications.append(cancelled)
        agent.notifs["source"] = notifications
        assert _poll_until(kvcr, bool) == [
            (handle, _op_entries({key: (OpEntryStatus.FAILED, "remote_failure")}))
        ]
        assert kvcr._core._outstanding_operations == 0
        return
    now = 1.0
    _wait_until(
        lambda: any(
            _decode_control_message(raw).get("type") == "write_probe"
            for _, raw in control.sent
        )
    )
    if outcome == "terminal":
        # The Guard's reply and a completed write may be observed in one poll.
        # The destination is still held, so this is not a late write.
        def guard_reply():
            control.recv = lambda: []
            agent.notifs["source"] = [
                _write_done_notification(handle, success=False),
                _write_done_notification(handle),
                _write_done_notification(handle, success=False),
            ]
            reply = _probe_ack(
                handle,
                source,
                sender_incarnation="guard",
                dead_incarnation="source",
            )
            return [(reply, control._clock())]

        control.recv = guard_reply
        assert _poll_until(kvcr, bool) == [
            (handle, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
        ]
        return
    now = 5.0
    if outcome == "raise":
        with pytest.raises(RuntimeError):
            _poll_until(kvcr, bool)
        assert [error.state for error in errors] == ["uncertain"]
    assert _poll_until(kvcr, bool) == [
        (handle, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
    ]
    # Let the metadata retry interval that the last probe started run out.
    now += 0.2
    kvcr.submit_hint(_router_hint(source), request_id="retry")
    other_handle = kvcr.deliver({key: [_mem_descriptor()]}, request_id="retry")
    _wait_until(
        lambda: any(
            _decode_control_message(raw).get("op_handle") == other_handle
            for _, raw in control.sent
        )
    )
    notifications = [
        _write_done_notification(handle, success=False, terminal=False),
        _write_done_notification(handle),
        _write_done_notification(handle, success=False, terminal=False),
        _write_done_notification(other_handle),
    ]
    if shutting_down:
        # Drain framework jobs, then resolve the old quarantine during close.
        agent.notifs["source"] = [_write_done_notification(other_handle)]
        assert _poll_until(kvcr, bool) == [(other_handle, _op_entries({key: True}))]
        with ThreadPoolExecutor(max_workers=1) as executor:
            closing = executor.submit(kvcr.close)
            _wait_until(lambda: kvcr._core._progress._startup_stage == "cleanup")
            if outcome == "shutdown_probe_reply":
                control.incoming.append(
                    _probe_ack(
                        handle,
                        source,
                        sender_incarnation="guard",
                        dead_incarnation="source",
                    )
                )
            else:
                agent.notifs["source"] = notifications
            closing.result(timeout=6)
        assert kvcr._core.is_quiescent()
    else:
        agent.notifs["source"] = notifications
    if outcome == "raise":
        with pytest.raises(RuntimeError):
            _poll_until(kvcr, bool)
    # Even a raising handler must not kill progress or lose another completion.
    if not shutting_down:
        assert _poll_until(kvcr, bool) == [(other_handle, _op_entries({key: True}))]
    if outcome == "log" or shutting_down:
        errors = [
            record.args[0]
            for record in caplog.records
            if record.args and getattr(record.args[0], "op_handle", None) == handle
        ]
    assert [error.state for error in errors] == ["uncertain", "quiesced"]
    for error in errors:
        assert error.op_handle == handle
        assert error.destination_regions == [_mem_descriptor()]
        assert error.destination_owner == "framework"
        assert error.source_blocks is error.source_owners is None
        assert "destination_owner='framework'" in str(error)
    kvcr.close()


def test_kvcr_target_ignores_unknown_op_handle_notification():
    """A write_done for an op_handle we never issued is dropped, not applied."""
    agent = FakeNixlAgent(metadata=b"target-md")
    control = FakeBytesControl()
    kvcr = _new_kvcr(agent, FakePrimaryPinning(), control)
    agent.notifs["source"] = [
        b"KVCR:"
        + msgspec.msgpack.encode(
            {"type": "write_done", "op_handle": 999, "success": True}
        )
    ]

    time.sleep(0.01)
    assert list(kvcr.poll_completed()) == []


@pytest.mark.parametrize("failure_source", ["control", "notification"])
def test_kvcr_receive_failure_is_logged(kvcr_caplog, failure_source):
    class FailingControl(FakeBytesControl):
        def recv(self) -> list[tuple[bytes, float]]:
            raise RuntimeError("receive failed")

    class FailingNotificationAgent(FakeNixlAgent):
        def get_new_notifs(self):
            raise RuntimeError("notification receive failed")

    agent = (
        FailingNotificationAgent(metadata=b"target-md")
        if failure_source == "notification"
        else FakeNixlAgent(metadata=b"target-md")
    )
    control = FailingControl() if failure_source == "control" else FakeBytesControl()
    _new_kvcr(agent, FakePrimaryPinning(), control)
    expected = f"{failure_source} receive failed"
    _wait_until(
        lambda: any(expected in record.getMessage() for record in kvcr_caplog.records)
    )

    assert any(
        expected in record.getMessage()
        for record in kvcr_caplog.records
        if record.levelno == logging.WARNING
    )


def test_kvcr_deliver_fails_closed_on_mixed_hint_sources():
    agent = FakeNixlAgent(metadata=b"target-md")
    control = FakeBytesControl()
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 16)]),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
    )
    key_a = _make_block_key(b"block-A", 0)
    key_b = _make_block_key(b"block-B", 0)
    kvcr.submit_hint(_router_hint("tcp://source-A:1"), request_id="req")
    kvcr.submit_hint(_router_hint("tcp://source-B:1"), request_id="req")

    op_handle = kvcr.deliver(
        {key_a: [_mem_descriptor()], key_b: [_mem_descriptor()]}, request_id="req"
    )

    assert list(kvcr.poll_completed()) == [
        (
            op_handle,
            _op_entries(
                dict.fromkeys(
                    (key_a, key_b), (OpEntryStatus.UNAVAILABLE, "hint_invalidated")
                )
            ),
        )
    ]
    assert control.sent == []


def test_kvcr_deliver_fails_closed_when_hint_source_missing():
    agent = FakeNixlAgent(metadata=b"target-md")
    control = FakeBytesControl()
    local, framework = ctypes.create_string_buffer(16), ctypes.create_string_buffer(16)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(framework, 16)],
    )
    key = _make_block_key(b"orphan", 0)

    op_handle = kvcr.deliver({key: [_mem_descriptor()]}, request_id="req")

    completed = list(kvcr.poll_completed())
    assert completed == [
        (op_handle, _op_entries({key: (OpEntryStatus.UNAVAILABLE, "hint_unavailable")}))
    ]
    assert control.sent == []

    # A rejected remote attempt must not hide a later local deposit.
    agent.state = "DONE"
    deposit = kvcr.deposit({key: [_mem_descriptor()]})
    assert dict(_poll_until(kvcr, bool))[deposit][key].success
    assert kvcr.query([key], "req") == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    delivery = kvcr.deliver({key: [_mem_descriptor()]}, "req")
    assert dict(_poll_until(kvcr, bool))[delivery][key].success


@pytest.mark.parametrize("select_with_query", [False, True])
@pytest.mark.parametrize("fail_remote", [False, True])
def test_kvcr_request_scoped_sources_survive_local_deposits(
    select_with_query, fail_remote
):
    agent = _CopyingWriteAgent(metadata=b"target-md")
    control = FakeBytesControl()
    local = ctypes.create_string_buffer(32)
    framework = ctypes.create_string_buffer(b"a" * 16 + b"b" * 16, 32)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        control,
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(eager_ctrl_connect=False),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(framework, 16, ":*")],
    )
    key = _make_block_key(b"shared-block", 0)
    kvcr.submit_hint(_router_hint("tcp://source-A:1"), request_id="req-a")
    kvcr.submit_hint(_router_hint("tcp://source-B:1"), request_id="req-b")

    def deliver_remote():
        previous = len(control.sent)
        handles = [
            kvcr.deliver({key: [_mem_descriptor(1, ":b")]}, request)
            for request in ("req-a", "req-b")
        ]

        def start_writes():
            return [
                endpoint
                for endpoint, raw in control.sent[previous:]
                if _decode_control_message(raw)["type"] == "start_write"
            ]

        _wait_until(lambda: len(start_writes()) == 2)
        assert start_writes() == ["tcp://source-A:1", "tcp://source-B:1"]
        # Remote deliveries are tracked per operation, not on block records.
        in_flight = {("target", handle) for handle in handles}
        assert in_flight <= set(kvcr._core._progress._in_flight_ops)
        assert in_flight.isdisjoint(_block_op_ids(kvcr))
        assert kvcr._core._outstanding_operations == 2
        agent.notifs["source"] = [
            _write_done_notification(handle) for handle in handles
        ]
        assert dict(_poll_until(kvcr, lambda done: len(done) == 2)) == {
            handle: _op_entries({key: True}) for handle in handles
        }
        assert kvcr._core._outstanding_operations == 0

    if select_with_query:
        for request in ("req-a", "req-b"):
            assert kvcr.query((key,), request) == [
                (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
            ]
    else:
        deliver_remote()

    agent.state = "DONE"
    deposit = kvcr.deposit(
        {key: [_mem_descriptor(0, ":a")]}, expected_layout=[":a", ":b"]
    )
    assert kvcr.query((key,), "req-a") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
    assert dict(_poll_until(kvcr, bool))[deposit][key].success
    assert kvcr.query((key,), "req-a") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
    assert kvcr.query((key,), "other") == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    deliver_remote()

    # A failed remote route must not silently switch to the partial local key.
    kvcr.submit_hint(_router_hint("tcp://different:1"), request_id="req-a")
    assert kvcr.query((key,), "req-a") == [(QueryStatus.MISS, None)]
    failed_probe = kvcr.probe((key,), "req-a", expected_layout=[":a"])
    assert (
        dict(kvcr.poll_completed())[failed_probe][key].status
        is OpEntryStatus.UNAVAILABLE
    )
    failed = kvcr.deliver({key: [_mem_descriptor(0, ":a")]}, "req-a")
    assert (
        dict(_poll_until(kvcr, bool))[failed][key].status is OpEntryStatus.UNAVAILABLE
    )
    kvcr.discard_hint("req-a")
    assert kvcr.query((key,), "req-a") == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr.query((key,), "req-b") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
    delivered = kvcr.deliver({key: [_mem_descriptor(0, ":a")]}, "req-a")
    assert dict(_poll_until(kvcr, bool))[delivered][key].success

    # A usable remote selection survives deposits until successful staging.
    rejected = kvcr.fetch([key], "req-b", expected_layout=[":a"])
    assert not dict(kvcr.poll_completed())[rejected][key].success
    assert kvcr.query([key], "req-b") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
    deposit = kvcr.deposit({key: [_mem_descriptor(1, ":b")]})
    assert dict(_poll_until(kvcr, bool))[deposit][key].success
    assert kvcr.query([key], "req-b") == [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]

    def probe_b() -> int:
        sent_before = len(control.sent)
        handle = kvcr.probe((key,), "req-b", expected_layout=[":a", ":b"])
        _wait_until(
            lambda: any(
                ep == "tcp://source-B:1"
                and _decode_control_message(raw)["type"] == "layout_probe"
                for ep, raw in control.sent[sent_before:]
            )
        )
        return handle

    # probe() follows the same remote preference as deliver() instead of
    # returning a false local hit while req-b is still routed to source-B,
    # and only encodes the preferred complete-local key once across submit+ack.
    encode_spy = Mock(wraps=kvcr._core._key_adapter.encode_to_router)
    kvcr._core._key_adapter.encode_to_router = encode_spy
    remote_probe = probe_b()
    assert encode_spy.call_count == 1
    control.incoming.append(
        _layout_probe_ack_message(remote_probe, "tcp://source-B:1", incarnation="b")
    )
    assert _poll_until(kvcr, bool) == [
        (remote_probe, _op_entries({key: (OpEntryStatus.UNAVAILABLE, "not_resident")}))
    ]
    assert encode_spy.call_count == 1
    delayed_probe = None
    if fail_remote:
        kvcr.submit_hint(_router_hint("tcp://different:1"), request_id="req-b")
        assert kvcr.query([key], "req-b") == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
        fallback_probe = kvcr.probe((key,), "req-b", expected_layout=[":a", ":b"])
        assert dict(kvcr.poll_completed())[fallback_probe] == _op_entries({key: True})
        framework[:] = b"\0" * 32
        delivered = kvcr.deliver(
            {key: [_mem_descriptor(0, ":a"), _mem_descriptor(1, ":b")]}, "req-b"
        )
        assert dict(_poll_until(kvcr, bool))[delivered][key].success
        assert framework.raw == b"a" * 16 + b"b" * 16
    else:
        # A probe of the original route can finish after fetch() selects local.
        delayed_probe = probe_b()
    staged = kvcr.fetch([key], "req-b", expected_layout=[":a", ":b"])
    claim = dict(kvcr.poll_completed())[staged][key].release_handle
    assert claim is not None
    if delayed_probe is not None:
        control.incoming.append(
            _layout_probe_ack_message(
                delayed_probe, "tcp://source-B:1", (key,), incarnation="b"
            )
        )
        assert _poll_until(kvcr, bool) == [(delayed_probe, _op_entries({key: True}))]
    assert kvcr.query([key], "req-b") == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    sent_before_local = len(control.sent)
    local_probe = kvcr.probe((key,), "req-b", expected_layout=[":a", ":b"])
    assert dict(kvcr.poll_completed())[local_probe] == _op_entries({key: True})
    assert len(control.sent) == sent_before_local
    assert kvcr.release([claim]) == [(claim, True)]


@pytest.mark.parametrize(
    ("eager_ctrl_connect", "missing_indices"),
    [
        (False, ()),
        (True, ()),
        (False, (1,)),
        (False, (0,)),
    ],
)
def test_remote_framework_dram_transfers_available_keys(
    eager_ctrl_connect: bool,
    missing_indices: tuple[int, ...],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KVCR_KEY_HISTORY", "1")
    caplog.set_level(logging.DEBUG, logger="kvcr.runtime.core")
    target_agent = FakeNixlAgent(metadata=b"target-md")
    source_agent = FakeNixlAgent(metadata=b"source-md")
    source_pinning = FakePrimaryPinning(missing_indices=missing_indices)
    target_control = FakeBytesControl("tcp://target:1")
    source_control = FakeBytesControl("tcp://source:1")
    target = _new_kvcr(
        target_agent,
        FakePrimaryPinning(),
        target_control,
        KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", 16)],
            enable_telemetry=True,
        ),
        key_adapter=_ConstantHashAdapter(),
        remote_options=RemoteFWDramOptions(
            eager_ctrl_connect=eager_ctrl_connect,
        ),
    )
    source = _new_kvcr(
        source_agent,
        source_pinning,
        source_control,
        KVCRConfig(
            nixl_agent_name="source",
            pool_layouts=[("", 16)],
            enable_telemetry=True,
        ),
        name="source",
        remote_options=RemoteFWDramOptions(backend="REMOTE"),
    )
    source._core._clock = lambda: 0.0
    source_op_handle = 17
    source._core._remote_fw_dram._next_source_op_id = source_op_handle
    keys = tuple(_make_block_key(b"k0", index) for index in range(3))
    completed_indices = [
        index for index in range(len(keys)) if index not in missing_indices
    ]

    target.submit_hint(_router_hint("tcp://source:1"), request_id="req")
    assert target.query(keys, "req") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
    ]

    if eager_ctrl_connect:
        _wait_until(lambda: len(target_control.sent) == 1)
        source_control.incoming.extend(message for _, message in target_control.sent)
        target_control.sent = []

    op_handle = target.deliver(
        {key: [_mem_descriptor(index)] for index, key in enumerate(keys)},
        request_id="req",
    )
    _start_write_sent(target_control)
    source_control.incoming.extend(message for _, message in target_control.sent)

    assert _poll_until(source, lambda _: bool(source_agent.xfers)) == []
    assert source_agent.xfer_backends == [["REMOTE"]]
    assert source_agent.xfers[0][3] == [
        (128 + index * 16, 16, 0) for index in completed_indices
    ]
    notification = source_agent.xfers[0][5]
    assert notification is not None

    source_agent.state = "DONE"
    assert _poll_until(source, lambda _: not _has_outstanding_operations(source)) == []
    assert source_pinning.unpins == ["pin"]

    target_agent.notifs["source"] = [notification]
    completed = _poll_until(target, bool)
    assert completed == [
        (
            op_handle,
            _op_entries(
                {
                    key: True
                    if index in completed_indices
                    else (OpEntryStatus.UNAVAILABLE, "not_resident")
                    for index, key in enumerate(keys)
                }
            ),
        )
    ]
    assert target.query(keys, "req") == [
        (QueryStatus.MISS, None)
        if index in missing_indices
        else (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
        for index in range(len(keys))
    ]
    (delivered,) = [
        r for r in _key_history(caplog) if r["event"] == "remote_deliver_completed"
    ]
    assert delivered["op"] == str(op_handle)
    assert delivered["key_sha256"] == ",".join(
        hashlib.sha256(keys[index]).hexdigest() for index in completed_indices
    )

    source_stats = source.get_stats()
    target_stats = target.get_stats()
    assert isinstance(source_stats, FakeTelemetryStats)
    assert isinstance(target_stats, FakeTelemetryStats)
    assert (
        "counter",
        TRANSFER_BYTES_METRIC,
        32,
        ("source_write",),
    ) in source_stats.records
    assert (
        "counter",
        TRANSFER_BLOCKS_METRIC,
        len(completed_indices),
        ("remote_deliver",),
    ) in target_stats.records
    events = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("KVCR_EVENT")
    ]
    source_ops = f"op={op_handle} source_op={source_op_handle}"
    assert any(
        "target_transfer_started" in event and "blocks=3 bytes=48" in event
        for event in events
    )
    assert any(
        "source_transfer_requested" in event
        and source_ops in event
        and "blocks=3 bytes=48" in event
        for event in events
    )
    completed = f"blocks={len(completed_indices)} bytes={16 * len(completed_indices)}"
    assert any(
        "source_transfer_completed" in event
        and source_ops in event
        and completed in event
        for event in events
    )
    unserved = f"not_resident:{len(missing_indices)}" if missing_indices else "-"
    assert any(
        "target_transfer_completed" in event
        and f"requested=3 {completed}" in event
        and event.endswith(f"unserved={unserved}")
        for event in events
    )
    assert any(
        "source_transfer_completed" in event and event.endswith(f"unserved={unserved}")
        for event in events
    )


def test_peer_reasons_are_limited_to_known_names():
    assert _known_reason("not_resident") == "not_resident"
    assert _known_reason("source_restarted") == "source_restarted"
    for reason in ("none", "unknown", "x" * 33, "bad\nline", 21, None):
        assert _known_reason(reason) is None


@pytest.mark.parametrize("observed", [None, "old", "newer"])
def test_dead_source_probe_refusal_names_the_restart(observed):
    endpoint = "tcp://source:1"
    backend = Mock(_refused_writes={}, _source_versions={endpoint: (1, observed)})
    dangling = _DanglingOps(backend)
    op = Mock(remote_ctrl_ep=endpoint, source_incarnation="old")
    progress = Mock(_in_flight_ops={("target", 7): op})
    dangling.handle_probe_ack(
        progress,
        _WriteProbeAck(
            op_handle=7,
            terminal=False,
            sender_control_endpoint=endpoint,
            sender_incarnation="new",
            dead_incarnation="old",
        ),
    )
    assert backend._refused_writes == {
        ("target", 7): {"success": False, "reason": "source_restarted"}
    }
    if observed == "newer":
        backend._update_source_incarnation.assert_not_called()
    else:
        backend._update_source_incarnation.assert_called_once_with(endpoint, "new")


def _unserved_counts(records) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = {}
    for _, name, value, labels in records:
        if name == UNSERVED_BLOCKS_METRIC:
            counts[labels] = counts.get(labels, 0) + value
    return counts


class _Peer:
    def __init__(self, name, slots=2, key_adapter=None, config=None):
        self.name = name
        self.primary = ctypes.create_string_buffer(b"a" * 16 + b"b" * 16, 32)
        self.local = ctypes.create_string_buffer(16 * slots)
        self.agent = _CopyingWriteAgent(metadata=name.encode())
        self.control = FakeBytesControl(f"tcp://{name}:1", answers=False)
        self.events, self.results = [], {}
        self.kvcr = _new_kvcr(
            self.agent,
            FakePrimaryPinning(),
            self.control,
            config=config,
            name=name,
            key_adapter=key_adapter,
            framework_regions=[
                _buffer_region(self.primary, 16),
                _buffer_region(self.primary, 16, ":*"),
            ],
            local_dram=LocalDramOptions(
                [("", ctypes.addressof(self.local), len(self.local))]
            ),
            inventory_sink=self.events.append,
        )
        self.now = 0.0
        self.kvcr._core._clock = lambda: self.now

    def ref(self, index=0, label=""):
        return _mem_descriptor(index, label=label, end_point_name=self.name)

    def deposit(self, key, index=0, protected=False):
        self.agent.state = "DONE"
        handle = self.kvcr.deposit({key: [self.ref(index)]}, no_evict=protected)
        result = dict(_poll_until(self.kvcr, bool))[handle][key]
        self.agent.state = "PROC"
        assert result.success
        return result.release_handle


class _Pair:
    """Use real buffers; forward control and completed fake-native notifications."""

    def __init__(self, source_config=None, target_config=None):
        self.source = _Peer("source", config=source_config)
        self.target = _Peer("target", config=target_config)
        self.offsets = [[0, 0], [0, 0]]
        self.delivered = set()

    def pump(self):
        for index, (peer, other) in enumerate(
            ((self.source, self.target), (self.target, self.source))
        ):
            peer.results.update(peer.kvcr.poll_completed())
            sent, notified = self.offsets[index]
            # Only what is addressed to the other peer arrives there; a message
            # addressed elsewhere (a third endpoint, or the sender itself) is lost.
            frames = peer.control.sent[sent:]
            notifications = peer.agent.sent_notifs[notified:]
            other.control.incoming.extend(
                raw for endpoint, raw in frames if endpoint == other.control.endpoint
            )
            other.agent.notifs.setdefault("peer", []).extend(
                raw for _, raw in notifications
            )
            self.offsets[index] = [sent + len(frames), notified + len(notifications)]
            for transfer, data in enumerate(peer.agent.xfers, 1):
                token = index, transfer
                if (
                    token not in self.delivered
                    and transfer in peer.agent.released_xfers
                ):
                    self.delivered.add(token)
                    if data[5] and peer.agent.state == "DONE":
                        other.agent.notifs.setdefault("peer", []).append(data[5])

    def until(self, predicate):
        def ready():
            self.pump()
            return predicate()

        _wait_until(ready, timeout=3)

    def idle(self):
        return not any(
            _has_outstanding_operations(peer.kvcr)
            or peer.kvcr._core._progress._in_flight_ops
            for peer in (self.source, self.target)
        )


@pytest.fixture
def pair(request):
    pair = _Pair(target_config=getattr(request, "param", None))
    yield pair
    pair.source.agent.state = pair.target.agent.state = "DONE"
    pair.until(pair.idle)


def test_expired_fetch_does_not_evict_another_cached_key(pair):
    """Expiry during the first allocation must prevent the next allocation."""
    target = pair.target
    cached = (BlockKey(b"cached-a"), BlockKey(b"cached-b"))
    for key in cached:
        target.deposit(key)
    now = [0.0]
    target.kvcr._core._clock = lambda: now[0]
    target.kvcr._core._key_adapter = _ConstantHashAdapter()
    target.kvcr.submit_hint(_router_hint(pair.source.control.endpoint), "req")

    def expire_after_eviction(event):
        if event.removed:
            now[0] = 1.5

    target.kvcr._core._inventory_sink_callback = expire_after_eviction
    handle = target.kvcr.fetch((BlockKey(b"new-a"), BlockKey(b"new-b")), "req")
    pair.until(lambda: handle in target.results and pair.idle())
    assert all(not entry.success for entry in target.results[handle].values())
    assert target.kvcr.query(cached).count((QueryStatus.HIT, CacheTier.LOCAL_G2)) == 1
    assert not any(
        _decode_control_message(raw)["type"] == "start_write"
        for _, raw in target.control.sent
    )


def test_expired_fetch_waiter_does_not_fail_request_advice(pair):
    """A failed deposit must not wake an expired fetch into a dead remote pull."""
    target = pair.target
    key = BlockKey(b"waiting")
    now = [0.0]
    target.kvcr._core._clock = lambda: now[0]
    target.kvcr._core._key_adapter = _ConstantHashAdapter()
    target.kvcr.submit_hint(_router_hint(pair.source.control.endpoint), "req")
    deposit = target.kvcr.deposit({key: [target.ref()]})
    fetch = target.kvcr.fetch((key,), "req")
    _wait_until(lambda: bool(target.agent.transfers))
    now[0] = 1.5
    target.agent.state = "DONE"
    pair.until(lambda: {deposit, fetch} <= target.results.keys() and pair.idle())
    assert not target.results[deposit][key].success
    assert not target.results[fetch][key].success
    assert not any(
        _decode_control_message(raw)["type"] == "start_write"
        for _, raw in target.control.sent
    )
    assert target.kvcr.query((key,), "req") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]


@pytest.mark.parametrize("endpoint", [None, "", 123, "self"])
def test_move_rejects_invalid_source_before_admission(pair, endpoint):
    """A cached self-move must never enqueue removal of its own copy."""
    target = pair.target
    key = BlockKey(b"cached")
    target.deposit(key)
    core = target.kvcr._core
    before = core._next_op_handle
    if endpoint == "self":
        endpoint = target.control.endpoint
    with pytest.raises(ValueError, match="move source"):
        core.fetch((key,), source_endpoint=endpoint, move=True)
    assert core._next_op_handle == before and not target.control.sent
    assert target.kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert core._block_record_map[key].local_dram.claim_count == 0


@pytest.mark.parametrize(
    "cached,protected,succeeds",
    [
        (0, False, True),
        (1, False, True),
        (2, False, True),
        (0, False, False),
        (1, False, False),
        (0, True, True),
        (1, True, True),
        (2, True, True),
    ],
)
def test_move_bytes_removal_protection_and_cache_hits(
    pair, cached, protected, succeeds
):
    source, target = pair.source, pair.target
    keys = (BlockKey(b"first"), BlockKey(b"second"))
    retentions = [source.deposit(key, i, protected) for i, key in enumerate(keys)]
    for index, key in enumerate(keys[:cached]):
        target.deposit(key, index)
    source.events.clear()
    target.events.clear()
    before = len(source.agent.xfers)
    handle = target.kvcr._core.fetch(
        keys, source_endpoint=source.control.endpoint, move=True
    )
    pair.until(lambda: len(source.agent.xfers) > before or handle in target.results)
    if not protected:
        pair.until(lambda: source.kvcr.query(keys) == [(QueryStatus.MISS, None)] * 2)
    else:
        assert source.kvcr.query(keys) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)] * 2
    source.agent.state = "DONE" if succeeds else "ERR"
    pair.until(lambda: handle in target.results)
    # Failed writes report first, then finish native cleanup before reopening.
    source.agent.state = "DONE"
    pair.until(pair.idle)
    results = target.results[handle]
    successful = [key for i, key in enumerate(keys) if i < cached or succeeds]
    assert [key for key in keys if results[key].success] == successful
    assert source.kvcr.query(keys) == [
        (QueryStatus.MISS, None)
        if key in successful and not protected
        else (QueryStatus.HIT, CacheTier.LOCAL_G2)
        for key in keys
    ]
    for index, key in enumerate(keys):
        result = results[key]
        if result.success:
            offset = result.descriptors[0].element_index * 16
            assert (
                target.local.raw[offset : offset + 16]
                == (b"a" if index == 0 else b"b") * 16
            )
            assert target.kvcr.release((result.release_handle,)) == [
                (result.release_handle, True)
            ]
        else:
            assert result.release_handle is None
    for peer, removed, expected in (
        (source, True, successful if not protected else []),
        (target, False, keys[cached:] if succeeds else []),
    ):
        assert Counter(
            key for e in peer.events if e.removed is removed for key in e.keys
        ) == Counter(expected)
    retained = [handle for handle in retentions if handle is not None]
    assert all(ok for _, ok in source.kvcr.release(retained))


@pytest.mark.parametrize("protected", [False, True])
def test_pending_removal_rejects_new_work_and_frees_after_reader(pair, protected):
    source = pair.source
    kvcr = source.kvcr
    key = BlockKey(b"reader")
    hashes = {key: 123, b"other": 456}
    kvcr._core._key_adapter = SimpleNamespace(encode_to_router=hashes.__getitem__)
    source.deposit(key)
    other = BlockKey(b"other")
    source.deposit(other, 1)
    fetched = kvcr.fetch((key,))
    claim = dict(kvcr.poll_completed())[fetched][key].release_handle
    kvcr.submit_hint(_router_hint(None, (123, 123), action_type="kv.invalidate"))
    assert kvcr.query((key,)) == [(QueryStatus.MISS, None)]
    handles = [
        kvcr.fetch((key,)),
        kvcr.deliver({key: [source.ref(1)]}),
        kvcr.deposit({key: [source.ref()]}, no_evict=protected),
    ]
    results = dict(kvcr.poll_completed())
    assert all(not results[handle][key].success for handle in handles)
    assert kvcr._core._invalidation_handler.has_pending()
    assert not any(event.removed for event in source.events)
    # A remote move of the pending key is unavailable; the readable one moves.
    target = pair.target
    moved = target.kvcr._core.fetch(
        (key, other), source_endpoint=source.control.endpoint, move=True
    )
    source.agent.state = "DONE"
    pair.until(lambda: moved in target.results)
    result = target.results[moved][key]
    assert (result.status, result.reason) == (OpEntryStatus.UNAVAILABLE, "not_resident")
    claim_other = target.results[moved][other].release_handle
    assert claim_other is not None
    assert target.kvcr.release((claim_other,)) == [(claim_other, True)]
    assert kvcr.release((claim,)) == [(claim, True)]
    pair.until(pair.idle)
    assert key not in kvcr._core._block_record_map
    assert not kvcr._core._invalidation_handler.has_pending()
    assert Counter(
        k for event in source.events if event.removed for k in event.keys
    ) == Counter((key, other))
    source.deposit(BlockKey(b"replacement"))
    assert kvcr.query((BlockKey(b"replacement"),)) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2)
    ]


def test_move_reports_a_block_the_source_lacks_as_not_resident(pair):
    source, target = pair.source, pair.target
    free, absent = BlockKey(b"free"), BlockKey(b"absent")
    source.deposit(free)
    source.agent.state = "DONE"
    moved = target.kvcr._core.fetch(
        (free, absent), source_endpoint=source.control.endpoint, move=True
    )
    pair.until(lambda: moved in target.results)
    assert target.results[moved][free].success
    result = target.results[moved][absent]
    assert (result.status, result.reason) == (
        OpEntryStatus.UNAVAILABLE,
        "not_resident",
    )


@pytest.mark.parametrize("incomplete", [False, True])
def test_move_rejects_busy_source_without_blocking_deposit(pair, incomplete):
    source, target = pair.source, pair.target
    key = BlockKey(b"busy")
    layout = ["", ":tail"] if incomplete else [""]
    source.agent.state = "DONE" if incomplete else "PROC"
    deposit = source.kvcr.deposit({key: [source.ref()]}, expected_layout=layout)
    _wait_until(lambda: bool(source.agent.xfers))
    if incomplete:
        assert dict(_poll_until(source.kvcr, bool))[deposit][key].success
    moved = target.kvcr._core.fetch(
        (key,),
        expected_layout=layout,
        source_endpoint=source.control.endpoint,
        move=True,
    )
    pair.until(lambda: moved in target.results)
    assert not target.results[moved][key].success
    assert target.results[moved][key].reason == Reason.NOT_RESIDENT
    assert not source.kvcr._core._invalidation_handler.has_pending()
    source.agent.state = "DONE"
    if incomplete:
        deposit = source.kvcr.deposit(
            {key: [source.ref(1, ":tail")]}, expected_layout=layout
        )
    pair.until(lambda: deposit in source.results)
    assert source.results[deposit][key].success
    assert source.kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]


def test_invalidation_preserves_an_already_admitted_remote_fetch(pair):
    source, target = pair.source, pair.target
    key = BlockKey(b"remote-reader")
    source.deposit(key)
    target.kvcr._core._key_adapter = _ConstantHashAdapter()
    target.kvcr.submit_hint(_router_hint(source.control.endpoint), "copy")
    before = len(source.agent.xfers)
    copied = target.kvcr.fetch((key,), "copy")
    pair.until(lambda: len(source.agent.xfers) > before)
    residency = source.kvcr._core._block_record_map[key].local_dram
    assert residency.source_readers == 1
    _invalidate(source.kvcr, (key,))
    assert source.kvcr.query((key,)) == [(QueryStatus.MISS, None)]
    assert source.kvcr._core._invalidation_handler.has_pending()
    inv_probe = source.kvcr.probe((key,))
    assert dict(source.kvcr.poll_completed())[inv_probe] == _op_entries({key: False})
    source.agent.state = "DONE"
    releases = source.kvcr._core._local_dram._pools._source_state.completions
    _wait_until(lambda: not releases.empty())
    # Submitting an empty probe must not apply the queued reader release.
    empty_probe = source.kvcr.probe(())
    assert source.kvcr._core._invalidation_handler.has_pending()
    assert key in source.kvcr._core._block_record_map
    rejected = source.kvcr.deliver({key: [source.ref()]}, "copy")
    pair.until(lambda: copied in target.results and pair.idle())
    assert source.results[empty_probe] == {}
    assert source.results[rejected] == _op_entries({key: False})
    result = target.results[copied][key]
    assert result.success
    assert target.local.raw[:16] == b"a" * 16
    assert key not in source.kvcr._core._block_record_map
    assert target.kvcr.release((result.release_handle,)) == [
        (result.release_handle, True)
    ]


@pytest.mark.parametrize(
    "pair",
    [
        KVCRConfig(
            nixl_agent_name="target", pool_layouts=[("", 16)], enable_telemetry=True
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    ("action", "outcome"),
    [("kv.fetch", "success"), ("kv.evict_on_fetch", "unavailable")],
)
def test_probe_uses_delivery_hint_eligibility(pair, action, outcome):
    source, target = pair.source, pair.target
    key, request = BlockKey(b"unadvertised"), "load"
    source.deposit(key)
    source.agent.state = target.agent.state = "DONE"
    target.kvcr._core._key_adapter = _ConstantHashAdapter()
    target.kvcr.submit_hint(
        _router_hint(source.control.endpoint, (999,), action_type=action), request
    )
    assert target.kvcr.query((key,), request) == [(QueryStatus.MISS, None)]

    transfers_before = len(source.agent.xfers)
    probe = target.kvcr.probe((key,), request, expected_layout=[""])
    pair.until(lambda: probe in target.results)
    assert len(source.agent.xfers) == transfers_before
    assert ("remote_layout_probe", outcome) in _duration_labels(
        target.kvcr.get_stats().records
    )
    delivery = target.kvcr.deliver({key: [target.ref()]}, request)
    pair.until(lambda: delivery in target.results)
    assert target.results[probe][key].success == target.results[delivery][key].success
    assert target.results[delivery][key].success == (action == "kv.fetch")


def test_probe_verifies_local_and_remote_layouts_without_transfer(pair):
    """Probe ready pieces on the selected G2 path without moving KV."""
    source, target = pair.source, pair.target
    local_only, partial_key, missing = (
        BlockKey(b"local-only"),
        BlockKey(b"partial-local"),
        BlockKey(b"remote-no"),
    )

    def run_probe(*args, **kwargs):
        handle = target.kvcr.probe(*args, **kwargs)
        pair.until(lambda: handle in target.results and pair.idle())
        return target.results[handle]

    def deposit_layout(peer, key, refs):
        handle = peer.kvcr.deposit({key: refs}, expected_layout=["", ":tail"])
        pair.until(lambda: handle in peer.results)
        assert peer.results[handle][key].success

    # Seed source before target has a local copy to test remote mismatch directly.
    target.agent.state = source.agent.state = "DONE"
    deposit_layout(source, partial_key, [source.ref(0, ""), source.ref(1, ":tail")])

    target.kvcr._core._key_adapter = _ConstantHashAdapter()
    target.kvcr.submit_hint(_router_hint(source.control.endpoint), request_id="probe")
    xfers_before = len(source.agent.xfers)

    assert run_probe(
        (partial_key, missing), request_id="probe", expected_layout=[":other"]
    ) == _op_entries(
        {
            partial_key: (OpEntryStatus.FAILED, "layout_mismatch"),
            missing: (OpEntryStatus.UNAVAILABLE, "not_resident"),
        }
    )
    assert target.kvcr.query((missing,), "probe") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]

    # Local-only probes and a mixed batch (local hit + remote hit in one completion).
    target.deposit(local_only)
    target.agent.state = "DONE"
    assert run_probe((local_only, missing)) == _op_entries(
        {local_only: True, missing: (OpEntryStatus.UNAVAILABLE, "not_resident")}
    )
    assert run_probe(
        (local_only,), request_id="probe", expected_layout=[":other"]
    ) == _op_entries({local_only: (OpEntryStatus.FAILED, "layout_mismatch")})
    assert run_probe(
        (local_only, partial_key), request_id="probe", expected_layout=[""]
    ) == _op_entries({local_only: True, partial_key: True})
    assert run_probe((partial_key,), request_id="probe") == _op_entries(
        {partial_key: True}
    )

    # The remote hit must not steer delivery away from a piece deposited later.
    target.primary[:16] = b"c" * 16
    deposit_layout(target, partial_key, [target.ref()])
    assert len(source.agent.xfers) == xfers_before
    target.primary[:16] = b"\0" * 16
    delivery = target.kvcr.deliver({partial_key: [target.ref()]}, "probe")
    pair.until(lambda: delivery in target.results)
    assert target.results[delivery] == _op_entries({partial_key: True})
    assert target.primary.raw[:16] == b"c" * 16
    assert len(source.agent.xfers) == xfers_before

    # A partial local copy is the normal delivery route without a remote selection.
    target.kvcr.submit_hint(_router_hint(source.control.endpoint), request_id="tail")
    sent = len(target.control.sent)
    for layout in (None, [":tail"]):
        assert run_probe((partial_key,), "tail", expected_layout=layout) == _op_entries(
            {partial_key: (OpEntryStatus.UNAVAILABLE, "not_resident")}
        )
    assert run_probe((partial_key,), "tail", expected_layout=[""]) == _op_entries(
        {partial_key: True}
    )
    assert not any(
        _decode_control_message(raw)["type"] == "layout_probe"
        for _, raw in target.control.sent[sent:]
    )
    assert len(source.agent.xfers) == xfers_before
    delivery = target.kvcr.deliver({partial_key: [target.ref(1, ":tail")]}, "tail")
    assert ("local_deliver", delivery) in (
        target.kvcr._core._local_dram._pending_deliver_ops
    )
    assert delivery not in target.results
    deposit_layout(target, partial_key, [target.ref(1, ":tail")])
    pair.until(lambda: delivery in target.results)
    assert target.results[delivery] == _op_entries({partial_key: True})
    assert len(source.agent.xfers) == xfers_before


def test_fresh_probe_succeeds_after_peer_replacement(pair, monkeypatch):
    source, target = pair.source, pair.target
    kvcr = target.kvcr
    backend = kvcr._core._remote_fw_dram
    monkeypatch.setattr(
        backend, "_options", RemoteFWDramOptions(eager_ctrl_connect=False)
    )
    kvcr._core._key_adapter = _ConstantHashAdapter()
    key = BlockKey(b"k-probe")
    endpoint = source.control.endpoint
    source.deposit(key)
    source.agent.state = target.agent.state = "DONE"
    kvcr.submit_hint(_router_hint(endpoint), request_id="initial")
    delivery = kvcr.deliver({key: [target.ref()]}, "initial")
    pair.until(lambda: delivery in target.results and pair.idle())
    assert target.results[delivery][key].success
    old_incarnation = backend._dangling_ops.sources[endpoint]

    source.kvcr.close()
    pair.source = new_source = _Peer("source")
    pair.offsets[0] = [0, 0]
    pair.delivered.clear()
    new_source.primary[:16] = b"b" * 16
    new_source.deposit(key)
    new_source.agent.state = "DONE"

    kvcr.submit_hint(_router_hint(endpoint), request_id="fresh")
    probe = kvcr.probe((key,), "fresh", expected_layout=[""])
    pair.until(lambda: probe in target.results)
    assert target.results[probe] == _op_entries({key: True})
    assert backend._dangling_ops.sources[endpoint] == old_incarnation

    delivery = kvcr.deliver({key: [target.ref()]}, "fresh")
    pair.until(lambda: delivery in target.results and pair.idle())
    assert target.results[delivery][key].success
    assert target.primary.raw[:16] == b"b" * 16


def _submit_layout_probe(peer: _Peer, key: BlockKey) -> int:
    peer.control.sent.clear()
    handle = peer.kvcr.probe((key,), request_id="r1", expected_layout=[""])
    _wait_until(
        lambda: any(
            _decode_control_message(raw)["type"] == "layout_probe"
            for _, raw in peer.control.sent
        )
    )
    return handle


def _learn_peer(peer, endpoint, incarnation):
    peer.control.incoming.append(
        msgspec.msgpack.encode(
            {
                "type": "target_metadata_ack",
                "sender_control_endpoint": endpoint,
                "sender_incarnation": incarnation,
            }
        )
    )
    backend = peer.kvcr._core._remote_fw_dram
    _wait_until(lambda: backend._dangling_ops.sources.get(endpoint) == incarnation)


def _wait_for_layout_probe_progress(peer, handle):
    _wait_until(
        lambda: ("layout_probe", handle) not in peer.kvcr._core._progress._in_flight_ops
    )


@pytest.mark.parametrize(
    "before_poll", [False, True], ids=["before-reply", "before-poll"]
)
@pytest.mark.parametrize(
    "late_metadata", [False, True], ids=["replaced", "late-old-ack"]
)
def test_probe_rejects_reply_from_superseded_peer(before_poll, late_metadata):
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    _learn_peer(peer, endpoint, "old")
    handle = _submit_layout_probe(peer, key)

    reply = _layout_probe_ack_message(handle, endpoint, (key,), incarnation="old")
    if before_poll:
        peer.control.incoming.append(reply)
        _wait_for_layout_probe_progress(peer, handle)
    _learn_peer(peer, endpoint, "new")
    if late_metadata:
        _learn_peer(peer, endpoint, "old")
    if not before_poll:
        peer.control.incoming.append(reply)
    assert _poll_until(peer.kvcr, bool) == [
        (handle, _op_entries({key: (OpEntryStatus.ABORTED, "source_restarted")}))
    ]
    assert peer.kvcr.query((key,), "r1") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]


def test_unreplied_probe_times_out_after_peer_replacement():
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    _learn_peer(peer, endpoint, "old")
    handle = _submit_layout_probe(peer, key)

    timeout = peer.kvcr._core.config.operation_timeout_ms / 1000
    peer.now = timeout / 2
    _learn_peer(peer, endpoint, "new")
    assert not list(peer.kvcr.poll_completed())

    peer.now = timeout
    assert _poll_until(peer.kvcr, bool) == [
        (handle, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
    ]


@pytest.mark.parametrize("learn_before_reply", [True, False])
@pytest.mark.parametrize("matches", [True, False])
def test_first_metadata_matches_in_flight_probe(learn_before_reply, matches):
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    handle = _submit_layout_probe(peer, key)
    learned = "worker" if matches else "other"
    if learn_before_reply:
        _learn_peer(peer, endpoint, learned)
    peer.control.incoming.append(
        _layout_probe_ack_message(handle, endpoint, (key,), incarnation="worker")
    )
    if not learn_before_reply:
        _wait_for_layout_probe_progress(peer, handle)
        _learn_peer(peer, endpoint, learned)
    expected = True if matches else (OpEntryStatus.ABORTED, "source_restarted")
    assert _poll_until(peer.kvcr, bool) == [(handle, _op_entries({key: expected}))]


@pytest.mark.parametrize(
    ("sender", "reason", "ack_first"),
    [
        ("worker", "metadata_required", True),
        ("worker", None, True),
        ("replacement", "metadata_required", True),
        ("replacement", "metadata_required", False),
        ("replacement", "refused", True),
    ],
)
def test_write_refusal_fences_old_probes_but_not_fresh_ones(sender, reason, ack_first):
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    peer.kvcr.submit_hint(_router_hint(endpoint), "write")
    _learn_peer(peer, endpoint, "worker")
    write = peer.kvcr.deliver({key: [peer.ref()]}, "write")
    frame = _start_write_sent(peer.control)
    assert frame["source_incarnation"] == "worker"
    wire_handle = frame["op_handle"]
    handle = _submit_layout_probe(peer, key)

    peer.control.incoming.append(
        msgspec.msgpack.encode(
            _metadata_refusal(
                endpoint,
                wire_handle,
                reason=reason,
                sender_incarnation=sender,
            )
        )
    )
    retry = reason == "metadata_required"
    peer.control.incoming.append(
        _layout_probe_ack_message(handle, endpoint, (key,), incarnation="worker")
    )
    # The positive probe result must not depend on a metadata refresh ACK.
    results = dict(
        _poll_until(peer.kvcr, lambda items: len(items) == (1 if retry else 2))
    )
    expected_probe = (
        True if sender == "worker" else (OpEntryStatus.ABORTED, "source_restarted")
    )
    assert results[handle] == _op_entries({key: expected_probe})
    if retry:
        frame = _start_write_sent(peer.control)
        assert frame["source_incarnation"] == sender and frame["target_agent_metadata"]
        if sender == "replacement":
            backend = peer.kvcr._core._remote_fw_dram
            assert endpoint not in backend._dangling_ops.sources
            assert endpoint not in backend._metadata_acked_sources
        fresh = _submit_layout_probe(peer, key)
        if ack_first:
            _learn_peer(peer, endpoint, sender)
        peer.control.incoming.append(
            _layout_probe_ack_message(fresh, endpoint, (key,), incarnation=sender)
        )
        if not ack_first:
            _wait_for_layout_probe_progress(peer, fresh)
            _learn_peer(peer, endpoint, sender)
        peer.agent.notifs["source"] = [_write_done_notification(wire_handle)]
        assert dict(_poll_until(peer.kvcr, lambda items: len(items) == 2)) == {
            fresh: _op_entries({key: True}),
            write: _op_entries({key: True}),
        }
    else:
        assert results[write] == _op_entries({key: (OpEntryStatus.ABORTED, "refused")})
        backend = peer.kvcr._core._remote_fw_dram
        assert endpoint not in backend._dangling_ops.sources
        assert endpoint not in backend._metadata_acked_sources
    assert peer.kvcr.query((key,), "r1") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ]


def test_probe_reply_does_not_refresh_write_metadata():
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    backend = peer.kvcr._core._remote_fw_dram
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    handle = _submit_layout_probe(peer, key)
    peer.control.incoming.extend(
        (
            _layout_probe_ack_message(handle, "tcp://other:9", incarnation="other"),
            _layout_probe_ack_message(handle, endpoint, (key,), incarnation="worker"),
            _layout_probe_ack_message(handle, endpoint, incarnation="worker"),
        )
    )
    assert _poll_until(peer.kvcr, bool) == [(handle, _op_entries({key: True}))]
    assert not _has_outstanding_operations(peer.kvcr)
    assert peer.kvcr.poll_completed() == []
    for address in (endpoint, "tcp://other:9"):
        assert address not in backend._source_answered_at
        assert address not in backend._metadata_acked_sources
        assert address not in backend._dangling_ops.sources


@pytest.mark.parametrize("confirmed_worker", [None, "replacement", "newer"])
def test_guard_ack_after_metadata_retry_rejects_dead_worker_probe(confirmed_worker):
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://source:1", BlockKey(b"old-write")
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    _learn_peer(peer, endpoint, "old")
    old_write = peer.kvcr.deliver({key: [peer.ref()]}, "r1")
    frame = _start_write_sent(peer.control)
    assert frame["source_incarnation"] == "old"
    wire_handle = frame["op_handle"]
    peer.control.incoming.append(
        msgspec.msgpack.encode(
            _metadata_refusal(endpoint, wire_handle, sender_incarnation="replacement")
        )
    )
    retry = _start_write_sent(peer.control, index=1)
    assert retry["source_incarnation"] == "replacement"
    probe = _submit_layout_probe(peer, key)
    peer.control.incoming.append(
        _layout_probe_ack_message(probe, endpoint, (key,), incarnation="replacement")
    )
    _wait_for_layout_probe_progress(peer, probe)

    peer.now += peer.kvcr._core.config.operation_timeout_ms / 1000
    _wait_until(
        lambda: any(
            _decode_control_message(raw)["type"] == "write_probe"
            for _, raw in peer.control.sent
        )
    )
    if confirmed_worker:
        _learn_peer(peer, endpoint, confirmed_worker)
    peer.control.incoming.append(
        _probe_ack(
            wire_handle,
            endpoint,
            sender_incarnation="guard",
            dead_incarnation="replacement",
        )
    )
    # Observe the Guard update before the owner consumes the queued probe result.
    _wait_until(
        lambda: ("target", wire_handle) not in peer.kvcr._core._progress._in_flight_ops
    )
    assert dict(_poll_until(peer.kvcr, lambda items: len(items) == 2)) == {
        old_write: _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}),
        probe: _op_entries({key: (OpEntryStatus.ABORTED, "source_restarted")}),
    }
    peer.control.sent.clear()
    peer.kvcr.submit_hint(_router_hint(endpoint), "r2")
    next_write = peer.kvcr.deliver({key: [peer.ref()]}, "r2")
    assert _start_write_sent(peer.control)["source_incarnation"] == (
        "newer" if confirmed_worker == "newer" else "guard"
    )
    peer.agent.notifs["source"] = [_write_done_notification(next_write)]
    assert _poll_until(peer.kvcr, bool) == [(next_write, _op_entries({key: True}))]


@pytest.mark.parametrize("sender", ["worker", "replacement"])
def test_write_probe_ack_updates_probe_freshness_without_quiescing_write(sender):
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    kvcr = peer.kvcr
    core = kvcr._core
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    kvcr.submit_hint(_router_hint(endpoint), "r1")
    _learn_peer(peer, endpoint, "worker")
    write = kvcr.deliver({key: [peer.ref()]}, "r1")
    wire_handle = _start_write_sent(peer.control)["op_handle"]
    write_id = ("target", wire_handle)
    in_flight = core._progress._in_flight_ops
    timeout = core.config.operation_timeout_ms / 1000
    peer.now = timeout / 2
    probe = _submit_layout_probe(peer, key)
    peer.now = timeout
    _wait_until(
        lambda: any(
            _decode_control_message(raw)["type"] == "write_probe"
            for _, raw in peer.control.sent
        )
    )
    try:
        peer.control.incoming.extend(
            (
                _layout_probe_ack_message(
                    probe, endpoint, (key,), incarnation="worker"
                ),
                _probe_ack(wire_handle, endpoint, sender_incarnation=sender),
            )
        )
        expected = (
            True if sender == "worker" else (OpEntryStatus.ABORTED, "source_restarted")
        )
        assert _poll_until(kvcr, bool) == [(probe, _op_entries({key: expected}))]
        assert write_id in in_flight
        assert core._remote_fw_dram._dangling_ops.sources[endpoint] == "worker"
        peer.now = core.config.abandon_timeout_ms / 1000
        assert _poll_until(kvcr, bool) == [
            (write, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
        ]
        assert write_id in in_flight  # The destination is still quarantined.
    finally:
        peer.agent.notifs["source"] = [_write_done_notification(wire_handle)]
        _wait_until(lambda: write_id not in in_flight)


def test_probe_burst_replies_while_reader_lock_is_held():
    peer = _Peer("source", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://target:1", BlockKey(b"ready")
    peer.deposit(key)
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    outgoing = BlockKey(b"outgoing")
    probe = _submit_layout_probe(peer, outgoing)
    timeout = peer.kvcr._core.config.operation_timeout_ms / 1000
    layouts = [(), ("",), (":missing",)]
    acks = []

    def all_replied():
        acks[:] = [
            frame
            for _, raw in peer.control.sent
            if (frame := _decode_control_message(raw))["type"] == "layout_probe_ack"
        ]
        return len(acks) == 65

    # Exceed the old retry queue's capacity while the reader lock stays held.
    with peer.kvcr._core._local_dram._pools._source_state.lock:
        peer.control.incoming.extend(
            msgspec.msgpack.encode(
                _LayoutProbe(
                    op_handle=handle,
                    sender_control_endpoint=endpoint,
                    keys=(key, BlockKey(b"absent")),
                    key_layout=layouts[handle % len(layouts)],
                )
            )
            for handle in range(65)
        )
        _wait_until(all_replied)
        peer.now = timeout
        _wait_for_layout_probe_progress(peer, probe)
    assert _poll_until(peer.kvcr, bool) == [
        (probe, _op_entries({outgoing: (OpEntryStatus.TIMEOUT, "deadline")}))
    ]
    for handle, ack in enumerate(acks):
        mismatch = layouts[handle % len(layouts)] == (":missing",)
        assert ack["op_handle"] == handle
        assert ack.get("present_keys", []) == ([] if mismatch else [key])
        assert ack.get("mismatched_keys", []) == ([key] if mismatch else [])


@pytest.mark.parametrize("scope", ["remote_layout_probe", "control_layout_probe_ack"])
def test_probe_telemetry_exception_does_not_lose_completions(scope, monkeypatch):
    peer = _Peer(
        "target",
        key_adapter=_ConstantHashAdapter(),
        config=KVCRConfig(
            pool_layouts=[("", 16)], enable_telemetry=True, nixl_agent_name="target"
        ),
    )
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    peer.kvcr.submit_hint(_router_hint(endpoint), "r1")
    stats = peer.kvcr._core._stats
    observe = stats.observe_histogram

    def fail_probe_metric(name, value, labels):
        if labels[0] == scope:
            raise RuntimeError("telemetry unavailable")
        observe(name, value, labels)

    monkeypatch.setattr(stats, "observe_histogram", fail_probe_metric)
    handles = [_submit_layout_probe(peer, key) for _ in range(2)]
    peer.control.incoming.extend(
        _layout_probe_ack_message(handle, endpoint, (key,), incarnation="worker")
        for handle in handles
    )
    assert _poll_until(peer.kvcr, lambda items: len(items) == 2) == [
        (handle, _op_entries({key: True})) for handle in handles
    ]
    assert not _has_outstanding_operations(peer.kvcr)
    assert peer.kvcr.poll_completed() == []


def test_probe_timeout_send_error_and_shutdown(monkeypatch):
    """An accepted ack beats the deadline; late acks and pre-send expiry time out."""
    peer = _Peer("target", key_adapter=_ConstantHashAdapter())
    endpoint, key = "tcp://source:1", BlockKey(b"k-probe")
    backend = peer.kvcr._core._remote_fw_dram
    in_flight = peer.kvcr._core._progress._in_flight_ops
    timeout_s = peer.kvcr._core.config.operation_timeout_ms / 1000
    try:
        peer.kvcr.submit_hint(_router_hint(endpoint), request_id="r1")

        late = _submit_layout_probe(peer, key)
        peer.now += timeout_s
        peer.control.incoming.append(
            _layout_probe_ack_message(late, endpoint, (key,), incarnation="worker")
        )
        assert _poll_until(peer.kvcr, bool) == [
            (late, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
        ]
        assert peer.kvcr.query((key,), "r1") == [
            (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
        ]
        assert not _has_outstanding_operations(peer.kvcr)

        on_time = _submit_layout_probe(peer, key)
        accept_ack = backend._handle_layout_probe_ack

        def accept_then_advance_clock(progress, payload):
            accept_ack(progress, payload)
            peer.now += timeout_s

        with monkeypatch.context() as clock:
            clock.setattr(
                backend, "_handle_layout_probe_ack", accept_then_advance_clock
            )
            peer.control.incoming.append(
                _layout_probe_ack_message(
                    on_time, endpoint, (key,), incarnation="worker"
                )
            )
            assert _poll_until(peer.kvcr, bool) == [(on_time, _op_entries({key: True}))]

        peer.control.sent.clear()
        peer.control.send_result = False
        progress = peer.kvcr._core._progress
        submit = progress.submit

        def submit_expired(item):
            peer.now += timeout_s
            submit(item)

        with monkeypatch.context() as clock:
            clock.setattr(progress, "submit", submit_expired)
            pre_expired = peer.kvcr.probe((key,), request_id="r1", expected_layout=[""])
        assert _poll_until(peer.kvcr, bool) == [
            (pre_expired, _op_entries({key: (OpEntryStatus.TIMEOUT, "deadline")}))
        ]
        assert not any(
            _decode_control_message(raw)["type"] == "layout_probe"
            for _, raw in peer.control.sent
        )
        _learn_peer(peer, endpoint, "worker")
        answered_at = backend._source_answered_at[endpoint]
        send_err = peer.kvcr.probe((key,), request_id="r1", expected_layout=[""])
        assert _poll_until(peer.kvcr, bool) == [
            (send_err, _op_entries({key: (OpEntryStatus.FAILED, "control_error")}))
        ]
        assert endpoint in backend._metadata_acked_sources
        assert backend._source_answered_at[endpoint] == answered_at
        peer.control.send_result = True
        _submit_layout_probe(peer, key)
        peer.kvcr.close()
        assert not any(op_id[0] == "layout_probe" for op_id in in_flight)
    finally:
        peer.kvcr.close()
