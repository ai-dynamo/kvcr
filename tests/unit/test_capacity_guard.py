# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Capacity-only Guard: lazy layout from the first writer, the hint-completed ack."""

import json
import os
import time
from unittest.mock import Mock

import msgspec
import pytest
from _kvcr_test_utils import _PrefixAdapter, _record_hint_results
from test_guard import _TEST_SPEC, _fake_attachment, _Journal
from test_hints_fetch import _KEY, _envelope, _idle, _independent
from test_kvcr_remote_target import _Pair

from kvcr.backends.remote_ops import (
    _FetchGroup,
    _KeysToFetch,
    _StartWrite,
    _TargetMetadata,
)
from kvcr.hints.hint_handler import (
    _HintFetch,
    _IndependentHintHandler,
    _PendingHint,
)
from kvcr.hints.results import HintResult, HintStatus
from kvcr.runtime.control_channels import KVCRServiceError
from kvcr.service import guard as guard_module
from kvcr.service import server
from kvcr.service.guard import (
    _FirstWriterGate,
    _Guard,
    _JsonlInventorySink,
    _Phase,
)
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    OpEntryResult,
    OpEntryStatus,
    QueryStatus,
)

_LAYOUT = [("", 16)]
_DIGEST = "model-a"


def _request(
    endpoint="tcp://w1:1",
    incarnation="i1",
    layouts=_LAYOUT,
    digest=_DIGEST,
) -> bytes:
    return msgspec.msgpack.encode(
        _KeysToFetch(
            action_id="a",
            message_id="m",
            move=False,
            groups=(_FetchGroup((b"k",), (1,), ("",), (16,)),),
            sender_control_endpoint=endpoint,
            sender_incarnation=incarnation,
            pool_layouts=layouts,
            compatibility_digest=digest,
        )
    )


_START_WRITE = msgspec.msgpack.encode(
    _StartWrite(op_handle=1, remaining_timeout_ms=1.0, keys=(), dst_descriptors=())
)
_METADATA = msgspec.msgpack.encode(_TargetMetadata())


class _Channel:
    endpoint = "tcp://guard:7"

    def __init__(self):
        self.incoming: list[bytes] = []
        self.initialized = 0
        self.closed = False

    def initialize(self):
        self.initialized += 1

    def recv(self):
        incoming, self.incoming = self.incoming, []
        return [(message, 0.0) for message in incoming]

    def wait_for_input(self, wake_fd, timeout):
        return False

    def close(self):
        self.closed = True


def _capacity_guard(advertise="guard") -> _Guard:
    return _Guard(
        _TEST_SPEC,
        None,
        compatibility_digest=None,
        pool_sizes_bytes=(_TEST_SPEC.data_bytes,),
        control=("0.0.0.0", 7, advertise),
    )


@pytest.fixture
def capacity(monkeypatch):
    """A capacity-only Guard with a fake channel and a mocked core, no thread."""
    core = Mock(_block_record_map={})
    monkeypatch.setattr("kvcr.service.guard._KVCRCore", Mock(return_value=core))
    guard = _capacity_guard()
    channel = _Channel()
    guard._gate = _FirstWriterGate(channel)
    guard._gate.initialize()
    guard._control = guard._gate
    guard._recovery.attachment = _fake_attachment()
    guard._recovery._journal = _Journal()
    guard.channel, guard.mock_core = channel, core
    return guard


def _deliver(guard, *messages):
    guard.channel.incoming.extend(messages)
    guard._poll()


def _read(guard):
    return [message for message, _ in guard._gate.recv()]


def test_l1_first_write_configures_and_is_the_cores_first_read(capacity):
    _deliver(capacity, _request())
    assert capacity._failure is None and capacity._serving
    assert capacity._configured.pool_layouts == _LAYOUT
    assert capacity._recovery._compatibility_digest == _DIGEST
    capacity.mock_core.start.assert_called_once_with()
    assert capacity._phase is _Phase.STANDBY
    # The core's control is the gate, and the held request is its first read.
    bindings = guard_module._KVCRCore.call_args.args[1]
    assert bindings.framework_control is capacity._gate
    capacity._gate.initialize()  # the core's own initialize does not rebind
    assert capacity.channel.initialized == 1
    assert _read(capacity) == [_request()]


@pytest.mark.parametrize(
    "late",
    [
        # Larger than the 32-byte test pool, and one pool too many.
        _request("tcp://w2:1", layouts=[("", 64)]),
        _request("tcp://w2:1", layouts=[("", 16), ("b", 16)]),
    ],
    ids=["block_size", "pool_count"],
)
def test_l2_mismatched_writer_is_dropped_and_the_guard_lives(capacity, late):
    _deliver(capacity, _request())
    _read(capacity)
    capacity.channel.incoming.append(late)
    assert _read(capacity) == []
    assert capacity._failure is None
    # An unusable first layout configures nothing and kills nothing.
    other = _capacity_guard(advertise=None)
    assert other._gate.endpoint is None  # no advertise host: reflected routes
    other._gate = _FirstWriterGate(_Channel())
    other._gate._channel.incoming.append(late)
    assert not other._gate.take_first_writer(other._layout_fits)


def test_l3_two_first_writes_have_one_winner(capacity):
    first = _request("tcp://w1:1")
    second = _request("tcp://w2:1", layouts=[("", 32)])
    _deliver(capacity, first, second)
    assert capacity._configured.pool_layouts == _LAYOUT
    capacity.mock_core.start.assert_called_once_with()
    assert _read(capacity) == [first]


def test_l4_pre_init_messages_are_dropped(capacity):
    unlabelled = _request("tcp://w0:1", layouts=None, digest=None)
    _deliver(capacity, _START_WRITE, _METADATA, unlabelled)
    assert capacity._core is None and not capacity._serving
    assert capacity._failure is None
    _deliver(capacity, _request())
    # Only the first writer survives; nothing from before it is replayed.
    assert _read(capacity) == [_request()]
    # After setup other messages pass untouched (consumers, fetch-back).
    capacity.channel.incoming.extend([_START_WRITE, _METADATA])
    assert _read(capacity) == [_START_WRITE, _METADATA]
    # The peer dropped before setup was not remembered: it may still pass.
    capacity.channel.incoming.append(_request("tcp://w0:1"))
    assert len(_read(capacity)) == 1


@pytest.mark.parametrize(
    "endpoint,incarnation",
    [(None, "i0"), ("tcp://w0:1", None)],
    ids=["no-endpoint", "no-incarnation"],
)
def test_l5_first_write_without_a_sender_does_not_pin_the_layout(
    capacity, endpoint, incarnation
):
    # The core would refuse it as invalid_request: it must not fix the layout
    # or digest, so a later valid writer with another digest still wins.
    anonymous = _request(endpoint, incarnation, digest="model-b")
    _deliver(capacity, anonymous)
    assert capacity._gate.pool_layouts is None and not capacity._serving
    assert capacity._gate.dropped == {"invalid_sender": 1}
    _deliver(capacity, _request())
    assert capacity._serving
    assert capacity._recovery._compatibility_digest == _DIGEST
    assert _read(capacity) == [_request()]


def test_gate_drops_are_counted_and_warned_once_per_interval(capacity, caplog):
    caplog.set_level("WARNING", logger="kvcr.service.guard")
    _deliver(capacity, _START_WRITE, _START_WRITE)
    _deliver(capacity, _request())
    _read(capacity)
    wrong = _request("tcp://w2:1", digest="model-b")
    capacity.channel.incoming.extend([wrong, wrong, wrong])
    assert _read(capacity) == []
    gate = capacity._gate
    assert gate.dropped == {
        "before_first_writer": 2,
        "incompatible_digest": 1,
        "refused_peer": 2,
    }
    # One warning per reason within the interval, naming the peer and field.
    assert caplog.text.count("reason=before_first_writer") == 1
    assert caplog.text.count("reason=refused_peer") == 1
    assert "'tcp://w2:1', 'i1'" in caplog.text and "digest='model-b'" in caplog.text
    # Once the interval has passed, the next drop warns again with its total.
    gate._last_log["refused_peer"] -= guard_module._GATE_LOG_INTERVAL_SECONDS
    capacity.channel.incoming.append(wrong)
    assert _read(capacity) == []
    assert caplog.text.count("reason=refused_peer") == 2
    assert "(3 dropped for this reason so far)" in caplog.text


def test_d1_wrong_digest_is_refused_once_and_the_guard_lives(capacity):
    _deliver(capacity, _request())
    _read(capacity)
    wrong = _request("tcp://w2:1", digest="model-b")
    capacity.channel.incoming.append(wrong)
    assert _read(capacity) == []
    # Refusal is remembered for the peer, even if it later sends the right one.
    capacity.channel.incoming.append(_request("tcp://w2:1"))
    assert _read(capacity) == []
    assert capacity._failure is None


def test_d2_restarted_peer_revalidates_and_checked_peers_pass(capacity):
    _deliver(capacity, _request())
    _read(capacity)
    # Checked once: the same peer passes without the fields.
    bare = _request(layouts=None, digest=None)
    capacity.channel.incoming.append(bare)
    assert _read(capacity) == [bare]
    # A new incarnation at the same endpoint is checked again.
    restarted_bare = _request(incarnation="i2", layouts=None, digest=None)
    restarted_wrong = _request(incarnation="i2", digest="model-b")
    capacity.channel.incoming.extend([restarted_bare, restarted_wrong])
    assert _read(capacity) == []
    capacity.channel.incoming.append(_request(incarnation="i3"))
    assert len(_read(capacity)) == 1


def test_capacity_guard_refuses_claims(capacity):
    with pytest.raises(KVCRServiceError, match="capacity only"):
        capacity._reserve_claim()


def test_capacity_flags_parse_and_conflicts_fail(capsys):
    base = ["--socket-path", "s", "--pool-dir", "p", "--pool-sizes-gb", "1"]
    args = server._parse_args(
        [*base, "--guard-count", "1", "--control-port", "7",
         "--control-advertise-host", "10.0.0.1"]
    )  # fmt: skip
    assert (args.control_host, args.control_port, args.control_advertise_host) == (
        "0.0.0.0",
        7,
        "10.0.0.1",
    )
    assert args.compatibility_digest is None
    for bad in (
        [*base, "--guard-count", "1"],
        [*base, "--guard-count", "2", "--control-port", "7"],
        [*base, "--guard-count", "1", "--control-port", "7",
         "--compatibility-digest", "d"],
    ):  # fmt: skip
        with pytest.raises(SystemExit):
            server._parse_args(bad)


@pytest.fixture
def guard_pair(monkeypatch):
    """A worker (source) and a capacity-only Guard's core (target) whose control
    goes through an already-configured gate."""
    pair = _Pair()
    pair.source.kvcr._core._key_adapter = _PrefixAdapter()
    pair.source.deposit(_KEY)
    pair.target.control.close = lambda: None
    gate = _FirstWriterGate(pair.target.control)
    gate._initialized = True
    gate.pool_layouts, gate.compatibility_digest = _LAYOUT, _DIGEST
    target = pair.target.kvcr._core
    target._remote_fw_dram._control = target.framework_control = gate
    pair.gate = gate
    pair.target_reports = _record_hint_results(monkeypatch, pair.target.kvcr)
    return pair


def _set_digest(pair, digest):
    remote = pair.source.kvcr._core._remote_fw_dram
    remote._options = msgspec.structs.replace(
        remote._options, compatibility_digest=digest
    )


@pytest.mark.parametrize(
    "digest,copied", [(_DIGEST, True), (None, True), ("model-b", False)]
)
def test_prefetch_copies_to_the_guard_unless_the_digest_differs(
    guard_pair, digest, copied
):
    pair = guard_pair
    _set_digest(pair, digest)
    pair.source.agent.state = "DONE"
    hint = _independent("action", pair.target.control.endpoint, (123,), "kv.prefetch")
    pair.source.kvcr.submit_hint(_envelope(hint))
    hit = (QueryStatus.HIT, CacheTier.LOCAL_G2)
    if copied:
        pair.until(lambda: pair.target_reports)
        assert pair.target_reports[-1].status is HintStatus.COMPLETED
        assert pair.target.kvcr.query((_KEY,)) == [hit]
    else:
        # Wait for the gate's verdict on the source, not for idleness.
        pair.until(lambda: list(pair.gate._peers.values()) == [False])
        _idle(pair)
        assert not pair.target_reports
        assert pair.target.kvcr.query((_KEY,)) == [(QueryStatus.MISS, None)]
    _idle(pair)
    # A copy: the source keeps its block.
    assert pair.source.kvcr.query((_KEY,)) == [hit]


@pytest.mark.parametrize("adapter_less", [True, False], ids=["no-adapter", "adapter"])
def test_completed_prefetch_emits_a_completion_ack_line(
    guard_pair, tmp_path, adapter_less
):
    pair = guard_pair
    if adapter_less:
        # A Guard core has no key adapter: the hint's hash is the one indexed.
        # (A target adapter that disagrees with the hint rejects the copy.)
        pair.target.kvcr._core._key_adapter = None
    _set_digest(pair, _DIGEST)
    path = tmp_path / "inventory.jsonl"
    sink = _JsonlInventorySink(str(path), 0)
    pair.target.kvcr._core._hint_ack_sink = sink.ack
    pair.source.agent.state = "DONE"
    hint = _independent(
        "action", pair.target.control.endpoint, (123, 999), "kv.prefetch"
    )
    pair.source.kvcr.submit_hint(_envelope(hint))
    pair.until(lambda: pair.target_reports)
    _idle(pair)
    sink.close()
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {
            "guard_index": 0,
            "kind": "hint_completed",
            "action_type": "kv.prefetch",
            "action_id": "action",
            "message_id": "m1",
            # 999 never resolved at the source, so it never reached the Guard.
            "block_hashes": [123],
        }
    ]


def test_digestless_writer_is_checked_by_layout_only(capacity, caplog):
    caplog.set_level("INFO", logger="kvcr.service.guard")
    _deliver(capacity, _request())
    _read(capacity)
    matching = _request("tcp://vllm:1", digest=None)
    mismatched = _request("tcp://vllm2:1", layouts=[("", 8)], digest=None)
    capacity.channel.incoming.extend([matching, mismatched, matching])
    assert _read(capacity) == [matching, matching]
    assert caplog.text.count("by layout only") == 1
    # A digest-less first writer fixes the layout alone.
    gate = _FirstWriterGate(_Channel())
    gate._channel.incoming.append(_request(digest=None))
    assert gate.take_first_writer(lambda layouts: True)
    assert (gate.pool_layouts, gate.compatibility_digest) == (_LAYOUT, None)


def _settle(index, groups, outcomes):
    """Settle one request, one group per (hash, key); ``index`` is the core's map."""
    core = Mock()
    core._block_hash_map = index
    acks = []
    core._hint_ack_sink = lambda receipt, hashes: acks.append(hashes)
    receipt = HintResult(
        action_id="a",
        action_type="kv.prefetch",
        status=HintStatus.ACCEPTED,
        failures={},
    )
    pending = _PendingHint(receipt, len(groups), None)
    handler = _IndependentHintHandler(core)
    for (block_hash, key), outcome in zip(groups, outcomes, strict=True):
        handler._complete(
            _HintFetch(pending, {block_hash: BlockKey(key)}),
            {BlockKey(key): outcome},
        )
    return acks, pending


_OK = OpEntryResult(OpEntryStatus.SUCCESS)
_FAILED = OpEntryResult(OpEntryStatus.FAILED)
_GROUPS = [(1, b"k1"), (2, b"k2")]


@pytest.mark.parametrize(
    "index,outcomes,acked",
    [
        # Block 1 landed, then the Guard evicted it while group 2 was pending.
        ({2: b"k2"}, [_OK, _OK], [(2,)]),
        # Partial failure: only the landed group is acked.
        ({1: b"k1", 2: b"k2"}, [_OK, _FAILED], [(1,)]),
        # Nothing held, nothing acked.
        ({}, [_OK, _FAILED], []),
        # k1 was evicted and another key took its hash: not this request's block.
        ({1: b"other", 2: b"k2"}, [_OK, _OK], [(2,)]),
        # An ambiguous hash (several keys) cannot be fetched, so it is not acked.
        ({1: {b"k1", b"other"}, 2: b"k2"}, [_OK, _OK], [(2,)]),
    ],
    ids=["evicted", "partial-failure", "none-held", "hash-reused", "ambiguous"],
)
def test_ack_lists_only_blocks_this_request_still_holds(index, outcomes, acked):
    index = {
        h: (set(map(BlockKey, e)) if isinstance(e, set) else BlockKey(e))
        for h, e in index.items()
    }
    acks, pending = _settle(index, _GROUPS, outcomes)
    assert acks == acked
    failed = {2: "operation_failed"} if outcomes[1] is _FAILED else None
    assert (pending.receipt.failures or None) == failed


def test_inventory_sink_path_must_not_be_a_fifo(tmp_path):
    fifo = tmp_path / "sink.fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="FIFO"):
        server._PoolRegistry(
            tmp_path, 1, (1 << 20,), 4096, None, inventory_sink_path=str(fifo)
        )


def test_sink_refuses_a_fifo_created_after_startup(tmp_path):
    fifo = tmp_path / "late.fifo"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)  # so the open can succeed
    try:
        sink = _JsonlInventorySink(str(fifo), 0)
        sink(InventoryEvent((BlockKey(b"k"),), CacheTier.LOCAL_G2, False))
        deadline = time.monotonic() + 5
        while sink.failed == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        sink.close()
        assert sink.failed == 1
        # The sink's writer is closed, so an empty read is EOF (b""), not EAGAIN.
        assert os.read(reader, 4096) == b""  # nothing was written
    finally:
        os.close(reader)
