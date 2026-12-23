# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A capacity-only Guard: no claimant, layout pinned by the first writer."""

import ctypes
import json
import os
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    _HintAction,
    _recovered_record,
    _router_hint,
    _use_nixl_agent,
    _wait_until,
    free_port,
)
from test_guard import _TEST_DIGEST, _TEST_SPEC, _fake_attachment, _guard
from test_hints_fetch import _envelope, _independent
from test_kvcr_remote_target import _CopyingWriteAgent, _Pair, _Peer, _set_digest

from kvcr.backends.local_dram_pools import _SourceState
from kvcr.backends.remote_ops import _FetchGroup, _KeysToFetch, _TargetMetadata
from kvcr.runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from kvcr.service import guard as guard_module
from kvcr.service import residency as residency_module
from kvcr.service.residency import _ResidencyFeed
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus

_LAYOUT = [("", 16)]


def _key(block_hash, group=0, prefix=b""):
    """A block key as vLLM builds it; its hash is the last eight bytes of a digest."""
    return BlockKey(prefix + block_hash.to_bytes(8, "big") + group.to_bytes(4, "big"))


_KEY = _key(1)


def _offer(layouts=_LAYOUT, digest=_TEST_DIGEST, endpoint="tcp://worker:1"):
    size = layouts[0][1] if layouts else 16
    return msgspec.msgpack.encode(
        _KeysToFetch(
            action_id="copy",
            message_id="m1",
            move=False,
            groups=(_FetchGroup((_KEY,), (1,), ("",), (size,)),),
            sender_control_endpoint=endpoint,
            sender_incarnation="worker-process",
            pool_layouts=layouts,
            compatibility_digest=digest,
        )
    )


class _GuardPeer:
    """The Guard in a `_Pair`, with each poll standing in for its actor thread."""

    def __init__(self, **kwargs):
        self.agent = _CopyingWriteAgent(metadata=b"guard")
        self.control = FakeBytesControl("tcp://guard:1", answers=False)
        self.control.close = lambda: None
        self.results = {}
        self.kvcr = self
        self.memory = ctypes.create_string_buffer(_TEST_SPEC.mapping_bytes)
        self.guard = _guard(capacity_control=self.control, **kwargs)
        self.guard._recovery.attachment = _fake_attachment()
        self.guard._recovery.attachment.address = ctypes.addressof(self.memory)

    def poll_completed(self):
        with _use_nixl_agent(self.agent):
            self.guard._poll()
        assert self.guard._failure is None
        return ()


def _listed(path):
    return json.loads(path.read_bytes())["complete_native_ids"]


@pytest.fixture
def holding(monkeypatch, tmp_path):
    """A Guard that copied block 1, paired with a reader, and the Guard's feed."""
    monkeypatch.setattr(residency_module, "_WRITE_SECONDS", 0)
    path = tmp_path / "feed.json"
    pair = _Pair()
    guard = pair.target = _GuardPeer(residency_feed=_ResidencyFeed(path))
    writer, reader = pair.source, _Peer("reader")
    for peer in (writer, reader):
        _set_digest(peer, _TEST_DIGEST)
    writer.deposit(_KEY)
    writer.agent.state = guard.agent.state = "DONE"
    with closing(guard.guard):
        writer.kvcr.submit_hint(
            _envelope(_independent("copy", "tcp://guard:1", [1], "kv.prefetch"))
        )
        pair.until(
            lambda: (
                guard.guard._serving
                and guard.guard._core.query((_KEY,))
                == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
            )
        )
        pair.source = reader
        pair.offsets[0] = [0, 0]
        yield pair, path


def _read(reader):
    reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1,)), "read")
    return reader.kvcr.deliver({_KEY: [reader.ref(1)]}, request_id="read")


def _remove(guard):
    remove = _HintAction("drop", "kv.invalidate", "1.0", {"block_hashes": [1]})
    guard.guard._core.submit_hint(_envelope(remove))


def test_capacity_guard_pulls_an_offered_block_and_serves_it(holding):
    pair, path = holding
    reader, guard = pair.source, pair.target
    incarnation = guard.guard._core._remote_fw_dram._dangling_ops.incarnation
    assert json.loads(path.read_bytes()) == {
        "guard_endpoint": "tcp://guard:1",
        "guard_incarnation": incarnation,
        "complete_native_ids": [1],
    }

    handle = _read(reader)
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success
    assert reader.primary.raw[16:] == b"a" * 16

    _remove(guard)
    pair.until(lambda: not _listed(path))


def test_feed_omits_an_invalidated_block_that_a_pull_still_reads(holding):
    pair, path = holding
    reader, guard = pair.source, pair.target
    guard.agent.state = "PROC"  # The pull holds the block until its write is done.
    writes = len(guard.agent.xfers)
    handle = _read(reader)
    pair.until(lambda: len(guard.agent.xfers) > writes)
    assert _listed(path) == [1]

    _remove(guard)
    pair.pump()
    assert _listed(path) == []

    guard.agent.state = "DONE"
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success  # So the Guard still held it.
    assert _listed(path) == []


def test_first_acceptable_offer_pins_the_layout(monkeypatch):
    core = Mock()
    monkeypatch.setattr(guard_module, "_KVCRCore", Mock(return_value=core))
    peer = _GuardPeer()
    guard = peer.guard
    with pytest.raises(KVCRServiceError, match="capacity-only"):
        guard.claim(Mock(), Mock(), ("127.0.0.1", 1))

    peer.control.incoming.extend(
        [
            b"junk",
            msgspec.msgpack.encode(_TargetMetadata()),
            _offer(digest=None),
            _offer(digest="other"),
            _offer(layouts=None),
            _offer(layouts=[("", 64)]),  # Larger than the pool.
            _offer(layouts=[("a", 16), ("b", 16)]),  # More pools than the Guard has.
        ]
    )
    peer.poll_completed()
    assert guard._configured is None and not guard._serving
    guard_module._KVCRCore.assert_not_called()

    # Once the layout is pinned, the worker checks the pull instead.
    later = _offer(layouts=[("", 8)], digest="other")
    peer.control.incoming.extend([_offer(), later])
    peer.poll_completed()
    config, _, backends = guard_module._KVCRCore.call_args.args
    assert config.pool_layouts == _LAYOUT
    assert backends.remote_fw_dram.compatibility_digest == _TEST_DIGEST
    core.start.assert_called_once_with()
    assert guard._serving
    received = core._independent_hint_handler.receive.call_args_list
    assert [call.args[0].pool_layouts for call in received] == [_LAYOUT, [("", 8)]]


def test_service_hands_the_guard_channel_to_its_core(tmp_path):
    """The Guard reads the first offer and its core then uses the same socket."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "feed.json"
    guard_port, worker_port = free_port(), free_port()
    worker_endpoint = f"tcp://127.0.0.1:{worker_port}"
    context = zmq.Context.instance()
    with (
        _use_nixl_agent(FakeNixlAgent()),
        closing(context.socket(zmq.PULL)) as replies,
        closing(context.socket(zmq.PUSH)) as offers,
        closing(
            _KVCRService(
                tmp_path / "service.sock",
                tmp_path,
                guard_count=1,
                pool_sizes_bytes=(page_size,),
                compatibility_digest=_TEST_DIGEST,
                journal_bytes=2 * page_size,
                capacity_control=ZmqPeerControlChannel(
                    "127.0.0.1", guard_port, "127.0.0.1"
                ),
                residency_feed=_ResidencyFeed(path),
            )
        ) as service,
    ):
        offers.linger = replies.linger = 0
        replies.setsockopt(zmq.RCVTIMEO, 5000)
        replies.bind(worker_endpoint)
        offers.connect(f"tcp://127.0.0.1:{guard_port}")
        offers.send(_offer(layouts=[("", page_size)], endpoint=worker_endpoint))

        request = msgspec.msgpack.decode(replies.recv())
        assert request["type"] == "target_metadata"
        assert request["sender_control_endpoint"] == f"tcp://127.0.0.1:{guard_port}"
        assert request["compatibility_digest"] == _TEST_DIGEST
        assert request["pool_layouts"] == [["", page_size]]

        core = service._registry._guards[0]._core
        received = Mock(wraps=core._independent_hint_handler.receive)
        core._independent_hint_handler.receive = received
        offers.send(_offer(layouts=[("", page_size)], endpoint=worker_endpoint))
        _wait_until(lambda: received.called, timeout=5)

        _wait_until(path.exists, timeout=5)
        cut = json.loads(path.read_bytes())
        assert cut["guard_endpoint"] == request["sender_control_endpoint"]
        assert cut["guard_incarnation"] == request["sender_incarnation"]
        assert cut["complete_native_ids"] == []


@pytest.fixture
def clock(monkeypatch):
    """The feed's clock; each `_cut` moves it to the next write."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        residency_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    return clock


def _feed(path):
    core = Mock(_block_hash_map={})
    core._remote_fw_dram._dangling_ops.incarnation = "guard-process"
    feed = _ResidencyFeed(path)
    feed.attach(core, "tcp://guard:1")
    return feed, core._block_hash_map


def _record(block_hash):
    record = _recovered_record(g2=[("", 0)])
    record.block_hash = block_hash
    return record


def _cut(feed, clock):
    clock.now += residency_module._WRITE_SECONDS
    feed.write()
    return _listed(feed._path)


def test_feed_lists_a_block_only_while_its_hash_resolves_to_it(clock, tmp_path):
    feed, index = _feed(tmp_path / "feed.json")
    native_id = (1 << 64) - 1
    key, other = _key(native_id, prefix=b"a"), _key(native_id, prefix=b"b")
    record = _record(native_id)

    feed._observe(key, record)  # A cache hit records the hash before the index does.
    assert _cut(feed, clock) == []
    index[native_id] = key
    feed._observe(key, record)
    assert _cut(feed, clock) == [native_id]

    index[native_id] = {key, other}
    feed._observe(other, _record(native_id))
    assert _cut(feed, clock) == []

    index[native_id] = key
    feed._observe(key, record)
    assert _cut(feed, clock) == [native_id]
    record.local_dram = None
    feed._observe(key, record)  # A removal is reported before the index drops it.
    assert index[native_id] == key
    assert _cut(feed, clock) == []


def test_feed_omits_a_block_withdrawn_without_an_observer_call(clock, tmp_path):
    feed, index = _feed(tmp_path / "feed.json")
    state = _SourceState()
    feed._source_index = state.index
    for block_hash in (1, 2):
        index[block_hash] = state.index[_key(block_hash)] = _key(block_hash)
        feed._observe(_key(block_hash), _record(block_hash))
    assert _cut(feed, clock) == [1, 2]

    state.withdraw(_key(1))  # As a submitted invalidation does.
    assert _cut(feed, clock) == [2]
    state.index[_key(1)] = _key(1)  # A failed move republishes it, also silently.
    assert _cut(feed, clock) == [1, 2]
    index[1] = {_key(1), _key(1, prefix=b"b")}  # Shared before the observer hears.
    assert _cut(feed, clock) == [2]


def test_feed_omits_partial_blocks_and_hashes_that_are_not_the_keys(clock, tmp_path):
    feed, index = _feed(tmp_path / "feed.json")
    partial = _record(1)
    partial.local_dram.pending_labels = {""}
    index.update({1: _key(1), 2: _key(3), b"4": _key(4)})
    feed._observe(_key(1), partial)
    feed._observe(_key(3), _record(2))
    feed._observe(_key(4), _record(b"4"))
    feed._observe(_key(5), _record(None))
    assert _cut(feed, clock) == []


def test_feed_stays_empty_once_a_second_group_appears(clock, tmp_path):
    feed, index = _feed(tmp_path / "feed.json")
    index.update({1: _key(1), 2: _key(2, group=1), 3: _key(3)})
    feed._observe(_key(1), _record(1))
    assert _cut(feed, clock) == [1]
    for block_hash in (2, 3):
        feed._observe(index[block_hash], _record(block_hash))
        assert _cut(feed, clock) == []


def test_feed_keeps_the_newest_ids(clock, monkeypatch, caplog, tmp_path):
    monkeypatch.setattr(residency_module, "_MAX_IDS", 2)
    feed, index = _feed(tmp_path / "feed.json")

    def store(*block_hashes):
        for block_hash in block_hashes:
            index[block_hash] = _key(block_hash)
            feed._observe(_key(block_hash), _record(block_hash))

    def cap_warnings():
        return sum("lists only the newest" in message for message in caplog.messages)

    store(1, 2)
    assert cap_warnings() == 0
    store(3)
    assert _cut(feed, clock) == [2, 3]
    store(4, 5)
    assert cap_warnings() == 1


def test_feed_is_a_heartbeat_that_survives_write_errors(clock, tmp_path):
    with pytest.raises(ValueError, match="directory not found"):
        _ResidencyFeed(tmp_path / "missing" / "feed.json")
    path = tmp_path / "feed.json"
    feed, _ = _feed(path)
    assert _cut(feed, clock) == []
    path.unlink()
    feed.write()
    assert not path.exists()  # Not due yet.
    assert _cut(feed, clock) == []  # Written again, though nothing changed.

    path.unlink()
    path.mkdir()  # A directory cannot be replaced by a file.
    clock.now += residency_module._WRITE_SECONDS
    feed.write()
    path.rmdir()
    assert _cut(feed, clock) == []
