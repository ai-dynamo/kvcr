# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A capacity-only Guard: no claimant, layout pinned by the first writer."""

import ctypes
import os
import select
import socket
from contextlib import closing, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    _decode_control_message,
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


@pytest.fixture
def holding():
    """A Guard that copied block 1, paired with a reader, and the Guard's feed."""
    feed = _ResidencyFeed("127.0.0.1", free_port())
    feed.bind()
    pair = _Pair()
    guard = pair.target = _GuardPeer(residency_feed=feed)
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
        yield pair, feed


def _read(reader):
    reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1,)), "read")
    return reader.kvcr.deliver({_KEY: [reader.ref(1)]}, request_id="read")


def _remove(guard):
    remove = _HintAction("drop", "kv.invalidate", "1.0", {"block_hashes": [1]})
    guard.guard._core.submit_hint(_envelope(remove))


def test_capacity_guard_pulls_an_offered_block_and_serves_it(holding):
    pair, feed = holding
    reader, guard = pair.source, pair.target
    assert feed.block_hashes() == [1]

    handle = _read(reader)
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success
    assert reader.primary.raw[16:] == b"a" * 16

    _remove(guard)
    pair.until(lambda: not feed.block_hashes())


def test_feed_omits_an_invalidated_block_that_a_pull_still_reads(holding):
    pair, feed = holding
    reader, guard = pair.source, pair.target
    guard.agent.state = "PROC"  # The pull holds the block until its write is done.
    writes = len(guard.agent.xfers)
    handle = _read(reader)
    pair.until(lambda: len(guard.agent.xfers) > writes)
    assert feed.block_hashes() == [1]

    _remove(guard)
    pair.pump()
    assert feed.block_hashes() == []

    guard.agent.state = "DONE"
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success  # So the Guard still held it.
    assert feed.block_hashes() == []


@pytest.mark.parametrize("digest", [None, "other"])
def test_serving_guard_refuses_a_pull_with_another_digest(holding, digest):
    pair, _ = holding
    reader, guard = pair.source, pair.target
    _set_digest(reader, digest)
    writes, before = len(guard.agent.xfers), reader.primary.raw

    handle = _read(reader)
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].reason == "layout_mismatch"
    assert len(guard.agent.xfers) == writes
    assert reader.primary.raw == before


@pytest.mark.parametrize("digest", [None, "other"])
def test_serving_guard_gets_no_block_offered_with_another_digest(holding, digest):
    """The worker refuses when the Guard asks for the block it offered."""
    pair, feed = holding
    reader, core = pair.source, pair.target.guard._core
    _set_digest(reader, digest)
    reader.deposit(_key(2))
    reader.agent.state = "DONE"
    writes = len(reader.agent.xfers)
    offer = _independent("later", "tcp://guard:1", [2], "kv.prefetch")
    reader.kvcr.submit_hint(_envelope(offer))

    def refusals():
        sent = [_decode_control_message(raw) for _, raw in reader.control.sent]
        return [m["reason"] for m in sent if m["type"] == "write_refused"]

    pair.until(lambda: refusals() or len(reader.agent.xfers) > writes)
    assert refusals() == ["layout_mismatch"]
    pair.until(lambda: not core._independent_hint_handler._pending_operations)
    assert len(reader.agent.xfers) == writes
    assert feed.block_hashes() == [1]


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


def _service(directory, control_port, feed_port):
    page_size = os.sysconf("SC_PAGE_SIZE")
    return _KVCRService(
        directory / "service.sock",
        directory,
        guard_count=1,
        pool_sizes_bytes=(page_size,),
        compatibility_digest=_TEST_DIGEST,
        journal_bytes=2 * page_size,
        capacity_control=ZmqPeerControlChannel("127.0.0.1", control_port, "127.0.0.1"),
        residency_feed=_ResidencyFeed("127.0.0.1", feed_port),
    )


@contextmanager
def _subscriber(port):
    with closing(zmq.Context.instance().socket(zmq.SUB)) as lists:
        lists.linger = 0
        lists.rcvhwm = 1
        lists.rcvtimeo = 5000
        lists.subscribe(b"")
        lists.connect(f"tcp://127.0.0.1:{port}")
        yield lists


def _receive(lists):
    [frame] = lists.recv_multipart()
    return msgspec.msgpack.decode(frame)


def test_service_hands_the_guard_channel_to_its_core(tmp_path):
    """The Guard reads the first offer and its core then uses the same socket."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    guard_port, feed_port, worker_port = free_port(), free_port(), free_port()
    worker_endpoint = f"tcp://127.0.0.1:{worker_port}"
    context = zmq.Context.instance()
    with (
        _use_nixl_agent(FakeNixlAgent()),
        closing(context.socket(zmq.PULL)) as replies,
        closing(context.socket(zmq.PUSH)) as offers,
        closing(_service(tmp_path, guard_port, feed_port)) as service,
        _subscriber(feed_port) as lists,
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
        assert _receive(lists) == {
            "guard_endpoint": request["sender_control_endpoint"],
            "guard_incarnation": request["sender_incarnation"],
            "complete_native_ids": [],
        }


def test_restarted_guard_publishes_a_new_incarnation_on_the_same_port(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(residency_module, "_PUBLISH_SECONDS", 0.01)
    control_port, feed_port = free_port(), free_port()
    offer = {
        "layouts": [("", os.sysconf("SC_PAGE_SIZE"))],
        "endpoint": f"tcp://127.0.0.1:{free_port()}",
    }
    incarnations = set()
    for _ in range(2):
        context = zmq.Context()
        monkeypatch.setattr(zmq.Context, "instance", lambda context=context: context)
        with (
            _use_nixl_agent(FakeNixlAgent()),
            closing(_service(tmp_path, control_port, feed_port)),
            _subscriber(feed_port) as lists,
            closing(context.socket(zmq.PUSH)) as offers,
        ):
            offers.linger = 0
            offers.connect(f"tcp://127.0.0.1:{control_port}")
            offers.send(_offer(**offer, digest="other"))
            for _ in range(20):  # Others come and go while the Guard is silent.
                with _subscriber(feed_port) as other:
                    assert not other.poll(10)
            assert not lists.poll(0)  # Silent until the Guard accepts an offer.
            offers.send(_offer(**offer))
            first = _receive(lists)
            assert _receive(lists) == first  # Sent again, though nothing changed.
            incarnations.add(first["guard_incarnation"])
        context.term()  # Returns once every socket has released its port.
    assert len(incarnations) == 2


def test_guard_handles_subscriber_connections_before_the_first_offer():
    port = free_port()
    feed = _ResidencyFeed("127.0.0.1", port)
    feed.bind()
    guard = _GuardPeer(residency_feed=feed)
    with closing(guard.guard):
        # Readable while the socket has a command that no call has handled.
        fd = feed._socket.getsockopt(zmq.FD)

        def waiting():
            return bool(select.select([fd], [], [], 0)[0])

        def handled():
            guard.poll_completed()
            return not waiting()

        with _subscriber(port) as lists:
            _wait_until(waiting, timeout=5)
            _wait_until(handled, timeout=5)
            assert not lists.poll(100)
        _wait_until(waiting, timeout=5)  # It left.
        _wait_until(handled, timeout=5)
        assert not guard.guard._serving


def test_a_core_that_will_not_stop_does_not_keep_the_feed_port(tmp_path):
    port = free_port()
    feed = _ResidencyFeed("127.0.0.1", port)
    feed.bind()
    guard = _guard(capacity_control=Mock(), residency_feed=feed)
    guard._recovery.attachment = attachment = _fake_attachment()
    guard._core = core = Mock()
    core.close.side_effect = RuntimeError("still moving")
    core.is_quiescent.return_value = False

    with pytest.raises(RuntimeError, match="still moving"):
        guard.close()

    attachment.close.assert_not_called()  # The pool stays mapped.

    def port_is_free():  # ZMQ releases it shortly after the close.
        try:
            socket.create_server(("127.0.0.1", port)).close()
        except OSError:
            return False
        return True

    _wait_until(port_is_free, timeout=5)
    with closing(_service(tmp_path, free_port(), port)):
        pass
    core.is_quiescent.return_value = True
    guard.close()
    attachment.close.assert_called_once()


def test_service_does_not_start_if_the_feed_port_is_taken(tmp_path):
    port = free_port()
    with (
        socket.create_server(("127.0.0.1", port)),
        pytest.raises(zmq.ZMQError, match=f"in use.*{port}"),
    ):
        _service(tmp_path, free_port(), port)
    assert not list(tmp_path.iterdir())


def _feed(port=0):
    core = Mock(_block_hash_map={})
    core._remote_fw_dram._dangling_ops.incarnation = "guard-process"
    feed = _ResidencyFeed("127.0.0.1", port)
    feed.attach(core, "tcp://guard:1")
    return feed, core._block_hash_map


def _record(block_hash):
    record = _recovered_record(g2=[("", 0)])
    record.block_hash = block_hash
    return record


def test_feed_lists_a_block_only_while_its_hash_resolves_to_it():
    feed, index = _feed()
    native_id = (1 << 64) - 1
    key, other = _key(native_id, prefix=b"a"), _key(native_id, prefix=b"b")
    record = _record(native_id)

    feed._observe(key, record)  # A cache hit records the hash before the index does.
    assert feed.block_hashes() == []
    index[native_id] = key
    feed._observe(key, record)
    assert feed.block_hashes() == [native_id]

    index[native_id] = {key, other}
    feed._observe(other, _record(native_id))
    assert feed.block_hashes() == []

    index[native_id] = key
    feed._observe(key, record)
    assert feed.block_hashes() == [native_id]
    record.local_dram = None
    feed._observe(key, record)  # A removal is reported before the index drops it.
    assert index[native_id] == key
    assert feed.block_hashes() == []


def test_feed_omits_a_block_withdrawn_without_an_observer_call():
    feed, index = _feed()
    state = _SourceState()
    feed._source_index = state.index
    for block_hash in (1, 2):
        index[block_hash] = state.index[_key(block_hash)] = _key(block_hash)
        feed._observe(_key(block_hash), _record(block_hash))
    assert feed.block_hashes() == [1, 2]

    state.withdraw(_key(1))  # As a submitted invalidation does.
    assert feed.block_hashes() == [2]
    state.index[_key(1)] = _key(1)  # A failed move republishes it, also silently.
    assert feed.block_hashes() == [1, 2]
    index[1] = {_key(1), _key(1, prefix=b"b")}  # Shared before the observer hears.
    assert feed.block_hashes() == [2]


def test_feed_omits_partial_blocks_and_hashes_that_are_not_the_keys():
    feed, index = _feed()
    partial = _record(1)
    partial.local_dram.pending_labels = {""}
    index.update({1: _key(1), 2: _key(3), b"4": _key(4)})
    feed._observe(_key(1), partial)
    feed._observe(_key(3), _record(2))
    feed._observe(_key(4), _record(b"4"))
    feed._observe(_key(5), _record(None))
    assert feed.block_hashes() == []


def test_feed_stays_empty_once_a_second_group_appears():
    feed, index = _feed()
    index.update({1: _key(1), 2: _key(2, group=1), 3: _key(3)})
    feed._observe(_key(1), _record(1))
    assert feed.block_hashes() == [1]
    for block_hash in (2, 3):
        feed._observe(index[block_hash], _record(block_hash))
        assert feed.block_hashes() == []


def test_feed_keeps_the_newest_ids(monkeypatch, caplog):
    monkeypatch.setattr(residency_module, "_MAX_IDS", 2)
    feed, index = _feed()

    def store(*block_hashes):
        for block_hash in block_hashes:
            index[block_hash] = _key(block_hash)
            feed._observe(_key(block_hash), _record(block_hash))

    def cap_warnings():
        return sum("lists only the newest" in message for message in caplog.messages)

    store(1, 2)
    assert cap_warnings() == 0
    store(3)
    assert feed.block_hashes() == [2, 3]
    store(4, 5)
    assert cap_warnings() == 1


def test_feed_sends_its_list_as_one_message(monkeypatch):
    monkeypatch.setattr(residency_module, "_PUBLISH_SECONDS", 0)
    port, native_id = free_port(), (1 << 64) - 1
    feed, index = _feed(port)
    index[native_id] = _key(native_id)
    feed._observe(_key(native_id), _record(native_id))
    feed.bind()
    with closing(feed), _subscriber(port) as lists:
        _wait_until(lambda: feed.publish() or lists.poll(1), timeout=5)
        assert _receive(lists) == {
            "guard_endpoint": "tcp://guard:1",
            "guard_incarnation": "guard-process",
            "complete_native_ids": [native_id],
        }


def test_feed_sends_once_a_second_and_drops_a_failed_send(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        residency_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    feed, _ = _feed()
    feed._socket = Mock()
    feed._socket.send.side_effect = zmq.ZMQError
    for clock.now, sends in ((0.0, 1), (0.9, 1), (1.0, 2), (2.0, 3)):
        feed.publish()
        assert feed._socket.send.call_count == sends


def test_stalled_subscriber_does_not_block_or_grow_the_guard(monkeypatch):
    monkeypatch.setattr(residency_module, "_PUBLISH_SECONDS", 0)
    port, sends = free_port(), 200
    feed, _ = _feed(port)
    feed.block_hashes = lambda: [(1 << 64) - 1] * residency_module._MAX_IDS
    feed.bind()
    with closing(feed), _subscriber(port) as stalled:
        _wait_until(lambda: feed.publish() or stalled.poll(1), timeout=5)
        for _ in range(sends):
            feed.publish()
        with _subscriber(port) as live:
            _wait_until(lambda: feed.publish() or live.poll(1), timeout=5)
        received = 0
        while stalled.poll(200):
            stalled.recv()
            received += 1
        assert received < sends  # The rest were dropped, not kept for it.
