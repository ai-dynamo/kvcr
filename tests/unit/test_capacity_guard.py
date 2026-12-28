# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A capacity-only Guard: no claimant, layout pinned by the first writer."""

import ctypes
import os
from contextlib import closing, contextmanager
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    _decode_control_message,
    _router_hint,
    _use_nixl_agent,
    _wait_until,
    free_port,
    listening_socket,
)
from test_guard import _TEST_DIGEST, _TEST_SPEC, _fake_attachment, _guard
from test_hints_fetch import _envelope, _independent
from test_kvcr_remote_target import _CopyingWriteAgent, _Pair, _Peer, _set_digest

from kvcr.backends.remote_ops import _FetchGroup, _KeysToFetch, _TargetMetadata
from kvcr.runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from kvcr.service import guard as guard_module
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus

_LAYOUT = [("", 16)]
_KEY, _LATER_KEY = (BlockKey(n.to_bytes(8, "big")) for n in (1, 2))
_HIT, _MISS = (QueryStatus.HIT, CacheTier.LOCAL_G2), (QueryStatus.MISS, None)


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

    def __init__(self):
        self.agent = _CopyingWriteAgent(metadata=b"guard")
        self.control = FakeBytesControl("tcp://guard:1", answers=False)
        self.control.close = lambda: None
        self.results = {}
        self.kvcr = self
        self.memory = ctypes.create_string_buffer(_TEST_SPEC.mapping_bytes)
        self.guard = _guard(capacity_control=self.control)
        self.guard._recovery.attachment = _fake_attachment()
        self.guard._recovery.attachment.address = ctypes.addressof(self.memory)

    def poll_completed(self):
        with _use_nixl_agent(self.agent):
            self.guard._poll()
        assert self.guard._failure is None
        return ()


@pytest.fixture
def holding():
    """A Guard that copied block 1, paired with a reader."""
    pair = _Pair()
    guard = pair.target = _GuardPeer()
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
            lambda: guard.guard._serving and guard.guard._core.query((_KEY,)) == [_HIT]
        )
        pair.source = reader
        pair.offsets[0] = [0, 0]
        yield pair


def _read(reader):
    reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1,)), "read")
    return reader.kvcr.deliver({_KEY: [reader.ref(1)]}, request_id="read")


def _remove(guard):
    """Drop block 1, which the Guard must stop offering at once."""
    core = guard.guard._core
    core.submit_hint(_router_hint(None, (1,), action_type="kv.invalidate"))
    assert core.query((_KEY,)) == [_MISS]


def test_capacity_guard_pulls_an_offered_block_and_serves_it(holding):
    reader, guard = holding.source, holding.target

    handle = _read(reader)
    holding.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success
    assert reader.primary.raw[16:] == b"a" * 16

    _remove(guard)


def test_guard_finishes_a_pull_of_a_block_invalidated_meanwhile(holding):
    reader, guard = holding.source, holding.target
    guard.agent.state = "PROC"  # The pull holds the block until its write is done.
    writes = len(guard.agent.xfers)
    handle = _read(reader)
    holding.until(lambda: len(guard.agent.xfers) > writes)

    _remove(guard)
    holding.pump()
    assert _KEY in guard.guard._core._block_record_map

    guard.agent.state = "DONE"
    holding.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success
    assert reader.primary.raw[16:] == b"a" * 16
    holding.until(lambda: _KEY not in guard.guard._core._block_record_map)


@pytest.mark.parametrize("digest", [None, "other"])
def test_serving_guard_refuses_a_pull_with_another_digest(holding, digest):
    reader, guard = holding.source, holding.target
    _set_digest(reader, digest)
    writes, before = len(guard.agent.xfers), reader.primary.raw

    handle = _read(reader)
    holding.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].reason == "layout_mismatch"
    assert len(guard.agent.xfers) == writes
    assert reader.primary.raw == before


@pytest.mark.parametrize("digest", [None, "other"])
def test_serving_guard_gets_no_block_offered_with_another_digest(holding, digest):
    """The worker refuses when the Guard asks for the block it offered."""
    reader, core = holding.source, holding.target.guard._core
    _set_digest(reader, digest)
    reader.deposit(_LATER_KEY)
    reader.agent.state = "DONE"
    writes = len(reader.agent.xfers)
    offer = _independent("later", "tcp://guard:1", [2], "kv.prefetch")
    reader.kvcr.submit_hint(_envelope(offer))

    def refusals():
        sent = [_decode_control_message(raw) for _, raw in reader.control.sent]
        return [m["reason"] for m in sent if m["type"] == "write_refused"]

    holding.until(lambda: refusals() or len(reader.agent.xfers) > writes)
    assert refusals() == ["layout_mismatch"]
    holding.until(lambda: not core._independent_hint_handler._pending_operations)
    assert len(reader.agent.xfers) == writes
    assert core.query((_KEY, _LATER_KEY)) == [_HIT, _MISS]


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


def _service(directory, control_port):
    page_size = os.sysconf("SC_PAGE_SIZE")
    return _KVCRService(
        directory / "service.sock",
        directory,
        guard_count=1,
        pool_sizes_bytes=(page_size,),
        compatibility_digest=_TEST_DIGEST,
        journal_bytes=2 * page_size,
        capacity_control=ZmqPeerControlChannel("127.0.0.1", control_port, "127.0.0.1"),
    )


@contextmanager
def _worker(guard_port):
    """A worker's sockets: a call that offers a block, and the Guard's replies."""
    endpoint = f"tcp://127.0.0.1:{free_port()}"
    offer = _offer(layouts=[("", os.sysconf("SC_PAGE_SIZE"))], endpoint=endpoint)
    context = zmq.Context.instance()
    with (
        closing(context.socket(zmq.PULL)) as replies,
        closing(context.socket(zmq.PUSH)) as offers,
    ):
        offers.linger = replies.linger = 0
        replies.rcvtimeo = 5000
        replies.bind(endpoint)
        offers.connect(f"tcp://127.0.0.1:{guard_port}")
        yield lambda: offers.send(offer), replies


def test_service_hands_the_guard_channel_to_its_core(tmp_path):
    """The Guard reads the first offer and its core then uses the same socket."""
    guard_port = free_port()
    with (
        _use_nixl_agent(FakeNixlAgent()),
        closing(_service(tmp_path, guard_port)) as service,
        _worker(guard_port) as (offer, replies),
    ):
        offer()
        request = msgspec.msgpack.decode(replies.recv())
        assert request["type"] == "target_metadata"
        assert request["sender_control_endpoint"] == f"tcp://127.0.0.1:{guard_port}"
        assert request["compatibility_digest"] == _TEST_DIGEST
        assert request["pool_layouts"] == [["", os.sysconf("SC_PAGE_SIZE")]]

        core = service._registry._guards[0]._core
        received = Mock(wraps=core._independent_hint_handler.receive)
        core._independent_hint_handler.receive = received
        offer()
        _wait_until(lambda: received.called, timeout=5)


def test_restarted_service_serves_the_same_port_as_a_new_guard(monkeypatch, tmp_path):
    guard_port = free_port()
    incarnations = set()
    for _ in range(2):
        context = zmq.Context()
        monkeypatch.setattr(zmq.Context, "instance", lambda context=context: context)
        with (
            _use_nixl_agent(FakeNixlAgent()),
            closing(_service(tmp_path, guard_port)),
            _worker(guard_port) as (offer, replies),
        ):
            offer()
            request = msgspec.msgpack.decode(replies.recv())
            incarnations.add(request["sender_incarnation"])
        context.term()  # Returns once every socket has released its port.
    assert len(incarnations) == 2


def test_service_does_not_start_if_the_control_port_is_taken(tmp_path):
    port = free_port()
    with listening_socket(port), pytest.raises(OSError, match="in use"):
        _service(tmp_path, port)
    assert not list(tmp_path.iterdir())
