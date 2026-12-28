# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A capacity-only Guard: no claimant, layout pinned by the first writer."""

import ctypes
import os
import threading
from contextlib import closing, contextmanager
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    _record_hint_results,
    _router_hint,
    _use_nixl_agent,
    _wait_until,
    free_port,
    listening_socket,
)
from test_guard import _TEST_DIGEST, _TEST_SPEC, _fake_attachment, _guard
from test_hints_fetch import _envelope, _independent
from test_kvcr_remote_target import _CopyingWriteAgent, _Pair, _Peer, _set_digest

from kvcr.backends.remote_ops import (
    _CONTROL_DECODER,
    _FetchGroup,
    _KeysToFetch,
    _StartWrite,
    _TargetMetadata,
    _WriteProbe,
    _WriteRefused,
)
from kvcr.runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from kvcr.service import guard as guard_module
from kvcr.service import server as server_module
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus

_LAYOUT = [("", 16)]
_KEY, _KEY_2, _LATER_KEY = (BlockKey(n.to_bytes(8, "big")) for n in (1, 2, 3))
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


def _start_write(endpoint):
    """A pull that quotes the Guard that ran before a restart."""
    return msgspec.msgpack.encode(
        _StartWrite(
            op_handle=7,
            sender_control_endpoint=endpoint,
            source_control_endpoint="tcp://guard:1",
            source_incarnation="previous-guard",
            remaining_timeout_ms=1000,
            keys=(_KEY,),
            dst_descriptors=((),),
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
    """A Guard whose two slots hold copied blocks 1 and 2, paired with a reader."""
    pair = _Pair()
    guard = pair.target = _GuardPeer()
    writer, reader = pair.source, _Peer("reader")
    for peer in (writer, reader):
        _set_digest(peer, _TEST_DIGEST)
    writer.deposit(_KEY)
    writer.deposit(_KEY_2, 1)
    writer.agent.state = guard.agent.state = "DONE"
    with closing(guard.guard):
        writer.kvcr.submit_hint(
            _envelope(_independent("copy", "tcp://guard:1", [1, 2], "kv.prefetch"))
        )

        def full():
            core = guard.guard._core
            return guard.guard._serving and core.query((_KEY, _KEY_2)) == [_HIT, _HIT]

        pair.until(full)
        pair.source = reader
        pair.offsets[0] = [0, 0]
        yield pair


def _read(reader, request_id="read"):
    reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1,)), request_id)
    return reader.kvcr.deliver({_KEY: [reader.ref(1)]}, request_id=request_id)


def test_capacity_guard_pulls_an_offered_block_and_serves_it(holding):
    reader = holding.source

    handle = _read(reader)
    holding.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success
    assert reader.primary.raw[16:] == b"a" * 16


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
def test_prefetch_refused_by_a_full_guard_evicts_no_block(holding, digest, monkeypatch):
    """A pull would evict a block to make room before the worker refuses it."""
    reader, guard = holding.source, holding.target
    core = guard.guard._core
    assert not any(core._local_dram._pools._free_slots.values())
    worker = holding.source = _Peer("worker")
    _set_digest(worker, digest)
    worker.deposit(_LATER_KEY)
    reports = _record_hint_results(monkeypatch, guard.guard)
    offer = _independent("later", "tcp://guard:1", [3], "kv.prefetch")
    worker.kvcr.submit_hint(_envelope(offer))

    holding.until(lambda: reports)
    assert core.query((_KEY, _KEY_2, _LATER_KEY)) == [_HIT, _HIT, _MISS]
    assert [report.reason for report in reports] == ["layout_mismatch"]
    assert worker.control.endpoint not in [to for to, _ in guard.control.sent]

    # The reader gets both blocks from the Guard, each into the other's place.
    holding.source, holding.offsets[0] = reader, [0, 0]
    reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1, 2)), "read")
    refs = {_KEY: [reader.ref(1)], _KEY_2: [reader.ref(0)]}
    handle = reader.kvcr.deliver(refs, request_id="read")
    holding.until(lambda: handle in reader.results)
    assert all(reader.results[handle][key].success for key in refs)
    assert reader.primary.raw == b"b" * 16 + b"a" * 16


def test_restarted_guard_refuses_a_pull_sent_to_the_old_one(holding):
    """The reader's clock stands still, so only an answer can end its pull."""
    reader = holding.source
    before = _read(reader, "before")
    holding.until(lambda: before in reader.results)
    assert reader.results[before][_KEY].success

    holding.target, holding.offsets[1] = _GuardPeer(), [0, 0]
    sent = len(reader.control.sent)
    after = _read(reader, "after")
    holding.until(lambda: after in reader.results)
    assert reader.results[after][_KEY].reason == "not_resident"
    messages = [_CONTROL_DECODER.decode(raw) for _, raw in reader.control.sent[sent:]]
    assert [type(message) for message in messages] == [_StartWrite]


@pytest.mark.parametrize("offers", [[], [_offer()]])
def test_new_guard_refuses_a_start_write_but_never_a_write_probe(monkeypatch, offers):
    """The previous Guard may have accepted the write that a probe asks about."""
    monkeypatch.setattr(guard_module, "_KVCRCore", Mock())
    peer = _GuardPeer()
    probe = msgspec.msgpack.encode(
        _WriteProbe(
            op_handle=7,
            sender_control_endpoint="tcp://reader:1",
            source_control_endpoint="tcp://guard:1",
            source_incarnation="previous-guard",
        )
    )
    peer.control.incoming.append(probe)
    peer.poll_completed()
    assert peer.control.sent == []

    peer.control.incoming.extend([*offers, probe, _start_write("tcp://reader:1")])
    peer.poll_completed()
    assert peer.guard._serving == bool(offers)
    assert [(to, _CONTROL_DECODER.decode(raw)) for to, raw in peer.control.sent] == [
        (
            "tcp://reader:1",
            _WriteRefused(
                op_handle=7,
                sender_control_endpoint="tcp://guard:1",
                reason="not_resident",
            ),
        )
    ]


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
            b"\x81\xa4type\xa1\xff",  # Invalid UTF-8.
            b"\x81\xa5extra" + b"\x91" * 100_000 + b"\xc0",  # Nested too deeply.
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

    # Once the layout is pinned, the core checks each offer instead.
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
    """A worker's sockets: a call that sends an offer by default, and the replies."""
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
        yield lambda message=offer: offers.send(message), replies


def test_service_hands_the_guard_channel_to_its_core(tmp_path):
    """The Guard reads and answers first; its core then uses the same sockets."""
    guard_port = free_port()
    with (
        _use_nixl_agent(FakeNixlAgent()),
        closing(_service(tmp_path, guard_port)) as service,
        _worker(guard_port) as (send, replies),
    ):
        send(_start_write(replies.getsockopt_string(zmq.LAST_ENDPOINT)))
        assert msgspec.msgpack.decode(replies.recv())["type"] == "write_refused"

        send()
        request = msgspec.msgpack.decode(replies.recv())
        assert request["type"] == "target_metadata"
        assert request["sender_control_endpoint"] == f"tcp://127.0.0.1:{guard_port}"
        assert request["compatibility_digest"] == _TEST_DIGEST
        assert request["pool_layouts"] == [["", os.sysconf("SC_PAGE_SIZE")]]

        core = service._registry._guards[0]._core
        received = Mock(wraps=core._independent_hint_handler.receive)
        core._independent_hint_handler.receive = received
        send()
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


def test_service_stops_if_its_guard_failed_during_startup(monkeypatch, tmp_path):
    """The Guard reads its port before the server can be told of a failure."""
    create = server_module._ThreadingUnixServer.__init__

    def create_late(server, socket_path, registry, digest):
        reported = threading.Event()
        registry.on_uncontained_failure = lambda error: reported.set()
        registry._guards[0]._poll_first_writer = Mock(side_effect=OSError("early"))
        assert reported.wait(5)
        create(server, socket_path, registry, digest)

    monkeypatch.setattr(server_module._ThreadingUnixServer, "__init__", create_late)
    with closing(_service(tmp_path, free_port())) as service:
        stop = threading.Timer(5, service.shutdown)
        stop.start()
        with pytest.raises(OSError, match="early"):
            service.serve_forever()
        stop.cancel()


def test_service_does_not_start_if_the_control_port_is_taken(tmp_path):
    port = free_port()
    with listening_socket(port), pytest.raises(OSError, match="in use"):
        _service(tmp_path, port)
    assert not list(tmp_path.iterdir())
