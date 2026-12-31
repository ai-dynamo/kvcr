# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for the progress-owned ZMQ peer control channel."""

import os
import socket
import time
from array import array
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from _kvcr_test_utils import _router_hint, free_port, listening_socket
from msgspec.msgpack import encode

from kvcr import ZmqPeerControlChannel
from kvcr.hints.hint_types import _KVNoRetainHint
from kvcr.runtime.control_channels import (
    _FRAME_HEADER,
    _MAX_FRAME_BYTES,
    _MAX_RECV_BATCH,
    _RANK_HEADER,
    _RANK_MAGIC,
    FramedConnection,
    KVCRGuardProtocolError,
    KVCRMsgFramingError,
)

Pair = tuple[socket.socket, socket.socket]


class _Message(msgspec.Struct, frozen=True):
    operation: str
    arguments: dict[str, int] | None = None


_MESSAGE_DECODER = msgspec.msgpack.Decoder(_Message)


@contextmanager
def _channel(
    port: int, advertise_host: str = "127.0.0.1"
) -> Iterator[ZmqPeerControlChannel]:
    with closing(ZmqPeerControlChannel("127.0.0.1", port, advertise_host)) as channel:
        yield channel


@contextmanager
def _push_socket(linger: int = 0) -> Iterator[zmq.Socket]:
    sender = zmq.Context.instance().socket(zmq.PUSH)
    sender.linger = linger
    with closing(sender):
        yield sender


@contextmanager
def _pipe() -> Iterator[tuple[int, int]]:
    """A pipe whose own ends are closed even if what was sent over them is not."""
    read_fd, write_fd = os.pipe()
    try:
        yield read_fd, write_fd
    finally:
        for file_descriptor in (read_fd, write_fd):
            with suppress(OSError):
                os.close(file_descriptor)


@contextmanager
def _recorded_closes(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Every descriptor os.close is asked for while this is active."""
    closed: list[int] = []
    real_close = os.close

    def close(file_descriptor: int) -> None:
        closed.append(file_descriptor)
        real_close(file_descriptor)

    with monkeypatch.context() as patcher:
        patcher.setattr(os, "close", close)
        yield closed


def _push_messages(endpoint: str, count: int) -> None:
    # Lingering, because the test reads these after the socket is gone.
    with _push_socket(linger=200) as sender:
        sender.connect(endpoint)
        for index in range(count):
            sender.send(msgspec.msgpack.encode({"seq": index}))


def _recv_until(channel: ZmqPeerControlChannel, count: int) -> list[bytes]:
    deadline = time.monotonic() + 1
    messages: list[bytes] = []
    while len(messages) < count and time.monotonic() < deadline:
        messages.extend(message for message, _ in channel.recv())
        if len(messages) < count:
            time.sleep(0.001)
    return messages


@pytest.fixture
def pair() -> Iterator[Pair]:
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    with sender, receiver:
        yield sender, receiver


@pytest.fixture
def channel() -> Iterator[ZmqPeerControlChannel]:
    with _channel(free_port()) as ready:
        ready.initialize()
        yield ready


def test_messages_keep_their_boundaries(pair: Pair) -> None:
    sender, receiver = pair
    claim = _Message("claim", {"guard_index": 3})
    FramedConnection(sender).send(claim)
    FramedConnection(sender).send(_Message("ping"))
    incoming = FramedConnection(receiver)

    assert incoming.receive(_MESSAGE_DECODER) == claim
    assert incoming.receive(_MESSAGE_DECODER) == _Message("ping")


def test_a_frame_carries_the_descriptor_count_its_message_expects(
    pair: Pair,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Descriptors arrive cloexec, in order; an unexpected count is refused."""
    sender, receiver = pair
    receiver.settimeout(1)
    incoming = FramedConnection(receiver)

    # One descriptor accompanies its frame and arrives non-inheritable.
    received_fds: list[int] = []
    with _pipe() as (read_fd, _write_fd), _pipe() as (other_fd, _other_peer):
        try:
            message = _Message("claim", {"guard_index": 3})
            FramedConnection(sender).send_with_fd(message, read_fd, other_fd)

            received, received_fds = incoming.receive_with_fd(
                _MESSAGE_DECODER, lambda _m: (2,)
            )

            assert received == message
            assert len(received_fds) == 2
            assert all(os.get_inheritable(fd) is False for fd in received_fds)
            assert os.fstat(received_fds[0]).st_ino == os.fstat(read_fd).st_ino
            assert os.fstat(received_fds[1]).st_ino == os.fstat(other_fd).st_ino
        finally:
            for fd in received_fds:
                os.close(fd)

    # A count the message did not expect is refused, and every one is closed.
    with _pipe() as (first, _first_peer), _pipe() as (second, _second_peer):
        payload = msgspec.msgpack.encode(_Message("claim"))
        frame = _FRAME_HEADER.pack(len(payload)) + payload
        sender.sendmsg(
            [frame],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array("i", [first, second]))],
        )

        with _recorded_closes(monkeypatch) as closed:
            with pytest.raises(KVCRMsgFramingError, match="unexpected number"):
                incoming.receive_with_fd(_MESSAGE_DECODER, lambda _m: (0, 1))

        assert len(closed) == 2
        # The body was consumed before the count was judged, so the stream is
        # still on a frame boundary: the next frame reads cleanly.
        FramedConnection(sender).send(_Message("ping"))
        assert incoming.receive(_MESSAGE_DECODER) == _Message("ping")

    # A frame with no descriptor is refused when one is expected.
    FramedConnection(sender).send(_Message("claim"))
    with pytest.raises(KVCRMsgFramingError, match="unexpected number"):
        incoming.receive_with_fd(_MESSAGE_DECODER, lambda _m: (2,))

    # A frame header that stops early is a truncation; its descriptor is closed.
    with _pipe() as (late_fd, _late_peer):
        sender.sendmsg(
            [_FRAME_HEADER.pack(64)[:2]],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array("i", [late_fd]))],
        )
        sender.close()

        with _recorded_closes(monkeypatch) as closed:
            with pytest.raises(KVCRMsgFramingError, match="truncated"):
                incoming.receive_with_fd(_MESSAGE_DECODER, lambda _m: (1,))

        assert len(closed) == 1


def test_complete_descriptor_frame_does_not_send_an_empty_tail(monkeypatch) -> None:
    """An empty sendall() still syscalls, so a peer that answered and closed
    between the two calls would raise EPIPE before its reply could be read."""
    connection = Mock()
    monkeypatch.setattr(
        socket,
        "send_fds",
        lambda _socket, buffers, _fds: len(buffers[0]),
    )

    FramedConnection(connection).send_with_fd(_Message("claim"), 42)

    connection.sendall.assert_not_called()


def test_a_departed_peer_ends_the_stream(pair: Pair) -> None:
    sender, receiver = pair
    sender.close()

    with pytest.raises(EOFError):
        FramedConnection(receiver).receive(_MESSAGE_DECODER)


def test_a_frame_that_stops_early_is_a_truncation(pair: Pair) -> None:
    sender, receiver = pair
    sender.sendall(_FRAME_HEADER.pack(64) + b"not the whole 64")
    sender.close()

    with pytest.raises(KVCRMsgFramingError, match="truncated"):
        FramedConnection(receiver).receive(_MESSAGE_DECODER)


def test_an_oversized_outbound_frame_is_refused() -> None:
    connection = Mock()

    with pytest.raises(KVCRMsgFramingError, match="too large"):
        FramedConnection(connection).send({"payload": b"x" * _MAX_FRAME_BYTES})

    connection.sendall.assert_not_called()


@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        (msgspec.msgpack.encode([1, 2, 3]), KVCRGuardProtocolError),
        (b"\xc1", KVCRMsgFramingError),
    ],
)
def test_invalid_payload_is_refused_by_typed_decoder(
    pair: Pair,
    payload: bytes,
    expected_error: type[Exception],
) -> None:
    sender, receiver = pair
    sender.sendall(_FRAME_HEADER.pack(len(payload)) + payload)

    with pytest.raises(expected_error, match="invalid message payload"):
        FramedConnection(receiver).receive(_MESSAGE_DECODER)


def test_recv_is_bounded_per_progress_turn(channel: ZmqPeerControlChannel) -> None:
    _push_messages(channel.endpoint, 65)
    time.sleep(0.02)

    first = [message for message, _ in channel.recv()]
    second = _recv_until(channel, 1)

    assert len(first) == 64
    assert len(second) == 1
    assert {
        msgspec.msgpack.decode(message)["seq"] for message in first + second
    } == set(range(65))


def test_recv_checks_for_data_without_blocking(monkeypatch) -> None:
    fake_socket = Mock()
    fake_socket.poll.return_value = False
    with _channel(free_port()) as channel:
        channel._socket = fake_socket

        assert channel.recv() == []
        fake_socket.poll.assert_called_once_with(0)

        fake_socket.poll.return_value = True
        fake_socket.recv.side_effect = [b"first", b"second", zmq.Again()]
        # Time advances on reads, so stamping after the batch would yield 3/3.
        monkeypatch.setattr(
            "kvcr.runtime.control_channels.time",
            Mock(monotonic=lambda: float(fake_socket.recv.call_count)),
        )
        assert channel.recv() == [(b"first", 1.0), (b"second", 2.0)]


def test_an_adopted_listener_serves_conflicts_primary_and_guard() -> None:
    """An adopted endpoint outlives bind conflicts, the primary, and a bad close."""
    # The service owns the endpoint; the worker adopts it, a Guard duplicates it.
    with listening_socket() as owner:
        port = int(owner.getsockname()[1])
        guarded = ZmqPeerControlChannel.from_shared_listener(
            socket.socket(fileno=os.dup(owner.fileno()))
        )
        with (
            _channel(port, "advertised-host") as primary,
            closing(guarded) as guard,
            _push_socket() as sender,
        ):
            # A returning primary constructs while a Guard holds its port; a
            # real conflict is still reported, but only at the point of use.
            with pytest.raises(OSError):
                primary.initialize()
            primary.adopt_listener(os.dup(owner.fileno()))
            # A primary needs a real advertised endpoint; a Guard reflects routes.
            assert primary.endpoint == f"tcp://advertised-host:{port}"
            # A whole instance, not one assembled by __new__.
            assert guard.control_bind_address() == ("127.0.0.1", port)
            owner.close()

            primary.initialize()
            with pytest.raises(RuntimeError):
                primary.adopt_listener(-1)
            sender.connect(f"tcp://127.0.0.1:{port}")
            sender.send(b"primary")
            assert _recv_until(primary, 1) == [b"primary"]

            # Stopping at the first close failure would leave the address bound.
            listener, pull = primary._listener, primary._socket
            stubborn = Mock()
            stubborn.close.side_effect = OSError("outgoing will not close")
            primary._outgoing = {"tcp://peer": stubborn}
            with pytest.raises(OSError, match="will not close"):
                primary.close()
            stubborn.close.assert_called_once_with()
            assert listener.fileno() == -1 and pull.closed
            # A second close finds nothing left to do.
            primary.close()

            guard.initialize()
            deadline = time.monotonic() + 2
            received: list[bytes] = []
            while not received and time.monotonic() < deadline:
                sender.send(b"guard")
                time.sleep(0.01)
                received.extend(message for message, _ in guard.recv())
            assert b"guard" in received


def test_peer_uses_matching_rank_and_rejects_wrong_route(caplog):
    host = "127.0.0.1"
    left, right = free_port(count=2), free_port(count=2)
    wrong = ZmqPeerControlChannel(host, right, host, rank=0, group_size=2)
    with listening_socket(right + 1) as listener:
        with pytest.raises(ValueError, match="Wrong rank"):
            wrong.adopt_listener(listener.fileno())
        dst = ZmqPeerControlChannel.from_shared_listener(listener, rank=1, group_size=2)
    with (
        closing(dst),
        closing(ZmqPeerControlChannel(host, left, host, rank=1, group_size=2)) as src,
        _push_socket() as wire,
    ):
        src.initialize()
        dst.initialize()
        assert dst.endpoint == f"tcp://{host}:{right}"
        assert src.send(dst.endpoint, b"probe")
        assert src.send(dst.endpoint, b"write")
        assert _recv_until(dst, 2) == [b"probe", b"write"]
        wire.connect(f"tcp://{host}:{right + 1}")
        header = _RANK_HEADER.pack(_RANK_MAGIC, 2, 1)
        wire.send_multipart([b"x"] * _MAX_RECV_BATCH + [header + b"fragment"])
        wire.send(_RANK_HEADER.pack(_RANK_MAGIC, 2, 0) + b"wrong rank")
        wire.send(_RANK_HEADER.pack(_RANK_MAGIC, 3, 1) + b"wrong width")
        wire.send(header + b"valid")
        assert _recv_until(dst, 1) == [b"valid"]
        assert len(caplog.messages) == 1
        assert "expected rank 1 of 2, received rank 0 of 2" in caplog.messages[0]


def test_standalone_hint_broadcast(monkeypatch, caplog):
    host, port = "127.0.0.1", free_port(count=2)
    fetch = _router_hint("tcp://peer:1234")
    hint = _router_hint(None, action_type="kv.no_retain")
    bad = encode(hint)  # Missing the required boolean.
    hint.actions[0].payload["no_retain"] = False
    # Repeated action IDs must not merge or reorder a set and a clear.
    mark = msgspec.structs.replace(
        hint.actions[0], payload={"block_hashes": [123], "no_retain": True}
    )
    hint.actions.insert(0, mark)
    valid = encode(hint)
    actions = [mark, *fetch.actions, {"action_type": []}, hint.actions[1]]
    mixed = encode(msgspec.structs.replace(hint, actions=actions))
    root, peer = (
        ZmqPeerControlChannel(host, port, host, rank=r, group_size=2) for r in (0, 1)
    )
    with closing(root), closing(peer), _push_socket() as wire:
        root.initialize()
        peer.initialize()
        # A failed sibling socket must not strand the local hint's queue slot.
        with monkeypatch.context() as mp:
            mp.setattr(root, "_ctx", Mock(socket=Mock(side_effect=zmq.ZMQError)))
            root.release_hint(root._hint(valid))
        wire.connect(root.endpoint)
        wire.send_multipart([valid, valid])
        # Peer-tagged frames go to the backend, never to the hint dispatcher.
        wire.send(root._rank_header + valid)
        [raw] = _recv_until(root, 1)
        assert type(raw) is bytes and raw == valid
        for frame in (b"not-msgpack", encode(fetch), bad, mixed):
            wire.send(frame)
        monkeypatch.setattr(
            "kvcr.runtime.control_channels._MAX_PENDING_HINT_BYTES", len(valid)
        )
        for control in (root, peer):
            [raw] = _recv_until(control, 1)
            assert raw == valid
            assert raw.hints == [
                _KVNoRetainHint("a1", frozenset({123}), flag) for flag in (True, False)
            ]
            assert control._hint(valid) is None
            assert control._hint(valid) is None
            control.release_hint(raw)
            assert control._pending_hints == control._pending_bytes == 0
        assert caplog.text.count(f"{peer._bind_endpoint} (receive backlog full)") == 1
        assert not peer._siblings


def test_full_burst_reaches_both_late_siblings_without_retries(caplog):
    host, port = "127.0.0.1", free_port(count=3)
    hint = _router_hint(None, [1, 2], action_type="kv.invalidate")
    with closing(ZmqPeerControlChannel(host, port, host, rank=0, group_size=3)) as root:
        root.initialize()
        # Both queues fill before either sibling connects. Overflow must leave
        # the two queued batches intact and warn only once.
        batch = [
            encode(msgspec.structs.replace(hint, message_id=str(i))) for i in range(128)
        ]
        for data in batch:
            root.release_hint(root._hint(data))
        assert "broadcast queue full" not in caplog.text
        root.release_hint(root._hint(batch[0]))
        assert caplog.text.count("broadcast queue full") == 1
        for rank in (1, 2):
            with closing(
                ZmqPeerControlChannel(host, port, host, rank=rank, group_size=3)
            ) as peer:
                peer.initialize()
                assert _recv_until(peer, len(batch)) == batch
