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
from _kvcr_test_utils import free_port, listening_socket

from kvcr import ZmqPeerControlChannel
from kvcr.runtime import control_channels
from kvcr.runtime.control_channels import (
    _FRAME_HEADER,
    _MAX_FRAME_BYTES,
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


def test_send_at_the_socket_limit_fails_without_raising(monkeypatch) -> None:
    """A Guard that has no core yet stops its service if send() raises."""
    context = zmq.Context()
    context.set(zmq.MAX_SOCKETS, 1)
    monkeypatch.setattr(zmq.Context, "instance", lambda: context)
    with _channel(free_port()) as channel:
        channel.initialize()  # Takes the only socket.
        assert not channel.send("tcp://127.0.0.1:1", b"message")
    context.term()


def test_send_keeps_only_the_most_recently_used_sockets(
    channel: ZmqPeerControlChannel, monkeypatch
) -> None:
    monkeypatch.setattr(control_channels, "_MAX_OUTGOING", 2, raising=False)
    context = zmq.Context.instance()
    with (
        closing(context.socket(zmq.PULL)) as first,
        closing(context.socket(zmq.PULL)) as second,
        closing(context.socket(zmq.PULL)) as third,
    ):
        peers = {f"tcp://127.0.0.1:{free_port()}": p for p in (first, second, third)}
        for peer in peers.values():
            peer.linger, peer.rcvtimeo = 0, 2000
        a, b, c = peers
        opened = []

        def send(endpoint: str, message: bytes) -> None:
            assert channel.send(endpoint, message)
            opened.append(channel._outgoing[endpoint])
            assert sum(not socket.closed for socket in set(opened)) <= 2

        # Nobody listens at b yet, so its message is still queued when c, the
        # newest, takes the place of b: a was used again in between.
        first.bind(a)
        third.bind(c)
        for endpoint, message in ((a, b"1"), (b, b"queued"), (a, b"2"), (c, b"new")):
            send(endpoint, message)
        assert [first.recv(), first.recv(), third.recv()] == [b"1", b"2", b"new"]
        assert list(channel._outgoing) == [a, c]

        second.bind(b)
        assert second.recv() == b"queued"
        send(b, b"back")
        assert second.recv() == b"back"
        assert list(channel._outgoing) == [c, b]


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
