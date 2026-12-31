# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Control and framing channels used by KVCR.

A pool's control endpoint outlives the worker holding it. The service binds
the port once and passes the listening socket itself, as a descriptor over the
claim connection, so the address is never reopened and no other process can
take it in between.
"""

import ipaddress
import logging
import os
import socket
import struct
import time
from array import array
from collections.abc import Callable, Collection
from contextlib import ExitStack, suppress
from threading import Lock
from typing import TypeVar

import msgspec
import zmq

from ..hints.dispatcher import parse_standalone

logger = logging.getLogger(__name__)

_FRAME_HEADER = struct.Struct("!I")
_MAX_FRAME_BYTES = 1 << 20
_TIMEOUT_SECONDS = 60.0
_MAX_RECV_BATCH = 64
_MAX_FDS = 2
_ENCODER = msgspec.msgpack.Encoder()
_T = TypeVar("_T")


class KVCRServiceError(RuntimeError):
    """KVCR-Service refused the request.

    A healthy service saying no. Callers must fail rather than silently
    substituting local memory.
    """


class KVCRSocketError(KVCRServiceError):
    """KVCR-Service could not be reached: connect, connection, or timeout."""


class KVCRMsgFramingError(KVCRServiceError):
    """A malformed length-prefixed message frame."""


class KVCRGuardProtocolError(KVCRServiceError):
    """A malformed or incompatible KVCR-Guard protocol message."""


class FramedConnection:
    """Exchange length-prefixed msgpack messages over one socket."""

    def __init__(self, connection: socket.socket) -> None:
        self._connection = connection

    @classmethod
    def connect(
        cls,
        endpoint: str | os.PathLike[str],
    ) -> "FramedConnection":
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.settimeout(_TIMEOUT_SECONDS)
            connection.connect(os.fspath(endpoint))
        except OSError as error:
            connection.close()
            raise KVCRSocketError(
                f"KVCR-Service is unreachable at {os.fspath(endpoint)}: {error}"
            ) from error
        return cls(connection)

    def close(self) -> None:
        self._connection.close()

    def send(self, message: object) -> None:
        self._connection.sendall(self._encode_frame(message))

    def send_with_fd(self, message: object, *file_descriptors: int) -> None:
        """Send one frame carrying its descriptors, in order, on its first byte."""
        frame = self._encode_frame(message)
        sent = socket.send_fds(self._connection, [frame], list(file_descriptors))
        if sent < len(frame):
            # sendall() of an empty tail still syscalls, so a peer that already
            # answered and closed would raise EPIPE before we read its reply.
            self._connection.sendall(frame[sent:])

    @staticmethod
    def _encode_frame(message: object) -> bytes:
        payload = _ENCODER.encode(message)
        if len(payload) > _MAX_FRAME_BYTES:
            raise KVCRMsgFramingError("frame is too large")
        return _FRAME_HEADER.pack(len(payload)) + payload

    def receive(self, decoder: msgspec.msgpack.Decoder[_T]) -> _T:
        header = self._receive_exact(_FRAME_HEADER.size)
        return self._receive_after_header(header, decoder)

    def receive_with_fd(
        self,
        decoder: msgspec.msgpack.Decoder[_T],
        expected_counts: Callable[[_T], Collection[int]],
    ) -> tuple[_T, list[int]]:
        """Receive one frame and its descriptors; a count the message does not
        expect is refused and every descriptor closed."""
        # Not socket.recv_fds: it drops the flags it is given, so MSG_CMSG_CLOEXEC
        # would never reach recvmsg.
        header, ancillary, flags, _ = self._connection.recvmsg(
            _FRAME_HEADER.size,
            socket.CMSG_SPACE(array("i").itemsize * _MAX_FDS),
            socket.MSG_CMSG_CLOEXEC,
        )
        if not header:
            raise EOFError

        descriptors = array("i")
        try:
            unexpected_ancillary = False
            for level, kind, data in ancillary:
                if level != socket.SOL_SOCKET or kind != socket.SCM_RIGHTS:
                    unexpected_ancillary = True
                    continue
                size = len(data) - len(data) % descriptors.itemsize
                descriptors.frombytes(data[:size])
            if flags & socket.MSG_CTRUNC:
                raise KVCRMsgFramingError("truncated ancillary data")
            if unexpected_ancillary:
                raise KVCRMsgFramingError("unexpected ancillary data")
            if len(header) < _FRAME_HEADER.size:
                try:
                    header += self._receive_exact(_FRAME_HEADER.size - len(header))
                except EOFError as error:
                    raise KVCRMsgFramingError("truncated frame") from error
            message = self._receive_after_header(header, decoder)
            if len(descriptors) not in expected_counts(message):
                raise KVCRMsgFramingError(
                    f"unexpected number of file descriptors: {len(descriptors)}"
                )
            return message, list(descriptors)
        except BaseException:
            for file_descriptor in descriptors:
                os.close(file_descriptor)
            raise

    def _receive_after_header(
        self, header: bytes, decoder: msgspec.msgpack.Decoder[_T]
    ) -> _T:
        (length,) = _FRAME_HEADER.unpack(header)
        if length == 0 or length > _MAX_FRAME_BYTES:
            raise KVCRMsgFramingError(f"invalid frame length: {length}")
        payload = self._receive_exact(length)
        try:
            return decoder.decode(payload)
        except msgspec.ValidationError as error:
            raise KVCRGuardProtocolError(f"invalid message payload: {error}") from error
        except msgspec.DecodeError as error:
            raise KVCRMsgFramingError(f"invalid message payload: {error}") from error

    def _receive_exact(self, length: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < length:
            chunk = self._connection.recv(length - len(chunks))
            if not chunk:
                if not chunks:
                    raise EOFError
                raise KVCRMsgFramingError("truncated frame")
            chunks.extend(chunk)
        return bytes(chunks)


_RANK_MAGIC = b"KVCRrp02"
_RANK_HEADER = struct.Struct("!8sHH")
_MAX_HINT_BYTES = 16 << 20
_MAX_BROADCAST_BYTES = 64 << 20
_MAX_PENDING_HINT_BYTES = 256 << 20


class _ControlRoute(msgspec.Struct):
    type: str | msgspec.UnsetType = msgspec.UNSET


_CONTROL_ROUTE_DECODER = msgspec.msgpack.Decoder(_ControlRoute)


# TODO: Support per-rank endpoints for groups spanning multiple hosts
# or using nonconsecutive ports.
def _validate_rank_ports(
    host: str, base: int, rank: int | None, group_size: int | None
) -> None:
    if type(group_size) is not int or not 1 <= group_size <= 256:
        raise ValueError("Invalid group size")
    if type(rank) is not int or not 0 <= rank < group_size:
        raise ValueError("Invalid rank")
    if type(base) is not int or not 1 <= base <= 65536 - group_size:
        raise ValueError("Invalid rank port range")
    if not isinstance(host, str):
        raise ValueError("Expected an IPv4 address")
    ip = ipaddress.IPv4Address(host)
    if ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        raise ValueError("Expected a concrete IPv4 address")


class ZmqPeerControlChannel:
    """Nonblocking peer channel.

    ``send`` returns immediately when the ZMQ queue cannot accept data; KVCR
    operation deadlines handle retry and failure. Constructed on main, but its
    sockets are only touched from the progress thread.

    With rank and group_size, ranks share one IP address and advertise
    bind_port. Each listens on bind_port + rank and connects to its peer rank.
    """

    endpoint: str | None
    _bind_endpoint: str
    _listener: socket.socket | None
    _ctx: zmq.Context | None
    _socket: zmq.Socket | None
    _outgoing: dict[str, zmq.Socket]
    _input_poller: zmq.Poller | None
    _input_wake_fd: int | None

    def __init__(
        self,
        bind_host: str,
        bind_port: int,
        advertise_host: str,
        *,
        rank: int | None = None,
        group_size: int | None = None,
    ) -> None:
        self.endpoint = f"tcp://{advertise_host}:{bind_port}"
        self.control_rank = rank
        self.control_group_size = group_size
        if rank is not None or group_size is not None:
            if bind_host != advertise_host:
                raise ValueError("Rank ports require matching hosts")
            _validate_rank_ports(bind_host, bind_port, rank, group_size)
            self._rank_header = _RANK_HEADER.pack(_RANK_MAGIC, group_size, rank)
            self._next_route_warning = 0.0
            self._hint_header = b"\xc1" + self._rank_header if rank else b""
            siblings = range(1, group_size) if rank == 0 else ()
            self._forward = [
                (
                    self._rank_endpoint(self.endpoint, r),
                    b"\xc1" + _RANK_HEADER.pack(_RANK_MAGIC, group_size, r),
                )
                for r in siblings
            ]
            self._hint_limit = min(
                _MAX_HINT_BYTES, _MAX_BROADCAST_BYTES // max(1, group_size - 1)
            )
            self._hint_lock = Lock()
            self._pending_bytes = self._pending_hints = 0
            bind_port += rank
        if bind_port <= 0:
            raise ValueError("KVCR control_port must be configured")
        self._bind_host = bind_host
        self._bind_port = bind_port
        self._advertise_host = advertise_host
        self._bind_endpoint = f"tcp://{bind_host}:{bind_port}"
        self._listener = None
        self._ctx = None
        self._socket = None
        self._outgoing = {}
        self._siblings: dict[str, zmq.Socket] = {}
        self._next_drop_warning = 0.0
        self._input_poller = None
        self._input_wake_fd = None

    @classmethod
    def from_shared_listener(
        cls,
        listener: socket.socket,
        *,
        rank: int | None = None,
        group_size: int | None = None,
    ) -> "ZmqPeerControlChannel":
        """Take ownership of a pre-bound TCP listener received by the service."""
        if listener.family != socket.AF_INET:
            raise ValueError("KVCR control listener must use TCP")
        if listener.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM:
            raise ValueError("KVCR control listener must be a stream socket")
        if listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 1:
            raise ValueError("KVCR control listener must already be listening")
        host, port = listener.getsockname()[:2]
        base = port if rank is None else port - rank
        channel = cls(host, base, host, rank=rank, group_size=group_size)
        channel.adopt_listener(listener.fileno())
        listener.detach()
        if rank is None:
            # The service cannot reconstruct the primary's advertised host; the
            # Guard replies using routes reflected in incoming requests.
            channel.endpoint = None
        return channel

    def control_bind_address(self) -> tuple[str, int]:
        return self._bind_host, self._bind_port

    def adopt_listener(self, listener_fd: int) -> None:
        """Take over a listener bound elsewhere instead of binding one.

        The service owns a pool's control endpoint across the death of the
        worker holding it, so a worker adopts that listener rather than
        competing for the port the service is about to hand it.
        """
        if self._listener is not None:
            raise RuntimeError("KVCR control channel already owns a listener")
        listener = socket.socket(fileno=listener_fd)
        try:
            host, port = listener.getsockname()[:2]
            if self.control_rank is not None and (
                (host, port) != self.control_bind_address()
                or not listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
            ):
                raise ValueError("Wrong rank listener")
        except BaseException:
            # Detached, not closed: the hold owns this descriptor until the
            # adoption returns, and closes it on release; closing here would
            # have the release double-close it.
            listener.detach()
            raise
        self._listener = listener
        self._bind_endpoint = f"tcp://{host}:{int(port)}"
        if self.control_rank is None:
            self.endpoint = f"tcp://{self._advertise_host}:{int(port)}"

    def initialize(self) -> None:
        if self._listener is None:
            self._listener = socket.create_server((self._bind_host, self._bind_port))
        self._ctx = zmq.Context.instance()
        self._socket = self._ctx.socket(zmq.PULL)
        self._socket.linger = 0
        self._multipart = False
        adopted_fd = os.dup(self._listener.fileno())
        try:
            self._socket.setsockopt(zmq.USE_FD, adopted_fd)
            self._socket.bind(self._bind_endpoint)
        except BaseException:
            # libzmq takes the descriptor at bind, so one that failed to bind
            # leaves it ours -- and it holds the pool's control address.
            os.close(adopted_fd)
            self._socket.close()
            self._socket = None
            raise
        self._input_poller = zmq.Poller()
        self._input_poller.register(self._socket, zmq.POLLIN)

    def _rank_endpoint(self, endpoint: str, rank: int) -> str:
        address, _, port = endpoint.rpartition(":")
        if not address.startswith("tcp://") or len(port) > 5:
            raise ValueError("Invalid rank endpoint")
        if not port.isascii() or not port.isdecimal():
            raise ValueError("Invalid rank port")
        base = int(port)
        if not 1 <= base <= 65536 - self.control_group_size:
            raise ValueError("Invalid rank port range")
        return f"{address}:{base + rank}"

    def send(self, endpoint: str, message: bytes) -> bool:
        if self.control_rank is not None:
            message = self._rank_header + message
        return self._send_peer_frame(endpoint, message)

    def _send_peer_frame(
        self, endpoint: str, message: bytes, *, broadcast: bool = False
    ) -> bool:
        if self._ctx is None or (broadcast and self._socket is None):
            raise RuntimeError("KVCR control channel is not initialized")
        sockets = self._siblings if broadcast else self._outgoing
        socket = sockets.get(endpoint)
        target = endpoint
        if socket is None and not broadcast and self.control_rank is not None:
            try:
                target = self._rank_endpoint(endpoint, self.control_rank)
            except ValueError:
                return False
        try:
            if socket is None:
                socket = self._ctx.socket(zmq.PUSH)
                socket.linger = 0
                if broadcast:
                    # ZeroMQ returns credits in half-window batches. Reserve a
                    # full receive batch even when the last credits are in flight.
                    socket.sndhwm = 2 * _MAX_RECV_BATCH
                socket.connect(target)
                sockets[endpoint] = socket
            socket.send(message, flags=zmq.NOBLOCK)
        except zmq.ZMQError as error:
            if broadcast and isinstance(error, zmq.Again) and endpoint in sockets:
                self._warn_hint_drop(endpoint, "broadcast queue full")
                return False  # Preserve queued hints and reconnect backoff.
            sockets.pop(endpoint, None)
            if socket is not None:
                with suppress(zmq.ZMQError):
                    socket.close()
            if broadcast:
                self._warn_hint_drop(endpoint, str(error))
            else:
                with suppress(Exception):
                    logger.warning(
                        "KVCR control send failed to %s (%s)", endpoint, error
                    )
            return False
        return True

    def _warn_wrong_route(self, message: bytes) -> None:
        if len(message) < _RANK_HEADER.size or not message.startswith(_RANK_MAGIC):
            return
        now = time.monotonic()
        if now < self._next_route_warning:
            return
        self._next_route_warning = now + 60
        _, width, rank = _RANK_HEADER.unpack_from(message)
        with suppress(Exception):
            logger.warning(
                "Dropped KVCR peer frame at %s "
                "(expected rank %d of %d, received rank %d of %d)",
                self._bind_endpoint,
                self.control_rank,
                self.control_group_size,
                rank,
                width,
            )

    def _warn_hint_drop(self, endpoint: str, reason: str) -> None:
        now = time.monotonic()
        if now >= self._next_drop_warning:
            self._next_drop_warning = now + 60
            with suppress(Exception):
                logger.warning("Dropped KVCR hint at %s (%s)", endpoint, reason)

    def release_hint(self, frame):
        with self._hint_lock:
            self._pending_bytes -= len(frame)
            self._pending_hints -= 1

    def _hint(self, data):
        """Accept standalone hints on every rank and forward them only from rank 0."""
        if (
            len(data) > _MAX_HINT_BYTES
            or _CONTROL_ROUTE_DECODER.decode(data).type is not msgspec.UNSET
        ):
            return None
        frame = parse_standalone(data, broadcast=self.control_group_size > 1)
        if frame is None or len(frame) > self._hint_limit:
            return None
        with self._hint_lock:
            room = _MAX_PENDING_HINT_BYTES - self._pending_bytes
            full = self._pending_hints >= 256 or len(frame) > room
            if not full:
                self._pending_bytes += len(frame)
                self._pending_hints += 1
        if full:
            self._warn_hint_drop(self._bind_endpoint, "receive backlog full")
            return None
        for endpoint, header in self._forward:
            self._send_peer_frame(endpoint, header + frame, broadcast=True)
        return frame

    def _decode_frame(self, raw: bytes) -> bytes | None:
        if raw.startswith(self._rank_header):
            # The backend's tagged decoder validates peer payloads.
            return raw[_RANK_HEADER.size :]
        if raw.startswith(_RANK_MAGIC):
            self._warn_wrong_route(raw)
            return None
        try:
            if raw.startswith(self._hint_header):
                return self._hint(raw[len(self._hint_header) :])
        except (ValueError, RecursionError, TypeError):
            pass
        return None

    def wait_for_input(self, wake_fd: int, timeout: float) -> bool:
        """Block until a peer message or ``wake_fd`` is readable, or ``timeout`` ends.

        Return whether either is ready. Like ``recv``, it may only be used from the
        progress thread.
        """
        poller = self._input_poller
        if poller is None:
            raise RuntimeError("KVCR control channel is not initialized")
        if wake_fd != self._input_wake_fd:
            if self._input_wake_fd is not None:
                poller.unregister(self._input_wake_fd)
            poller.register(wake_fd, zmq.POLLIN)
            self._input_wake_fd = wake_fd
        return bool(poller.poll(timeout * 1000))

    def recv(self) -> list[tuple[bytes, float]]:
        socket = self._socket
        if socket is None:
            raise RuntimeError("KVCR control channel is not initialized")
        messages: list[tuple[bytes, float]] = []
        try:
            if not socket.poll(0):
                return messages
            hint_budget = 64 << 10
            for _ in range(_MAX_RECV_BATCH):
                if hint_budget <= 0:
                    break
                message = socket.recv(flags=zmq.NOBLOCK)
                if self.control_rank is not None:
                    if not message.startswith(self._rank_header):
                        hint_budget -= len(message)
                    # A multipart message may span multiple recv() calls.
                    previous, self._multipart = self._multipart, socket.get(zmq.RCVMORE)
                    if previous or self._multipart:
                        continue
                messages.append((message, time.monotonic()))
        except zmq.Again:
            pass
        except zmq.ZMQError:
            # Warning suppression can be added if persistent ZMQ failures
            # cause excessive receive logs.
            logger.warning("KVCR control recv failed", exc_info=True)
        if self.control_rank is not None:
            return [
                (frame, received)
                for raw, received in messages
                if (frame := self._decode_frame(raw)) is not None
            ]
        return messages

    def close(self) -> None:
        """Give up every socket, whatever any one of them does about it.

        A first-failure stop leaves the pool's control address bound, unclaimable.
        """
        self._input_poller = self._input_wake_fd = None
        with ExitStack() as sockets:
            for target in (
                *self._siblings.values(),
                *self._outgoing.values(),
                self._socket,
                self._listener,
            ):
                if target is not None:
                    sockets.callback(target.close)
            # Dropped before any close runs: a raising close is not retried.
            self._siblings.clear()
            self._outgoing = {}
            self._socket = None
            self._listener = None
