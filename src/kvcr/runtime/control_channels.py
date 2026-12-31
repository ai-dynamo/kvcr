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
from typing import TypeVar

import msgspec
import zmq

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


_MAX_BYTES = 64 << 20
_RANK_MAGIC = b"KVCRrp02"
_HEADER = struct.Struct("!8sHH")


# TODO: Support per-rank endpoints for groups spanning multiple hosts
# or using nonconsecutive ports.
class _RankPorts(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Port range shared by the worker and its standby Guard."""

    host: str
    port: int
    group_size: int

    def __post_init__(self):
        if type(self.group_size) is not int or not 1 <= self.group_size <= 256:
            raise ValueError("Invalid group size")
        if type(self.port) is not int or not 1 <= self.port <= 65536 - self.group_size:
            raise ValueError("Invalid rank port range")
        if not isinstance(self.host, str):
            raise ValueError("Expected an IPv4 address")
        ip = ipaddress.IPv4Address(self.host)
        if ip.is_unspecified or ip.is_multicast or ip.is_reserved:
            raise ValueError("Expected a concrete IPv4 address")

    def rank_for(self, address: tuple[str, int]) -> int:
        host, port = address
        rank = port - self.port
        if host != self.host or not 0 <= rank < self.group_size:
            raise ValueError("Control address outside the TP group's rank ports")
        return rank

    def header(self, rank):
        return _HEADER.pack(_RANK_MAGIC, self.group_size, rank)


class ZmqPeerControlChannel:
    """Nonblocking peer channel.

    ``send`` returns immediately when the ZMQ queue cannot accept data; KVCR
    operation deadlines handle retry and failure. Constructed on main, but its
    sockets are only touched from the progress thread.

    With rank and group_size, ranks share one IP address and advertise
    bind_port. Each listens on bind_port + rank and connects to its peer rank.
    """

    endpoint: str | None
    _ports: _RankPorts | None = None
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
        if rank is not None or group_size is not None:
            if rank is None or group_size is None or bind_host != advertise_host:
                raise ValueError(
                    "Rank ports require rank, group_size and matching hosts"
                )
            self._ports = _RankPorts(bind_host, bind_port, group_size)
            if type(rank) is not int or not 0 <= rank < group_size:
                raise ValueError("Invalid rank")
            self._rank = rank
            self._header = self._ports.header(rank)
            self._next_route_warning = 0.0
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
        self._input_poller = None
        self._input_wake_fd = None

    @classmethod
    def from_shared_listener(
        cls, listener: socket.socket, *, ports: _RankPorts | None = None, rank: int = 0
    ) -> "ZmqPeerControlChannel":
        """Take ownership of a pre-bound TCP listener received by the service."""
        if listener.family != socket.AF_INET:
            raise ValueError("KVCR control listener must use TCP")
        if listener.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM:
            raise ValueError("KVCR control listener must be a stream socket")
        if listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 1:
            raise ValueError("KVCR control listener must already be listening")
        if ports is None:
            host, port = listener.getsockname()[:2]
            channel = cls(host, int(port), host)
        else:
            channel = cls(
                ports.host,
                ports.port,
                ports.host,
                rank=rank,
                group_size=ports.group_size,
            )
        channel.adopt_listener(listener.fileno())
        listener.detach()
        if ports is None:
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
            if self._ports and (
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
        if not self._ports:  # All ranks keep the replica's advertised address.
            self.endpoint = f"tcp://{self._advertise_host}:{int(port)}"

    def initialize(self) -> None:
        if self._listener is None:
            self._listener = socket.create_server((self._bind_host, self._bind_port))
        self._ctx = zmq.Context.instance()
        self._socket = self._ctx.socket(zmq.PULL)
        self._socket.linger = 0
        if self._ports:
            self._socket.maxmsgsize = _MAX_BYTES + _HEADER.size
            self._socket.rcvhwm = _MAX_RECV_BATCH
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

    def send(self, endpoint: str, message: bytes) -> bool:
        if self._ports:
            if len(message) > _MAX_BYTES:
                return False
            message = self._header + message
        if self._ctx is None:
            raise RuntimeError("KVCR control channel is not initialized")
        socket = self._outgoing.get(endpoint)
        if socket is None:
            target = endpoint
            if self._ports:
                address, _, port = endpoint.rpartition(":")
                if not address.startswith("tcp://") or len(port) > 5:
                    return False
                if not port.isascii() or not port.isdecimal():
                    return False
                base = int(port)
                if not 1 <= base <= 65536 - self._ports.group_size:
                    return False
                target = f"{address}:{base + self._rank}"
            socket = self._ctx.socket(zmq.PUSH)
            socket.linger = 0
            try:
                socket.connect(target)
            except zmq.ZMQError:
                logger.warning("KVCR control connect failed to %s", target)
                socket.close()
                return False
            self._outgoing[endpoint] = socket
        try:
            socket.send(message, flags=zmq.NOBLOCK)
        except zmq.Again:
            logger.warning("KVCR control send queue is full for %s", endpoint)
            socket.close()
            self._outgoing.pop(endpoint, None)
            return False
        except zmq.ZMQError:
            logger.warning("KVCR control send failed to %s", endpoint)
            socket.close()
            self._outgoing.pop(endpoint, None)
            return False
        return True

    def _warn_wrong_route(self, message: bytes) -> None:
        if len(message) < _HEADER.size or not message.startswith(_RANK_MAGIC):
            return
        now = time.monotonic()
        if now < self._next_route_warning:
            return
        self._next_route_warning = now + 60
        _, width, rank = _HEADER.unpack_from(message)
        with suppress(Exception):
            logger.warning(
                "Dropped KVCR peer frame at %s "
                "(expected rank %d of %d, received rank %d of %d)",
                self._bind_endpoint,
                self._rank,
                self._ports.group_size,
                rank,
                width,
            )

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
            budget = 1 << 20
            for _ in range(_MAX_RECV_BATCH):
                if self._ports and budget <= 0:
                    break
                message = socket.recv(flags=zmq.NOBLOCK)
                if self._ports:
                    budget -= len(message)
                    # A multipart message may span two receive budgets.
                    previous, self._multipart = self._multipart, socket.get(zmq.RCVMORE)
                    if previous or self._multipart:
                        continue
                    if not message.startswith(self._header):
                        self._warn_wrong_route(message)
                        continue
                    message = message[_HEADER.size :]
                messages.append((message, time.monotonic()))
        except zmq.Again:
            return messages
        except zmq.ZMQError:
            # Warning suppression can be added if persistent ZMQ failures
            # cause excessive receive logs.
            logger.warning("KVCR control recv failed", exc_info=True)
        return messages

    def close(self) -> None:
        """Give up every socket, whatever any one of them does about it.

        A first-failure stop leaves the pool's control address bound, unclaimable.
        """
        self._input_poller = self._input_wake_fd = None
        with ExitStack() as sockets:
            for target in (*self._outgoing.values(), self._socket, self._listener):
                if target is not None:
                    sockets.callback(target.close)
            # Dropped before any close runs: a raising close is not retried.
            self._outgoing = {}
            self._socket = None
            self._listener = None
