# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pass CUDA VMM allocation descriptors between same-user, same-host peers."""

import os
import socket
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from typing import Any

import msgspec

from .control_channels import FramedConnection

_MAX_FDS = 253  # Linux SCM_MAX_FD per sendmsg.
_SOCKET_TIMEOUT = 0.1
_SIZES = msgspec.msgpack.Decoder(tuple[int, ...])


def _checked(result):
    if result[0]:
        raise RuntimeError(f"CUDA VMM operation failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def _fd_type(driver: Any):
    return driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR


def _check_peer(sock: socket.socket) -> None:
    _, uid, _ = struct.unpack(
        "3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )
    if uid != os.geteuid():
        raise PermissionError("CUDA VMM peer must run as the same user")


class _VmmExports:
    """Serve only offered allocations. Socket names are public, tokens are not."""

    def __init__(self, driver: Any) -> None:
        self._driver = driver
        self._chunks: dict[int, tuple[int, Any, int]] = {}
        self._tokens: dict[tuple[int, int], bytes] = {}
        self._name = os.urandom(16)
        self._offers: dict[bytes, tuple[int, int]] = {}
        self._socket = socket.socket(socket.AF_UNIX)
        try:
            self._socket.bind(b"\0" + self._name)
            self._socket.listen()
            self._thread = threading.Thread(
                target=self._serve, name="kvcr-vmm", daemon=True
            )
            self._thread.start()
        except BaseException:
            self._socket.close()
            raise

    def export(self, device: int, base: int, end: int) -> tuple[bytes, int]:
        """A single expandable tensor can span many physical allocations."""
        driver = self._driver
        addr = base
        while addr < end:
            if addr not in self._chunks:
                start, size = _checked(driver.cuMemGetAddressRange(addr))
                if int(start) != addr or size <= 0:
                    raise ValueError("non-contiguous CUDA VMM range")
                handle = _checked(driver.cuMemRetainAllocationHandle(addr))
                try:
                    props = _checked(
                        driver.cuMemGetAllocationPropertiesFromHandle(handle)
                    )
                    shareable = int(props.requestedHandleTypes) & int(_fd_type(driver))
                    if not shareable:
                        raise ValueError(
                            "VMM allocation cannot export POSIX descriptors"
                        )
                    self._chunks[addr] = size, handle, props.location.id
                except BaseException:
                    _checked(driver.cuMemRelease(handle))
                    raise
            size, _, owner = self._chunks[addr]
            if owner != device:
                raise ValueError("CUDA VMM range spans devices")
            addr += size
        return self.offer(base, addr), addr - base

    def offer(self, base: int, end: int) -> bytes:
        key = base, end
        if key not in self._tokens:
            token = os.urandom(16)
            self._offers[token] = key
            self._tokens[key] = self._name + token
        return self._tokens[key]

    def _send(self, connection: FramedConnection, addr: int, end: int) -> None:
        # Large pools can span thousands of allocations. Hold only one
        # SCM_RIGHTS message worth of descriptors in either process.
        d = self._driver
        while addr < end:
            sizes, fds = [], []
            try:
                while addr < end and len(fds) < _MAX_FDS:
                    size, handle, _ = self._chunks[addr]
                    fds.append(
                        _checked(d.cuMemExportToShareableHandle(handle, _fd_type(d), 0))
                    )
                    sizes.append(size)
                    addr += size
                connection.send_with_fd(sizes, *fds)
            finally:
                for fd in fds:
                    os.close(fd)

    def _serve(self) -> None:
        while True:
            try:
                client, _ = self._socket.accept()
            except OSError:
                return
            with client:
                try:
                    client.settimeout(_SOCKET_TIMEOUT)
                    _check_peer(client)
                    span = self._offers.get(client.recv(16, socket.MSG_WAITALL))
                    if span is not None:
                        self._send(FramedConnection(client), *span)
                except Exception:
                    # The requesting peer sees EOF and can fall back to NIXL.
                    continue

    def close(self) -> None:
        self._socket.shutdown(socket.SHUT_RDWR)
        self._socket.close()
        self._thread.join()
        while self._chunks:
            _, handle, _ = next(reversed(self._chunks.values()))
            _checked(self._driver.cuMemRelease(handle))
            self._chunks.popitem()


def _receive_chunks(
    token: bytes, timeout: float, size: int
) -> Iterator[tuple[int, int]]:
    if len(token) != 32 or timeout <= 0 or size <= 0:
        raise ValueError("invalid CUDA VMM offer")
    deadline = time.monotonic() + timeout
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(min(_SOCKET_TIMEOUT, timeout))
        sock.connect(b"\0" + token[:16])
        _check_peer(sock)
        sock.sendall(token[16:])
        connection = FramedConnection(sock)
        while size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("expired during CUDA VMM import")
            sock.settimeout(min(_SOCKET_TIMEOUT, remaining))
            sizes, fds = connection.receive_with_fd(
                _SIZES, lambda values: (len(values),), max_fds=_MAX_FDS
            )
            try:
                size -= sum(sizes)
                if not sizes or min(sizes) <= 0 or size < 0:
                    raise ValueError("invalid CUDA VMM chunk size")
                yield from zip(sizes, fds)
            finally:
                for fd in fds:
                    os.close(fd)


class _VmmMapping:
    """Keep ownership of even a partially mapped range until cleanup succeeds."""

    def __init__(self, driver: Any, size: int) -> None:
        self.driver = driver
        self.size = size
        self.addr = 0
        self.mapped = 0
        self.handle = None

    def open(self, token: bytes, device: int, timeout: float) -> None:
        d = self.driver
        with closing(_receive_chunks(token, timeout, self.size)) as chunks:
            for length, fd in chunks:
                if not self.addr:
                    self.addr = int(_checked(d.cuMemAddressReserve(self.size, 0, 0, 0)))
                self.handle = _checked(
                    d.cuMemImportFromShareableHandle(fd, _fd_type(d))
                )
                _checked(d.cuMemMap(self.addr + self.mapped, length, 0, self.handle, 0))
                self.mapped += length
                _checked(d.cuMemRelease(self.handle))
                self.handle = None
        desc = d.CUmemAccessDesc()
        desc.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        desc.location.id = device
        desc.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _checked(d.cuMemSetAccess(self.addr, self.size, [desc], 1))

    def close(self) -> None:
        if self.handle is not None:
            _checked(self.driver.cuMemRelease(self.handle))
            self.handle = None
        if self.mapped:
            _checked(self.driver.cuMemUnmap(self.addr, self.mapped))
            self.mapped = 0
        if self.addr:
            _checked(self.driver.cuMemAddressFree(self.addr, self.size))
            self.addr = 0
