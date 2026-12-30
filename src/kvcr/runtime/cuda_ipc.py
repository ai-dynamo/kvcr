# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Lifetime of imported CUDA allocations across peer writes."""

import os
import socket
import time
from contextlib import ExitStack


class _ExportLeases:
    """Keep an export alive until every caching peer confirms unmapping."""

    def __init__(self) -> None:
        # Abstract socket names are public. Only a peer given the second
        # half of the token can establish a lease.
        self.token = os.urandom(32)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self.listener.bind(b"\0kvcr-" + self.token[:16])
            self.listener.listen()
            self.listener.setblocking(False)
        except BaseException:
            self.listener.close()
            raise

    def close(self) -> None:
        # Importers subscribe before write_done. Once all writes have drained,
        # the listen queue holds every subscription, with no polling on export.
        with self.listener, ExitStack() as stack:
            waiting = []
            while True:
                try:
                    peer, _ = self.listener.accept()
                except BlockingIOError:
                    break
                stack.enter_context(peer)
                peer.setblocking(False)
                try:
                    if peer.recv(17) != self.token[16:]:
                        continue
                except BlockingIOError:
                    continue
                peer.shutdown(socket.SHUT_WR)
                waiting.append(peer)
            deadline = time.monotonic() + 2.0
            for peer in waiting:
                peer.settimeout(max(0.0, deadline - time.monotonic()))
                if peer.recv(1) != b"+":
                    raise RuntimeError("CUDA IPC peer did not release its imports")


def _connect_lease(token: bytes) -> socket.socket | None:
    """Fall back to per-write cleanup across isolated network namespaces."""
    if len(token) != 32:
        return None
    with ExitStack() as stack:
        try:
            peer = stack.enter_context(
                socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            )
            peer.setblocking(False)
            peer.connect(b"\0kvcr-" + token[:16])
            peer.sendall(token[16:])
        except OSError:
            return None
        stack.pop_all()
        return peer
