# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Publish over ZMQ which blocks a capacity-only Guard holds."""

import logging
import time
from typing import TYPE_CHECKING

import msgspec
import zmq

from ..types import BlockKey

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)

_PUBLISH_SECONDS = 1.0
_MAX_IDS = 16_384


class _ResidencyFeed:
    """List the vLLM block hashes that a pull from this Guard can resolve.

    Every message is the whole list, and also the Guard's heartbeat. Bound before
    the Guard's actor thread starts and then used by that thread only, so it has
    no lock.
    """

    def __init__(self, bind_host: str, bind_port: int) -> None:
        self._bind_endpoint = f"tcp://{bind_host}:{bind_port}"
        self._socket: zmq.Socket | None = None
        self._next_publish = 0.0
        # A hash names one block here, but one block per group on the engine.
        self._single_group = True
        self._ids: dict[int, None] = {}  # Oldest first.
        self._cap_logged = False

    def bind(self) -> None:
        self._socket = zmq.Context.instance().socket(zmq.PUB)
        self._socket.linger = 0
        # Keep one waiting list per slow subscriber: more would only be older.
        self._socket.sndhwm = 1
        self._socket.bind(self._bind_endpoint)

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def attach(self, core: "_KVCRCore", endpoint: str) -> None:
        """Follow a core that has not started."""
        self._endpoint = endpoint
        self._incarnation = core._remote_fw_dram._dangling_ops.incarnation
        self._block_hash_map = core._block_hash_map
        self._source_index = core._local_dram._pools._source_state.index
        core._local_dram._pools.observe_residency(self._observe)

    def _observe(self, key: BlockKey, record: "_BlockRecord") -> None:
        # vLLM keys end in the block hash and four bytes of KV cache group index.
        if self._single_group and key[-4:] != bytes(4):
            logger.warning(
                "KVCR residency feed stays empty: block %r is not in KV cache group 0",
                key,
            )
            self._single_group = False
            self._ids.clear()
        block_hash, local = record.block_hash, record.local_dram
        self._ids.pop(block_hash, None)
        if (
            self._single_group
            and local is not None
            and not local.pending_labels
            # The index can lag this call: it may still name a removed block, not
            # name a new one yet, or hold a set when two blocks share the hash.
            and self._block_hash_map.get(block_hash) == key
            and int.from_bytes(key[-12:-4], "big") == block_hash
        ):
            self._ids[block_hash] = None
            if len(self._ids) > _MAX_IDS:
                del self._ids[next(iter(self._ids))]
                if not self._cap_logged:
                    logger.warning(
                        "KVCR residency feed lists only the newest %d blocks: older "
                        "blocks are still served but not advertised",
                        _MAX_IDS,
                    )
                    self._cap_logged = True

    def handle_connections(self) -> None:
        """Let the socket free subscribers that left, while nothing is sent.

        ZMQ queues connects and disconnects until the socket's thread calls into
        it, as publish() does once the Guard serves.
        """
        self._socket.getsockopt(zmq.EVENTS)

    def block_hashes(self) -> list[int]:
        """Return the whole list, not the changes since the last call."""
        # Removal can withdraw a block without telling the observer.
        return [
            block_hash
            for block_hash in self._ids
            if isinstance(key := self._block_hash_map.get(block_hash), bytes)
            and self._source_index.get(key) is not None
        ]

    def publish(self) -> None:
        """Send the list once per interval, even if it is unchanged."""
        now = time.monotonic()
        if now < self._next_publish:
            return
        self._next_publish = now + _PUBLISH_SECONDS
        message = msgspec.msgpack.encode(
            {
                "guard_endpoint": self._endpoint,
                "guard_incarnation": self._incarnation,
                "complete_native_ids": self.block_hashes(),
            }
        )
        try:
            # PUB drops the message for a subscriber whose queue is full.
            self._socket.send(message, flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            logger.warning("KVCR residency feed send failed", exc_info=True)
