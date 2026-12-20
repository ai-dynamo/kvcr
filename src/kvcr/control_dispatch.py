# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit progress-owned inboxes sharing one framework control transport."""

import logging
from collections import deque

import msgspec

from .config import FrameworkControl

logger = logging.getLogger(__name__)


class _ControlChannel:
    def __init__(self, dispatcher: "_ControlDispatcher") -> None:
        self._dispatcher = dispatcher
        self._messages: deque[bytes | tuple[bytes, float]] = deque()

    @property
    def endpoint(self) -> str | None:
        return getattr(self._dispatcher.transport, "endpoint", None)

    def initialize(self) -> None:
        self._dispatcher.initialize()

    def close(self) -> None:
        self._dispatcher.close()

    def send(self, endpoint: str, message: bytes) -> bool:
        return self._dispatcher.transport.send(endpoint, message)

    def recv(self) -> list[bytes | tuple[bytes, float]]:
        messages = list(self._messages)
        self._messages.clear()
        return messages


class _ControlDispatcher:
    def __init__(self, transport: FrameworkControl, *, g3_capacity: int = 256) -> None:
        self.transport = transport
        self.dram = _ControlChannel(self)
        self.g3 = _ControlChannel(self)
        self.g3_capacity = g3_capacity
        self._initialized = False
        self._closed = False

    def initialize(self) -> None:
        if self._initialized:
            return
        initialize = getattr(self.transport, "initialize", None)
        if initialize is not None:
            initialize()
        self._initialized = True

    def close(self) -> None:
        if self._closed:
            return
        close = getattr(self.transport, "close", None)
        if close is not None:
            close()
        self._closed = True

    def poll(self) -> bool:
        try:
            messages = self.transport.recv()
        except Exception:
            logger.warning("KVCR control receive failed", exc_info=True)
            return False
        for message, received_at in messages:
            try:
                payload = msgspec.msgpack.decode(message)
            except (TypeError, msgspec.DecodeError):
                payload = None
            if isinstance(payload, dict) and payload.get("type") == "kvcr_g3":
                if len(self.g3._messages) < self.g3_capacity:
                    self.g3._messages.append(message)
            else:
                self.dram._messages.append((message, received_at))
        return bool(messages)
