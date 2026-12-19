# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private host scratch space; slots are never KVCR cache residencies."""

import ctypes
import mmap
from collections import deque

from kvcr.runtime.progress import _MemDescriptor


class _StagingPool:
    def __init__(self, block_size: int, slots: int) -> None:
        alignment = max(4096, mmap.PAGESIZE)
        self.block_size = block_size
        self.stride = ((block_size + alignment - 1) // alignment) * alignment
        self.size = self.stride * slots
        self._mapping: mmap.mmap | None = mmap.mmap(-1, self.size)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
        self._available = deque(range(slots))
        self._leased: set[int] = set()

    @property
    def leased(self) -> int:
        return len(self._leased)

    def acquire(self) -> int | None:
        if self._mapping is None:
            raise RuntimeError("NIXL SSD Pooling staging is closed")
        if not self._available:
            return None
        slot = self._available.popleft()
        self._leased.add(slot)
        return slot

    def descriptor(self, slot: int) -> _MemDescriptor:
        if slot not in self._leased:
            raise RuntimeError("NIXL SSD Pooling staging slot is not leased")
        return _MemDescriptor(
            "DRAM", self.address + slot * self.stride, self.block_size, 0
        )

    def release(self, slot: int) -> None:
        self._leased.remove(slot)
        self._available.append(slot)

    def close(self) -> None:
        if self._leased:
            raise RuntimeError("NIXL SSD Pooling staging still has leased slots")
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
