# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared G4 storage through NIXL: G2 eviction writes, presence checks and reads."""

import ctypes
import errno
import hashlib
import logging
import os
import stat
import threading
import time
import traceback
import uuid
from collections import Counter, OrderedDict, deque
from collections.abc import Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from enum import Enum
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import msgspec
from nixl import nixl_agent, nixl_agent_config, nixlBackendError

from ..config import G4DocaMemosOptions, G4ObjectOptions, G4Options
from ..identity import KV_VERSION, MAX_BLOCK_KEY_BYTES, SharedBlockId
from ..runtime.progress import (
    _FAILED_RESULT,
    _SUCCESS_RESULT,
    _TIMEOUT_RESULT,
    _KVCRProgress,
    _MemDescriptor,
    _Op,
    _TransferRef,
)
from ..types import (
    BlockKey,
    BlockMeta,
    CacheTier,
    OpEntryResult,
    OpEntryStatus,
    OpHandle,
    PlacementAction,
    PlacementFailure,
    Reason,
)

if TYPE_CHECKING:
    from ..runtime.core import _KVCRCore

logger = logging.getLogger(__name__)
_G4_MOVE = (PlacementAction.MOVE_TO, CacheTier.G4)
_POLL_INTERVAL = 0.001
# Telemetry scope for reads into G2 or framework CPU buffers.
_DELIVER_SCOPE = "g4_deliver"
# How long a presence answer, or a failed read, stays cached.
_QUERY_TTL_SECONDS = 1.0
# A cached NIXL error repeats on every poll. Report it a few times, then park
# the transfer instead of holding the worker.
_QUIESCE_FAULTS = 2
# Keep the agent and its buffers alive even if a caller drops an unclosed reader.
_RETAINED_READS: list[object] = []


@dataclass(eq=False)
class _ReadResources:
    agent: Any
    buffer: memoryview | None
    pinned: Any
    handle: Any = None
    registrations: list[Any] = field(default_factory=list)
    quiesced: bool = True


class G4Availability(Enum):
    AVAILABLE = "available"
    MISSING = "missing"
    CHECK_FAILED = "check_failed"


class G4LoadStatus(Enum):
    LOADED = "loaded"
    MISSING = "missing"
    INCOMPLETE = "incomplete"
    INCOMPATIBLE = "incompatible"
    MALFORMED = "malformed"
    FAILED = "failed"


class G4QueryResult(msgspec.Struct, frozen=True, kw_only=True):
    key: BlockKey
    status: G4Availability
    size_bytes: int | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class G4LoadedBlock:
    key: BlockKey
    status: G4LoadStatus
    data: bytes | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class G4Load:
    """One outcome per requested key.

    ``prefix_length`` is the leading run of loaded blocks. Later keys still
    carry their own status and data.
    """

    blocks: tuple[G4LoadedBlock, ...]
    prefix_length: int


def _load_result(block: G4LoadedBlock | None, expired: bool) -> OpEntryResult:
    if expired or (block is not None and block.reason == "deadline"):
        return _TIMEOUT_RESULT
    if block is None:
        return _FAILED_RESULT
    if block.status is G4LoadStatus.LOADED:
        return _SUCCESS_RESULT
    if block.status is G4LoadStatus.MISSING:
        return OpEntryResult(
            OpEntryStatus.UNAVAILABLE, reason=Reason.NOT_RESIDENT.value
        )
    return OpEntryResult(OpEntryStatus.FAILED, reason=Reason.TRANSFER_FAILED.value)


def _key_problem(key: BlockKey) -> str | None:
    # BlockKey is a NewType, so type(key) is never bytes to the checker.
    raw = cast(object, key)
    if type(raw) is not bytes:
        raise TypeError("block key must be bytes")
    if not 1 <= len(raw) <= MAX_BLOCK_KEY_BYTES:
        return "malformed_key"
    return None


def _block_id(prefix: str, key: BlockKey, block_size_bytes: int) -> SharedBlockId:
    return SharedBlockId(
        version=KV_VERSION,
        block_key=key,
        block_size_bytes=block_size_bytes,
        prefix=prefix,
    )


class _FileLocator:
    """Raw files named by ``SharedBlockId.file_path()``."""

    mem_type = "FILE"
    size_required = True
    # A short read fails the POSIX transfer, and the query reports the file size.
    tail_probe = False

    def __init__(self, root: Path, block_size_bytes: int, prefix: str) -> None:
        self.block_size_bytes = block_size_bytes
        self._prefix = prefix
        self._mount = root
        self._was_mount = False

    def note_mount(self) -> None:
        """Record whether the root is a mount point, once it has been opened."""
        try:
            self._was_mount = _is_mount_point(self._mount, os.stat(self._mount))
        except OSError:
            self._was_mount = False

    def location(self, key: BlockKey) -> str:
        return os.fspath(
            _block_id(self._prefix, key, self.block_size_bytes).file_path(self._mount)
        )

    def read_meta(self, key: BlockKey) -> str:
        return "ro:" + self.location(key)

    def reachable(self) -> bool:
        # Only the mounted root must exist. Size directories appear on first write.
        try:
            info = os.stat(self._mount)
        except OSError:
            return False
        return (
            stat.S_ISDIR(info.st_mode)
            and os.access(self._mount, os.R_OK | os.X_OK)
            and (not self._was_mount or _is_mount_point(self._mount, info))
        )

    def absent(self, key: BlockKey) -> tuple[G4Availability, str]:
        # POSIX queryMem collapses ENOENT and stat errors, stat again to tell a
        # missing block from inaccessible storage.
        try:
            os.stat(self.location(key))
        except FileNotFoundError:
            return G4Availability.MISSING, "not_found"
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EPERM, errno.ENOTDIR):
                return G4Availability.CHECK_FAILED, "inaccessible"
            return G4Availability.CHECK_FAILED, "storage_error"
        return G4Availability.CHECK_FAILED, "storage_error"


class _ObjectLocator:
    mem_type = "OBJ"
    size_required = False
    # A successful S3 range request can return fewer bytes than requested.
    tail_probe = True

    def __init__(self, prefix: str, block_size_bytes: int) -> None:
        self.block_size_bytes = block_size_bytes
        self._prefix = prefix

    def location(self, key: BlockKey) -> str:
        return _block_id(self._prefix, key, self.block_size_bytes).object_key()

    def read_meta(self, key: BlockKey) -> str:
        return self.location(key)

    def reachable(self) -> bool:
        return True

    def absent(self, key: BlockKey) -> tuple[G4Availability, str]:
        # A successful OBJ query uses None for a missing object and raises for
        # access errors. A missing result can still be a write that is not
        # visible yet; this does not retry.
        del key
        return G4Availability.MISSING, "not_found"


class _MemosLocator(_ObjectLocator):
    """DOCA_MEMOS keys: the first 16 bytes of the SHA-256 of the object name.

    The device key is at most 16 bytes, so the block name used for objects is
    hashed and passed as a 32-character hex ``metaInfo`` (default key mode).
    """

    # A READ fails unless the stored value length equals the buffer length.
    tail_probe = False

    def location(self, key: BlockKey) -> str:
        name = super().location(key)
        return hashlib.sha256(name.encode()).hexdigest()[:32]


def _is_mount_point(path: Path, info: os.stat_result) -> bool:
    """True if ``path``, whose stat is ``info``, is the root of a mount.

    One stat of the parent instead of ``os.path.ismount``, which resolves
    every component of the path.
    """
    try:
        parent = os.stat(os.path.join(path, ".."))
    except OSError:
        return False
    return info.st_dev != parent.st_dev or info.st_ino == parent.st_ino


def _make_block_dir(root: Path, directory: Path) -> bool:
    """Create ``directory`` below ``root``; True if anything was created.

    One mkdir for the common case, where every level already exists. ``root``
    itself is never created, so a root that vanished with its mount fails here
    instead of being recreated on the local disk.
    """
    try:
        directory.mkdir()
    except FileExistsError:
        return False
    except FileNotFoundError:
        current = root
        for part in directory.relative_to(root).parts:
            current = current / part
            current.mkdir(exist_ok=True)
    return True


class _BlockDirCache:
    """Block directories this process has already created or found.

    ``_make_block_dir`` costs one ``mkdir`` per write even when the directory
    is already there, because a call that fails with ``EEXIST`` cannot be
    served from a cache. On a local disk that is free, but on network storage
    it is a round trip: measured at ~395us against ~4us for a cached lookup on
    NFS. Remembering the directories this process has seen removes the call
    from every write after the first to a given directory.

    The default layout has 65,536 leaves per prefix, version and block size, so
    the cache holds a whole namespace. Past ``limit`` it starts again rather
    than evicting one entry at a time: a forgotten directory costs one extra
    ``mkdir``, not a wrong answer.

    Set operations are atomic under the GIL, so write lanes share one cache
    without a lock. Two lanes may create the same directory at once; the loser
    sees ``EEXIST`` and reports that it created nothing, which is correct.
    """

    def __init__(self, limit: int = 1 << 16) -> None:
        self._seen: set[str] = set()
        self._limit = limit

    def ensure(self, root: Path, directory: Path) -> bool:
        """Create ``directory`` unless it is already known. True if created."""
        name = str(directory)
        if name in self._seen:
            return False
        created = _make_block_dir(root, directory)
        seen = self._seen
        if len(seen) >= self._limit:
            seen.clear()
        seen.add(name)
        return created

    def forget(self) -> None:
        """Drop every entry, for a root that is no longer the probed one."""
        self._seen.clear()


class _CheckBreaker:
    """Skip G4 while presence checks keep failing or hanging.

    Closed: checks run. After ``threshold`` consecutive failures it opens and
    G4 is skipped for ``backoff`` seconds. Then one probe check is allowed. A
    successful probe closes the breaker; a failed one reopens it with the wait
    doubled, up to ``max_backoff``. A ``threshold`` of 0 never opens.
    """

    def __init__(self, threshold: int, min_backoff: float, max_backoff: float) -> None:
        self.threshold = threshold
        self.min_backoff = min_backoff
        self.max_backoff = max_backoff
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until: float | None = None
        self._backoff = min_backoff
        self._probing = False
        self._held_until = 0.0

    def state(self, now: float) -> str:
        """``closed``, ``open`` (skip G4) or ``probe`` (one check may run)."""
        with self._lock:
            if self._open_until is None:
                return "closed"
            if now < self._open_until or self._probing:
                return "open"
            return "probe"

    def hold_open(self, now: float) -> str | None:
        """Skip G4 for ``min_backoff`` more seconds; a probe cannot close it sooner."""
        with self._lock:
            if not self.threshold:
                return None
            self._held_until = now + self.min_backoff
            if self._open_until is None:
                self._failures = 0
                self._backoff = self.min_backoff
                self._open_until = self._held_until
                return "breaker_opened"
            self._open_until = max(self._open_until, self._held_until)
            return None

    def begin_probe(self) -> None:
        with self._lock:
            self._probing = True

    def record(self, ok: bool, now: float, probe: bool = False) -> str | None:
        """Record one check outcome. Returns the state change, if any."""
        with self._lock:
            if probe:
                self._probing = False
            if ok:
                self._failures = 0
                if self._open_until is None or now < self._held_until:
                    return None
                self._open_until = None
                self._backoff = self.min_backoff
                return "breaker_closed"
            if probe:
                self._backoff = min(self._backoff * 2, self.max_backoff)
                self._open_until = now + self._backoff
                return "breaker_reopened"
            if self._open_until is not None or not self.threshold:
                # An older check that finished while open says nothing new.
                return None
            self._failures += 1
            if self._failures < self.threshold:
                return None
            self._backoff = self.min_backoff
            self._open_until = now + self._backoff
            return "breaker_opened"


@dataclass
class _Fill:
    future: Future[G4Load]
    blocks: dict[BlockKey, list[_TransferRef]]
    deadline: float
    # Each block's size: pools can differ, so the byte counts cannot be derived
    # from the block count.
    sizes: dict[BlockKey, int] = field(default_factory=dict)
    # For a block that spans several slots: the keys its slots are stored under, and
    # the size of slot 0, which names the block for presence checks.
    pieces: dict[BlockKey, tuple[BlockKey, ...]] = field(default_factory=dict)
    heads: dict[BlockKey, int] = field(default_factory=dict)
    started_at: float | None = None
    abandoned: bool = False
    job: "_ReadJob | None" = None

    @property
    def bytes(self) -> int:
        return sum(self.sizes.values())


@dataclass(eq=False, slots=True)
class _ReadJob:
    """Phase times of one lane load job, when telemetry is on."""

    # The lane fills and records ``phases`` and stamps ``finished_at`` before
    # the job's future resolves; the main loop reads ``finished_at`` only after.
    phases: Counter[str] = field(default_factory=Counter)
    finished_at: float | None = None


@dataclass(eq=False)
class _ReadLane:
    """One independent read pipeline: its own NIXL agent and worker thread.

    The lane keeps one reader per block size. They share the lane's agent, so
    extra pools add no storage connections.
    """

    executor: ThreadPoolExecutor
    readers: "dict[int, _G4Reader]" = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Bytes of load jobs submitted to this lane and not finished, so a new job
    # goes to the least loaded lane.
    pending_bytes: int = 0


class _G4Reader:
    """Check and read raw G4 blocks through one NIXL agent.

    The runner registers G2 and framework CPU destinations once, then reads
    whole blocks straight into them. ``load`` exchanges validated Python bytes.
    """

    def __init__(
        self,
        agent: Any,
        backend: str,
        locator: "_FileLocator | _ObjectLocator | _MemosLocator",
        *,
        max_query_keys: int,
        max_read_batch: int,
        max_inflight_reads: int,
        operation_timeout_seconds: float,
        use_direct_io: bool,
        poll_interval_seconds: float,
    ) -> None:
        if use_direct_io and locator.block_size_bytes % os.sysconf("SC_PAGE_SIZE"):
            raise ValueError("use_direct_io block size must be page aligned")
        self._agent = agent
        self._backend = backend
        self._locator = locator
        self._max_record_bytes = locator.block_size_bytes
        self._max_query_keys = max_query_keys
        self._max_read_batch = max_read_batch
        self._max_inflight_reads = max_inflight_reads
        self._read_progress: float | None = None
        self._query_progress = 0.0
        self._query_slowest = 0.0
        self._use_direct_io = use_direct_io
        self._poll_interval_seconds = poll_interval_seconds
        self._next_dev = 1
        self._timeout = operation_timeout_seconds
        self._pending_cleanup: list[_ReadResources] = []
        self._pinned: list[tuple[int, int, tuple[int, ...], list[Any]]] = []
        self._destinations: list[tuple[int, int, Any]] = []
        self._closed = False
        # Set by the lane thread for the length of one load_into call.
        self._phases: Counter[str] | None = None
        if isinstance(locator, _FileLocator):
            # Opening the root mounts an automounted one first.
            locator.note_mount()

    def location(self, key: BlockKey) -> str:
        """Return a file path or object key."""
        if _key_problem(key) is not None:
            raise ValueError("block hash must be 1..256 bytes")
        return self._locator.location(key)

    def query(
        self, keys: Sequence[BlockKey], *, deadline: float | None = None
    ) -> list[G4QueryResult]:
        """Report each key as available, missing, or check failed. No payload."""
        if self._closed:
            raise RuntimeError("G4 storage is closed")
        _require_keys(keys)
        if deadline is not None and time.monotonic() >= deadline:
            return [_failed(key, "deadline") for key in keys]
        self._retry_cleanup()
        indexed: list[G4QueryResult | None] = [None] * len(keys)
        pending: list[tuple[int, BlockKey]] = []
        for index, key in enumerate(keys):
            problem = _key_problem(key)
            if problem is not None:
                indexed[index] = G4QueryResult(
                    key=key, status=G4Availability.CHECK_FAILED, reason=problem
                )
            else:
                pending.append((index, key))
        self._query_slowest = 0.0
        if pending and not self._locator.reachable():
            for index, key in pending:
                indexed[index] = G4QueryResult(
                    key=key,
                    status=G4Availability.CHECK_FAILED,
                    reason="inaccessible",
                )
            pending = []
        for start in range(0, len(pending), self._max_query_keys):
            chunk = pending[start : start + self._max_query_keys]
            chunk_keys = [key for _index, key in chunk]
            if deadline is not None and time.monotonic() >= deadline:
                found = [_failed(key, "deadline") for key in chunk_keys]
            else:
                found = self._query_chunk(
                    chunk_keys, self._operation_deadline(deadline)
                )
            for (index, _key), result in zip(chunk, found, strict=True):
                indexed[index] = result
        if any(result is None for result in indexed):
            raise RuntimeError("G4 query lost a block result")
        return [result for result in indexed if result is not None]

    def attach_pinned(self, address: int, length: int, devices: Sequence[int]) -> None:
        """Register one G2 range once. Later payload transfers reuse it.

        Registration can clear the buffer, so this runs before the pool is filled.
        A reader of a size shared by several pools attaches each pool's range.
        """
        if (
            type(address) is not int
            or type(length) is not int
            or address <= 0
            or length < 1
        ):
            raise ValueError("pinned range must be a positive address and length")
        if (
            isinstance(devices, (bytes, str))
            or not isinstance(devices, Sequence)
            or not devices
            or any(type(device) is not int or device < 0 for device in devices)
        ):
            raise ValueError("pinned devices must be non-negative integers")
        registrations = []
        for device in dict.fromkeys(devices):
            registrations.append(
                self._agent.register_memory(
                    [(address, length, device, "")],
                    "DRAM",
                    backends=[self._backend],
                )
            )
        self._pinned.append(
            (address, length, tuple(dict.fromkeys(devices)), registrations)
        )

    def detach_pinned(self) -> bool:
        """Drop the G2 registration. False leaves it attached for a retry."""
        while self._destinations:
            try:
                if (
                    self._agent.deregister_memory(
                        self._destinations[-1][2], backends=[self._backend]
                    )
                    is False
                ):
                    return False
            except Exception:
                logger.warning("G4 destination deregister failed", exc_info=True)
                return False
            self._destinations.pop()
        while self._pinned:
            registrations = self._pinned[-1][3]
            while registrations:
                try:
                    released = self._agent.deregister_memory(
                        registrations[-1], backends=[self._backend]
                    )
                except Exception:
                    logger.warning("G4 pinned deregister failed", exc_info=True)
                    return False
                if released is False:
                    return False
                registrations.pop()
            self._pinned.pop()
        return True

    def _covers(self, address: int, length: int, device: int) -> bool:
        if (
            device == 0
            and length > 0
            and any(
                address >= base and length <= size - (address - base)
                for base, size, _registration in self._destinations
            )
        ):
            return True
        return length > 0 and any(
            device in devices and address >= base and length <= size - (address - base)
            for base, size, devices, _registrations in self._pinned
        )

    def attach_destination(self, address: int, length: int) -> None:
        """Register a caller-owned CPU region once, before accepting deliveries."""
        registration = self._agent.register_memory(
            [(address, length, 0, "")], "DRAM", backends=[self._backend]
        )
        self._destinations.append((address, length, registration))

    def _operation_deadline(self, deadline: float | None) -> float:
        own = time.monotonic() + self._timeout
        return own if deadline is None else min(own, deadline)

    def load(self, keys: Sequence[BlockKey], deadline: float | None = None) -> G4Load:
        """Load every key and return its own outcome.

        ``prefix_length`` counts the leading loaded blocks. A missing key does
        not skip the ones after it. ``deadline`` is a ``time.monotonic`` instant
        that may only shorten the configured operation timeout.
        """
        deadline = self._operation_deadline(deadline)
        queried = self.query(keys, deadline=deadline)
        size = self._locator.block_size_bytes
        blocks: list[G4LoadedBlock | None] = [None] * len(queried)
        pending: list[int] = []
        for index, result in enumerate(queried):
            if result.status is G4Availability.AVAILABLE:
                pending.append(index)
            else:
                status, reason = _status_from_query(result)
                blocks[index] = G4LoadedBlock(result.key, status, reason=reason)
        for start in range(0, len(pending), self._max_read_batch):
            chunk = pending[start : start + self._max_read_batch]
            buffer, pinned = _scratch(size * len(chunk))
            base = ctypes.addressof(pinned)
            group = [
                (queried[index].key, base + position * size)
                for position, index in enumerate(chunk)
            ]
            outcomes = self._read_group(
                group, deadline, (buffer, pinned), pre_probe=False
            )
            for position, (index, outcome) in enumerate(
                zip(chunk, outcomes, strict=True)
            ):
                if outcome.status is G4LoadStatus.LOADED:
                    data = bytes(buffer[position * size : (position + 1) * size])
                    outcome = G4LoadedBlock(outcome.key, outcome.status, data=data)
                blocks[index] = outcome
        return _finish_load([block for block in blocks if block is not None])

    def load_into(
        self,
        slots: Sequence[tuple[BlockKey, int, int]],
        deadline: float | None = None,
        *,
        known_keys: frozenset[BlockKey] = frozenset(),
        phases: Counter[str] | None = None,
    ) -> G4Load:
        """Load each payload straight into its ``(key, address, length)`` slot.

        ``data`` stays empty. ``LOADED`` means the slot already holds the payload.
        Slots are read in transfers of up to ``max_read_batch`` blocks.
        ``phases``, when given, sums the time spent in each read phase.
        """
        self._mark_read_progress()
        self._phases = phases
        try:
            return self._load_into(slots, deadline, known_keys)
        finally:
            self._phases = None
            self._read_progress = None

    def _mark_read_progress(self) -> None:
        self._read_progress = time.monotonic()

    def _load_into(
        self,
        slots: Sequence[tuple[BlockKey, int, int]],
        deadline: float | None,
        known_keys: frozenset[BlockKey],
    ) -> G4Load:
        deadline = self._operation_deadline(deadline)
        checked = iter(
            self._check(
                tuple(key for key, _address, _length in slots if key not in known_keys),
                deadline,
            )
        )
        queried = [
            G4QueryResult(key=key, status=G4Availability.AVAILABLE)
            if key in known_keys
            else next(checked)
            for key, _address, _length in slots
        ]
        self._mark_read_progress()
        blocks: list[G4LoadedBlock | None] = [None] * len(slots)
        eligible: list[int] = []
        for index, (result, (_key, address, length)) in enumerate(
            zip(queried, slots, strict=True)
        ):
            if result.status is not G4Availability.AVAILABLE:
                status, reason = _status_from_query(result)
                blocks[index] = G4LoadedBlock(result.key, status, reason=reason)
            elif not self._covers(address, length, 0):
                blocks[index] = G4LoadedBlock(
                    result.key, G4LoadStatus.FAILED, reason="unpinned"
                )
            elif length != self._locator.block_size_bytes:
                blocks[index] = G4LoadedBlock(
                    result.key, G4LoadStatus.INCOMPATIBLE, reason="size"
                )
            elif self._use_direct_io and address % os.sysconf("SC_PAGE_SIZE"):
                blocks[index] = G4LoadedBlock(
                    result.key, G4LoadStatus.FAILED, reason="unaligned"
                )
            else:
                eligible.append(index)
        groups = [
            [
                (slots[index][0], slots[index][1])
                for index in eligible[start : start + self._max_read_batch]
            ]
            for start in range(0, len(eligible), self._max_read_batch)
        ]
        for index, outcome in zip(
            eligible, self._read_groups(groups, deadline), strict=True
        ):
            blocks[index] = outcome
        return _finish_load([block for block in blocks if block is not None])

    def _read_group(
        self,
        group: Sequence[tuple[BlockKey, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
        *,
        pre_probe: bool = True,
    ) -> list[G4LoadedBlock]:
        """Read whole blocks, one ``(key, destination address)`` each.

        One transfer carries the group, so a single block is a group of one.
        When the transfer fails, each block is settled on its own, so one missing
        block does not fail the others.
        """
        size = self._locator.block_size_bytes
        keys = [key for key, _address in group]
        try:
            # OBJ reports a short GET as success. Confirm the final byte exists
            # before transferring into a managed G2 slot, and again afterwards.
            done = (
                not (self._locator.tail_probe and pre_probe)
                or self._read_tails(keys, deadline) is not None
            ) and self._read_batch(
                [(key, address, 0, size) for key, address in group], deadline, scratch
            )
            if not done:
                return self._read_group_again(group, deadline, scratch, pre_probe)
            if not self._locator.tail_probe:
                return [G4LoadedBlock(key, G4LoadStatus.LOADED) for key in keys]
            tails = self._read_tails(keys, deadline)
            return [
                G4LoadedBlock(key, G4LoadStatus.LOADED)
                if tails is not None
                and tails[position] == ctypes.string_at(address + size - 1, 1)
                else self._failed_read(key, deadline)
                for position, (key, address) in enumerate(group)
            ]
        except TimeoutError:
            return [
                G4LoadedBlock(key, G4LoadStatus.FAILED, reason="deadline")
                for key in keys
            ]

    def _read_group_again(
        self,
        group: Sequence[tuple[BlockKey, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None,
        pre_probe: bool,
    ) -> list[G4LoadedBlock]:
        """Settle a failed transfer block by block.

        A group of one cannot be split, so its key is checked again: a block that
        vanished is reported as removed, any other failure as failed. A larger
        group is read again as groups of one, so one missing block does not
        fail the others.
        """
        if time.monotonic() >= deadline:
            return [
                G4LoadedBlock(key, G4LoadStatus.FAILED, reason="deadline")
                for key, _address in group
            ]
        if len(group) == 1:
            return [self._failed_read(group[0][0], deadline)]
        return [
            block
            for item in group
            for block in self._read_group(
                [item], deadline, scratch, pre_probe=pre_probe
            )
        ]

    def _read_tails(
        self, keys: Sequence[BlockKey], deadline: float
    ) -> list[bytes] | None:
        """Read the last byte of each block with one transfer."""
        size = self._locator.block_size_bytes
        buffer, pinned = _scratch(len(keys))
        base = ctypes.addressof(pinned)
        done = self._read_batch(
            [(key, base + position, size - 1, 1) for position, key in enumerate(keys)],
            deadline,
            (buffer, pinned),
        )
        return (
            [bytes(buffer[position : position + 1]) for position in range(len(keys))]
            if done
            else None
        )

    def _check(self, keys: Sequence[BlockKey], deadline: float) -> list[G4QueryResult]:
        """Run ``query`` as the check phase of a load."""
        marks = {} if self._phases is not None and keys else None
        _mark(marks, "checking")
        try:
            return self.query(keys, deadline=deadline)
        finally:
            _mark(marks, "checked")
            self._add_phases(marks)

    def _add_phases(self, marks: dict[str, float] | None) -> None:
        if marks is not None and self._phases is not None:
            for scope, start, end in _phase_spans(_READ_PHASES, marks):
                self._phases[scope] += end - start

    def _failed_read(self, key: BlockKey, deadline: float) -> G4LoadedBlock:
        again = self._check((key,), deadline)[0]
        if time.monotonic() >= deadline:
            return G4LoadedBlock(key, G4LoadStatus.FAILED, reason="deadline")
        if again.status is G4Availability.MISSING:
            return G4LoadedBlock(key, G4LoadStatus.MISSING, reason="removed")
        logger.warning("G4 read into local DRAM failed and the block is still present")
        return G4LoadedBlock(key, G4LoadStatus.FAILED, reason="transfer_failed")

    def _post_read_batch(
        self,
        items: Sequence[tuple[BlockKey, int, int, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
    ) -> tuple[_ReadResources, str] | None:
        """Read ``(key, address, offset, length)`` ranges with one NIXL transfer.

        ``scratch`` is a local buffer that this call registers. Without it the
        addresses are pre-registered pinned slots that belong to vLLM, so the
        transfer is never abandoned and has stopped touching them on return.
        False means the transfer failed and the destinations hold nothing usable.
        """
        if time.monotonic() >= deadline:
            raise TimeoutError("G4 read deadline expired")
        # A failed release can still own native registrations. Do not build up
        # more reads until those registrations can be released safely.
        self._retry_cleanup()
        if self._pending_cleanup:
            return None
        # Lengths come from stored bytes. Never size a buffer from them unbounded.
        if not items or any(
            length <= 0
            or (self._max_record_bytes is not None and length > self._max_record_bytes)
            for _key, _address, _offset, length in items
        ):
            logger.warning("G4 record read length is out of bounds")
            return None
        if scratch is None and not all(
            self._covers(address, length, 0) for _key, address, _offset, length in items
        ):
            return None
        marks = {} if self._phases is not None else None
        _mark(marks, "opened")
        devices = list(range(self._next_dev, self._next_dev + len(items)))
        self._next_dev += len(items)
        resources = _ReadResources(
            self._agent,
            scratch[0] if scratch is not None else None,
            scratch[1] if scratch is not None else None,
        )
        handed_off = False
        try:
            if self._use_direct_io:
                for _key, address, offset, length in items:
                    self._require_alignment(address, offset, length)
            resources.registrations.append(
                self._agent.register_memory(
                    [
                        (
                            offset,
                            length,
                            device,
                            "ro,direct:" + self._locator.location(key)
                            if self._use_direct_io
                            else self._locator.read_meta(key),
                        )
                        for (key, _address, offset, length), device in zip(
                            items, devices, strict=True
                        )
                    ],
                    self._locator.mem_type,
                    backends=[self._backend],
                )
            )
            if scratch is not None:
                resources.registrations.append(
                    self._agent.register_memory(
                        [(ctypes.addressof(scratch[1]), len(scratch[0]), 0, "")],
                        "DRAM",
                        backends=[self._backend],
                    )
                )
            resources.handle = self._agent.initialize_xfer(
                "READ",
                self._agent.get_xfer_descs(
                    [(address, length, 0) for _key, address, _offset, length in items],
                    "DRAM",
                ),
                self._agent.get_xfer_descs(
                    [
                        (offset, length, device)
                        for (_key, _address, offset, length), device in zip(
                            items, devices, strict=True
                        )
                    ],
                    self._locator.mem_type,
                ),
                self._agent.name,
                backends=[self._backend],
            )
            resources.quiesced = False
            _mark(marks, "posting")
            state = self._agent.transfer(resources.handle)
            _mark(marks, "posted")
            handed_off = True
            return resources, state
        except TimeoutError:
            raise
        except Exception:
            logger.warning("G4 read submission failed", exc_info=True)
            return None
        finally:
            if not handed_off:
                _mark(marks, "releasing")
                if marks is not None:
                    # A failed submission ends its open or post phase here.
                    marks.setdefault(
                        "posted" if "posting" in marks else "posting",
                        marks["releasing"],
                    )
                self._cleanup_read(resources, scratch is None)
                _mark(marks, "released")
            self._add_phases(marks)

    def _require_alignment(self, address: int, offset: int, length: int) -> None:
        alignment = os.sysconf("SC_PAGE_SIZE")
        if address % alignment or offset % alignment or length % alignment:
            raise ValueError(
                "G4 direct I/O address, offset and length must be page aligned"
            )

    def _cleanup_read(self, resources: _ReadResources, external: bool) -> None:
        if external and resources.handle is not None and not resources.quiesced:
            self._wait_for_pinned_read(resources)
        if not self._release_transfer(resources):
            self._pending_cleanup.append(resources)
            _RETAINED_READS.append(resources)

    def _finish_read_batch(
        self,
        resources: _ReadResources,
        state: str,
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
    ) -> bool:
        marks = {} if self._phases is not None else None
        _mark(marks, "waiting")
        try:
            while state in ("PROC", "PEND"):
                remaining = deadline - time.monotonic()
                if remaining <= 0 and scratch is not None:
                    raise TimeoutError("G4 read deadline expired")
                time.sleep(
                    self._poll_interval_seconds
                    if remaining <= 0
                    else min(self._poll_interval_seconds, remaining)
                )
                state = self._read_state(resources)
            self._mark_read_progress()
            resources.quiesced = state == "DONE" or (
                state == "ERR" and self._backend == "OBJ"
            )
            if scratch is None and state not in ("PROC", "PEND"):
                resources.quiesced = True
            return state == "DONE"
        except TimeoutError:
            raise
        except Exception:
            logger.warning("G4 read into local DRAM failed", exc_info=True)
            return False
        finally:
            _mark(marks, "releasing")
            self._cleanup_read(resources, scratch is None)
            _mark(marks, "released")
            self._add_phases(marks)

    def _read_batch(
        self,
        items: Sequence[tuple[BlockKey, int, int, int]],
        deadline: float,
        scratch: tuple[memoryview, Any] | None = None,
    ) -> bool:
        posted = self._post_read_batch(items, deadline, scratch)
        return posted is not None and self._finish_read_batch(
            *posted, deadline, scratch
        )

    def _read_groups(
        self,
        groups: Sequence[Sequence[tuple[BlockKey, int]]],
        deadline: float,
    ) -> list[G4LoadedBlock]:
        # OBJ needs tail probes; keep its validation path intact. POSIX can post
        # multiple whole-block transfers before waiting for any of them.
        if self._max_inflight_reads == 1 or self._locator.tail_probe:
            return [
                block for group in groups for block in self._read_group(group, deadline)
            ]
        result = []
        size = self._locator.block_size_bytes
        for start in range(0, len(groups), self._max_inflight_reads):
            posted = []
            completed = []
            try:
                for group in groups[start : start + self._max_inflight_reads]:
                    try:
                        transfer = self._post_read_batch(
                            [(key, address, 0, size) for key, address in group],
                            deadline,
                        )
                    except TimeoutError:
                        transfer = None
                    posted.append((group, transfer))
            finally:
                # Drain everything already posted even if a later submission
                # fails. The caller owns every destination in this window.
                error = None
                for group, transfer in posted:
                    try:
                        ok = transfer is not None and self._finish_read_batch(
                            *transfer, deadline
                        )
                        completed.append((group, ok))
                    except Exception as exc:
                        # _finish_read_batch cleans up its own resources. Drain
                        # the remaining destinations before propagating errors.
                        error = error or exc
                if error is not None:
                    raise error
            # Retry failed groups only after all transfers in the window have
            # stopped. A metadata/retry error must not strand later destinations.
            for group, ok in completed:
                if ok:
                    result.extend(
                        G4LoadedBlock(key, G4LoadStatus.LOADED) for key, _ in group
                    )
                elif time.monotonic() >= deadline:
                    result.extend(
                        G4LoadedBlock(key, G4LoadStatus.FAILED, reason="deadline")
                        for key, _ in group
                    )
                else:
                    result.extend(self._read_group_again(group, deadline, None, True))
        return result

    def _wait_for_pinned_read(self, resources: _ReadResources) -> None:
        """Do not return while the backend may still write into vLLM's slots.

        Parking the transfer, as ``_wait_until_quiesced`` does, would let the
        caller reuse a slot under native I/O. When polling keeps failing, an
        accepted release of the handle is the proof that the transfer stopped.
        """
        faults = 0
        while resources.handle is not None and not resources.quiesced:
            try:
                state = self._read_state(resources)
            except Exception:
                faults += 1
                if faults == 1:
                    logger.warning("G4 pinned transfer still active", exc_info=True)
                if faults >= _QUIESCE_FAULTS and self._release_stopped(resources):
                    return
                time.sleep(self._poll_interval_seconds)
                continue
            faults = 0
            if state not in ("PROC", "PEND"):
                resources.quiesced = True
                return
            time.sleep(self._poll_interval_seconds)

    def _release_stopped(self, resources: _ReadResources) -> bool:
        try:
            if self._agent.release_xfer_handle(resources.handle) is False:
                return False
        except Exception:
            return False
        resources.handle = None
        resources.quiesced = True
        return True

    def _release_transfer(self, resources: _ReadResources) -> bool:
        if resources.handle is not None:
            if not resources.quiesced:
                try:
                    state = self._read_state(resources)
                except Exception:
                    if not resources.quiesced:
                        return False
                else:
                    resources.quiesced = state == "DONE" or (
                        state == "ERR" and self._backend == "OBJ"
                    )
                if not resources.quiesced:
                    return False
            try:
                if self._agent.release_xfer_handle(resources.handle) is False:
                    return False
            except Exception:
                logger.warning("G4 transfer release failed", exc_info=True)
                return False
            resources.handle = None
        while resources.registrations:
            registration = resources.registrations[-1]
            try:
                if (
                    registration is not None
                    and self._agent.deregister_memory(
                        registration, backends=[self._backend]
                    )
                    is False
                ):
                    return False
            except Exception:
                logger.warning("G4 deregister failed", exc_info=True)
                return False
            resources.registrations.pop()
        resources.pinned = None
        return True

    def _read_state(self, resources: _ReadResources) -> str:
        try:
            return self._agent.check_xfer_state(resources.handle)
        except nixlBackendError:
            # One OBJ descriptor has one SDK callback; its backend error is
            # published only after that read stops accessing the buffer.
            if self._backend == "OBJ":
                resources.quiesced = True
            raise

    def _retry_cleanup(self) -> None:
        for resources in tuple(self._pending_cleanup):
            if self._release_transfer(resources):
                self._pending_cleanup.remove(resources)
                _RETAINED_READS.remove(resources)

    def close(self) -> None:
        """Release retained reads; a failed close may be retried safely."""
        self._closed = True
        self._retry_cleanup()
        if self._pending_cleanup:
            raise RuntimeError("G4 transfers or registrations are still active")

    def _query_chunk(
        self, keys: list[BlockKey], deadline: float
    ) -> list[G4QueryResult]:
        # shortcut: OBJ queryMem fails the whole batch when any key errors,
        # retry by halves so missing and storage errors stay per key. Halving
        # stops at ``deadline``: against hung storage every call can take the
        # backend's own timeout, and the calls double at each level.
        if not keys:
            return []
        if time.monotonic() >= deadline:
            return [_failed(key, "timeout") for key in keys]
        started = time.monotonic()
        try:
            infos = self._agent.query_memory(
                [(0, 0, 0, self._locator.location(key)) for key in keys],
                self._backend,
                self._locator.mem_type,
            )
        except Exception:
            self._note_query_call(started)
            logger.warning(
                "G4 availability query failed for %s blocks",
                len(keys),
                exc_info=True,
            )
            return self._split_query(keys, deadline)
        self._note_query_call(started)
        if not isinstance(infos, list) or len(infos) != len(keys):
            logger.warning("G4 availability query returned an unexpected result count")
            return self._split_query(keys, deadline)
        return [self._one_info(key, info) for key, info in zip(keys, infos)]

    def _note_query_call(self, started: float) -> None:
        """One presence storage call returned: progress for both stall rules."""
        now = time.monotonic()
        self._query_slowest = max(self._query_slowest, now - started)
        self._query_progress = now
        if self._read_progress is not None:
            self._read_progress = now

    def _split_query(
        self, keys: list[BlockKey], deadline: float
    ) -> list[G4QueryResult]:
        if time.monotonic() >= deadline:
            return [_failed(key, "timeout") for key in keys]
        if len(keys) == 1:
            return [_failed(keys[0], "storage_error")]
        mid = len(keys) // 2
        return self._query_chunk(keys[:mid], deadline) + self._query_chunk(
            keys[mid:], deadline
        )

    def _one_info(self, key: BlockKey, info: object) -> G4QueryResult:
        if info is None:
            status, reason = self._locator.absent(key)
            return G4QueryResult(key=key, status=status, reason=reason)
        if not isinstance(info, dict):
            return _failed(key, "storage_error")
        try:
            size = _parse_size(info.get("size"))
        except ValueError:
            return _failed(key, "storage_error")
        if size is None and self._locator.size_required:
            return _failed(key, "storage_error")
        if size is not None:
            expected = self._locator.block_size_bytes
            if size != expected:
                if size < expected and isinstance(self._locator, _FileLocator):
                    # Shorter than the block size named by the path.
                    return G4QueryResult(
                        key=key,
                        status=G4Availability.CHECK_FAILED,
                        size_bytes=size,
                        reason="incomplete",
                    )
                return _failed(key, "incompatible")
        return G4QueryResult(key=key, status=G4Availability.AVAILABLE, size_bytes=size)


def _scratch(size: int) -> tuple[memoryview, Any]:
    """Return a local buffer and a ctypes view that keeps it from resizing."""
    alignment = os.sysconf("SC_PAGE_SIZE")
    owner = bytearray(size + alignment)
    address = ctypes.addressof((ctypes.c_char * len(owner)).from_buffer(owner))
    offset = -address % alignment
    buffer = memoryview(owner)[offset : offset + size]
    return buffer, (ctypes.c_char * size).from_buffer(buffer)


def _failed_block(key: BlockKey, part: G4LoadedBlock | None) -> G4LoadedBlock:
    """The failure of one slot, reported for the block that owns the slot."""
    if part is None:
        return G4LoadedBlock(key, G4LoadStatus.FAILED, reason="slot_missing")
    return G4LoadedBlock(key, part.status, reason=part.reason)


def _handled_at(fill: _Fill) -> float | None:
    return time.monotonic() if fill.job is not None else None


def _finish_load(blocks: list[G4LoadedBlock]) -> G4Load:
    prefix = next(
        (
            i
            for i, block in enumerate(blocks)
            if block.status is not G4LoadStatus.LOADED
        ),
        len(blocks),
    )
    return G4Load(blocks=tuple(blocks), prefix_length=prefix)


def _status_from_query(result: G4QueryResult) -> tuple[G4LoadStatus, str]:
    if result.reason == "timeout":
        return G4LoadStatus.FAILED, "deadline"
    if result.status is G4Availability.MISSING:
        return G4LoadStatus.MISSING, result.reason or "not_found"
    mapped = {
        "incomplete": G4LoadStatus.INCOMPLETE,
        "incompatible": G4LoadStatus.INCOMPATIBLE,
        "malformed_key": G4LoadStatus.MALFORMED,
    }.get(result.reason)
    if mapped is not None:
        return mapped, result.reason
    return G4LoadStatus.FAILED, result.reason or "storage_error"


def _failed(key: BlockKey, reason: str) -> G4QueryResult:
    return G4QueryResult(key=key, status=G4Availability.CHECK_FAILED, reason=reason)


def _parse_size(raw: object) -> int | None:
    if raw is None:
        return None
    if type(raw) is not str or len(raw) > 20 or not raw.isdecimal():
        raise ValueError("G4 query size is not a decimal size")
    return int(raw)


def _require_keys(keys: Sequence[BlockKey]) -> None:
    if isinstance(keys, (bytes, str)) or not isinstance(keys, Sequence):
        raise TypeError("keys must be a sequence of block keys")


def _piece_key(key: BlockKey, index: int, label: str) -> BlockKey:
    """Storage key of slot ``index`` of a block that spans several pool slots.

    Slot 0 keeps the block's own key, so a block of one slot is named as before and
    a presence check for the key finds slot 0. Later slots append their position and
    pool, so a fetch that lays the block out differently finds nothing instead of
    reading one slot's bytes into another.
    """
    if index == 0:
        return key
    pool = label.partition(":")[0]
    derived = BlockKey(key + b"\x00" + f"{index}:{pool}".encode())
    if len(derived) > MAX_BLOCK_KEY_BYTES:
        raise ValueError("block key is too long to name its slots")
    return derived


@dataclass(frozen=True)
class _Write:
    key: BlockKey
    source: _MemDescriptor
    deadline: float
    started: float | None
    # The block's later slots, each stored as its own object under its _piece_key().
    rest: tuple[tuple[BlockKey, _MemDescriptor], ...] = ()

    @property
    def size(self) -> int:
        """Size of slot 0: the size the block's own key is stored under."""
        return self.source.size

    @property
    def bytes(self) -> int:
        return self.source.size + sum(source.size for _name, source in self.rest)


@dataclass
class _WriteLane:
    agent: Any
    executor: ThreadPoolExecutor
    capacity: int
    g2_registrations: dict[str, Any] = field(default_factory=dict)
    framework_registrations: list[tuple[str, Any]] = field(default_factory=list)
    batch: tuple[_Write, ...] = ()
    future: Future[set[BlockKey]] | None = None
    started: float | None = None


_WRITE_PHASES = (
    ("g4_write_open", "started", "placed"),
    ("g4_write_post", "placed", "submitted"),
    ("g4_write_wait", "submitted", "finished"),
    ("g4_write_release", "finished", "released"),
    ("g4_write_publish", "released", "published"),
)


# Each read phase is the lane thread's own time, summed over the checks and
# transfers of one load job, so the phases never overlap.
_READ_PHASES = (
    ("g4_read_check", "checking", "checked"),
    ("g4_read_open", "opened", "posting"),
    ("g4_read_post", "posting", "posted"),
    ("g4_read_wait", "waiting", "releasing"),
    ("g4_read_release", "releasing", "released"),
)


def _phase_spans(
    table: tuple[tuple[str, str, str], ...], marks: dict[str, float]
) -> list[tuple[str, float, float]]:
    """Return (scope, start, end) for each phase of ``table`` with both marks."""
    return [
        (scope, marks[start], marks[end])
        for scope, start, end in table
        if start in marks and end in marks
    ]


def _write_phases(marks: dict[str, float]) -> list[tuple[str, float, float]]:
    """Return (scope, start, end) for each write phase that has both marks."""
    return _phase_spans(_WRITE_PHASES, marks)


def _write_result(served: int, total: int) -> str:
    return "success" if served == total else "partial" if served else "failed"


def _mark(marks: dict[str, float] | None, name: str) -> None:
    if marks is not None:
        marks[name] = time.monotonic()


class _G4:
    def __init__(
        self, options: G4Options, agent_name: str, kvcr: "_KVCRCore | None" = None
    ) -> None:
        if type(agent_name) is not str or not agent_name:
            raise ValueError("G4 agent name must be non-empty")
        self._config = options
        # Pools may differ in block size. A block's name includes its size, so G4
        # keeps one reader per distinct size and sizes each block individually.
        self._block_sizes: tuple[int, ...] = (
            tuple(dict.fromkeys(size for _name, size in kvcr.pool_layouts))
            if kvcr is not None
            else ()
        )
        self._agent_name = agent_name
        self._kvcr = kvcr
        self._agent: Any | None = None
        self._lanes: list[_WriteLane] = []
        self._queued: deque[_Write] = deque()
        self._pending: set[BlockKey] = set()
        self._direct_deposits: dict[
            OpHandle, tuple[dict[BlockKey, OpEntryResult], set[BlockKey]]
        ] = {}
        self._direct_waiters: dict[BlockKey, list[OpHandle]] = {}
        self._stopping = threading.Event()
        self._workers_closed = True
        self._file_identity: tuple[int, int] | None = None
        self._file_root_was_mount = False
        self._block_dirs = _BlockDirCache()
        self._init_reads()

    def initialize_progress(self, progress: _KVCRProgress) -> None:
        # The storage probe blocks in NIXL. Running it here puts it on the progress
        # thread, inside the caller's startup_timeout_seconds wait.
        self._open_client()
        self._open_readers()
        local = self._kvcr._local_dram if self._kvcr is not None else None
        if self._kvcr is None:
            return
        options = self._config
        regions = (
            local._pools.memory_regions
            if local is not None
            else self._kvcr._memory_regions[0].values()
        )
        descriptors = [
            (
                region.addr,
                region.size + (region.count - 1) * (region.stride or region.size),
                region.device_Id,
                "",
            )
            for region in regions
            if region.mem_type == "DRAM"
        ]
        backends = (
            [options.backend]
            if options.root is not None
            else [
                target.backend
                for target in (options.obj, options.memos)
                if target is not None
            ]
        )
        capacity, extra = divmod(options.max_inflight_writes, options.write_workers)
        for index in range(options.write_workers):
            lane = _WriteLane(
                self._agent
                if index == 0
                else self._create_client(f"{self._agent_name}-write{index}"),
                ThreadPoolExecutor(1, thread_name_prefix=f"kvcr-g4-write{index}"),
                min(options.max_write_batch, capacity + (index < extra)),
            )
            self._lanes.append(lane)
            self._workers_closed = False
            # Register a single G2 pool once per lane, as in g4-dev2. The
            # residency claim keeps every direct source alive until native I/O stops.
            for backend in dict.fromkeys(backends):
                if local is not None:
                    registration = lane.agent.register_memory(
                        descriptors, "DRAM", backends=[backend]
                    )
                    if registration is None:
                        raise RuntimeError(f"G4 {backend} G2 registration failed")
                    lane.g2_registrations[backend] = registration
                else:
                    for descriptor in descriptors:
                        registration = lane.agent.register_memory(
                            [descriptor], "DRAM", backends=[backend]
                        )
                        if registration is None:
                            raise RuntimeError(
                                f"G4 {backend} framework registration failed"
                            )
                        lane.framework_registrations.append((backend, registration))

    def _open_client(self) -> None:
        if self._agent is None:
            self._agent = self._create_client(self._agent_name)

    def _create_client(self, name: str) -> Any:
        obj = self._config.obj
        memos = self._config.memos
        backends: list[
            tuple[G4ObjectOptions | G4DocaMemosOptions | None, dict[str, str]]
        ] = []
        if obj is not None:
            backends.append((obj, _object_params(obj)))
        if memos is not None:
            backends.append((memos, _memos_params(memos)))
        if not backends:
            backends.append((None, _file_params(self._config)))
        agent = None
        try:
            agent = nixl_agent(name, nixl_agent_config(backends=[]))
            plugins = agent.get_plugin_list()
            for storage, params in backends:
                backend = (
                    storage.backend if storage is not None else self._config.backend
                )
                if backend not in plugins:
                    raise RuntimeError(f"NIXL {backend} plugin is not available")
                agent.create_backend(backend, params)
                self._probe_backend(agent, backend, storage, name)
            return agent
        except BaseException as error:
            # The caller keeps this exception, and its traceback keeps every frame
            # alive, including each frame's reference to the half-open agent.
            # register_memory can fail and probe.unlink can then raise; the
            # registration error stays chained and its frames keep the agent too.
            # The agent has no explicit close, so dropping those references is what
            # frees its native backend and Linux AIO context.
            _clear_exception_frames(error)
            agent = None
            raise

    def _probe_backend(
        self,
        agent: Any,
        backend: str,
        storage: G4ObjectOptions | G4DocaMemosOptions | None,
        name: str,
    ) -> None:
        if storage is not None:
            # A missing key returns None. Access and connection errors raise.
            # Query only because NIXL cannot delete an object after a write.
            key = f"{storage.prefix}/{name}_test_{uuid.uuid4().hex}"
            if isinstance(storage, G4DocaMemosOptions):
                key = hashlib.sha256(key.encode()).digest()[:16].hex()
            result = agent.query_memory([(0, 0, 0, key)], backend, "OBJ")
            if len(result) != 1:
                raise RuntimeError(f"invalid G4 {backend} probe response")
            return

        # rw,create: is NIXL path mode for open(O_CREAT), which also opens an
        # existing file. direct adds O_DIRECT. Deregister only closes the fd, so
        # the probe file is removed. NIXL cannot create exclusively, so a NIXL
        # query first refuses a pre-existing path, which is never opened or
        # removed.
        root = self._config.root
        assert root is not None
        probe = root / f"{name}_{threading.get_ident()}_test"
        if agent.query_memory([(0, 0, 0, str(probe))], backend, "FILE")[0] is not None:
            raise RuntimeError(
                f"G4 probe file {probe} already exists; refusing to reuse or "
                "remove it. Remove it if it is a stale probe file."
            )
        mode = "rw,create,direct" if self._config.use_direct_io else "rw,create"
        try:
            created = agent.register_memory(
                [(0, 0, 0, f"{mode}:{probe}")],
                "FILE",
                backends=[backend],
            )
            if created is None:
                raise RuntimeError("failed to create G4 probe file")
            if agent.deregister_memory(created, backends=[backend]) is False:
                raise RuntimeError("G4 probe registration did not close")
        finally:
            probe.unlink(missing_ok=True)
        if self._file_identity is None:
            info = root.stat()
            self._file_identity = (info.st_dev, info.st_ino)
            # An automounted root is mounted by now, so a root that is not a
            # mount point here is a plain directory and stays one.
            self._file_root_was_mount = _is_mount_point(root, info)

    def close_progress(self) -> None:
        self._stopping.set()
        active = [lane.future for lane in self._lanes if lane.future is not None]
        if active and wait(active, timeout=1).not_done:
            raise RuntimeError("G4 write workers did not quiesce")
        self._close_readers()
        for lane in self._lanes:
            lane.executor.shutdown()
            while lane.framework_registrations:
                backend, registration = lane.framework_registrations[-1]
                if (
                    lane.agent.deregister_memory(registration, backends=[backend])
                    is False
                ):
                    raise RuntimeError(
                        f"G4 {backend} framework registration did not close"
                    )
                lane.framework_registrations.pop()
            for backend, registration in tuple(lane.g2_registrations.items()):
                if (
                    lane.agent.deregister_memory(registration, backends=[backend])
                    is False
                ):
                    raise RuntimeError(f"G4 {backend} G2 registration did not close")
                del lane.g2_registrations[backend]
            lane.agent = None
        self._workers_closed = True
        self._agent = None

    def is_quiescent(self) -> bool:
        return self._workers_closed

    def close_main(self) -> None:
        assert self._kvcr is not None
        self.poll_main()
        self._lanes.clear()
        self._queued.clear()
        with self._telemetry_lock:
            self._store_resolved_at.clear()
        for key in self._pending:
            if self._kvcr._local_dram is None:
                self._finish_direct(key, False)
            else:
                self._kvcr._release_local_dram_sources(("g4_store", key))
        self._pending.clear()

    def deposit_direct(
        self,
        op_handle: OpHandle,
        blocks: dict[BlockKey, list[_TransferRef]],
        expected_layout: tuple[str, ...] | None,
    ) -> None:
        """Write framework blocks in place; callers retain them until completion."""
        core = self._kvcr
        assert core is not None and core._local_dram is None
        results: dict[BlockKey, OpEntryResult] = {}
        waiting: set[BlockKey] = set()
        for key, refs in blocks.items():
            try:
                if (
                    self._stopping.is_set()
                    or expected_layout is not None
                    or len(refs) != 1
                ):
                    raise ValueError("G4 direct writes require one whole block")
                source = core._address_descriptor(refs[0])
                if source.mem_type != "DRAM" or source.size not in self._block_sizes:
                    raise ValueError("G4 direct write requires a framework DRAM block")
                SharedBlockId(
                    version=KV_VERSION,
                    block_key=key,
                    block_size_bytes=source.size,
                    prefix=self._config.prefix,
                )
            except (ValueError, TypeError):
                results[key] = _FAILED_RESULT
                continue
            if key not in self._pending:
                self._queued.append(
                    _Write(
                        key,
                        source,
                        time.monotonic() + core.config.operation_timeout_ms / 1000,
                        core._timer(),
                    )
                )
                self._pending.add(key)
            waiting.add(key)
            self._direct_waiters.setdefault(key, []).append(op_handle)
        if waiting:
            self._direct_deposits[op_handle] = (results, waiting)
        else:
            core._complete(op_handle, results)

    def _finish_direct(self, key: BlockKey, published: bool) -> None:
        assert self._kvcr is not None
        for handle in self._direct_waiters.pop(key, ()):
            results, waiting = self._direct_deposits[handle]
            results[key] = _SUCCESS_RESULT if published else _FAILED_RESULT
            waiting.remove(key)
            if not waiting:
                del self._direct_deposits[handle]
                self._kvcr._complete(handle, results)

    # Reads and presence checks. Each read lane and the check worker own a NIXL
    # agent, so a stalled storage call cannot hold up another lane or the writes.

    def _init_reads(self) -> None:
        options = self._config
        self._pending_read_bytes = 0
        # Each key's block size, learned from this process's writes, reads and
        # presence checks. A check for an unknown key tries every pool's size.
        # The check worker reads it too, so one lock guards it.
        self._key_sizes: OrderedDict[BlockKey, int] = OrderedDict()
        self._key_sizes_lock = threading.Lock()
        self._deliveries: list[tuple[_Fill, _Op]] = []
        self._events: Counter[str] = Counter()
        self._telemetry_lock = threading.Lock()
        self._timings: deque[tuple[str, float, str]] = deque()
        self._store_resolved_at: dict[BlockKey, float] = {}
        self._read_stalled = False
        self._read_lanes: list[_ReadLane] = []
        self._next_read_lane = 0
        self._query_executor: ThreadPoolExecutor | None = None
        self._size_executor: ThreadPoolExecutor | None = None
        self._query_readers: dict[int, _G4Reader] = {}
        self._queries: dict[Future, list[BlockKey]] = {}
        self._querying: set[BlockKey] = set()
        self._query_started: dict[BlockKey, float] = {}
        kvcr = self._kvcr
        self._telemetry_enabled = kvcr is not None and kvcr._stats is not None
        self._slow_query_logged_at = float("-inf")
        # The batch whose storage call has not started. Later keys join it.
        self._open_query: list[BlockKey] | None = None
        self._query_lock = threading.Lock()
        self._breaker = _CheckBreaker(
            options.breaker_failures,
            options.breaker_min_backoff_seconds,
            options.breaker_max_backoff_seconds,
        )
        # The batch that is the breaker's probe, and the storage call now
        # running on the check worker: [started, counted as a stall, is probe].
        self._probe_batch: list[BlockKey] | None = None
        self._call: list | None = None
        self._available: OrderedDict[BlockKey, tuple[bool, float]] = OrderedDict()
        # Keys whose last G4 read failed, until when they answer MISS. The
        # framework recomputes them instead of loading again from bad storage.
        self._read_failed: OrderedDict[BlockKey, float] = OrderedDict()
        # Keys whose block this process wrote or read back. G4 is never
        # reclaimed, so a block it holds needs no second write.
        self._persisted: OrderedDict[BlockKey, None] = OrderedDict()
        self._fills: list[_Fill] = []

    def _readers(self, agent_name: str) -> dict[int, _G4Reader]:
        """One reader per block size over a single new agent."""
        client = self._create_client(agent_name)
        return {size: self._reader(client, size) for size in self._block_sizes}

    def _reader(self, client: Any, block_size: int) -> _G4Reader:
        options = self._config
        kvcr = self._kvcr
        assert kvcr is not None
        locator: _FileLocator | _ObjectLocator | _MemosLocator
        target = options.obj or options.memos
        if options.root is not None:
            backend = options.backend
            locator = _FileLocator(options.root, block_size, options.prefix)
        elif isinstance(target, G4DocaMemosOptions):
            backend = target.backend
            locator = _MemosLocator(target.prefix, block_size)
        else:
            assert target is not None
            backend = target.backend
            locator = _ObjectLocator(target.prefix, block_size)
        return _G4Reader(
            client,
            backend,
            locator,
            max_query_keys=options.max_query_keys,
            max_read_batch=options.max_read_batch,
            max_inflight_reads=options.max_inflight_reads,
            operation_timeout_seconds=kvcr.config.operation_timeout_ms / 1000,
            use_direct_io=options.root is not None and options.use_direct_io,
            poll_interval_seconds=options.poll_interval_seconds,
        )

    def _open_readers(self) -> None:
        """Create the read and check agents on the progress thread."""
        kvcr = self._kvcr
        if kvcr is None:
            return
        for index in range(self._config.read_workers):
            lane = _ReadLane(
                ThreadPoolExecutor(1, thread_name_prefix=f"kvcr-g4-read{index}")
            )
            self._read_lanes.append(lane)
            self._workers_closed = False
            lane.readers = self._readers(f"{self._agent_name}-read{index}")
        self._query_executor = ThreadPoolExecutor(1, thread_name_prefix="kvcr-g4-check")
        self._workers_closed = False
        if self._config.parallel_size_queries and len(self._block_sizes) > 1:
            # One agent per size: a lookup under each size runs on its own thread.
            self._query_readers = {
                size: self._reader(
                    self._create_client(f"{self._agent_name}-check{size}"), size
                )
                for size in self._block_sizes
            }
            self._size_executor = ThreadPoolExecutor(
                len(self._query_readers), thread_name_prefix="kvcr-g4-check-size"
            )
        else:
            self._query_readers = self._readers(f"{self._agent_name}-check")
        local = kvcr._local_dram
        if local is not None:
            # Each pool's G2 range goes to the readers of its block size.
            for region in local._pools.memory_regions:
                if region.size not in self._block_sizes:
                    raise ValueError(
                        "G4 requires each pool to be one contiguous block of "
                        "its configured size"
                    )
                for lane in self._read_lanes:
                    lane.readers[region.size].attach_pinned(
                        region.addr, region.size * region.count, (0,)
                    )
        for region in kvcr._memory_regions[0].values():
            # Only direct delivery reads into framework memory. Registering it
            # otherwise would also demand memory the backend can pin (DOCA_MEMOS
            # needs hugepages) for buffers G4 never touches. A region of another
            # size cannot be a direct destination.
            if (
                self._config.direct_delivery
                and region.mem_type == "DRAM"
                and region.size in self._block_sizes
            ):
                extent = region.size + (region.count - 1) * (
                    region.stride or region.size
                )
                for lane in self._read_lanes:
                    lane.readers[region.size].attach_destination(region.addr, extent)

    def _close_readers(self) -> None:
        """Stop reads and checks, then release their registrations."""
        for future in self._queries:
            future.cancel()
        reads = [*self._fills, *(fill for fill, _op in self._deliveries)]
        for fill in reads:
            fill.future.cancel()
        active = [*self._queries, *(fill.future for fill in reads)]
        if active and wait(active, timeout=1).not_done:
            raise RuntimeError("G4 operations are still active")
        self._reap_reads()
        executors = [lane.executor for lane in self._read_lanes]
        if self._query_executor is not None:
            executors.append(self._query_executor)
        if self._size_executor is not None:
            executors.append(self._size_executor)
        for executor in executors:
            executor.shutdown()
        readers = [
            *(reader for lane in self._read_lanes for reader in lane.readers.values()),
            *self._query_readers.values(),
        ]
        for reader in readers:
            reader._retry_cleanup()
            if reader._pending_cleanup or not reader.detach_pinned():
                raise RuntimeError("G4 transfers or registrations are still active")
            reader.close()
        self._read_lanes.clear()
        self._query_executor = None
        self._size_executor = None
        self._query_readers = {}

    def accepts(self, key: BlockKey) -> bool:
        return (
            bool(self._query_readers)
            and not self._stopping.is_set()
            and _key_problem(key) is None
        )

    def query(self, keys: tuple[BlockKey, ...]) -> set[BlockKey]:
        """Return the keys known to be in G4. See ``query_state``."""
        return self.query_state(keys)[0]

    def query_state(
        self, keys: tuple[BlockKey, ...], request_id: str | None = None
    ) -> tuple[set[BlockKey], set[BlockKey]]:
        """Enqueue unknown presence checks without blocking the framework.

        Returns the keys known to be in G4 and the keys whose check has not
        finished. The caller answers the second set with a retry, not a miss.
        """
        if not self._query_readers or self._stopping.is_set():
            return set(), set()
        now = time.monotonic()
        if self._telemetry_enabled:
            self._log_slow_checks(keys, now, request_id)
        mode = self._breaker.state(now)
        if mode == "open":
            # Storage keeps failing or hanging: report a miss, call nothing.
            self._event("check_skipped_breaker")
            return set(), set()
        if mode == "probe":
            return set(), self._start_probe(keys, now)
        stalled = self._check_stalled(now)
        found = set()
        unknown = set()
        pending = []
        for key in dict.fromkeys(keys):
            if not self.accepts(key):
                continue
            failed_until = self._read_failed.get(key)
            if failed_until is not None:
                if now < failed_until:
                    self._event("read_failed_skipped")
                    continue
                del self._read_failed[key]
            if self._config.trust_own_writes and key in self._persisted:
                self._persisted.move_to_end(key)
                found.add(key)
                self._event("check_skipped_known")
                continue
            known = self._available.get(key)
            if known is not None and now < known[1]:
                if known[0]:
                    found.add(key)
            else:
                started = self._query_started.get(key)
                if started is not None and now - started >= self._operation_timeout():
                    self._event("query_timeout")
                    continue
                if stalled and key not in self._querying:
                    # The check worker is stuck. A new check would only queue
                    # behind it, so answer now rather than after a wait.
                    self._event("check_skipped_stalled")
                    continue
                unknown.add(key)
                if key not in self._querying:
                    pending.append(key)
        if pending:
            executor = self._query_executor
            assert executor is not None
            with self._query_lock:
                # Keys that arrive before this call starts share it.
                room = max(0, self._config.max_pending_query_keys - len(self._querying))
                if len(pending) > room:
                    self._event("query_capacity", len(pending) - room)
                    unknown.difference_update(pending[room:])
                pending = pending[:room]
                if not pending:
                    return found, unknown
                cap = self._config.query_batch_keys
                index = 0
                while index < len(pending):
                    open_query = self._open_query
                    if open_query is not None and len(open_query) < cap:
                        # Keys that arrive before the open batch starts share it.
                        take = pending[index : index + cap - len(open_query)]
                        open_query.extend(take)
                    elif len(self._queries) < self._config.max_pending_queries:
                        take = pending[index : index + cap]
                        self._open_query = take
                        future = executor.submit(
                            self._timed,
                            "g4_check",
                            self._run_query,
                            take,
                            queued_at=now,
                        )
                        self._queries[future] = take
                    else:
                        rest = pending[index:]
                        unknown.difference_update(rest)
                        self._event("query_capacity", len(rest))
                        break
                    self._querying.update(take)
                    self._query_started.update((key, now) for key in take)
                    index += len(take)
        return found, unknown

    def _log_slow_checks(
        self, keys: tuple[BlockKey, ...], now: float, request_id: str | None
    ) -> None:
        """Log the oldest pending check among ``keys``, once per interval."""
        slow_after = self._config.slow_query_log_seconds
        # A key joins _query_started only when absent, so the first entry is
        # the oldest pending check.
        oldest = next(iter(self._query_started.values()), None)
        if (
            oldest is None
            or now - oldest < slow_after
            or now - self._slow_query_logged_at < slow_after
        ):
            return
        slow_keys = 0
        first: tuple[float, BlockKey] | None = None
        for key in dict.fromkeys(keys):
            started = self._query_started.get(key)
            if started is not None and now - started >= slow_after:
                slow_keys += 1
                if first is None or started < first[0]:
                    first = (started, key)
        if first is None:
            return
        with self._telemetry_lock:
            if now - self._slow_query_logged_at < slow_after:
                return
            self._slow_query_logged_at = now
        logger.warning(
            "G4 presence check pending: key_sha256=%s age_seconds=%.1f "
            "request_id=%s slow_keys=%d",
            hashlib.sha256(bytes(first[1])).hexdigest(),
            now - first[0],
            request_id,
            slow_keys,
        )

    def _count_expired_answers(self, results: list[G4QueryResult]) -> None:
        """Count results that replace a cached answer already past its TTL."""
        now = time.monotonic()
        self._event(
            "query_answer_expired",
            sum(
                (previous := self._available.get(result.key)) is not None
                and previous[1] <= now
                for result in results
            ),
        )

    def _run_query(self, batch: list[BlockKey]) -> list[G4QueryResult]:
        readers = self._query_readers
        assert readers
        started = time.monotonic()
        with self._query_lock:
            keys = tuple(batch)
            if self._open_query is batch:
                self._open_query = None
            probe = batch is self._probe_batch
            call = self._call = [started, False, probe]
        try:
            results, used = self._query_sizes(keys)
        except BaseException:
            self._end_call(call, False)
            raise
        # Judged by its slowest storage call, not by the batch total.
        self._end_call(
            call,
            max((reader._query_slowest for reader in used), default=0.0)
            < self._operation_timeout()
            and any(
                result.status is not G4Availability.CHECK_FAILED for result in results
            ),
        )
        return results

    def _query_sizes(
        self, keys: tuple[BlockKey, ...]
    ) -> tuple[list[G4QueryResult], list[_G4Reader]]:
        """Check each key under the size its pool writes it with.

        A name includes the block size, so a key of unknown size is looked up
        under every pool's size and the size that holds it is remembered.
        Pools are normally few, and one size costs a single lookup.
        """
        readers = self._query_readers
        wanted: dict[int, list[BlockKey]] = {size: [] for size in readers}
        for key in keys:
            size = self._size_of(key)
            for candidate in (size,) if size in readers else readers:
                wanted[candidate].append(key)
        found: dict[BlockKey, list[G4QueryResult]] = {key: [] for key in keys}
        groups = [(size, group) for size, group in wanted.items() if group]
        used = [readers[size] for size, _group in groups]
        executor = self._size_executor
        if executor is not None and len(groups) > 1:
            futures = [
                executor.submit(readers[size].query, group) for size, group in groups
            ]
            wait(futures)
            answers = [future.result() for future in futures]
        else:
            answers = [readers[size].query(group) for size, group in groups]
        for (size, _group), results in zip(groups, answers, strict=True):
            for result in results:
                found[result.key].append(result)
                if result.status is G4Availability.AVAILABLE:
                    self._note_size(result.key, size)
        return [self._merge_checks(found[key]) for key in keys], used

    @staticmethod
    def _merge_checks(results: list[G4QueryResult]) -> G4QueryResult:
        """A key is present if any size holds it. A failed lookup beats a miss."""
        for result in results:
            if result.status is G4Availability.AVAILABLE:
                return result
        for result in results:
            if result.status is G4Availability.CHECK_FAILED:
                return result
        return results[0]

    def _size_of(self, key: BlockKey) -> int | None:
        with self._key_sizes_lock:
            return self._key_sizes.get(key)

    def _note_size(self, key: BlockKey, size: int) -> None:
        with self._key_sizes_lock:
            self._key_sizes[key] = size
            self._key_sizes.move_to_end(key)
            while len(self._key_sizes) > self._config.max_persisted_keys:
                self._key_sizes.popitem(last=False)

    def _operation_timeout(self) -> float:
        assert self._kvcr is not None
        return self._kvcr.config.operation_timeout_ms / 1000

    def _end_call(self, call: list, ok: bool) -> None:
        with self._query_lock:
            if self._call is call:
                self._call = None
            counted = call[1]
        # A call that outlived the timeout was counted as a failure already.
        if not counted:
            self._event(self._breaker.record(ok, time.monotonic(), call[2]) or "")

    def _check_stalled(self, now: float) -> bool:
        with self._query_lock:
            call = self._call
        return call is not None and now - self._call_progress(call) >= (
            self._operation_timeout()
        )

    def _call_progress(self, call: list) -> float:
        """When a check batch last advanced: its start or its last storage call."""
        return max(
            [
                call[0],
                *(reader._query_progress for reader in self._query_readers.values()),
            ]
        )

    def _start_probe(self, keys: tuple[BlockKey, ...], now: float) -> set[BlockKey]:
        """Run one check, for the first key not already being checked."""
        executor = self._query_executor
        assert executor is not None
        for key in dict.fromkeys(keys):
            if not self.accepts(key) or key in self._querying:
                continue
            batch = [key]
            with self._query_lock:
                if len(self._queries) >= self._config.max_pending_queries:
                    return set()
                self._probe_batch = batch
                self._breaker.begin_probe()
                future = executor.submit(
                    self._timed, "g4_check", self._run_query, batch, queued_at=now
                )
                self._queries[future] = batch
                self._querying.add(key)
                self._query_started[key] = now
            self._event("breaker_probe")
            return {key}
        return set()

    def _event(self, reason: str, count: int = 1) -> None:
        if not count or not reason:
            return
        with self._telemetry_lock:
            self._events[reason] += count

    def _timed(
        self,
        scope: str,
        function,
        *args,
        queued_at: float | None = None,
        job: _ReadJob | None = None,
        **kwargs,
    ):
        started = time.monotonic()
        result = "failed"
        try:
            value = function(*args, **kwargs)
            result = "success"
            if isinstance(value, G4Load):
                served = sum(
                    block.status is G4LoadStatus.LOADED for block in value.blocks
                )
                result = (
                    "success"
                    if served == len(value.blocks)
                    else "partial"
                    if served
                    else "failed"
                )
            elif isinstance(value, list) and any(
                isinstance(item, G4QueryResult)
                and item.status is G4Availability.CHECK_FAILED
                for item in value
            ):
                result = "failed"
            return value
        finally:
            with self._telemetry_lock:
                if queued_at is not None:
                    self._timings.append(
                        (scope + "_queue", started - queued_at, "started")
                    )
                self._timings.append((scope, time.monotonic() - started, result))
                if job is not None:
                    self._timings.extend(
                        (phase, elapsed, result)
                        for phase, elapsed in job.phases.items()
                    )
                    job.finished_at = time.monotonic()

    def _admit_read(self, size: int) -> bool:
        if len(self._fills) + len(self._deliveries) >= self._config.max_pending_fills:
            self._event("read_jobs_capacity")
            return False
        if self._pending_read_bytes + size > self._config.max_pending_read_bytes:
            self._event("read_bytes_capacity")
            return False
        return True

    def _submit_read(
        self, slots, deadline: float
    ) -> tuple[Future[G4Load], _ReadJob | None]:
        kwargs: dict[str, Any] = {}
        if self._config.trust_own_writes:
            kwargs["known_keys"] = frozenset(
                key for key, _address, _length in slots if key in self._persisted
            )
        size = sum(length for _key, _address, length in slots)
        # Least loaded lane; equal loads rotate so the lanes fill evenly.
        count = len(self._read_lanes)
        start = self._next_read_lane
        self._next_read_lane = (start + 1) % count
        lane = min(
            (self._read_lanes[(start + step) % count] for step in range(count)),
            key=lambda candidate: candidate.pending_bytes,
        )
        job = _ReadJob() if self._telemetry_enabled else None
        if job is not None:
            kwargs["phases"] = job.phases
        with lane.lock:
            lane.pending_bytes += size
        try:
            future = lane.executor.submit(
                self._timed,
                "g4_read",
                self._load_slots,
                lane,
                slots,
                deadline,
                queued_at=time.monotonic(),
                job=job,
                **kwargs,
            )
        except BaseException:
            with lane.lock:
                lane.pending_bytes -= size
            raise

        def release(_future: Future, lane: _ReadLane = lane, size: int = size) -> None:
            with lane.lock:
                lane.pending_bytes -= size

        future.add_done_callback(release)
        self._pending_read_bytes += size
        return future, job

    @staticmethod
    def _load_slots(
        lane: _ReadLane,
        slots: tuple[tuple[BlockKey, int, int], ...],
        deadline: float,
        **kwargs,
    ) -> G4Load:
        """Read slots of every size on one lane, in the caller's slot order."""
        by_size: dict[int, list[tuple[BlockKey, int, int]]] = {}
        for slot in slots:
            by_size.setdefault(slot[2], []).append(slot)
        if len(by_size) == 1 and slots[0][2] in lane.readers:
            return lane.readers[slots[0][2]].load_into(slots, deadline, **kwargs)
        loaded: dict[BlockKey, G4LoadedBlock] = {}
        for size, group in by_size.items():
            reader = lane.readers.get(size)
            if reader is None:
                loaded.update(
                    (key, G4LoadedBlock(key, G4LoadStatus.INCOMPATIBLE, reason="size"))
                    for key, _address, _length in group
                )
                continue
            loaded.update(
                (block.key, block)
                for block in reader.load_into(group, deadline, **kwargs).blocks
            )
        return _finish_load([loaded[key] for key, _address, _length in slots])

    def start_deliver(self, op_handle, blocks, deadline: float) -> bool | None:
        """None selects managed staging for noncontiguous or remote destinations."""
        core = self._kvcr
        assert core is not None
        if not self._config.direct_delivery:
            return None
        slots = []
        try:
            for key, refs in blocks.items():
                if len(refs) != 1:
                    return None
                region = core._region(refs[0])
                if region.mem_type != "DRAM" or region.size not in self._block_sizes:
                    return None
                slots.append(self._slot(key, refs[0]))
        except ValueError:
            return None
        if self._stopping.is_set() or not self._admit_read(
            sum(length for _key, _address, length in slots)
        ):
            return False
        if self._stalled_read_lane(time.monotonic()):
            self._event("read_skipped_stalled")
            return False
        if self._breaker.state(time.monotonic()) != "closed":
            self._event("read_skipped_breaker")
            return False
        op = _Op(("g4_deliver", op_handle), frozenset(blocks))
        core._add_block_dependencies(op, new_operation=True)
        try:
            remaining = max(0.0, deadline - core._clock())
            future, job = self._submit_read(tuple(slots), time.monotonic() + remaining)
        except BaseException:
            core._remove_block_dependencies(op)
            raise
        self._deliveries.append(
            (
                _Fill(
                    future,
                    dict(blocks),
                    deadline,
                    sizes={key: length for key, _address, length in slots},
                    started_at=core._timer(),
                    job=job,
                ),
                op,
            )
        )
        return True

    def _finish_deliveries(self) -> None:
        core = self._kvcr
        assert core is not None
        for fill, op in tuple(self._deliveries):
            if not fill.future.done():
                continue
            handled_at = _handled_at(fill)
            self._deliveries.remove((fill, op))
            self._pending_read_bytes -= fill.bytes
            loaded = {}
            try:
                loaded = {block.key: block for block in fill.future.result().blocks}
            except CancelledError:
                pass
            except Exception:
                logger.warning("G4 direct delivery failed", exc_info=True)
            expired = self._stopping.is_set() or core._clock() >= fill.deadline
            results = {}
            for key in fill.blocks:
                block = loaded.get(key)
                self._available.pop(key, None)
                if block is not None and block.status is G4LoadStatus.LOADED:
                    self._remember_persisted(key, fill.sizes[key])
                    if expired:
                        # Loaded after the deadline: the framework sees a timeout.
                        self._remember_read_failed(key)
                else:
                    self._persisted.pop(key, None)
                    self._remember_read_failed(key)
                    self._event(
                        "read_"
                        + (
                            block.reason
                            if block is not None and block.reason
                            else "failed"
                        )
                    )
                results[key] = _load_result(block, expired)
            try:
                self._record_deliver(fill, loaded, expired, handled_at)
                core._complete(op.op_id[1], results)
            finally:
                core._remove_block_dependencies(op)

    def start_fill(
        self, blocks: dict[BlockKey, list[_TransferRef]], deadline: float
    ) -> bool:
        core = self._kvcr
        assert core is not None
        if self._stopping.is_set() or not self._read_lanes or not all(blocks.values()):
            return False
        pieces: dict[BlockKey, tuple[BlockKey, ...]] = {}
        heads: dict[BlockKey, int] = {}
        sizes: dict[BlockKey, int] = {}
        try:
            slots = []
            for key, refs in blocks.items():
                # Each pool slot of a block is its own object in storage.
                block_slots = [
                    self._slot(_piece_key(key, index, ref.label), ref)
                    for index, ref in enumerate(refs)
                ]
                slots.extend(block_slots)
                sizes[key] = sum(length for _key, _address, length in block_slots)
                if len(block_slots) > 1:
                    pieces[key] = tuple(name for name, _address, _length in block_slots)
                    heads[key] = block_slots[0][2]
            slots = tuple(slots)
        except Exception:
            logger.warning("G4 fill could not address a pool slot", exc_info=True)
            return False
        if not self._admit_read(sum(length for _key, _address, length in slots)):
            return False
        if self._stalled_read_lane(time.monotonic()):
            self._event("read_skipped_stalled")
            return False
        if self._breaker.state(time.monotonic()) != "closed":
            self._event("read_skipped_breaker")
            return False
        # The worker receives slot addresses and writes them through NIXL. The
        # slot stays reserved until that read returns, so a deadline cannot
        # reuse it underneath the transfer.
        remaining = max(0.0, deadline - core._clock())
        future, job = self._submit_read(slots, time.monotonic() + remaining)
        self._fills.append(
            _Fill(
                future,
                dict(blocks),
                deadline,
                sizes=sizes,
                pieces=pieces,
                heads=heads,
                started_at=core._timer(),
                job=job,
            )
        )
        return True

    def _slot(self, key: BlockKey, ref: _TransferRef) -> tuple[BlockKey, int, int]:
        assert self._kvcr is not None
        region = self._kvcr._region(ref)
        if region.size not in self._block_sizes:
            raise RuntimeError("G4 fill size does not match a pool block")
        address = region.addr + ref.element_index * (region.stride or region.size)
        return key, address, region.size

    def _stalled_read_lane(self, now: float) -> bool:
        """A lane whose load made no progress for the operation timeout."""
        timeout = self._operation_timeout()
        for lane in self._read_lanes:
            for reader in lane.readers.values():
                progress = reader._read_progress
                if progress is not None and now - progress >= timeout:
                    return True
        return False

    def _expire_reads(self) -> None:
        """Bound reads past their deadline without touching buffers under I/O."""
        core = self._kvcr
        assert core is not None
        now = core._clock()
        for fill in tuple(self._fills):
            if (
                now < fill.deadline
                or fill.abandoned
                or fill.future.done()
                or fill.future.cancel()
            ):
                continue
            # Still reading: fail its waiters now; the read keeps the slots.
            fill.abandoned = True
            self._event("read_abandoned", len(fill.blocks))
            core._discard_local_dram_fill(
                tuple(fill.blocks), dict.fromkeys(fill.blocks, _TIMEOUT_RESULT)
            )
        for fill, _op in self._deliveries:
            # Only a queued one cancels; a running one writes framework memory.
            if now >= fill.deadline:
                fill.future.cancel()
        stalled = self._stalled_read_lane(time.monotonic())
        if stalled and not self._read_stalled:
            self._event("read_stalled")
        self._read_stalled = stalled
        if stalled:
            self._event(self._breaker.hold_open(time.monotonic()) or "")

    def _poll_reads(self) -> None:
        core = self._kvcr
        if core is None or not self._query_readers:
            return
        self._expire_reads()
        with self._telemetry_lock:
            timings = list(self._timings)
            self._timings.clear()
            events = self._events.copy()
            self._events.clear()
        stats = core._stats
        if stats is not None:
            from ..runtime.core import DURATION_METRIC, G4_EVENTS_METRIC

            for scope, elapsed, result in timings:
                stats.observe_histogram(DURATION_METRIC, elapsed, (scope, result))
            for reason, count in events.items():
                stats.increase_counter(G4_EVENTS_METRIC, count, (reason,))
        self._finish_deliveries()
        self._count_stalled_check()
        for future, keys in tuple(self._queries.items()):
            if not future.done():
                continue
            del self._queries[future]
            self._querying.difference_update(keys)
            for key in keys:
                self._query_started.pop(key, None)
            try:
                results = future.result()
            except Exception:
                logger.warning("G4 presence check failed", exc_info=True)
                results = []
            if self._telemetry_enabled:
                self._count_expired_answers(results)
            for result in results:
                if result.status is G4Availability.CHECK_FAILED:
                    self._event("check_failed")
                elif result.status is G4Availability.MISSING:
                    self._event("check_missing")
                self._available[result.key] = (
                    result.status is G4Availability.AVAILABLE,
                    time.monotonic() + _QUERY_TTL_SECONDS,
                )
                self._available.move_to_end(result.key)
        if self._telemetry_enabled:
            self._event(
                "query_key_evicted",
                max(0, len(self._available) - self._config.max_cached_keys),
            )
        while len(self._available) > self._config.max_cached_keys:
            self._available.popitem(last=False)
        self._reap_fills()

    def _reap_reads(self) -> None:
        if self._kvcr is None:
            return
        self._reap_fills()
        self._finish_deliveries()

    def _count_stalled_check(self) -> None:
        """A storage call past the operation timeout holds the breaker open."""
        now = time.monotonic()
        with self._query_lock:
            call = self._call
            if call is None or now - self._call_progress(call) < (
                self._operation_timeout()
            ):
                return
            first = not call[1]
            call[1] = True
            probe = call[2]
        if first:
            self._event("check_stalled")
            if probe:
                self._event(self._breaker.record(False, now, probe) or "")
        self._event(self._breaker.hold_open(now) or "")

    def _reap_fills(self) -> None:
        for fill in tuple(self._fills):
            if fill.future.done():
                self._finish_fill(fill)

    def _finish_fill(self, fill: _Fill) -> None:
        core = self._kvcr
        assert core is not None
        handled_at = _handled_at(fill)
        self._fills.remove(fill)
        self._pending_read_bytes -= fill.bytes
        loaded: dict[BlockKey, G4LoadedBlock] = {}
        expired = core._clock() >= fill.deadline
        try:
            loaded = {block.key: block for block in fill.future.result().blocks}
        except CancelledError:
            expired = True
        except Exception:
            logger.warning("G4 fill failed", exc_info=True)
        for key, names in fill.pieces.items():
            # A block that spans several slots is loaded only if every slot is.
            parts = [loaded.get(name) for name in names]
            failed = next(
                (
                    part
                    for part in parts
                    if part is None or part.status is not G4LoadStatus.LOADED
                ),
                None,
            )
            if failed is not None:
                loaded[key] = (
                    failed if failed.key == key else _failed_block(key, failed)
                )
            for name in names[1:]:
                loaded.pop(name, None)
        for key in fill.blocks:
            self._finish_key(
                key, loaded.get(key), expired, fill.heads.get(key, fill.sizes[key])
            )
        self._record_deliver(fill, loaded, expired, handled_at)

    def _record_deliver(
        self,
        fill: _Fill,
        loaded: dict[BlockKey, G4LoadedBlock],
        expired: bool,
        handled_at: float | None,
    ) -> None:
        """Count blocks read from G4 into G2 or framework memory."""
        core = self._kvcr
        assert core is not None
        served_keys = [
            key
            for key, block in loaded.items()
            if block.status is G4LoadStatus.LOADED and not expired
        ]
        served = len(served_keys)
        if served == len(fill.blocks):
            result = "success"
        elif served:
            result = "partial"
        else:
            result = "failed"
        core._record_duration(_DELIVER_SCOPE, fill.started_at, result)
        if fill.job is not None:
            # Lane job end to this poll: the wait for the main loop.
            core._record_interval(
                "g4_read_handoff", fill.job.finished_at, handled_at, result
            )
        self._count_blocks(
            _DELIVER_SCOPE, served, sum(fill.sizes.get(key, 0) for key in served_keys)
        )

    def _count_blocks(self, scope: str, blocks: int, size_bytes: int) -> None:
        assert self._kvcr is not None
        stats = self._kvcr._stats
        if stats is None or blocks <= 0:
            return
        from ..runtime.core import TRANSFER_BLOCKS_METRIC, TRANSFER_BYTES_METRIC

        stats.increase_counter(TRANSFER_BLOCKS_METRIC, blocks, (scope,))
        stats.increase_counter(TRANSFER_BYTES_METRIC, size_bytes, (scope,))

    def _finish_key(
        self, key: BlockKey, block: G4LoadedBlock | None, expired: bool, size: int
    ) -> None:
        """Publish one key. The payload is already in its G2 slot."""
        core = self._kvcr
        assert core is not None
        self._available.pop(key, None)
        if block is not None and block.status is G4LoadStatus.LOADED:
            self._remember_persisted(key, size)
            if expired:
                self._remember_read_failed(key)
        else:
            self._persisted.pop(key, None)
            self._remember_read_failed(key)
            self._event(
                "read_"
                + (block.reason if block is not None and block.reason else "failed")
            )
        record = core._block_record_map.get(key)
        residency = record.local_dram if record is not None else None
        success = (
            not expired
            and residency is not None
            and not residency.remote_cancelled
            and block is not None
            and block.status is G4LoadStatus.LOADED
        )
        failure = _load_result(block, expired)
        core._complete_local_dram_fill(
            (key,),
            success=success,
            failures={key: _FAILED_RESULT if failure.success else failure},
        )

    def _remember_read_failed(self, key: BlockKey) -> None:
        """Answer MISS for ``key`` for one presence-cache TTL after a failed read."""
        self._read_failed[key] = time.monotonic() + _QUERY_TTL_SECONDS
        self._read_failed.move_to_end(key)
        while len(self._read_failed) > self._config.max_cached_keys:
            self._read_failed.popitem(last=False)

    def _remember_persisted(self, key: BlockKey, size: int) -> None:
        self._note_size(key, size)
        self._read_failed.pop(key, None)
        self._persisted[key] = None
        self._persisted.move_to_end(key)
        while len(self._persisted) > self._config.max_persisted_keys:
            self._persisted.popitem(last=False)

    def _remember_written(self, key: BlockKey, size: int) -> None:
        """A published write is present: answer checks for it without storage."""
        self._remember_persisted(key, size)
        self._available[key] = (True, time.monotonic() + _QUERY_TTL_SECONDS)
        self._available.move_to_end(key)

    def telemetry_state(self) -> dict[str, int]:
        return {
            "g4_pending_queries": len(self._queries),
            "g4_pending_fills": len(self._fills),
            "g4_pending_direct": len(self._deliveries),
            "g4_pending_query_keys": len(self._querying),
            "g4_pending_read_bytes": self._pending_read_bytes,
            "g4_pending_stores": len(self._pending),
            "g4_queued_writes": len(self._queued),
            "g4_inflight_writes": sum(len(lane.batch) for lane in self._lanes),
        }

    def resolve_eviction(
        self, meta: BlockMeta
    ) -> tuple[PlacementAction, CacheTier | None]:
        """Claim a complete G2 entry until the worker finishes publishing it."""
        core = self._kvcr
        assert core is not None and core._local_dram is not None
        key = meta.block_key
        if (
            key in self._pending
            or len(self._pending) >= self._config.max_inflight_writes
        ):
            return _G4_MOVE
        if key in self._persisted:
            # Storage already holds this block, so the G2 copy costs nothing to
            # drop. Rewriting it would spend a transfer and hold the slot until
            # the write landed.
            self._persisted.move_to_end(key)
            return (PlacementAction.DROP, None)
        if self._stopping.is_set():
            # No spill can start now, and dropping would lose a block that is
            # still resident. Leave it to the pool to reclaim.
            return (PlacementAction.KEEP, None)
        if not core._has_complete_local(key):
            return (PlacementAction.DROP, None)
        try:
            # Validate before claiming so a bad key cannot reserve capacity.
            SharedBlockId(
                version=KV_VERSION,
                block_key=key,
                block_size_bytes=meta.size_bytes,
                prefix=self._config.prefix,
            )
        except ValueError as error:
            return self._recover(meta, str(error))
        op_id = ("g4_store", key)
        sources = core._claim_local_dram_sources(op_id, (key,))
        if key not in sources:
            return (PlacementAction.KEEP, None)
        try:
            residency = sources[key]
            refs = core._local_dram._pools.source_refs(
                residency, range(len(residency.slots))
            )
            parts = [core._address_descriptor(ref) for ref in refs]
            if (
                not parts
                or any(
                    part.mem_type != "DRAM" or part.size not in self._block_sizes
                    for part in parts
                )
                or sum(part.size for part in parts) != meta.size_bytes
            ):
                raise ValueError("G4 store sources must match their DRAM pool slots")
            rest = tuple(
                (_piece_key(key, index, ref.label), part)
                for index, (ref, part) in enumerate(zip(refs, parts))
                if index
            )
            self._queued.append(
                _Write(
                    key,
                    parts[0],
                    time.monotonic() + core.config.operation_timeout_ms / 1000,
                    core._timer(),
                    rest,
                )
            )
            self._pending.add(key)
        except Exception:
            core._release_local_dram_sources(op_id)
            logger.warning("Could not prepare G4 spill", exc_info=True)
            return self._recover(meta, "could not prepare G4 spill")
        return _G4_MOVE

    def poll_main(self) -> None:
        core = self._kvcr
        assert core is not None
        self._poll_reads()
        for lane in self._lanes:
            future = lane.future
            if future is None or not future.done():
                continue
            try:
                published = future.result()
            except Exception:
                logger.warning("G4 batch write failed", exc_info=True)
                published = set()
            batch = lane.batch
            lane.future = None
            lane.batch = ()
            if lane.started is not None:
                served = sum(item.key in published for item in batch)
                result = _write_result(served, len(batch))
                with self._telemetry_lock:
                    self._timings.append(
                        ("g4_write", time.monotonic() - lane.started, result)
                    )
                lane.started = None
            for item in batch:
                self._finish_store(item, item.key in published)
        if self._stopping.is_set():
            return
        idle = [lane for lane in self._lanes if lane.future is None]
        for index, lane in enumerate(idle):
            # Spread a short queue across the available workers, keeping each
            # transfer within its share of the configured block budget.
            count = min(lane.capacity, ceil(len(self._queued) / (len(idle) - index)))
            if count:
                lane.batch = tuple(self._queued.popleft() for _ in range(count))
                lane.started = core._timer()
                # Separating the wait for a lane from the write itself tells a
                # starved lane apart from slow storage.
                queued = [
                    ("g4_spill_queue", lane.started - item.started, "started")
                    for item in lane.batch
                    if lane.started is not None and item.started is not None
                ]
                if queued:
                    with self._telemetry_lock:
                        self._timings.extend(queued)
                lane.future = lane.executor.submit(
                    self._write_batch_stamped, lane.agent, lane.batch
                )

    def _recover(
        self, meta: BlockMeta, reason: str
    ) -> tuple[PlacementAction, CacheTier | None]:
        assert self._kvcr is not None
        return self._kvcr._policy.decide_recovery(
            meta, PlacementFailure(_G4_MOVE, CacheTier.LOCAL_G2, reason, 1)
        )

    def _finish_store(self, item: _Write, published: bool) -> None:
        core = self._kvcr
        assert core is not None
        key = item.key
        core._record_transfer("g4_spill", item.started, published, 1, item.bytes)
        if item.started is not None:
            with self._telemetry_lock:
                resolved_at = self._store_resolved_at.pop(key, None)
            # Lane resolve to this poll: the wait for the main loop.
            core._record_duration(
                "g4_spill_handoff", resolved_at, "success" if published else "failed"
            )
        if not published:
            self._event("write_failed")
        if core._local_dram is None:
            if published:
                self._remember_written(key, item.size)
                core._publish_inventory((key,), CacheTier.G4, removed=False)
            self._pending.remove(key)
            self._finish_direct(key, published)
            return
        pools = core._local_dram._pools
        if published:
            self._remember_written(key, item.size)
            core._publish_inventory((key,), CacheTier.G4, removed=False)
        else:
            self._recover(
                core._block_meta(key, core._block_record_map[key], item.bytes),
                "G4 write failed",
            )
        pools.retire_sources((key,))
        # The waiter queued behind this spill must stop waiting for its slot,
        # whether the write landed or the block stays resident.
        pools.abandon_capacity_eviction(key)
        self._pending.remove(key)
        core._release_local_dram_sources(("g4_store", key))

    def _write_batch_stamped(
        self, agent: Any, batch: tuple[_Write, ...]
    ) -> set[BlockKey]:
        timed = any(item.started is not None for item in batch)
        try:
            return self._write_batch(agent, batch)
        finally:
            if timed:
                now = time.monotonic()
                with self._telemetry_lock:
                    for item in batch:
                        self._store_resolved_at[item.key] = now

    def _write_batch(self, agent: Any, batch: tuple[_Write, ...]) -> set[BlockKey]:
        now = time.monotonic()
        live = [item for item in batch if item.deadline > now]
        # A spill that waited out its deadline never reaches storage. It also
        # ends failed, so it counts under write_failed as well.
        self._event("write_queue_expired", len(batch) - len(live))
        if not live or self._stopping.is_set():
            return set()
        # A block that spans several pool slots stores each later slot as its own
        # object first, and slot 0, which a presence check looks for, only once
        # they all landed. A crash in between leaves a block that reads as absent.
        # Summed over pieces and targets, so each phase is one sample per batch.
        timed = any(item.started is not None for item in live)
        phases: Counter[str] | None = Counter() if timed else None
        published: set[BlockKey] = set()
        try:
            tails = [
                _Write(name, source, item.deadline, item.started)
                for item in live
                for name, source in item.rest
            ]
            landed = self._write_pieces(agent, tails, phases) if tails else set()
            heads = [
                _Write(item.key, item.source, item.deadline, item.started)
                for item in live
                if all(name in landed for name, _source in item.rest)
            ]
            if heads:
                published = self._write_pieces(agent, heads, phases)
        finally:
            if phases:
                result = _write_result(len(published), len(batch))
                with self._telemetry_lock:
                    self._timings.extend(
                        (scope, elapsed, result) for scope, elapsed in phases.items()
                    )
        return published

    def _write_pieces(
        self, agent: Any, live: list[_Write], phases: Counter[str] | None
    ) -> set[BlockKey]:
        """Write each item as one object and return the keys that landed."""
        opts = self._config
        if opts.root is not None:
            published = self._write_target(
                agent, live, opts.backend, opts.prefix, "FILE", phases=phases
            )
        else:
            published = {item.key for item in live}
            for target in (opts.obj, opts.memos):
                if target is not None:
                    published &= self._write_target(
                        agent,
                        live,
                        target.backend,
                        target.prefix,
                        "OBJ",
                        memos=isinstance(target, G4DocaMemosOptions),
                        phases=phases,
                    )
        return published

    def _write_target(
        self,
        agent: Any,
        batch: list[_Write],
        backend: str,
        prefix: str,
        memory_type: str,
        *,
        memos: bool = False,
        phases: Counter[str] | None,
    ) -> set[BlockKey]:
        root = self._config.root if memory_type == "FILE" else None
        direct = root is not None and self._config.use_direct_io
        mode = "rw,create,direct:" if direct else "rw,create:"
        alignment = os.sysconf("SC_PAGE_SIZE") if direct else 1
        staged: dict[BlockKey, tuple[Path, Path]] = {}
        items: list[_Write] = []
        remote: list[tuple[int, int, int, str]] = []
        published: set[BlockKey] = set()
        marks = {"started": time.monotonic()} if phases is not None else None
        try:
            if root is not None:
                self._check_root(root)
            for item in batch:
                block = SharedBlockId(
                    version=KV_VERSION,
                    block_key=item.key,
                    block_size_bytes=item.size,
                    prefix=prefix,
                )
                if item.source.addr % alignment or item.size % alignment:
                    logger.warning("G4 O_DIRECT address and size must be page-aligned")
                    self._event("write_rejected")
                    continue
                if root is not None:
                    path = block.file_path(root)
                    try:
                        # Only a write that created a directory can have raced a
                        # mount that dropped, so only that one re-checks the root.
                        if self._block_dirs.ensure(root, path.parent):
                            self._check_root(root)
                    except OSError:
                        logger.warning("Could not stage G4 file", exc_info=True)
                        self._event("write_rejected")
                        continue
                    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
                    staged[item.key] = (temp, path)
                    name = f"{mode}{temp}"
                else:
                    name = block.object_key()
                    if memos:
                        name = hashlib.sha256(name.encode()).hexdigest()[:32]
                remote.append((0, item.size, len(remote), name))
                items.append(item)
            if items:
                local = [
                    (item.source.addr, item.size, item.source.device_Id)
                    for item in items
                ]
                registration = agent.register_memory(
                    remote, memory_type, backends=[backend]
                )
                if registration is None:
                    raise RuntimeError(f"G4 {memory_type} registration failed")
                _mark(marks, "placed")
                try:
                    written = self._post_and_finish(
                        agent, backend, memory_type, items, local, remote, marks
                    )
                finally:
                    self._deregister(agent, registration, backend)
                    _mark(marks, "released")
                for item in items:
                    if item.key in written and (
                        root is None
                        or self._publish_file(root, staged[item.key], item.size)
                    ):
                        published.add(item.key)
                _mark(marks, "published")
        finally:
            for temp, _ in staged.values():
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "Could not remove G4 staging file %s", temp, exc_info=True
                    )
            if phases is not None and marks is not None:
                for scope, start, end in _write_phases(marks):
                    phases[scope] += end - start
        return published

    def _check_root(self, root: Path) -> None:
        """Fail the write unless the root is the one G4 probed, or a remount.

        When a mounted root drops, its mountpoint directory stays and leads to
        the local disk, where spills would be invisible to peers and hidden
        again by the next mount. A remount gives the root a new device, so an
        identity that changed is accepted only while the root is still the root
        of a mount, and the new identity is kept for later writes.
        """
        info = root.stat()
        identity = (info.st_dev, info.st_ino)
        if identity == self._file_identity:
            return
        if self._file_root_was_mount and _is_mount_point(root, info):
            self._file_identity = identity
            # The directories this process created went with the old mount.
            self._block_dirs.forget()
            return
        raise OSError(f"G4 file root changed: {root}")

    def _publish_file(self, root: Path, staged: tuple[Path, Path], size: int) -> bool:
        temp, path = staged
        try:
            self._check_root(root)
            if temp.stat().st_size != size:
                raise OSError(f"G4 staged file has an unexpected size: {temp}")
            try:
                os.link(temp, path)
            except FileExistsError:
                existing = path.lstat()
                return stat.S_ISREG(existing.st_mode) and existing.st_size == size
        except OSError:
            logger.warning("Could not publish G4 file %s", path, exc_info=True)
            return False
        return True

    def _post_and_finish(
        self,
        agent: Any,
        backend: str,
        memory_type: str,
        batch: list[_Write],
        local: list[tuple[int, int, int]],
        remote: list[tuple[int, int, int, str]],
        marks: dict[str, float] | None,
    ) -> set[BlockKey]:
        # OBJ may report the first failed descriptor while other callbacks are
        # still using the registered buffer. Give each object its own handle,
        # and post those handles together before polling any of them.
        file_batch = memory_type == "FILE"
        groups = (
            [list(range(len(batch)))]
            if file_batch
            else [[i] for i in range(len(batch))]
        )
        posted: list[tuple[list[int], Any, float, str | None]] = []
        written: set[BlockKey] = set()
        try:
            for indexes in groups:
                deadline = max(batch[i].deadline for i in indexes)
                if self._stopping.is_set():
                    break
                if time.monotonic() >= deadline:
                    continue
                try:
                    handle = agent.initialize_xfer(
                        "WRITE",
                        agent.get_xfer_descs([local[i] for i in indexes], "DRAM"),
                        agent.get_xfer_descs(
                            [remote[i][:3] for i in indexes], memory_type
                        ),
                        agent.name,
                        backends=[backend],
                    )
                    if handle is None:
                        raise RuntimeError("G4 could not initialize write transfer")
                except Exception:
                    logger.warning("Could not initialize G4 write", exc_info=True)
                    continue
                state = None
                try:
                    state = agent.transfer(handle)
                except Exception:
                    logger.warning("Could not post G4 write", exc_info=True)
                finally:
                    # A raised post can still have submitted native I/O.
                    posted.append((indexes, handle, deadline, state))
        finally:
            _mark(marks, "submitted")
            for indexes, handle, deadline, state in posted:
                if self._finish_transfer(agent, handle, deadline, state, file_batch):
                    written.update(batch[i].key for i in indexes)
            _mark(marks, "finished")
        return written

    def _finish_transfer(
        self,
        agent: Any,
        handle: Any,
        deadline: float,
        state: str | None,
        can_cancel: bool,
    ) -> bool:
        faults = 0
        while True:
            try:
                if state not in ("DONE", "ERR"):
                    state = agent.check_xfer_state(handle)
                faults = 0
            except Exception as error:
                if not can_cancel and isinstance(error, nixlBackendError):
                    # A single object has one callback. Its backend error is
                    # reported only after that callback stops using the buffer.
                    state = "ERR"
                if faults == 0:
                    logger.warning("G4 transfer status failed", exc_info=True)
                faults += 1
            if state in ("DONE", "ERR") or (
                can_cancel
                and (
                    faults >= 2
                    or self._stopping.is_set()
                    or time.monotonic() >= deadline
                )
            ):
                try:
                    # A release accepted by NIXL proves it no longer needs the
                    # memory, even if posting or polling reported an error.
                    if agent.release_xfer_handle(handle) is not False:
                        return state == "DONE"
                except Exception:
                    pass
            time.sleep(_POLL_INTERVAL)

    @staticmethod
    def _deregister(agent: Any, registration: Any, backend: str) -> None:
        while True:
            try:
                if (
                    agent.deregister_memory(registration, backends=[backend])
                    is not False
                ):
                    return
            except Exception:
                pass
            time.sleep(_POLL_INTERVAL)


def _clear_exception_frames(error: BaseException) -> None:
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        for chained in (current.__cause__, current.__context__):
            if chained is not None:
                pending.append(chained)
        pending.extend(getattr(current, "exceptions", ()))


def _file_params(options: G4Options) -> dict[str, str]:
    params = dict(options.backend_options)
    if options.backend == "POSIX" and not any(
        name in params for name in ("use_uring", "use_aio", "use_posix_aio")
    ):
        params["use_aio"] = "true"
    return params


def _object_params(options: G4ObjectOptions) -> dict[str, str]:
    params = {
        "bucket": options.bucket,
        "endpoint_override": options.endpoint,
        "access_key": options.access_key,
        "secret_key": options.secret_key,
        "accelerated": "true" if options.accelerated else "false",
    }
    if options.region:
        params["region"] = options.region
    if options.session_token:
        params["session_token"] = options.session_token
    if params.keys() & options.backend_options.keys():
        raise ValueError("G4 object backend options repeat configured fields")
    return {**params, **options.backend_options}


def _memos_params(options: G4DocaMemosOptions) -> dict[str, str]:
    params = {"device_name": options.device_name}
    if options.num_tasks is not None:
        params["num_tasks"] = str(options.num_tasks)
    if options.nguid:
        params["nguid"] = options.nguid
    if params.keys() & options.backend_options.keys():
        raise ValueError("G4 memos backend options repeat configured fields")
    if options.backend_options.get("convert_key_to_128bit", "false").lower() == "true":
        raise ValueError("G4 memos requires convert_key_to_128bit to be false")
    return {**params, **options.backend_options}
