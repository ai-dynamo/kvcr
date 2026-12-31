# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Recovery wire projection, mirroring, and bounded journal storage."""

import ctypes
import ctypes.util
import hashlib
import hmac
import logging
import mmap
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Annotated, Any

import msgspec

from ..backends.local_disk import _G3, _G3Residency
from ..backends.local_dram_pools import (
    _LocalDramPools,
    _LocalDramResidency,
    _LocalDramState,
    _validate_key_layout,
)
from ..config import KVCRBackendConfigs, KVCRConfig, KVCRGuardConfig
from ..runtime.core import _BlockRecord, _KVCRCore
from ..types import BlockKey, RecoveryMirrorError
from .memory import _JOURNAL_HEADER_BYTES, KVCRPoolAttachment, KVCRPoolSpec
from .protocol import KVCRClient, KVCRPoolHold, _PoolDescriptor

if TYPE_CHECKING:
    from ..api import KVCRBindings

logger = logging.getLogger(__name__)

_ACQUIRE, _RELEASE = 2, 3


@cache
def _atomics() -> tuple[Any, Any]:
    """Bind libatomic's 8-byte acquire/release operations on first use.

    Late because libatomic is a system library, not a declared dependency:
    importing kvcr must not require what only recovery uses.
    """
    # Keep the GIL across these tiny atomics to avoid a handoff for every frame.
    library = ctypes.PyDLL(ctypes.util.find_library("atomic") or "libatomic.so.1")
    load, store = library["__atomic_load_8"], library["__atomic_store_8"]
    load.argtypes, load.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_uint64
    store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    store.restype = None
    return load, store


class _AtomicU64:
    def __init__(self, address: int) -> None:
        self._address = address
        self._load, self._store = _atomics()

    def load_acquire(self) -> int:
        return int(self._load(self._address, _ACQUIRE))

    def store_release(self, value: int) -> None:
        self._store(self._address, value, _RELEASE)


_INVALID_OFFSET, _PUBLISHED_OFFSET, _CONSUMED_OFFSET = 0, 128, 192
_VALID, _INVALID = 0, 1
_ALIGNMENT = 8
_MAX_FRAME_SIZE = (1 << 16) - 1
# Size, record type, key size. Per frame because BlockKey has no declared
# width, so nothing would make a lease-wide key size true.
_FRAME_HEADER = struct.Struct("<HHH")

# A reader must never infer a record's kind from whether it happens to decode.
_RECORD_BLOCK = 1
_RECORD_TYPES = frozenset({_RECORD_BLOCK})


# Arrays avoid repeating field names in the bounded ring. G3 stores its complete
# layout and slots; recovery records from the old single-slot format are rejected.
class _RecoveryBlock(msgspec.Struct, frozen=True, array_like=True):
    # Ordered (full descriptor label, slot) pairs, or nothing. Pools may repeat.
    g2: (
        Annotated[
            list[tuple[str, Annotated[int, msgspec.Meta(ge=0)]]],
            msgspec.Meta(min_length=1),
        ]
        | None
    ) = None
    g3: (
        tuple[
            Annotated[tuple[str, ...], msgspec.Meta(min_length=1)],
            Annotated[
                tuple[Annotated[int, msgspec.Meta(ge=0)], ...],
                msgspec.Meta(min_length=1),
            ],
        ]
        | None
    ) = None
    position: Annotated[int, msgspec.Meta(ge=-1)] = -1
    block_hash: int | bytes | None = None
    key_layout: tuple[str, ...] | None = None


# A handback frame may append the block's last access. Journal frames keep the
# encoding above byte for byte, so they never grow; a frame written without it
# decodes as never accessed.
class _HandbackRecoveryBlock(_RecoveryBlock, frozen=True, array_like=True):
    last_access: float | None = None


_RECOVERY_ENCODER = msgspec.msgpack.Encoder()
_RECOVERY_DECODER = msgspec.msgpack.Decoder(_HandbackRecoveryBlock)


# Only a handback record carries the block's last access: it is written once
# from the closed core's table, so the Guard's serves cost nothing extra. A
# journal frame is written only when a residency changes, so any time it held
# would be stale by promotion; journal frames and the mirror a Guard keeps
# therefore leave it unset, and a promoted Guard ranks by position. A handback
# frame that would exceed _MAX_FRAME_SIZE with the time drops it. Times come
# from time.monotonic(), shared by every process that maps the pool.
def _is_recoverable(record: _BlockRecord) -> bool:
    """Whether this record still names bytes a later holder of the pool can use.

    Both carriers of recovered state ask this -- the frames written to a
    handback region and the records a standing-down Guard keeps -- so that the
    two cannot come to describe different pools.
    """
    local_dram = record.local_dram
    return record.g3 is not None or (
        local_dram is not None
        and local_dram.state is _LocalDramState.READY
        and not local_dram.pending_labels
    )


def _project_recovery_record(record: _BlockRecord) -> _RecoveryBlock:
    """The persistent part of a record, as a journal frame carries it."""
    disk = record.g3
    local_dram = record.local_dram
    complete = (
        local_dram is not None
        and local_dram.state is _LocalDramState.READY
        and not local_dram.pending_labels
    )
    # Slots already encode the whole declaration unless some pieces were excluded.
    key_layout = disk.key_layout if disk is not None else None
    if complete and len(local_dram.key_layout) != len(local_dram.slots):
        key_layout = local_dram.key_layout
    return _RecoveryBlock(
        g2=local_dram.slots if complete else None,
        g3=(disk.layout, disk.slots) if disk is not None else None,
        position=record.position,
        block_hash=record.block_hash if complete or disk is not None else None,
        key_layout=key_layout,
    )


def _handback_payload(key: bytes, record: _BlockRecord) -> bytes:
    """A handback frame's payload: the journal form plus last access, if it fits."""
    projected = _project_recovery_record(record)
    if record.last_access is not None:
        timed = _RECOVERY_ENCODER.encode(
            _HandbackRecoveryBlock(
                **msgspec.structs.asdict(projected), last_access=record.last_access
            )
        )
        if _FRAME_HEADER.size + len(key) + len(timed) <= _MAX_FRAME_SIZE:
            return timed
    return _RECOVERY_ENCODER.encode(projected)


def _decode_recovery_record(
    payload: bytes, pool_names: tuple[str, ...]
) -> _BlockRecord:
    recovered = _RECOVERY_DECODER.decode(payload)
    key_layout = recovered.key_layout
    disk = (
        _G3Residency(*recovered.g3, key_layout=key_layout)
        if recovered.g3 is not None
        else None
    )
    if key_layout is None:
        if disk is not None:
            labels = set()
            for label in disk.layout:
                pool, separator, part = label.partition(":")
                if pool not in pool_names or (
                    separator and (part in ("", "*") or label in labels)
                ):
                    raise ValueError("G3 recovery layout does not match the pool group")
                labels.add(label)
        labels: set[str] = set()
        for label, _ in recovered.g2 or ():
            pool, separator, part = label.partition(":")
            if pool not in pool_names or (
                separator and (part in ("", "*") or label in labels)
            ):
                raise ValueError("G2 recovery location does not match the pool group")
            labels.add(label)
    else:
        # Matching the validated local pieces also validates both tiers' labels.
        local = _validate_key_layout(key_layout, pool_names)
        if (
            (recovered.g2 is None and disk is None)
            or (disk is not None and local != disk.layout)
            or (
                recovered.g2 is not None
                and local != tuple(label for label, _ in recovered.g2)
            )
        ):
            raise ValueError("recovery reservation does not match key layout")
    return _BlockRecord(
        local_dram=(
            _LocalDramResidency(
                recovered.g2, _LocalDramState.READY, key_layout=key_layout
            )
            if recovered.g2 is not None
            else None
        ),
        g3=disk,
        position=recovered.position,
        block_hash=recovered.block_hash,
        last_access=recovered.last_access,
    )


class RecoveryJournalError(RuntimeError):
    """The shared journal is incomplete or malformed."""


class RecoveryJournalTornError(RecoveryJournalError):
    """A handback region whose write never finished.

    Distinct from a region that disagrees about terms: this one is a write this
    service itself did not complete, so nobody is ever going to make sense of
    it and it can be thrown away. A region under other terms means the pool's
    configuration moved, which is not supposed to happen and is reported.
    """


class RecoveryJournal:
    """One-producer, one-consumer ring over a shared pool attachment.

    Each side caches only the cursor it advances and acquire-loads the peer's: a
    libatomic call through ctypes costs ~1.2us against ~140ns for the frame it
    orders. The invalid flag is read once per side, on first use.
    """

    def __init__(self, pool: KVCRPoolAttachment) -> None:
        self._pool = pool
        self._capacity = pool._spec.journal_bytes - _JOURNAL_HEADER_BYTES
        base = pool.address
        self._published = _AtomicU64(base + _PUBLISHED_OFFSET)
        self._consumed = _AtomicU64(base + _CONSUMED_OFFSET)
        self._invalid = _AtomicU64(base + _INVALID_OFFSET)
        # On first use: this may attach to a journal already in progress.
        self._published_local: int | None = None
        self._consumed_local: int | None = None
        self._invalid_local = False

    def reset(self) -> None:
        """Reset while no producer or consumer is using the pool."""
        self._pool._require_mapping()
        self._consumed.store_release(0)
        self._published.store_release(0)
        self._invalid.store_release(_VALID)
        self._published_local = self._consumed_local = 0
        self._invalid_local = False

    def publish(self, record_type: int, key: bytes, payload: bytes) -> bool:
        """Publish one typed keyed frame, or permanently invalidate the journal."""
        mapping = self._pool._require_mapping()
        if record_type not in _RECORD_TYPES:
            raise ValueError(f"unknown journal record type: {record_type}")
        if self._invalid_local:
            return False

        frame_size = _FRAME_HEADER.size + len(key) + len(payload)
        if frame_size > _MAX_FRAME_SIZE:
            return self._invalidate(
                f"frame is {frame_size} bytes; maximum is {_MAX_FRAME_SIZE} bytes"
            )
        stored_size = frame_size + (-frame_size % _ALIGNMENT)
        published = self._published_local
        if published is None:
            if self.is_invalid():
                self._invalid_local = True
                return False
            published = self._published.load_acquire()
        # Acquire: what follows writes into space this cursor declares free, and
        # those writes are unordered against the consumer's reads on ARM.
        consumed = self._consumed.load_acquire()
        if not self._valid_cursors(published, consumed):
            return self._invalidate(
                f"publish cursors are invalid: {published=} {consumed=}"
            )
        if stored_size > self._capacity - (published - consumed):
            return self._invalidate(
                f"ring is full: {stored_size} bytes needed, "
                f"{self._capacity - (published - consumed)} available"
            )

        frame = _pack_frame(record_type, key, payload, stored_size)
        self._write_ring(mapping, published % self._capacity, frame)
        # Ordered: every byte above must be visible before the cursor offering it.
        self._published_local = published + stored_size
        self._published.store_release(self._published_local)
        return True

    def read_next(self) -> tuple[int, bytes, bytes] | None:
        mapping = self._pool._require_mapping()
        if self._invalid_local:
            raise RecoveryJournalError("recovery journal is invalid")
        consumed = self._consumed_local
        if consumed is None:
            if self.is_invalid():
                self._invalid_local = True
                raise RecoveryJournalError("recovery journal is invalid")
            consumed = self._consumed_local = self._consumed.load_acquire()
        # Acquire: the frame bytes below must not be hoisted above the cursor that
        # says they are there. x86 gives that to any load; ARM does not.
        published = self._published.load_acquire()
        if not self._valid_cursors(published, consumed):
            raise self._fail("recovery journal cursor is invalid")
        if published == consumed:
            # Caught up looks the same as given up on, so the flag is re-read here --
            # and only here, where it costs the idle poll rather than the reading path.
            if self.is_invalid():
                self._invalid_local = True
                raise RecoveryJournalError("recovery journal is invalid")
            return None

        position = consumed % self._capacity
        frame_size, record_type, key_size = _FRAME_HEADER.unpack(
            self._read_ring(mapping, position, _FRAME_HEADER.size)
        )
        if frame_size < _FRAME_HEADER.size + key_size:
            raise self._fail("journal frame has an invalid key size")
        if record_type not in _RECORD_TYPES:
            raise self._fail(f"journal frame has an unknown type: {record_type}")
        stored_size = frame_size + (-frame_size % _ALIGNMENT)
        if stored_size > self._capacity or stored_size > published - consumed:
            raise self._fail("journal frame exceeds the published bytes")

        frame = self._read_ring(mapping, position, stored_size)
        if any(frame[frame_size:]):
            raise self._fail("journal frame padding is not zero")
        key_start = _FRAME_HEADER.size
        key_end = key_start + key_size
        self._consumed_local = consumed + stored_size
        self._consumed.store_release(self._consumed_local)
        return record_type, frame[key_start:key_end], frame[key_end:frame_size]

    def drain(self) -> Iterator[tuple[int, bytes, bytes]]:
        """Every frame the producer left behind, for one that cannot add more.

        Only correct once the writing process is reaped: that is what makes an empty
        ring a complete one. Invalidation raises out of read_next.
        """
        while (record := self.read_next()) is not None:
            yield record

    def is_invalid(self) -> bool:
        self._pool._require_mapping()
        return self._invalid.load_acquire() != _VALID

    def invalidate(self) -> bool:
        """Permanently disable recovery publication for this lease."""
        self._pool._require_mapping()
        return self._invalidate("invalidated by its owner")

    def _valid_cursors(self, published: int, consumed: int) -> bool:
        return (
            published % _ALIGNMENT == 0
            and consumed % _ALIGNMENT == 0
            and consumed <= published <= consumed + self._capacity
        )

    def _invalidate(self, reason: str) -> bool:
        logger.warning("KVCR recovery journal invalidated: %s", reason)
        self._invalid_local = True
        self._invalid.store_release(_INVALID)
        return False

    def _fail(self, message: str) -> RecoveryJournalError:
        self._invalidate(message)
        return RecoveryJournalError(message)

    def _write_ring(self, mapping: object, position: int, data: bytes) -> None:
        first = min(len(data), self._capacity - position)
        start = _JOURNAL_HEADER_BYTES + position
        mapping[start : start + first] = data[:first]
        if first < len(data):
            end = _JOURNAL_HEADER_BYTES + len(data) - first
            mapping[_JOURNAL_HEADER_BYTES:end] = data[first:]

    def _read_ring(self, mapping: object, position: int, length: int) -> bytes:
        first = min(length, self._capacity - position)
        start = _JOURNAL_HEADER_BYTES + position
        data = bytes(mapping[start : start + first])
        if first < length:
            end = _JOURNAL_HEADER_BYTES + length - first
            data += bytes(mapping[_JOURNAL_HEADER_BYTES:end])
        return data


class _RecoveryMirror:
    def __init__(self, pool_names: tuple[str, ...]) -> None:
        self._pool_names = pool_names
        self._records: dict[BlockKey, _BlockRecord] = {}

    def apply(self, record_type: int, key: bytes, payload: bytes) -> None:
        block_key = BlockKey(key)
        try:
            if record_type != _RECORD_BLOCK:
                raise ValueError(f"unknown recovery record type: {record_type}")
            record = _decode_recovery_record(payload, self._pool_names)
        except (TypeError, ValueError, msgspec.DecodeError) as error:
            raise RecoveryMirrorError("recovery record is malformed") from error
        if record.local_dram is None and record.g3 is None:
            self._records.pop(block_key, None)
        else:
            self._records[block_key] = record

    def adopt(self, records: dict[BlockKey, _BlockRecord]) -> None:
        """Take a closed core's records as this mirror's state, canonicalized in place.

        In place because rebuilding costs a second copy of the set per million
        blocks. Only complete residencies survive; writer ownership does not.
        """
        stale = []
        for key, record in records.items():
            local_dram = record.local_dram
            if local_dram is not None:
                if (
                    local_dram.state is not _LocalDramState.READY
                    or local_dram.pending_labels
                ):
                    record.local_dram = None
                else:
                    local_dram.pending_deposits = 0
                    local_dram.writers = None
                    local_dram.remote_indices = None
                    local_dram.remote_cancelled = False
                    local_dram.claim_count = 0
                    local_dram.source_readers = 0
                    local_dram.retire_on_release = False
                    local_dram.retention_claims = 0
                    # References name the previous agent, unlike the slot layout.
                    local_dram.refs = {}
            if record.g3 is not None:
                record.g3.claim_count = 0
            record.pending_invalidation = False
            record.fw_mem = None
            record.in_flight_ops = None
            record.access_count = 0
            # A later promotion would rank by a time the replacement's own
            # hits never refresh here, so it starts from position, as for
            # every journal frame.
            record.last_access = None
            if not _is_recoverable(record):
                stale.append(key)
        for key in stale:
            del records[key]
        self._records = records

    def take_records(self) -> dict[BlockKey, _BlockRecord]:
        """Hand the records over, leaving this mirror empty.

        A promoted core is the sole owner from that point, so copying the table
        would leave two complete populations of the set alive at the moment a
        worker has just died.
        """
        records, self._records = self._records, {}
        return records


def _attach_journal(
    local_dram: _LocalDramPools, journal: RecoveryJournal, g3: _G3 | None = None
) -> None:
    """Attach stable G2/G3 residency publication to one journal."""
    enabled = True

    def publish(key: BlockKey, record: _BlockRecord) -> None:
        nonlocal enabled
        if not enabled:
            return
        payload = _RECOVERY_ENCODER.encode(_project_recovery_record(record))
        try:
            if not journal.publish(_RECORD_BLOCK, bytes(key), payload):
                logger.warning(
                    "KVCR recovery publication disabled after a rejected frame"
                )
                enabled = False
        except Exception:
            logger.warning("KVCR recovery publication failed", exc_info=True)
            enabled = False
            with suppress(Exception):
                journal.invalidate()

    if g3 is not None:

        def preflight(key: BlockKey, record: _BlockRecord, disk: _G3Residency) -> bool:
            candidate = msgspec.structs.replace(record, g3=disk)
            payload = _RECOVERY_ENCODER.encode(_project_recovery_record(candidate))
            size = _FRAME_HEADER.size + len(key) + len(payload)
            return (
                size <= _MAX_FRAME_SIZE
                and size + (-size % _ALIGNMENT) <= journal._capacity
            )

        g3.observe_residency(publish, recovery_preflight=preflight)
    local_dram.observe_residency(publish)


def install_recovery_records(
    core: _KVCRCore, records: dict[BlockKey, _BlockRecord]
) -> None:
    """Seed a core that has not started with recovered residencies.

    The mechanics live on the core: seeding, admission and ranking touch
    invariants only the core owns.
    """
    core.adopt_recovery_records(records)


@dataclass
class ClaimedPool:
    """A pool leased from the KVCR-Service and whatever was left in it."""

    hold: KVCRPoolHold
    recovered: _RecoveryMirror
    adopt_listener: Callable[[int], None]


def claim_guarded_pool(
    config: KVCRConfig,
    guard_config: KVCRGuardConfig,
    bindings: "KVCRBindings",
    backend_configs: KVCRBackendConfigs,
) -> ClaimedPool:
    """Lease a service-owned pool and read the state a Guard left behind.

    A guard_config opts into both, so failing to get either is a failure. A Guard
    answers on a listener the service owns, so a control that cannot adopt one
    cannot be guarded.
    """
    if backend_configs.local_dram is not None:
        raise ValueError("guard_config conflicts with backend_configs.local_dram")
    # Duck-typed: what matters is whether the framework's control can hand its
    # endpoint over, not what class it is.
    framework_control = bindings.framework_control
    bind_address = getattr(framework_control, "control_bind_address", None)
    adopt_listener = getattr(framework_control, "adopt_listener", None)
    if not callable(bind_address) or not callable(adopt_listener):
        raise ValueError(
            "guard_config needs a framework control that can share its control "
            "endpoint, so that a Guard can answer on it after this worker dies"
        )
    hold = KVCRClient(guard_config.kvcr_service_socket_path).claim(
        guard_config.guard_index,
        config.pool_layouts,
        guard_config.compatibility_digest,
        bind_address(),
        backend_configs.g3,
        backend_configs.remote_fw_dram.backend,
        backend_configs.remote_fw_dram.backend_options,
        rank=getattr(framework_control, "control_rank", None),
        group_size=getattr(framework_control, "control_group_size", None),
    )
    # The lease is live from here, and the caller cannot release what it has not
    # been handed yet: anything that fails before this returns has to give the pool
    # back itself or leave it held until the process exits.
    try:
        recovered = read_handback(
            hold._attachment,
            guard_config.compatibility_digest,
            hold._pools,
        )
    except BaseException:
        # A failing release must not mask the error that made the claim unusable.
        with suppress(BaseException):
            hold.release(activated=False)
        raise
    return ClaimedPool(hold, recovered, adopt_listener)


def claimed_core(
    config: KVCRConfig,
    bindings: "KVCRBindings",
    backend_configs: KVCRBackendConfigs,
    claimed: ClaimedPool,
) -> _KVCRCore:
    """A core over the pool this claim was granted, built but not yet wired.

    Only construction, so the caller owns the core before anything that can
    fail runs against it: a startup that released the pool without closing the
    core would leave it mapping bytes the next claimant is given.
    """
    return _KVCRCore(
        config,
        bindings,
        msgspec.structs.replace(backend_configs, local_dram=claimed.hold.local_dram),
    )


def adopt_claimed_pool(core: _KVCRCore, claimed: ClaimedPool) -> None:
    """Wire a core the caller already owns to the pool it was granted.

    The listener is adopted last, and disowned only once the channel has taken
    it: anything that fails before that leaves the hold owning the descriptor,
    which is what closes it on release.
    """
    hold = claimed.hold
    if hold._incarnation is not None:
        dangling = core._remote_fw_dram._dangling_ops
        dangling.incarnation = hold._incarnation
        dangling.dead_incarnations.update(hold._dead_incarnations)
    if core._local_dram is None:
        raise ValueError("a claimed pool must give the core its local DRAM tier")
    _attach_journal(
        core._local_dram._pools, RecoveryJournal(hold._attachment), core._g3
    )
    install_recovery_records(core, claimed.recovered.take_records())
    hold.hand_listener_to(claimed.adopt_listener)


def commit_claimed_pool(claimed: ClaimedPool | None) -> None:
    """Take ownership of the recovered slots once the replacement is serving.

    Dropping the region before start would strand the cache if start failed.
    No inventory is announced for recovered blocks: the router learned them
    from the primary that stored them, on a control endpoint that never moves.
    """
    if claimed is None:
        return
    clear_recovery_snapshot(claimed.hold._attachment)


def _pack_frame(record_type: int, key: bytes, payload: bytes, size: int) -> bytearray:
    """One typed keyed frame, zero-padded out to size.

    The ring pads to its alignment and a handback region does not, but the reader
    parses one shape, so it is written in one place.
    """
    frame = bytearray(size)
    frame_size = _FRAME_HEADER.size + len(key) + len(payload)
    _FRAME_HEADER.pack_into(frame, 0, frame_size, record_type, len(key))
    body_start = _FRAME_HEADER.size + len(key)
    frame[_FRAME_HEADER.size : body_start] = key
    frame[body_start:frame_size] = payload
    return frame


def _recovery_frames(
    records: Mapping[BlockKey, _BlockRecord],
) -> Iterator[tuple[int, bytes, bytes]]:
    """Every frame a returning primary needs to rebuild this state."""
    for key, record in records.items():
        if not _is_recoverable(record):
            continue
        yield _RECORD_BLOCK, bytes(key), _handback_payload(bytes(key), record)


# Bound to the pool and to the geometry: a slot index only means the same
# bytes under the same file and layout. The generation stops a replay into a
# different pool of the same shape; the digest separates finished from filling.
_SNAPSHOT_HEADER = struct.Struct("<32sQ")
_SNAPSHOT_DOMAIN = b"KVCR-HANDBACK\0"
_SNAPSHOT_TERMS = struct.Struct("<QQQQ")


def canonical_pool_terms(
    compatibility_digest: str,
    pools: tuple[_PoolDescriptor, ...],
    spec: "KVCRPoolSpec",
) -> bytes:
    """Encode what a handback region must not be replayed across."""
    return (
        _SNAPSHOT_DOMAIN
        + compatibility_digest.encode()
        + b"\0"
        + bytes.fromhex(spec.generation)
        + msgspec.msgpack.encode(pools)
        + _SNAPSHOT_TERMS.pack(
            spec.journal_bytes,
            spec.mapping_bytes,
            spec.device,
            spec.inode,
        )
    )


def _snapshot_digest(terms: bytes, mapping: mmap.mmap, start: int, size: int) -> bytes:
    digest = hashlib.sha256(terms)
    # memoryview avoids a tier-sized copy; an exported view blocks mmap close.
    with memoryview(mapping) as view, view[start : start + size] as window:
        digest.update(window)
    return digest.digest()


def write_recovery_snapshot(
    pool: KVCRPoolAttachment, terms: bytes, frames: Iterable[tuple[int, bytes, bytes]]
) -> None:
    """Publish this pool's state as a handback region past the pool itself.

    In the pool's own file, so no second name can be orphaned or replaced. The
    header lands last: until the digest is there the region is unfinished.
    """
    body = bytearray()
    for record_type, key, payload in frames:
        frame_size = _FRAME_HEADER.size + len(key) + len(payload)
        if frame_size > _MAX_FRAME_SIZE:
            raise RecoveryJournalError(
                f"handback frame is {frame_size} bytes; "
                f"maximum is {_MAX_FRAME_SIZE} bytes"
            )
        body += _pack_frame(record_type, key, payload, frame_size)
    if not body:
        pool.release_snapshot_region()
        logger.debug("KVCR_EVENT snapshot_empty pool=%s bytes=0", pool._spec.pool_id)
        return

    digest = hashlib.sha256(terms)
    digest.update(body)
    with pool.snapshot_region(_SNAPSHOT_HEADER.size + len(body)) as region:
        # A previous region's header is retired before this body overwrites what it
        # describes. Left there, an interrupted rewrite would read as written for
        # other terms -- which is refused permanently -- instead of as unfinished,
        # which is discarded.
        region[: _SNAPSHOT_HEADER.size] = bytes(_SNAPSHOT_HEADER.size)
        region.flush()
        region[_SNAPSHOT_HEADER.size : _SNAPSHOT_HEADER.size + len(body)] = body
        region[: _SNAPSHOT_HEADER.size] = _SNAPSHOT_HEADER.pack(
            digest.digest(), len(body)
        )
        region.flush()
    logger.debug(
        "KVCR_EVENT snapshot_written pool=%s bytes=%d",
        pool._spec.pool_id,
        _SNAPSHOT_HEADER.size + len(body),
    )


def read_recovery_snapshot(
    pool: KVCRPoolAttachment, terms: bytes
) -> Iterator[tuple[int, bytes, bytes]]:
    """Replay the pool's handback region, if a finished one is there.

    Nothing there is the ordinary case. A digest that does not match these terms
    means a different geometry or an unfinished write; either is refused.
    """
    with pool.mapped_snapshot() as region:
        if region is None:
            return
        available = len(region)
        if available < _SNAPSHOT_HEADER.size:
            raise RecoveryJournalTornError("handback region is truncated")
        digest, size = _SNAPSHOT_HEADER.unpack_from(region, 0)
        if not size:
            # An empty snapshot is truncated away and the header lands last, so a region
            # here declaring nothing never finished being written.
            raise RecoveryJournalTornError("handback region is unfinished")
        if size > available - _SNAPSHOT_HEADER.size:
            raise RecoveryJournalTornError("handback region length disagrees")
        expected = _snapshot_digest(terms, region, _SNAPSHOT_HEADER.size, size)
        if not hmac.compare_digest(digest, expected):
            raise RecoveryJournalError(
                "handback region is unfinished or was written for other terms"
            )
        end = _SNAPSHOT_HEADER.size + size
        offset = _SNAPSHOT_HEADER.size
        while offset < end:
            if end - offset < _FRAME_HEADER.size:
                raise RecoveryJournalError("handback frame header is truncated")
            frame_size, record_type, key_size = _FRAME_HEADER.unpack_from(
                region, offset
            )
            if frame_size < _FRAME_HEADER.size + key_size or offset + frame_size > end:
                raise RecoveryJournalError("handback frame is malformed")
            if record_type not in _RECORD_TYPES:
                raise RecoveryJournalError(
                    f"handback frame has an unknown type: {record_type}"
                )
            key_start = offset + _FRAME_HEADER.size
            key_end = key_start + key_size
            payload = bytes(region[key_end : offset + frame_size])
            yield record_type, bytes(region[key_start:key_end]), payload
            offset += frame_size


def read_handback(
    pool: KVCRPoolAttachment,
    compatibility_digest: str,
    pools: tuple[_PoolDescriptor, ...],
    *,
    keep_last_access: bool = True,
) -> _RecoveryMirror:
    """Replay whatever the last Guard left for this pool, if anything.

    Only the replacement that claims the pool keeps the handed-back times
    (keep_last_access). A Guard reading the snapshot back into its own mirror
    drops them: if that mirror is later promoted, the times are stale.

    A region that disagrees about terms is refused, not discarded: every pool of
    a service runs one configuration for its lifetime, so terms that disagree
    mean something is wrong rather than something has moved on. A region whose
    write never finished is this service's own, and is thrown away -- nothing
    else ever would, and it would refuse every later claim on this pool too.
    """
    pool_names = tuple(pool.name for pool in pools)
    mirror = _RecoveryMirror(pool_names)
    terms = canonical_pool_terms(compatibility_digest, pools, pool._spec)
    try:
        for frame in read_recovery_snapshot(pool, terms):
            mirror.apply(*frame)
    except RecoveryJournalTornError:
        logger.warning(
            "KVCR discarding a handback region that was never finished", exc_info=True
        )
        pool.release_snapshot_region()
        return _RecoveryMirror(pool_names)
    if not keep_last_access:
        for record in mirror._records.values():
            record.last_access = None
    return mirror


def clear_recovery_snapshot(pool: KVCRPoolAttachment) -> None:
    """Drop handback state once it has been installed."""
    pool.release_snapshot_region()
