# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import mmap
import struct
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import msgspec
import pytest
from _kvcr_test_utils import _recovered_record

from kvcr.backends.local_disk import _G3, _G3Residency
from kvcr.runtime.core import _BlockRecord
from kvcr.runtime.idle_ttl import _IdleStamp
from kvcr.runtime.progress import _TransferRef
from kvcr.service.memory import KVCRPoolAttachment, KVCRPoolSpec, _KVCRPoolOwner
from kvcr.service.protocol import _IdleConfig, _PoolDescriptor
from kvcr.service.recovery_journal import (
    _FRAME_HEADER,
    _JOURNAL_HEADER_BYTES,
    _MAX_FRAME_SIZE,
    _RECORD_BLOCK,
    _RECORD_IDLE_ACCESS,
    _RECORD_IDLE_BLOCK,
    _RECORD_IDLE_TICK,
    _SNAPSHOT_HEADER,
    _TICK,
    RecoveryJournal,
    RecoveryJournalError,
    RecoveryJournalTornError,
    RecoveryMirrorError,
    _attach_journal,
    _decode_recovery_record,
    _project_recovery_record,
    _recovery_frames,
    _RecoveryMirror,
    canonical_pool_terms,
    prune_expired,
    read_handback,
    read_recovery_snapshot,
    write_recovery_snapshot,
)
from kvcr.types import BlockKey

_TEST_JOURNAL_BYTES = 2 * _JOURNAL_HEADER_BYTES
_INVALID_OFFSET = 0
_PUBLISHED_OFFSET = 128
_CONSUMED_OFFSET = 192
_GENERATION = "a" * 32
_TEST_DIGEST = "Opaque-Digest"


def _attachment(mapping: mmap.mmap, journal_bytes: int) -> KVCRPoolAttachment:
    attachment = object.__new__(KVCRPoolAttachment)
    attachment._mapping = mapping
    attachment._spec = KVCRPoolSpec(
        pool_id="pool_0",
        path=f"/tmp/kvcr-pool_0-{_GENERATION}",
        generation=_GENERATION,
        device=0,
        inode=0,
        mapping_bytes=len(mapping),
        journal_bytes=journal_bytes,
    )
    return attachment


@pytest.fixture
def journal_and_mapping(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[RecoveryJournal, mmap.mmap]]:
    journal_bytes = getattr(request, "param", _TEST_JOURNAL_BYTES)
    mapping = mmap.mmap(-1, journal_bytes + mmap.PAGESIZE)
    journal = RecoveryJournal(_attachment(mapping, journal_bytes))
    journal.reset()
    try:
        yield journal, mapping
    finally:
        mapping.close()


def test_ring_round_trips_wraps_and_drains_streaming(
    journal_and_mapping: tuple[RecoveryJournal, mmap.mmap],
) -> None:
    """Frames land at documented offsets, replay in order, wrap, and drain lazily."""
    journal, mapping = journal_and_mapping
    records = [
        (b"", b"serialized block record"),
        (b"k", b""),
        (b"variable-width-key", bytes(range(31))),
    ]
    for key, payload in records:
        assert journal.publish(_RECORD_BLOCK, key, payload)

    assert struct.unpack_from("<Q", mapping, _INVALID_OFFSET) == (0,)
    assert struct.unpack_from("<Q", mapping, _PUBLISHED_OFFSET) == (
        sum((6 + len(key) + len(payload) + 7) // 8 * 8 for key, payload in records),
    )
    assert struct.unpack_from("<Q", mapping, _CONSUMED_OFFSET) == (0,)
    assert struct.unpack_from("<HHH", mapping, _JOURNAL_HEADER_BYTES) == (
        6 + len(records[0][0]) + len(records[0][1]),
        _RECORD_BLOCK,
        len(records[0][0]),
    )
    assert [journal.read_next() for _ in records] == [
        (_RECORD_BLOCK, key, payload) for key, payload in records
    ]
    assert journal.read_next() is None

    for index in range(400):
        key = index.to_bytes(4, "little")
        payload = bytes([index % 256]) * 9
        assert journal.publish(_RECORD_BLOCK, key, payload)
        assert journal.read_next() == (_RECORD_BLOCK, key, payload)
    assert journal._published.load_acquire() > journal._capacity
    assert journal._consumed.load_acquire() == journal._published.load_acquire()
    assert not journal.is_invalid()

    # Streaming, so a promotion does not hold a second copy of the ring.
    for index in range(3):
        assert journal.publish(_RECORD_BLOCK, bytes([index]), bytes([index + 3]))
    published = journal._published.load_acquire()
    drained = journal.drain()
    assert next(drained) == (_RECORD_BLOCK, b"\x00", b"\x03")
    assert journal._consumed.load_acquire() < published
    assert list(drained) == [
        (_RECORD_BLOCK, b"\x01", b"\x04"),
        (_RECORD_BLOCK, b"\x02", b"\x05"),
    ]
    assert journal._consumed.load_acquire() == published


def test_install_cutoff_only_before_first_write_and_with_capability(
    journal_and_mapping,
):
    journal, _ = journal_and_mapping
    cutoffs = []
    journal.on_install = cutoffs.append
    assert journal.publish_install(0.25)
    replacement = (_RECORD_BLOCK, b"key", b"replacement")
    assert journal.publish(*replacement)
    assert journal.read_next() == replacement
    assert cutoffs == [0.25]
    assert journal.publish_install(0.5)
    with pytest.raises(RecoveryJournalError, match="installation"):
        journal.read_next()
    journal.reset()
    assert journal.publish_install(0.75)
    with pytest.raises(RecoveryJournalError, match="installation"):
        journal.read_next()
    journal.reset()
    journal.on_install = cutoffs.append
    assert journal.publish_install(float("nan"))
    with pytest.raises(RecoveryJournalError, match="installation time"):
        journal.read_next()
    assert cutoffs == [0.25]


def test_tick_wrap_and_cursor_reset(journal_and_mapping):
    writer, mapping = journal_and_mapping
    reader = RecoveryJournal(_attachment(mapping, _TEST_JOURNAL_BYTES))
    # End eight bytes before the ring boundary so the timestamp wraps.
    filler = (_RECORD_BLOCK, b"", bytes(writer._capacity - 8 - _FRAME_HEADER.size))
    assert writer.publish(*filler)
    assert reader.read_next() == filler
    tick = (_RECORD_IDLE_TICK, b"", _TICK.pack(0xFFFF, 10.25))
    assert writer.publish(*tick)
    assert reader.read_next() == tick
    assert reader.read_next() is None
    writer.reset()
    reader.reset()
    assert reader.read_next() is None
    for _ in range(writer._capacity // 16):
        assert writer.publish(*tick)
    # A cached limit from before reset must not let this overwrite unread data.
    assert not writer.publish(*tick)
    assert reader.is_invalid()


def test_bad_tick_size_invalidates_recovery(journal_and_mapping):
    journal, mapping = journal_and_mapping
    with pytest.raises(ValueError, match="idle tick"):
        journal.publish(_RECORD_IDLE_TICK, b"key", _TICK.pack(1, 2.0))
    assert journal.publish(_RECORD_IDLE_TICK, b"", _TICK.pack(1, 2.0))
    struct.pack_into("<H", mapping, _JOURNAL_HEADER_BYTES, 15)
    with pytest.raises(RecoveryJournalError, match="tick size"):
        journal.read_next()
    assert journal.is_invalid()


class _Source:
    def __init__(self) -> None:
        self._observer: Callable[[BlockKey, _BlockRecord], None] | None = None

    def observe_residency(
        self,
        observer: Callable[[BlockKey, _BlockRecord], None],
        *,
        recovery_preflight: object = None,
    ) -> None:
        self._observer = observer

    def emit(self, key: BlockKey, record: _BlockRecord) -> None:
        assert self._observer is not None
        self._observer(key, record)


@pytest.mark.parametrize(
    ("slot_count", "journal_and_mapping"),
    [(16385, _JOURNAL_HEADER_BYTES + 128 * 1024), (1024, _TEST_JOURNAL_BYTES)],
    indirect=["journal_and_mapping"],
    ids=["frame-limit", "capacity-limit"],
)
def test_g3_rejects_spill_that_would_exceed_recovery_frame(
    journal_and_mapping, slot_count
):
    journal, _ = journal_and_mapping
    key = BlockKey(b"large")
    slots = tuple(range(65536, 65536 + slot_count))
    oversized = _BlockRecord(g3=_G3Residency(("full", "tiny"), slots))
    payload = msgspec.msgpack.encode(_project_recovery_record(oversized))
    size = _FRAME_HEADER.size + len(key) + len(payload)
    exceeds_frame = size > _MAX_FRAME_SIZE
    exceeds_capacity = (size + 7) // 8 * 8 > journal._capacity
    assert exceeds_frame != exceeds_capacity

    core = Mock(_block_record_map={key: _BlockRecord()})
    core._descriptor_bytes.return_value = len(slots) * mmap.PAGESIZE
    # Avoid preallocating a large real file; this exercises reservation admission.
    g3 = object.__new__(_G3)
    g3._kvcr = core
    g3._slot_size = mmap.PAGESIZE
    g3._free_slots = deque(slots)
    g3._evictable_slots = 0
    g3._pending_keys = set()
    _attach_journal(_Source(), journal, g3)
    assert g3._recovery_preflight(
        key, core._block_record_map[key], _G3Residency(("full", "tiny"), (0, 1))
    )

    refs = [_TransferRef("local", 0, "full"), _TransferRef("local", 0, "tiny")]
    assert not g3._start_store(("g3_store", key), {key: refs}, float("inf"))
    assert not journal.is_invalid()
    assert journal._published.load_acquire() == 0
    assert len(g3._free_slots) == len(slots) and not g3._pending_keys


def test_publisher_streams_mutations_until_the_journal_refuses_or_fails(
    journal_and_mapping: tuple[RecoveryJournal, mmap.mmap],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stable mutations stream through the ring; a refusal or failure stops all."""
    journal, _ = journal_and_mapping
    local_dram, g3 = _Source(), _Source()
    key = BlockKey(b"block")
    _attach_journal(local_dram, journal, g3)
    caplog.set_level("WARNING", logger="kvcr.service.recovery_journal")

    local_dram.emit(key, _recovered_record(g2=[("pool0", 2)]))
    g3.emit(key, _recovered_record(g2=[("pool0", 2)], g3=7, g3_pool="pool0"))
    local_dram.emit(key, _recovered_record(g3=7, g3_pool="pool0"))
    g3.emit(key, _BlockRecord())
    frames = [journal.read_next() for _ in range(4)]
    assert journal.read_next() is None
    assert [
        _decode_recovery_record(payload, ("pool0",)) for _, _, payload in frames
    ] == [
        _recovered_record(g2=[("pool0", 2)]),
        _recovered_record(g2=[("pool0", 2)], g3=7, g3_pool="pool0"),
        _recovered_record(g3=7, g3_pool="pool0"),
        _BlockRecord(),
    ]
    assert caplog.messages == []

    # One refused attempt, then publication stays off with one warning: the
    # count is the contract, not the wording.
    journal.invalidate()
    caplog.clear()
    with patch.object(journal, "publish", wraps=journal.publish) as publish:
        local_dram.emit(key, _recovered_record(g2=[("pool0", 0)]))
        with patch(
            "kvcr.service.recovery_journal._project_recovery_record",
            side_effect=AssertionError("disabled publication projected a record"),
        ):
            local_dram.emit(key, _recovered_record(g2=[("pool0", 1)]))
    assert publish.call_count == 1
    assert len(caplog.messages) == 1

    # A publish that raises invalidates recovery; the mutation itself survives.
    with mmap.mmap(-1, _TEST_JOURNAL_BYTES + mmap.PAGESIZE) as fresh_mapping:
        fresh = RecoveryJournal(_attachment(fresh_mapping, _TEST_JOURNAL_BYTES))
        fresh.reset()
        source = _Source()
        _attach_journal(source, fresh)
        assert not fresh.is_invalid()
        with patch.object(fresh, "publish", side_effect=RuntimeError("publish failed")):
            source.emit(
                BlockKey(b"still-serving"),
                _recovered_record(g2=[("pool0", 0)]),
            )
        assert fresh.is_invalid()


def test_invalidation_stops_every_role_until_an_owner_reset(
    journal_and_mapping: tuple[RecoveryJournal, mmap.mmap],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Oversize, overflow, or corruption kills the ring for every role until reset."""
    journal, mapping = journal_and_mapping
    caplog.set_level("WARNING", logger="kvcr.service.recovery_journal")
    consumer = RecoveryJournal(_attachment(mapping, _TEST_JOURNAL_BYTES))
    assert journal.publish(_RECORD_BLOCK, b"key0", b"record")
    assert consumer.read_next() is not None
    assert consumer.read_next() is None

    # A frame past the uint16 size header is refused without publication.
    before = journal._published.load_acquire()
    assert not journal.publish(_RECORD_BLOCK, b"key", bytes(1 << 16))
    assert journal._published.load_acquire() == before
    assert journal.is_invalid()
    assert "frame is 65545 bytes; maximum is 65535 bytes" in caplog.text

    # Caught up and finished look identical unless the shared flag is re-read.
    with pytest.raises(RecoveryJournalError, match="invalid"):
        consumer.read_next()
    # A role that attaches to a finished journal never starts.
    late = RecoveryJournal(_attachment(mapping, _TEST_JOURNAL_BYTES))
    assert not late.publish(_RECORD_BLOCK, b"key", b"payload")
    with pytest.raises(RecoveryJournalError, match="invalid"):
        RecoveryJournal(_attachment(mapping, _TEST_JOURNAL_BYTES)).read_next()

    journal.reset()
    assert journal._published.load_acquire() == 0
    assert journal._consumed.load_acquire() == 0
    assert not journal.is_invalid()

    # A ring without room for the next frame invalidates whole, not partially.
    published = 0
    while journal.publish(_RECORD_BLOCK, b"key", bytes(1000)):
        published = journal._published.load_acquire()
    assert published > 0
    assert journal._published.load_acquire() == published
    assert journal.is_invalid()
    with pytest.raises(RecoveryJournalError, match="invalid"):
        journal.read_next()
    with pytest.raises(RecoveryJournalError, match="invalid"):
        list(journal.drain())

    # A frame header declaring less than its own key is a corrupt ring.
    journal.reset()
    assert journal.publish(_RECORD_BLOCK, b"key", b"payload")
    struct.pack_into("<HH", mapping, _JOURNAL_HEADER_BYTES, 2, 0)
    with pytest.raises(RecoveryJournalError, match="key size"):
        journal.read_next()
    assert journal.is_invalid()

    # Alignment padding the producer left as zeros must still be zeros.
    journal.reset()
    assert journal.publish(_RECORD_BLOCK, b"keys", b"x")
    mapping[_JOURNAL_HEADER_BYTES + 12] = 1
    with pytest.raises(RecoveryJournalError, match="padding"):
        journal.read_next()
    assert journal.is_invalid()

    # An owner's own declaration kills the ring exactly the same way, and a
    # consumer that was caught up re-reads the shared flag to notice it.
    journal.reset()
    assert journal.publish(_RECORD_BLOCK, b"key1", b"record")
    fresh = RecoveryJournal(_attachment(mapping, _TEST_JOURNAL_BYTES))
    assert fresh.read_next() is not None
    assert fresh.read_next() is None
    assert journal.invalidate() is False
    with pytest.raises(RecoveryJournalError, match="invalid"):
        fresh.read_next()


@contextmanager
def _attached(
    tmp_path: Path, pool_size_bytes: int = 8192 + 4096
) -> Iterator[KVCRPoolAttachment]:
    """An owned pool, mapped, the way a Guard or a claimant holds one."""
    owner = _KVCRPoolOwner.allocate(
        pool_id="pool_0",
        pool_size_bytes=pool_size_bytes,
        journal_bytes=8192,
        pool_dir=tmp_path,
    )
    try:
        attachment = KVCRPoolAttachment.attach(owner.spec)
        try:
            yield attachment
        finally:
            attachment.close()
    finally:
        owner.close()


def _write_slot(pool: KVCRPoolAttachment, terms: bytes, key: bytes, slot: int) -> None:
    """One-slot handback region: the smallest finished snapshot."""
    frames = _recovery_frames(
        {BlockKey(key * 32): _recovered_record(g2=[("pool0", slot)])},
    )
    write_recovery_snapshot(pool, terms, frames)


@pytest.mark.parametrize(
    "pool_size_bytes",
    [8192 + 4096, 4 * mmap.ALLOCATIONGRANULARITY, 4 * mmap.ALLOCATIONGRANULARITY + 1],
    ids=["small-pool", "page-aligned-pool", "unaligned-pool"],
)
def test_a_handback_region_lives_and_dies_inside_the_pool_file(
    tmp_path: Path, caplog, pool_size_bytes: int
) -> None:
    """Replayed whole under its own terms, discardable when torn, gone once released."""
    caplog.set_level(logging.DEBUG, logger="kvcr.service.recovery_journal")
    with _attached(tmp_path, pool_size_bytes) as pool:
        path = Path(pool._spec.path)
        pools = (
            _PoolDescriptor("pool0", 2048, 1024, pool._spec.journal_bytes),
            _PoolDescriptor("pool1", 2048, 1024, pool._spec.journal_bytes + 2048),
        )
        terms = canonical_pool_terms(_TEST_DIGEST, pools, pool._spec)
        assert list(read_recovery_snapshot(pool, terms)) == []

        records = {
            BlockKey(b"a" * 32): _recovered_record(g2=[("pool0", 3)]),
            # One with both halves, one only on disk.
            BlockKey(b"b" * 32): _recovered_record(
                g2=[("pool0", 4)], g3=9, g3_pool="pool0"
            ),
            BlockKey(b"c" * 32): _recovered_record(g3=2, g3_pool="pool0"),
        }
        write_recovery_snapshot(pool, terms, _recovery_frames(records))
        written = [r for r in caplog.records if "snapshot_written " in r.message]
        with pool.mapped_snapshot() as snapshot:
            assert snapshot is not None
            # The snapshot's byte count excludes alignment padding after the pool.
            assert written[-1].args == (pool._spec.pool_id, len(snapshot))
        # Inside the pool file, so it has no name of its own to be found under.
        assert set(tmp_path.iterdir()) == {path}
        assert path.stat().st_size > pool._spec.mapping_bytes

        # The mirror the ring feeds is also what replays the region.
        mirror = _RecoveryMirror(("pool0",))
        for frame in read_recovery_snapshot(pool, terms):
            mirror.apply(*frame)
        assert mirror.take_records() == records

        # A slot number only means the same bytes under the same geometry.
        changed = msgspec.structs.replace(pools[0], block_size_bytes=2048)
        for digest, layout in (
            ("another-digest", pools),
            (_TEST_DIGEST, (changed, pools[1])),
            (_TEST_DIGEST, tuple(reversed(pools))),
        ):
            other = canonical_pool_terms(digest, layout, pool._spec)
            with pytest.raises(RecoveryJournalError, match="other terms"):
                list(read_recovery_snapshot(pool, other))

        # Stopped once the replacing body has landed but before its header has.
        interrupted = Mock(
            size=_SNAPSHOT_HEADER.size, pack=Mock(side_effect=OSError("interrupted"))
        )
        with patch("kvcr.service.recovery_journal._SNAPSHOT_HEADER", interrupted):
            with pytest.raises(OSError, match="interrupted"):
                _write_slot(pool, terms, b"b", 2)

        # The failed rewrite took the tail with it -- including the previous
        # snapshot. Old frames must not replay against a Guard whose mirror
        # already gave up on this handover.
        assert list(read_recovery_snapshot(pool, terms)) == []

        # A crash leaves torn bytes no exception path can truncate: a region
        # whose header never landed reads as unfinished, and read_handback
        # discards it rather than serving it as another handover's terms.
        _write_slot(pool, terms, b"c", 3)
        with pool.snapshot_region(_SNAPSHOT_HEADER.size + 64) as region:
            region[: _SNAPSHOT_HEADER.size] = bytes(_SNAPSHOT_HEADER.size)
        with pytest.raises(RecoveryJournalTornError, match="unfinished"):
            list(read_recovery_snapshot(pool, terms))
        assert read_handback(pool, _TEST_DIGEST, pools)._records == {}
        assert list(read_recovery_snapshot(pool, terms)) == []

        # A released region is truncated away, so it replays nothing.
        _write_slot(pool, terms, b"d", 4)
        assert list(read_recovery_snapshot(pool, terms))
        pool.release_snapshot_region()
        assert list(read_recovery_snapshot(pool, terms)) == []


@pytest.mark.parametrize("compact", [False, True])
def test_idle_ticks_require_matching_lease_slot_and_ttl(journal_and_mapping, compact):
    journal, _ = journal_and_mapping
    local = _Source()
    core = Mock(_idle_ttl=None)
    _attach_journal(local, journal, core=core, compact_idle=compact)
    mirror = _RecoveryMirror(("",))
    a, b = BlockKey(b"a"), BlockKey(b"b")
    records = {}
    for i, (key, generation) in enumerate(
        ((a, 1), (b, 4097), (BlockKey(b"c"), 1 << 32), (BlockKey(b"d" * 257), 9))
    ):
        record = records[key] = _recovered_record(g2=[("", i)])
        record.idle = _IdleStamp(10.0, 100, generation)
        local.emit(key, record)
        mirror.apply(*journal.read_next())

    def renew(key, at, ttl, expect_tick=False):
        record = records[key]
        record.idle = _IdleStamp(at, ttl, record.idle.generation)
        start = journal._published.load_acquire()
        core._idle_publish(key, record, False)
        frame = journal.read_next()
        if compact and expect_tick:
            assert frame == (
                _RECORD_IDLE_TICK,
                b"",
                _TICK.pack(record.idle.generation, at),
            )
            assert journal._published.load_acquire() - start == 16
        else:
            assert frame[:2] == (_RECORD_IDLE_ACCESS, key)
        mirror.apply(*frame)
        assert mirror._records[key].idle == record.idle

    renew(b, 11.0, 100, True)
    renew(a, 12.0, 100)  # collides with b
    renew(a, 13.0, 250)  # explicit TTL change
    renew(a, 14.0, 250, True)
    renew(b, 15.0, 100)
    renew(b, 16.0, 100, True)
    renew(BlockKey(b"c"), 17.0, 100)
    renew(BlockKey(b"d" * 257), 18.0, 100)
    for payload in (
        b"",
        _TICK.pack(1, 18.0),
        _TICK.pack(4097, 15.0),
        _TICK.pack(4097, float("nan")),
    ):
        with pytest.raises(RecoveryMirrorError):
            mirror.apply(_RECORD_IDLE_TICK, b"", payload)
    local.emit(b, _BlockRecord())
    mirror.apply(*journal.read_next())
    with pytest.raises(RecoveryMirrorError):
        mirror.apply(_RECORD_IDLE_TICK, b"", _TICK.pack(4097, 19.0))


def test_idle_access_journal_stream_and_invalidation(journal_and_mapping):
    journal, _ = journal_and_mapping
    key = BlockKey(b"a")
    local = _Source()
    core = Mock(_idle_ttl=None)
    _attach_journal(local, journal, core=core)
    record = _recovered_record(g2=[("", 2)], g3=9)
    record.idle = _IdleStamp(10.0, 10000, 1)
    local.emit(key, record)
    initial = journal.read_next()
    assert initial[0] == _RECORD_IDLE_BLOCK
    mirror = _RecoveryMirror(("",))
    mirror.apply(*initial)
    for i in range(1, 512):
        record.idle = _IdleStamp(10.0 + i, 10000, 1)
        core._idle_publish(key, record, False)
        frame = journal.read_next()
        assert frame[0] == _RECORD_IDLE_TICK
        assert len(frame[2]) < len(initial[2])
        mirror.apply(*frame)
    assert mirror._records[key] == record
    local.emit(key, _BlockRecord())
    mirror.apply(*journal.read_next())
    assert not mirror._records
    record.idle = _IdleStamp(550.0, 100, 2)
    local.emit(key, record)
    mirror.apply(*journal.read_next())
    with pytest.raises(RecoveryMirrorError):
        mirror.apply(
            _RECORD_IDLE_ACCESS,
            key,
            msgspec.msgpack.encode(_IdleStamp(555.0, 10000, 1)),
        )
    assert mirror.take_records()[key].idle == record.idle

    # Saturating the ring must disable recovery, never lose only a deadline.
    for _ in range(journal._capacity):
        core._idle_publish(key, record, False)
        if journal.is_invalid():
            break
    assert journal.is_invalid()
    with pytest.raises(RecoveryJournalError):
        list(journal.drain())


@pytest.mark.parametrize(
    "value",
    [[], [float("nan"), 5, 1], [float("inf"), 5, 1], [1, 0, 1], [1, 5, 0], [1, 5, 1]],
)
def test_bad_or_backdated_idle_refresh_is_rejected(value):
    mirror = _RecoveryMirror(("",))
    record = _recovered_record(g2=[("", 1)])
    record.idle = _IdleStamp(2.0, 500, 1)
    mirror.apply(*next(_recovery_frames({BlockKey(b"a"): record})))
    with pytest.raises(RecoveryMirrorError):
        mirror.apply(_RECORD_IDLE_ACCESS, b"a", msgspec.msgpack.encode(value))


def test_handback_binds_clock_and_filters_on_exact_deadline(tmp_path, monkeypatch):
    with _attached(tmp_path) as pool:
        pools = (_PoolDescriptor("pool0", 4096, 1024, pool._spec.journal_bytes),)
        terms = canonical_pool_terms(_TEST_DIGEST, pools, pool._spec)
        config = _IdleConfig("boot/clock", None, 125)
        first = _recovered_record(g2=[("pool0", 0)])
        second = _recovered_record(g3=2, g3_pool="pool0")
        first.idle = _IdleStamp(10.0, 125, 1)
        second.idle = _IdleStamp(10.0, 250, 2)
        records = {BlockKey(b"a"): first, BlockKey(b"b"): second}
        write_recovery_snapshot(pool, terms, _recovery_frames(records, config))
        with pytest.raises(RecoveryJournalError, match="idle TTL"):
            read_handback(
                pool,
                _TEST_DIGEST,
                pools,
                msgspec.structs.replace(config, clock="other"),
            )
        monkeypatch.setattr(
            "kvcr.service.recovery_journal.time", Mock(monotonic=lambda: 10.125)
        )
        mirror = read_handback(pool, _TEST_DIGEST, pools, config)
        # A snapshot from a prior lease cannot prime a keyless renewal.
        tick = (_RECORD_IDLE_TICK, b"", _TICK.pack(2, 10.2))
        with pytest.raises(RecoveryMirrorError):
            mirror.apply(*tick)
        mirror.apply(_RECORD_IDLE_ACCESS, b"b", msgspec.msgpack.encode(second.idle))
        mirror.apply(*tick)
        assert mirror.take_records()[b"b"].idle == _IdleStamp(10.2, 250, 2)
        assert read_handback(pool, _TEST_DIGEST, pools, config).take_records() == {
            b"b": second
        }
        write_recovery_snapshot(pool, terms, _recovery_frames(records))
        with pytest.raises(RecoveryJournalError, match="clock"):
            read_handback(pool, _TEST_DIGEST, pools, config)


def test_guard_prune_bounds_inventory_batches_by_keys_and_bytes(monkeypatch):
    record = _recovered_record(g2=[("", 2)], g3=9)
    record.idle = _IdleStamp(10.0, 500, 1)
    keys = [BlockKey(bytes([i])) for i in range(129)]
    keys.extend([BlockKey(b"x" * 60000), BlockKey(b"y" * 60000)])
    records = dict.fromkeys(keys, record)
    events = []
    monkeypatch.setattr(
        "kvcr.service.recovery_journal.time", Mock(monotonic=lambda: 10.5)
    )
    prune_expired(records, events.append)
    assert not records
    assert len(events) == 8
    for tier in {"DRAM", "G3"}:
        batches = [e for e in events if e.tier.value == tier]
        assert [key for e in batches for key in e.keys] == keys
        assert all(e.removed and len(e.keys) <= 64 for e in batches)
        assert all(len(msgspec.msgpack.encode(e)) < 120 * 1024 for e in batches)


def test_guard_prune_reports_both_tiers_despite_sink_failure(monkeypatch):
    from kvcr.types import CacheTier

    record = _recovered_record(g2=[("", 2)], g3=9)
    record.idle = _IdleStamp(10.0, 500, 1)
    key = BlockKey(b"a")
    records = {key: record}
    events = []

    def failing(event):
        events.append((event.keys, event.tier, event.removed, key in records))
        raise RuntimeError("receiver stopped")

    monkeypatch.setattr(
        "kvcr.service.recovery_journal.time", Mock(monotonic=lambda: 10.5)
    )
    prune_expired(records, failing)
    prune_expired(records, failing)
    assert events == [
        ((key,), tier, True, False) for tier in (CacheTier.LOCAL_G2, CacheTier.G3)
    ]


def test_g3_preflight_accounts_for_idle_stamp(journal_and_mapping):
    journal, _ = journal_and_mapping
    disk = object.__new__(_G3)
    _attach_journal(_Source(), journal, disk)
    key = BlockKey(b"k")
    record = _recovered_record(g2=[("", 0)])
    candidate = _G3Residency(("",), (1,))
    plain = msgspec.structs.replace(record, g3=candidate)
    size = (
        _FRAME_HEADER.size
        + len(key)
        + len(msgspec.msgpack.encode(_project_recovery_record(plain)))
    )
    journal._capacity = size + (-size % 8)
    assert disk._recovery_preflight(key, record, candidate)
    record.idle = _IdleStamp(20.0, 8000, 3)
    assert not disk._recovery_preflight(key, record, candidate)
    assert not journal.is_invalid()
