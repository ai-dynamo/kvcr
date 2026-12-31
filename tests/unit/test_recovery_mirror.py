# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import msgspec
import pytest
from _kvcr_test_utils import _recovered_record
from msgspec.structs import replace

from kvcr.backends.local_disk import _G3Residency
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.runtime.core import _BlockRecord
from kvcr.runtime.progress import _TransferRef
from kvcr.service.recovery_journal import (
    _FRAME_HEADER,
    _MAX_FRAME_SIZE,
    _RECORD_BLOCK,
    _RECOVERY_ENCODER,
    RecoveryMirrorError,
    _decode_recovery_record,
    _handback_payload,
    _HandbackRecoveryBlock,
    _project_recovery_record,
    _recovery_frames,
    _RecoveryMirror,
)
from kvcr.types import BlockKey

_ONE_POOL = ("",)
_TWO_POOLS = ("full", "swa")


def _payload(record: _BlockRecord) -> bytes:
    return _RECOVERY_ENCODER.encode(_project_recovery_record(record))


# Live-only fields are stripped; complete residencies and position survive, and a
# handback frame also keeps last access.
_FULLY_LOADED_RECORD = _BlockRecord(
    fw_mem=object(),
    local_dram=_LocalDramResidency(
        [("", 3)],
        _LocalDramState.READY,
        claim_count=2,
        retire_on_release=True,
    ),
    g3=_G3Residency(("",), (5,), claim_count=4),
    in_flight_ops={("deposit", 7)},
    access_count=8,
    last_access=9.0,
    position=3,
)


@pytest.mark.parametrize(
    ("record", "pool_names", "legacy_wire", "recovered"),
    [
        (
            _FULLY_LOADED_RECORD,
            _ONE_POOL,
            [[["", 3]], [[""], [5]], 3],
            replace(_recovered_record(g2=[("", 3)], g3=5), position=3, last_access=9.0),
        ),
        (
            _recovered_record(
                g2=[("full", 7), ("full", 2), ("swa", 9)], g3=5, g3_pool="full"
            ),
            _TWO_POOLS,
            [[["full", 7], ["full", 2], ["swa", 9]], [["full"], [5]], -1],
            _recovered_record(
                g2=[("full", 7), ("full", 2), ("swa", 9)], g3=5, g3_pool="full"
            ),
        ),
        (_BlockRecord(block_hash=123), _ONE_POOL, [None, None, -1], _BlockRecord()),
        (
            replace(_recovered_record(g2=[(":a", 3), (":part:b:", 2)]), position=4),
            _ONE_POOL,
            [[[":a", 3], [":part:b:", 2]], None, 4],
            replace(_recovered_record(g2=[(":a", 3), (":part:b:", 2)]), position=4),
        ),
        (
            replace(_recovered_record(g3=5), position=6, block_hash=b"advertised"),
            _ONE_POOL,
            [None, [[""], [5]], 6],
            replace(_recovered_record(g3=5), position=6, block_hash=b"advertised"),
        ),
        (
            _BlockRecord(
                g3=_G3Residency(("full", "swa:a", "swa:b"), (1, 3, 5, 7)),
                position=12,
            ),
            _TWO_POOLS,
            [None, [["full", "swa:a", "swa:b"], [1, 3, 5, 7]], 12],
            _BlockRecord(
                g3=_G3Residency(("full", "swa:a", "swa:b"), (1, 3, 5, 7)),
                position=12,
            ),
        ),
        # A G2 slot still FILLING or DISCARDING never settled, so it must not wire.
        (
            _BlockRecord(
                local_dram=_LocalDramResidency([("", 0)], _LocalDramState.FILLING)
            ),
            _ONE_POOL,
            [None, None, -1],
            _BlockRecord(),
        ),
        (
            _BlockRecord(
                local_dram=_LocalDramResidency([("", 0)], _LocalDramState.DISCARDING)
            ),
            _ONE_POOL,
            [None, None, -1],
            _BlockRecord(),
        ),
        (
            _BlockRecord(
                local_dram=_LocalDramResidency(
                    [(":pending", 0), (":ready", 1)],
                    _LocalDramState.READY,
                    key_layout=(":pending", ":ready", "!other:piece"),
                    pending_labels={":pending"},
                    pending_deposits=1,
                )
            ),
            _ONE_POOL,
            [None, None, -1],
            _BlockRecord(),
        ),
    ],
)
def test_recovery_wire_round_trip_keeps_settled_slots_and_position(
    record: _BlockRecord,
    pool_names: tuple[str, ...],
    legacy_wire: list[object],
    recovered: _BlockRecord,
) -> None:
    """Complete residencies survive; decode rebuilds the rest."""
    journal = _payload(record)

    # The outer record stays positional; G2 locations carry their pool names.
    # A journal frame is encoded as before last access was carried: it would be
    # stale by promotion, and an extra field would grow every frame.
    assert msgspec.msgpack.decode(journal) == [
        *legacy_wire,
        recovered.block_hash,
        None,
    ]
    assert _decode_recovery_record(journal, pool_names) == replace(
        recovered, last_access=None
    )
    # A handback frame appends last access after the key layout when the block has one.
    handback = _handback_payload(b"key", record)
    timed = [] if recovered.last_access is None else [recovered.last_access]
    assert msgspec.msgpack.decode(handback) == [
        *legacy_wire,
        recovered.block_hash,
        None,
        *timed,
    ]
    assert _decode_recovery_record(handback, pool_names) == recovered
    # A frame written before last_access was carried decodes as never accessed.
    old = _decode_recovery_record(msgspec.msgpack.encode(legacy_wire), pool_names)
    assert old == replace(recovered, block_hash=None, last_access=None)


def test_handback_frame_drops_last_access_where_it_would_overflow() -> None:
    """A block that fits the journal is still handed back, without its time."""
    record = replace(_recovered_record(g2=[("", 3)], g3=5), last_access=9.0)
    journal = _payload(record)
    # The largest key whose journal frame still fits.
    key = b"k" * (_MAX_FRAME_SIZE - _FRAME_HEADER.size - len(journal))
    ((_, framed_key, payload),) = _recovery_frames({BlockKey(key): record})
    assert framed_key == key
    assert payload == journal
    assert _FRAME_HEADER.size + len(key) + len(payload) == _MAX_FRAME_SIZE
    assert _decode_recovery_record(payload, _ONE_POOL).last_access is None
    # A key with room for the time keeps it.
    shorter = key[: -len(_handback_payload(b"", record)) + len(journal)]
    payload = _handback_payload(shorter, record)
    assert _FRAME_HEADER.size + len(shorter) + len(payload) == _MAX_FRAME_SIZE
    assert _decode_recovery_record(payload, _ONE_POOL).last_access == 9.0


def test_recovery_preserves_exclusions_across_spill() -> None:
    layout = (":ready", "!other:piece")
    dram = _LocalDramResidency(
        [(":ready", 1)], _LocalDramState.READY, key_layout=layout
    )
    disk = _G3Residency((":ready",), (5,), key_layout=layout)
    for g2, g3 in ((dram, None), (dram, disk), (None, disk)):
        record = _BlockRecord(local_dram=g2, g3=g3, block_hash=42)
        assert _decode_recovery_record(_payload(record), _ONE_POOL) == record
        timed_record = replace(record, last_access=9.0)
        assert (
            _decode_recovery_record(_handback_payload(b"key", timed_record), _ONE_POOL)
            == timed_record
        )


def test_recovery_encoding_accepts_a_field_appended_later() -> None:
    """Appending is the one change this format allows, and it has to work."""

    class _RecoveryBlockV2(_HandbackRecoveryBlock):
        appended: int = 0

    legacy = msgspec.msgpack.encode([[["", 3]], 5])
    with pytest.raises(msgspec.ValidationError):
        _decode_recovery_record(legacy, _ONE_POOL)
    positioned = replace(_recovered_record(g2=[("", 3)], g3=5), position=6)
    today = _payload(positioned)

    upgraded = msgspec.msgpack.Decoder(_RecoveryBlockV2).decode(today)
    assert upgraded.g2 == [("", 3)]
    assert upgraded.g3 == (("",), (5,))
    assert upgraded.position == 6
    assert upgraded.appended == 0
    future = msgspec.msgpack.encode(replace(upgraded, appended=42))
    assert _decode_recovery_record(future, _ONE_POOL) == positioned


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        msgspec.msgpack.encode({"g4": {"slot": 0}}),
        msgspec.msgpack.encode([0, None]),
        msgspec.msgpack.encode([[[""]], None]),
        msgspec.msgpack.encode([[["other", 0]], None]),
        msgspec.msgpack.encode([[["other:part", 0]], None]),
        msgspec.msgpack.encode([[[":", 0]], None]),
        msgspec.msgpack.encode([[[":*", 0]], None]),
        msgspec.msgpack.encode([[[":same", 0], [":same", 1]], None]),
        msgspec.msgpack.encode([[["", -1]], None]),
        msgspec.msgpack.encode([[], None]),
        msgspec.msgpack.encode([None, [[""], [5]], -2]),
        msgspec.msgpack.encode([None, 0, -1]),
        msgspec.msgpack.encode([None, [[""], []], -1]),
        msgspec.msgpack.encode([None, [[], [0]], -1]),
        msgspec.msgpack.encode([None, [["missing"], [0]], -1]),
        msgspec.msgpack.encode([None, [[":a", ":a"], [0, 1]], -1]),
        msgspec.msgpack.encode([[[":a", 0]], None, -1, None, [":b"]]),
        msgspec.msgpack.encode([None, [[":a"], [0]], -1, None, [":b"]]),
        msgspec.msgpack.encode([[[":a", 0]], None, -1, None, ["!:a"]]),
    ],
)
def test_mirror_rejects_malformed_or_unknown_wire_state(payload: bytes) -> None:
    """A frame that does not decode to valid wire state is refused, not applied."""
    mirror = _RecoveryMirror(_ONE_POOL)

    with pytest.raises(RecoveryMirrorError, match="malformed"):
        mirror.apply(_RECORD_BLOCK, b"block", payload)


def test_mirror_replaces_blocks_whole_and_hands_them_over_uncopied() -> None:
    """Frames replace blocks whole in _records (mirrored table); take transfers it."""
    mirror = _RecoveryMirror(_ONE_POOL)
    key = BlockKey(b"spilled")

    mirror.apply(_RECORD_BLOCK, key, _payload(_recovered_record(g2=[("", 1)])))
    mirror.apply(_RECORD_BLOCK, key, _payload(_recovered_record(g2=[("", 1)], g3=7)))

    assert mirror._records == {key: _recovered_record(g2=[("", 1)], g3=7)}

    mirror.apply(_RECORD_BLOCK, key, _payload(_recovered_record(g3=7)))

    assert mirror._records == {key: _recovered_record(g3=7)}

    # An all-absent record is the tombstone.
    mirror.apply(_RECORD_BLOCK, key, _payload(_BlockRecord()))

    assert mirror._records == {}

    mirror.apply(_RECORD_BLOCK, b"resident", _payload(_recovered_record(g2=[("", 1)])))
    held = mirror._records

    taken = mirror.take_records()

    # Sole ownership: copying would leave two live populations of the set.
    assert taken is held
    assert taken == {BlockKey(b"resident"): _recovered_record(g2=[("", 1)])}
    assert mirror._records == {}


def test_mirror_adopts_exactly_what_a_handback_region_would_carry() -> None:
    """Adoption keeps the served table in place, pruned to what frames would carry."""
    ready, spilled = BlockKey(b"ready"), BlockKey(b"spilled")
    filling, forgotten = BlockKey(b"filling"), BlockKey(b"forgotten")
    filling_spill = BlockKey(b"filling-spill")
    discarding_spill = BlockKey(b"discarding-spill")
    partially_ready = BlockKey(b"partially-ready")
    partial_spill = BlockKey(b"partial-spill")
    served = {
        ready: _BlockRecord(
            local_dram=_LocalDramResidency(
                [("full", 0), ("swa", 10)],
                _LocalDramState.READY,
                claim_count=2,
                source_readers=2,
                retire_on_release=True,
                pending_deposits=1,
                writers=[1, 1],
                remote_indices=(0,),
                remote_cancelled=True,
            ),
            in_flight_ops={("target", 7)},
            access_count=12,
            last_access=99.5,
            position=7,
        ),
        spilled: _BlockRecord(g3=_G3Residency(("full",), (3,), claim_count=2)),
        filling: _BlockRecord(
            local_dram=_LocalDramResidency(
                [("full", 1), ("swa", 11)], _LocalDramState.FILLING
            )
        ),
        forgotten: _BlockRecord(),
        # A good G3 residency must not carry a half-written G2 slot with it.
        filling_spill: _BlockRecord(
            local_dram=_LocalDramResidency(
                [("full", 7), ("swa", 17)], _LocalDramState.FILLING
            ),
            g3=_G3Residency(("full",), (4,)),
        ),
        discarding_spill: _BlockRecord(
            local_dram=_LocalDramResidency(
                [("full", 8), ("swa", 18)], _LocalDramState.DISCARDING
            ),
            g3=_G3Residency(("full",), (5,)),
        ),
        partially_ready: _BlockRecord(
            local_dram=_LocalDramResidency(
                [("full:a", 2), ("full:b", 3)],
                _LocalDramState.READY,
                pending_labels={"full:a"},
            ),
        ),
        partial_spill: _BlockRecord(
            local_dram=_LocalDramResidency(
                [("full:a", 4), ("full:b", 5)],
                _LocalDramState.READY,
                pending_labels={"full:b"},
            ),
            g3=_G3Residency(("full",), (6,)),
        ),
    }
    # A kept mirror must match what the handback frames carry, without the
    # last access a later promotion would find stale.
    residency = served[ready].local_dram
    residency.refs = (
        _TransferRef("old-agent", 0, "full", framework=False),
        _TransferRef("old-agent", 10, "swa", framework=False),
    )
    framed = {
        BlockKey(key): _decode_recovery_record(payload, _TWO_POOLS)
        for _, key, payload in _recovery_frames(served)
    }
    mirror = _RecoveryMirror(_TWO_POOLS)
    mirror.adopt(served)

    assert mirror._records is served
    assert mirror._records[ready].local_dram is residency
    assert residency.source_readers == 0
    assert not residency.refs  # A new agent must regenerate its own references.
    assert partially_ready not in mirror._records
    assert framed[ready].last_access == 99.5
    assert mirror._records == {
        key: replace(record, last_access=None) for key, record in framed.items()
    }
    assert mirror._records == {
        ready: replace(_recovered_record(g2=[("full", 0), ("swa", 10)]), position=7),
        spilled: _recovered_record(g3=3, g3_pool="full"),
        filling_spill: _recovered_record(g3=4, g3_pool="full"),
        discarding_spill: _recovered_record(g3=5, g3_pool="full"),
        partial_spill: _recovered_record(g3=6, g3_pool="full"),
    }
