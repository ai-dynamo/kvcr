# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes

import numpy as np
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _has_outstanding_operations,
    _invalidate,
    _new_kvcr,
    _new_local_kvcr,
    _op_entries,
    _poll_until,
)

from kvcr.types import BlockKey, MemoryRefBatch, OpEntryStatus

_KEYS = (BlockKey(b"a"), BlockKey(b"b"))
_WILDCARD_PIECE = ":a"
_EXACT_PIECE = ":b"


@pytest.fixture
def local_cache():
    wildcard = ctypes.create_string_buffer(b"a" * 8 + b"b" * 8 + b"_" * 16, 32)
    exact = ctypes.create_string_buffer(b"c" * 8 + b"d" * 8 + b"_" * 16, 32)
    short = ctypes.create_string_buffer(8)
    local = ctypes.create_string_buffer(32)
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr = _new_local_kvcr(
        agent,
        local,
        4,
        framework_regions=[
            _buffer_region(wildcard, 8, ":*"),
            _buffer_region(exact, 8, _EXACT_PIECE),
            _buffer_region(short, 8, ":short"),
        ],
    )
    yield kvcr, wildcard, exact


def test_partial_round_trip(local_cache, make_blocks):
    kvcr, wildcard, exact = local_cache
    layout = [_WILDCARD_PIECE, _EXACT_PIECE]
    with pytest.raises(ValueError, match="local key layout"):
        kvcr.deposit(make_blocks(_KEYS, layout[:1], [1, 0]), expected_layout=layout[1:])

    partial = kvcr.deposit(
        make_blocks(_KEYS, layout[:1], [np.int16(1), 0]), expected_layout=layout
    )
    assert dict(_poll_until(kvcr, bool))[partial] == _op_entries(
        dict.fromkeys(_KEYS, True)
    )

    keys = list(_KEYS)
    labels = layout[::-1]
    indices = np.array([2, 0, 3, 0], dtype=np.uint32)[::2]
    destinations = make_blocks(keys, labels, indices)
    handle = kvcr.deliver(destinations)
    assert not kvcr.poll_completed()  # Delivery is waiting for the other piece.
    if isinstance(destinations, MemoryRefBatch):
        keys.clear()
        labels.clear()
        indices[:] = 0
    else:
        for refs in destinations.values():
            refs.clear()
        destinations.clear()
    complete = kvcr.deposit(make_blocks(_KEYS, layout[1:], [1, 0]), no_evict=True)
    done = dict(_poll_until(kvcr, lambda entries: len(entries) == 2))
    assert done[handle] == _op_entries(dict.fromkeys(_KEYS, True))
    assert all(
        entry.success and entry.release_handle is not None
        for entry in done[complete].values()
    )
    assert wildcard.raw == b"a" * 8 + b"b" * 16 + b"a" * 8
    assert exact.raw == b"c" * 8 + b"d" * 16 + b"c" * 8
    claims = [done[complete][key].release_handle for key in _KEYS]
    assert kvcr.release(claims) == [(claim, True) for claim in claims]


def test_deposit_skips_key_pending_invalidation(local_cache, make_blocks):
    kvcr, wildcard, exact = local_cache
    rejected, accepted = _KEYS
    labels = [_EXACT_PIECE, _WILDCARD_PIECE]
    initial = kvcr.deposit(make_blocks([rejected], labels, [0]))
    assert dict(_poll_until(kvcr, bool))[initial][rejected].success
    reader = kvcr.fetch([rejected], expected_layout=labels)
    claim = dict(kvcr.poll_completed())[reader][rejected].release_handle
    assert claim is not None
    assert _invalidate(kvcr, [rejected]) == (rejected,)

    handle = kvcr.deposit(make_blocks(_KEYS, labels, [0, 1]), no_evict=True)
    results = dict(_poll_until(kvcr, bool))[handle]
    assert results[rejected].status is OpEntryStatus.FAILED
    assert results[rejected].release_handle is None
    assert results[accepted].success
    retained = results[accepted].release_handle
    assert retained is not None

    delivery = kvcr.deliver(make_blocks(_KEYS, labels, [2, 3]))
    results = dict(_poll_until(kvcr, bool))[delivery]
    assert not results[rejected].success and results[accepted].success
    assert wildcard.raw[16:] == b"_" * 8 + b"b" * 8
    assert exact.raw[16:] == b"_" * 8 + b"d" * 8
    assert kvcr.release([claim, retained]) == [(claim, True), (retained, True)]


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"element_indices": [0]}, "length"),
        ({"keys": (_KEYS[0], _KEYS[0])}, "duplicate"),
        ({"keys": memoryview(b"ab")}, "sequence of block keys"),
        ({"element_indices": dict.fromkeys((0, 1))}, "sequence of integers"),
        ({"element_indices": b"\x00\x01"}, "sequence of integers"),
        ({"element_indices": memoryview(b"\x00\x01")}, "sequence of integers"),
        ({"element_indices": np.array(1)}, "one-dimensional"),
        ({"element_indices": [0, True]}, "integer"),
        ({"element_indices": [0, np.timedelta64(1, "ns")]}, "integer"),
        ({"element_indices": [0, np.ma.masked_where(True, 1)]}, "integer"),
        (
            {"element_indices": np.ma.array([0, 1], mask=[False, True])},
            "plain 1-D NumPy array",
        ),
        ({"element_indices": np.array([0.0, 1.0])}, "integer"),
        ({"element_indices": [0, -1]}, "outside its region"),
        (
            {"element_indices": np.array([2**64 - 1, 0], dtype=np.uint64)},
            "outside its region",
        ),
        ({"labels": (_WILDCARD_PIECE, ":short")}, "outside its region"),
        ({"end_point_name": "other"}, "owning agent"),
        ({"labels": ("missing:part",)}, "registration"),
        ({"labels": (_WILDCARD_PIECE, _WILDCARD_PIECE)}, "unique"),
        ({"labels": _WILDCARD_PIECE}, "sequence of piece labels"),
        ({"labels": ()}, "at least one"),
    ],
)
def test_invalid_batch_is_rejected_before_submission(local_cache, overrides, message):
    kvcr, _, _ = local_cache
    fields = {
        "end_point_name": "target",
        "keys": _KEYS,
        "labels": (_WILDCARD_PIECE,),
        "element_indices": (0, 1),
    }
    batch = MemoryRefBatch(**(fields | overrides))
    for submit in (kvcr.deposit, kvcr.deliver):
        with pytest.raises(ValueError, match=message):
            submit(batch)
        assert not _has_outstanding_operations(kvcr)
    assert not kvcr.poll_completed()


@pytest.mark.parametrize("labels, indices", [([":a"], [0, 0]), ([":a", ":c"], [0])])
def test_duplicate_destinations(local_cache, make_blocks, labels, indices):
    kvcr, _, _ = local_cache
    # Both labels resolve to the same wildcard registration.
    keys = _KEYS[: len(indices)]
    blocks = make_blocks(keys, labels, indices)
    with pytest.raises(ValueError, match="duplicate delivery destination"):
        kvcr.deliver(blocks)
    assert not _has_outstanding_operations(kvcr)
    deposit = kvcr.deposit(blocks)
    assert dict(_poll_until(kvcr, bool))[deposit] == _op_entries(
        dict.fromkeys(keys, True)
    )


def test_empty_completion_and_deposit_without_local_dram(make_blocks):
    kvcr = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
    empty = make_blocks((), (), [])
    deliver = kvcr.deliver(empty)
    deposit = kvcr.deposit(empty)
    assert dict(kvcr.poll_completed()) == {deliver: {}, deposit: {}}

    deposit = kvcr.deposit(make_blocks(_KEYS, ("",), [0, 1]))
    assert dict(kvcr.poll_completed())[deposit] == _op_entries(
        dict.fromkeys(_KEYS, False)
    )
