# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""G3 object mode: slots live as objects in an object-store NIXL backend."""

import ctypes
import os

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakePrimaryPinning,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
)
from test_g3 import _FakeG3Agent, _RecordingG3LRUPolicy

from kvcr.config import G3Options, KVCRConfig, LocalDramOptions
from kvcr.types import BlockKey, CacheTier, QueryStatus, RegionDescriptor


def _object_options(slots: int, **overrides) -> G3Options:
    settings = {
        "object_capacity_bytes": os.sysconf("SC_PAGE_SIZE") * slots,
        "backend": "MOCK",
        "backend_options": {"key_prefix": "kvcr/test/"},
    }
    settings.update(overrides)
    return G3Options(**settings)


def _new_object_kvcr(local, agent, g3, framework_regions=None):
    return _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("", len(local))]),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        g3=g3,
        policy=_RecordingG3LRUPolicy(),
        framework_regions=framework_regions,
    )


def _deposit(kvcr, key, index):
    handle = kvcr.deposit({key: [_mem_descriptor(index)]})
    return dict(_poll_until(kvcr, bool))[handle][key]


def test_g3_object_mode_spills_and_delivers_through_object_slots() -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page_size * 5)
    primary.raw = b"a" * page_size + b"\0" * page_size + b"b" * page_size
    local = ctypes.create_string_buffer(page_size)
    destination = (ctypes.c_char * (page_size * 3)).from_buffer(primary, page_size * 2)
    first, second = BlockKey(b"first"), BlockKey(b"second")
    agent = _FakeG3Agent()
    kvcr = _new_object_kvcr(
        local,
        agent,
        _object_options(2),
        framework_regions=[
            RegionDescriptor(
                addr=ctypes.addressof(primary),
                size=page_size,
                stride=2 * page_size,
                count=3,
            ),
        ],
    )

    # One OBJ descriptor per slot, keyed by slot number, registered before DRAM.
    assert agent.backends == {"MOCK": {"key_prefix": "kvcr/test/"}}
    assert agent.registrations[0] == (
        [(0, page_size, 0, ""), (0, page_size, 1, "")],
        "OBJ",
    )
    assert [mem_type for _, mem_type in agent.registrations] == ["OBJ", "DRAM", "DRAM"]

    assert _deposit(kvcr, first, 0).success
    # The second deposit needs the only local slot, so the first spills to an object.
    assert _deposit(kvcr, second, 1).success
    assert kvcr.query((first,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert kvcr._core._block_record_map[first].local_dram is None
    write = next(
        xfer
        for handle, xfer in enumerate(agent.xfers, start=1)
        if xfer[0] == "WRITE" and agent._xfer_backends.get(handle) == ("MOCK",)
    )
    assert [tuple(desc) for desc in write[3]] == [(0, page_size, 0)]

    destination.raw = b"\0" * len(destination)
    deliver = kvcr.deliver({first: [_mem_descriptor(2)]})
    assert dict(_poll_until(kvcr, bool))[deliver][first].success
    assert destination.raw == b"\0" * (2 * page_size) + b"a" * page_size


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"paths": ("/tmp/g3.data",)}, "does not use file paths"),
        ({"object_capacity_bytes": 1}, "at least one complete slot"),
    ],
)
def test_g3_object_mode_rejects_bad_options(overrides, message) -> None:
    local = ctypes.create_string_buffer(os.sysconf("SC_PAGE_SIZE"))
    options = _object_options(2, **overrides)
    if "paths" not in overrides:
        # A capacity below one slot is indistinguishable from "object mode off" at zero,
        # so only a positive too-small value is rejected.
        assert options.object_capacity_bytes == 1
    with pytest.raises(ValueError, match=message):
        _new_object_kvcr(local, _FakeG3Agent(), options)
