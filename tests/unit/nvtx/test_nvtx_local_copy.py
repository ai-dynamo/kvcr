# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
from unittest.mock import Mock

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
)
from _nvtx_test_utils import spans
from msgspec.structs import replace

from kvcr._nvtx import Status
from kvcr.config import KVCRConfig, LocalDramOptions
from kvcr.types import BlockKey

_BLOCK = 8


def _local_kvcr(agent):
    primary = ctypes.create_string_buffer(b"a" * _BLOCK * 2, _BLOCK * 2)
    local = ctypes.create_string_buffer(_BLOCK * 2)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", _BLOCK)]),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[_buffer_region(primary, _BLOCK)],
    )
    return kvcr, (primary, local)


@pytest.mark.parametrize("success", [True, False])
def test_local_copy_range_carries_bytes_and_result(recording, monkeypatch, success):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    keys = (BlockKey(b"first"), BlockKey(b"second"))
    blocks = {key: [_mem_descriptor(index)] for index, key in enumerate(keys)}

    if not success:
        failure = Mock(side_effect=RuntimeError("submission failed"))
        monkeypatch.setattr(agent, "make_prepped_xfer", failure)
    deposit = kvcr.deposit(blocks)
    _poll_until(kvcr, lambda done: deposit in dict(done))
    handles = [deposit]
    if success:
        deliver = kvcr.deliver(blocks)
        _poll_until(kvcr, lambda done: deliver in dict(done))
        handles.append(deliver)

    # Bytes are present at low detail: GB/s is bytes over the range length.
    started = [event[2] for event in spans(recording, "local.copy")]
    assert [int(event["op_handle"]) for event in started] == handles
    assert [int(event["local_fill"]) for event in started] == [1, 0][: len(handles)]
    assert all(int(event["requested_blocks"]) == 2 for event in started)
    assert all(int(event["requested_bytes"]) == 2 * _BLOCK for event in started)

    completed = [
        event[2] for event in spans(recording, "local.copy.completed", kind="mark")
    ]
    assert [int(event["trace_id"]) for event in completed] == [
        int(event["trace_id"]) for event in started
    ]
    for event in completed:
        assert int(event["status"]) == (Status.SUCCESS if success else Status.FAILED)
        assert int(event["completed_bytes"]) == (2 * _BLOCK if success else 0)
    assert len(spans(recording, "local.copy", kind="end")) == len(handles)

    # The direction is in a second name: an exporter drops the local_fill field.
    for direction, expected in (("fill", handles[:1]), ("deliver", handles[1:])):
        name = f"local.copy.{direction}"
        assert [int(event[2]["op_handle"]) for event in spans(recording, name)] == (
            expected
        )
        assert len(spans(recording, name, kind="end")) == len(expected)
        marks = [event[2] for event in spans(recording, f"{name}.completed", "mark")]
        assert [int(event["completed_bytes"]) for event in marks] == [
            2 * _BLOCK if success else 0
        ] * len(expected)
    if success:
        # A deliver served from KVCR DRAM repeats its lifecycle as local.
        assert len(spans(recording, "op.deliver.lifecycle.local")) == 1
        assert len(spans(recording, "op.deliver.lifecycle.local", "end")) == 1
    assert not recording.ranges


def test_local_copy_is_not_traced_when_nvtx_is_off(monkeypatch):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "off")
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    key = BlockKey(b"key")
    deposit = kvcr.deposit({key: [_mem_descriptor(0)]})
    assert dict(_poll_until(kvcr, lambda done: deposit in dict(done)))[deposit][
        key
    ].success
    assert kvcr._core._nvtx is None


@pytest.mark.parametrize("mem_type", ["DRAM", "VRAM"])
def test_local_copy_names_framework_memory_kind_at_medium(
    recording, monkeypatch, mem_type
):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    agent = FakeNixlAgent()
    agent.state = "DONE"
    primary = ctypes.create_string_buffer(b"a" * _BLOCK * 2, _BLOCK * 2)
    local = ctypes.create_string_buffer(_BLOCK * 2)
    region = _buffer_region(primary, _BLOCK)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", _BLOCK)]),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        framework_regions=[replace(region, mem_type=mem_type)],
    )
    keys = (BlockKey(b"first"), BlockKey(b"second"))
    blocks = {key: [_mem_descriptor(index)] for index, key in enumerate(keys)}
    deposit = kvcr.deposit(blocks)
    _poll_until(kvcr, lambda done: deposit in dict(done))
    deliver = kvcr.deliver(blocks)
    _poll_until(kvcr, lambda done: deliver in dict(done))

    # The framework side's kind: the source of a fill, the target of a deliver.
    kind = mem_type.lower()
    for direction, handle in (("fill", deposit), ("deliver", deliver)):
        name = f"local.copy.{direction}.{kind}"
        assert [int(event[2]["op_handle"]) for event in spans(recording, name)] == [
            handle
        ]
        assert len(spans(recording, name, kind="end")) == 1
        marks = [event[2] for event in spans(recording, f"{name}.completed", "mark")]
        assert [int(event["completed_bytes"]) for event in marks] == [2 * _BLOCK]
        assert int(marks[0]["status"]) == Status.SUCCESS
    assert not recording.ranges


def test_local_copy_has_no_memory_kind_name_at_low(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    key = BlockKey(b"key")
    deposit = kvcr.deposit({key: [_mem_descriptor(0)]})
    _poll_until(kvcr, lambda done: deposit in dict(done))

    # Low skips the descriptor scan, so only the direction names appear.
    assert len(spans(recording, "local.copy.fill")) == 1
    kinds = {f"local.copy.fill.{kind}" for kind in ("dram", "vram", "file")}
    assert not [event for event in recording.events if event[1] in kinds]
