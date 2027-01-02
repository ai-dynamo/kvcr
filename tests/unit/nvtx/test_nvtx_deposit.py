# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A deposit is timed from request to returned result, like a deliver."""

from unittest.mock import Mock

import pytest
from _kvcr_test_utils import FakeNixlAgent, _mem_descriptor, _poll_until
from _nvtx_test_utils import completion_order, payloads, spans
from test_nvtx_local_copy import _BLOCK, _local_kvcr

from kvcr._nvtx import Status
from kvcr.types import BlockKey

KEYS = (BlockKey(b"first"), BlockKey(b"second"))


def _deposit(kvcr):
    blocks = {key: [_mem_descriptor(index)] for index, key in enumerate(KEYS)}
    handle = kvcr.deposit(blocks)
    _poll_until(kvcr, lambda done: handle in dict(done))
    return handle


def test_deposit_lifecycle_and_completion(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    handle = _deposit(kvcr)

    assert len(spans(recording, "op.deposit", kind="push")) == 1
    (started,) = spans(recording, "op.deposit.lifecycle")
    assert len(spans(recording, "op.deposit.lifecycle", kind="end")) == 1
    for name in ("op.deposit.completion_queued", "op.deposit.completion_returned"):
        (result,) = payloads(recording, name)
        assert int(result["op_handle"]) == handle
        assert int(result["status"]) == Status.SUCCESS
        assert int(result["completed_blocks"]) == 2
    # The wait for the caller is a range from queued to returned.
    order = completion_order(recording, "op.deposit")
    assert order == sorted(order)
    # Low detail: no size-named repeats and no deliver marks for a deposit.
    names = {name for _, name, _, _ in recording.events}
    assert not [
        name for name in names if name.startswith("op.deposit.") and "-" in name
    ]
    assert "op.completion_returned" not in names
    assert not recording.ranges
    assert not kvcr._core._nvtx_operations


def test_deposit_is_named_by_size_at_medium(recording, monkeypatch):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    _deposit(kvcr)

    (result,) = payloads(recording, "op.deposit.completion_returned")
    (tagged,) = payloads(recording, "op.deposit.completion_returned.2-7")
    assert int(result["completed_bytes"]) == 2 * _BLOCK
    for field in ("status", "completed_blocks", "completed_bytes"):
        assert int(tagged[field]) == int(result[field])
    assert len(spans(recording, "op.deposit.lifecycle.2-7", kind="end")) == 1
    assert not recording.ranges


def test_a_deposit_that_raises_closes_its_trace(recording, monkeypatch):
    agent = FakeNixlAgent()
    kvcr, _buffers = _local_kvcr(agent)
    # Fail where progress takes the copy, after the copy ranges have started.
    monkeypatch.setattr(
        kvcr._core._progress, "submit", Mock(side_effect=RuntimeError("boom"))
    )
    blocks = {key: [_mem_descriptor(index)] for index, key in enumerate(KEYS)}
    with pytest.raises(RuntimeError, match="boom"):
        kvcr.deposit(blocks)

    (rejected,) = payloads(recording, "op.deposit.rejected")
    assert int(rejected["status"]) == Status.REJECTED
    assert len(spans(recording, "op.deposit.lifecycle", kind="end")) == 1
    assert not recording.ranges
    assert not recording.stack
    assert not kvcr._core._nvtx_operations
