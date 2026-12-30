# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Deposit blocks that need no copy are marked by why: already resident in
KVCR DRAM, or attached to another deposit's copy still in flight."""

from _kvcr_test_utils import FakeNixlAgent, _mem_descriptor, _poll_until
from _nvtx_test_utils import payloads
from test_nvtx_local_copy import _BLOCK, _local_kvcr

from kvcr import _nvtx
from kvcr.types import BlockKey


def _blocks(names):
    return {BlockKey(name): [_mem_descriptor(i)] for i, name in enumerate(names)}


def _skipped(recording):
    return {
        kind: (
            sum(int(p["completed_blocks"]) for p in marks),
            sum(int(p["completed_bytes"]) for p in marks),
        )
        for kind in ("resident", "inflight")
        for marks in [payloads(recording, f"op.deposit.skipped.{kind}")]
    }


def test_first_deposit_marks_nothing(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    handle = kvcr.deposit(_blocks((b"a", b"b")))
    _poll_until(kvcr, lambda done: handle in dict(done))
    assert _skipped(recording) == {"resident": (0, 0), "inflight": (0, 0)}


def test_resident_blocks_are_marked_with_bytes(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    for _ in range(2):
        handle = kvcr.deposit(_blocks((b"a", b"b")))
        _poll_until(kvcr, lambda done: handle in dict(done))
    assert _skipped(recording) == {"resident": (2, 2 * _BLOCK), "inflight": (0, 0)}
    marks = payloads(recording, "op.deposit.skipped.resident")
    assert all(int(p["status"]) == _nvtx.Status.SUCCESS for p in marks)


def test_inflight_block_is_marked_once_and_not_again_as_resident(recording):
    agent = FakeNixlAgent()  # copies stay in flight until state is DONE
    kvcr, _buffers = _local_kvcr(agent)
    first = kvcr.deposit(_blocks((b"a",)))
    second = kvcr.deposit(_blocks((b"a",)))
    agent.state = "DONE"
    _poll_until(kvcr, lambda done: {first, second} <= set(dict(done)))
    assert _skipped(recording) == {"resident": (0, 0), "inflight": (1, _BLOCK)}


def test_attached_block_copied_after_the_shared_copy_fails_is_not_skipped(
    recording, monkeypatch
):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    make = agent.make_prepped_xfer
    calls = []

    def fail_first(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("first copy fails")
        return make(*args, **kwargs)

    monkeypatch.setattr(agent, "make_prepped_xfer", fail_first)
    first = kvcr.deposit(_blocks((b"a",)))
    second = kvcr.deposit(_blocks((b"a",)))  # attaches before the failure is seen
    _poll_until(kvcr, lambda done: {first, second} <= set(dict(done)))

    # The second deposit copied the block itself, so no copy was avoided.
    assert _skipped(recording) == {"resident": (0, 0), "inflight": (0, 0)}
    fills = payloads(recording, "local.copy.fill.completed")
    assert [int(p["status"]) for p in fills] == [
        _nvtx.Status.FAILED,
        _nvtx.Status.SUCCESS,
    ]
