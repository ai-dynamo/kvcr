# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A finished operation's wait for the caller is a range, so a metrics backend,
which drops mark timestamps, still gets the completion-delivery delay."""

from _kvcr_test_utils import FakeNixlAgent, _mem_descriptor
from _nvtx_test_utils import make_target, spans
from test_nvtx_deposit import _deposit
from test_nvtx_local_copy import _local_kvcr

from kvcr.types import BlockKey


def _order(recording, prefix):
    names = [(kind, name) for kind, name, *_ in recording.events]
    return [
        names.index(("mark", f"{prefix}.completion_queued")),
        names.index(("start", f"{prefix}.completion_wait")),
        names.index(("mark", f"{prefix}.completion_returned")),
        names.index(("end", f"{prefix}.completion_wait")),
    ]


def test_deliver_waits_from_queued_to_returned(recording):
    kvcr, _, _ = make_target()
    kvcr.deliver({BlockKey(b"k"): [_mem_descriptor()]})
    list(kvcr.poll_completed())
    assert len(spans(recording, "op.completion_wait")) == 1
    assert len(spans(recording, "op.completion_wait", "end")) == 1
    order = _order(recording, "op")
    assert order == sorted(order)
    assert not recording.ranges


def test_deposit_waits_from_queued_to_returned(recording):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    kvcr, _buffers = _local_kvcr(agent)
    _deposit(kvcr)
    assert len(spans(recording, "op.deposit.completion_wait", "end")) == 1
    order = _order(recording, "op.deposit")
    assert order == sorted(order)
    assert not recording.ranges


def test_unreturned_wait_ends_at_shutdown(recording):
    kvcr, _, _ = make_target()
    kvcr.deliver({BlockKey(b"k"): [_mem_descriptor()]})
    kvcr.close()
    assert len(spans(recording, "op.completion_wait")) == 1
    assert len(spans(recording, "op.completion_wait", "end")) == 1
    assert not spans(recording, "op.completion_returned", "mark")
    assert not recording.ranges
