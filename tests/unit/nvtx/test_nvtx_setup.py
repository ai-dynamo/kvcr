# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Setup and release steps are timed: memory registration, peer connection
and framework pin release."""

from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    PendingPrimaryPinning,
    _new_kvcr,
    _poll_until,
    _start_write_message,
)
from _nvtx_test_utils import make_source, make_target, payloads, spans

from kvcr import _nvtx
from kvcr.types import BlockKey


def test_memory_registration_is_timed_with_its_bytes(recording):
    kvcr, agent, _ = make_target()
    _poll_until(
        kvcr, lambda _: bool(payloads(recording, "setup.register_memory.completed"))
    )
    [completed] = payloads(recording, "setup.register_memory.completed")
    assert int(completed["status"]) == _nvtx.Status.SUCCESS
    assert int(completed["completed_bytes"]) > 0
    assert len(spans(recording, "setup.register_memory", "end")) == 1


def test_first_peer_write_connects_and_later_writes_reuse(recording):
    source, agent, pinning = make_source((9, 10))
    agent.state = "DONE"
    pinning.complete(0)
    _poll_until(source, lambda _: bool(pinning.unpins))
    [connected] = payloads(recording, "peer.connect.completed")
    assert int(connected["status"]) == _nvtx.Status.SUCCESS
    assert len(spans(recording, "peer.connect", "end")) == 1
    assert payloads(recording, "peer.connect.reused")


def test_pin_release_is_timed_with_its_blocks(recording):
    source, agent, pinning = make_source()
    agent.state = "DONE"
    pinning.complete(0)
    _poll_until(source, lambda _: pinning.unpins == ["pin"])
    [released] = payloads(recording, "source.pin.release.completed")
    assert int(released["status"]) == _nvtx.Status.SUCCESS
    assert int(released["completed_blocks"]) == 1
    assert len(spans(recording, "source.pin.release", "end")) == 1


def test_refused_pin_release_is_marked_failed_then_retried(recording, monkeypatch):
    def refuse_first(self, pin_handle):
        self.unpins.append(pin_handle)
        return len(self.unpins) > 1

    monkeypatch.setattr(PendingPrimaryPinning, "release_pin", refuse_first)
    source, agent, pinning = make_source()
    agent.state = "DONE"
    pinning.complete(0)
    _poll_until(
        source, lambda _: len(payloads(recording, "source.pin.release.completed")) == 2
    )
    refused, released = payloads(recording, "source.pin.release.completed")
    assert int(refused["status"]) == _nvtx.Status.FAILED
    assert int(refused["completed_blocks"]) == 0
    assert int(released["status"]) == _nvtx.Status.SUCCESS
    assert int(released["completed_blocks"]) == 1
    assert len(spans(recording, "source.pin.release", "end")) == 2


def test_timed_steps_survive_annotation_failures(recording):
    tracer = _nvtx.create_tracer()
    recording.fail = "attributes"
    assert tracer.timed("peer.connect") is None
    tracer.timed_end(None, True)
    tracer.event("peer.connect.reused")
    recording.fail = None
    trace = tracer.timed("peer.connect")
    recording.fail = "end"
    tracer.timed_end(trace, True)
    assert not recording.stack


def test_write_on_already_pinned_blocks_counts_a_reused_pin(recording):
    agent = FakeNixlAgent(metadata=b"source-md")
    pinning, control = PendingPrimaryPinning(), FakeBytesControl()
    source = _new_kvcr(agent, pinning, control, name="source")
    control.incoming.append(_start_write_message(9, BlockKey(b"k0")))
    _poll_until(source, lambda _: bool(pinning.pending))
    pinning.complete(0)
    _poll_until(source, lambda _: bool(payloads(recording, "source.pin.completed")))
    control.incoming.append(_start_write_message(10, BlockKey(b"k0")))
    _poll_until(source, lambda _: bool(payloads(recording, "source.pin.reused")))
    [reused] = payloads(recording, "source.pin.reused")
    assert int(reused["completed_blocks"]) == 1
    assert len(pinning.searches) == 1  # No second request_pin.
    assert len(payloads(recording, "source.pin.registered")) == 1
    agent.state = "DONE"
    _poll_until(source, lambda _: pinning.unpins == ["pin"])
