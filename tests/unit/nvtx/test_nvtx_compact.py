# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compact annotations retain identity without doing optional work at low."""

import logging
import threading
from types import SimpleNamespace

import pytest
from _kvcr_test_utils import (
    _mem_descriptor,
    _poll_until,
    _router_hint,
    _start_write_sent,
    _write_done_notification,
)
from _nvtx_test_utils import make_target, payloads, reason_of

from kvcr import _nvtx
from kvcr.types import BlockKey


def test_compact_fields_preserve_types_and_values(recording):
    tracer = _nvtx.create_tracer()
    fields = dict(op_handle=-(2**63), transfer_id=2**64 - 1, value_utf8=255, status=4)
    tracer._emit("typed", 7, fields, method=recording.mark)
    payload = recording.events[0][2]
    assert set(payload.dtype.names) == {
        "schema_version",
        "instance_hi",
        "instance_lo",
        "trace_id",
        "status",
        "reason",
        "op_handle",
        "transfer_id",
        "value_utf8",
    }
    for name, dtype in (
        ("schema_version", "u2"),
        ("trace_id", "u8"),
        ("status", "u1"),
        ("op_handle", "i8"),
        ("transfer_id", "u8"),
        ("value_utf8", ("u1", (256,))),
    ):
        assert payload.dtype[name] == tracer.numpy.dtype(dtype)
    assert int(payload["schema_version"]) == 5
    assert int(payload["op_handle"]) == -(2**63)
    assert int(payload["transfer_id"]) == 2**64 - 1
    assert int(payload["status"]) == 4
    assert payload["value_utf8"].tobytes() == b"\xff" * 256
    with pytest.raises(KeyError):
        tracer._emit("typed", 8, dict(unknown_field=1), method=recording.mark)
    assert len(recording.events) == 1


def test_immutable_context_is_not_repeated_on_transitions(recording):
    trace = _nvtx.create_tracer().lifecycle(
        request_id="req-α",
        target_agent="target",
        target_incarnation="inc",
        op_handle=41,
        requested_blocks=7,
    )
    trace.mark("source.write.completed", status=2, completed_blocks=7)
    trace.mark("nixl.write.correlated", transfer_id=8)
    contexts = payloads(recording, "request.context")
    assert len(contexts) == 1
    assert int(contexts[0]["op_handle"]) == 41
    assert int(contexts[0]["requested_blocks"]) == 7
    for _, name, raw, _ in recording.events:
        if name == "request.context":
            continue
        assert "request_hi" not in raw.dtype.names
        assert "target_agent_hi" not in raw.dtype.names
        assert "requested_blocks" not in raw.dtype.names
    result = payloads(recording, "source.write.completed")[0]
    assert int(result["op_handle"]) == 41
    assert int(result["completed_blocks"]) == 7


@pytest.mark.parametrize("level,scanned", [("low", False), ("medium", True)])
def test_low_avoids_descriptor_diagnostics(recording, monkeypatch, level, scanned):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", level)
    calls = []
    monkeypatch.setattr(_nvtx, "tier", lambda refs: calls.append("tier") or 1)
    monkeypatch.setattr(
        _nvtx, "memory_kind", lambda refs, regions: calls.append("memory") or 1
    )
    kvcr = SimpleNamespace(
        _descriptor_bytes=lambda refs: calls.append("bytes") or 16,
        _memory_regions=({}, {}),
    )
    op = SimpleNamespace(
        src_descriptors=((object(),),),
        dst_descriptors=((object(),),),
        route=("target", 1),
        op_handle=41,
        op_id=("source", 9),
        nvtx_state=SimpleNamespace(target_incarnation="inc", requested_blocks=1),
        source_keys=(b"key",),
    )
    trace = _nvtx.create_tracer().source(op, kvcr)
    assert trace is not None
    assert bool(calls) == scanned
    context = payloads(recording, "request.context")[0]
    assert int(context["selected_bytes"]) == (16 if scanned else -1)


def test_repeated_events_reuse_attributes_and_preserve_snapshots(recording):
    trace = _nvtx.create_tracer().lifecycle(op_handle=4)
    trace.mark("nixl.write.correlated", transfer_id=1)
    recording.fail = "attributes"
    trace.mark("nixl.write.correlated", transfer_id=2)
    events = payloads(recording, "nixl.write.correlated")
    assert [int(e["transfer_id"]) for e in events] == [1, 2]


@pytest.mark.parametrize("context", [False, True], ids=["compact", "context"])
def test_reentrant_emission_does_not_overwrite_outer_payload(recording, context):
    tracer = _nvtx.create_tracer()
    name = "request.context" if context else "nixl.write.correlated"
    field = "requested_blocks" if context else "transfer_id"
    original = recording.mark
    entering = False

    def reenter(attrs):
        nonlocal entering
        if not entering:
            entering = True
            tracer._emit(
                name,
                22,
                {} if context else {field: 22},
                context=context,
                method=tracer.domain.mark,
            )
            entering = False
        original(attrs)

    recording.mark = reenter
    tracer._emit(name, 11, {field: 11}, context=context, method=tracer.domain.mark)
    assert [(int(p["trace_id"]), int(p[field])) for _, _, p, _ in recording.events] == [
        (22, -1 if context else 22),
        (11, 11),
    ]


@pytest.mark.parametrize("context", [False, True], ids=["compact", "context"])
def test_concurrent_emission_owns_separate_payload_storage(recording, context):
    tracer = _nvtx.create_tracer()
    barrier = threading.Barrier(2)
    original = recording.mark

    def overlap(attrs):
        barrier.wait(timeout=5)
        original(attrs)

    def annotate(value):
        if context:
            tracer.lifecycle(**({"requested_blocks": value} if value == 11 else {}))
        else:
            trace = tracer.begin(value)
            trace.registered(value)
            trace.finish("success", completed_blocks=value)

    recording.mark = overlap
    threads = [threading.Thread(target=annotate, args=(value,)) for value in (11, 22)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    events = payloads(
        recording, "request.context" if context else "source.pin.completed"
    )
    assert len(events) == len({int(p["trace_id"]) for p in events}) == 2
    assert {int(p["requested_blocks"]) for p in events} == {11, -1 if context else 22}
    if not context:
        assert all(
            p["pin_request_id"] == p["completed_blocks"] == p["requested_blocks"]
            for p in events
        )


def test_reused_context_clears_optional_values_without_rebinding(recording):
    tracer = _nvtx.create_tracer()
    tracer._emit(
        "request.context",
        11,
        dict(
            requested_blocks=16,
            requested_bytes=65536,
            hint_trace_id=123,
            value_utf8=99,
            status=_nvtx.Status.FAILED,
            reason=_nvtx.Reason.CALLBACK_ERROR,
        ),
        context=True,
        method=tracer.domain.mark,
    )
    # Rebinding would fail; the existing attributes and storage must be reused.
    recording.fail = "attributes"
    tracer._emit("request.context", 12, {}, context=True, method=tracer.domain.mark)
    first, second = [e[2] for e in recording.events]
    assert [int(p["trace_id"]) for p in (first, second)] == [11, 12]
    assert (first["requested_blocks"], second["requested_blocks"]) == (16, -1)
    assert (first["requested_bytes"], second["requested_bytes"]) == (65536, -1)
    assert (first["hint_trace_id"], second["hint_trace_id"]) == (123, 0)
    assert int(second["schema_version"]) == 5
    assert int(second["instance_hi"]) == tracer.instance_hi
    assert int(second["instance_lo"]) == tracer.instance_lo
    assert first["value_utf8"].tobytes() == b"c" * 256
    assert second["value_utf8"].tobytes() == bytes(256)
    assert first["status"] == _nvtx.Status.FAILED
    assert second["status"] == _nvtx.Status.PENDING
    assert reason_of(first) == _nvtx.Reason.CALLBACK_ERROR
    assert reason_of(second) == _nvtx.Reason.NONE


def test_context_recovers_after_partial_assignment_failure(recording):
    tracer = _nvtx.create_tracer()
    with pytest.raises((TypeError, ValueError)):
        tracer._emit(
            "request.context",
            11,
            dict(request_known=1, value_utf8=99, requested_blocks="not-an-integer"),
            context=True,
            method=tracer.domain.mark,
        )
    recording.fail = "attributes"
    tracer._emit("request.context", 12, {}, context=True, method=tracer.domain.mark)
    [(_, _, payload, _)] = recording.events
    assert int(payload["trace_id"]) == 12
    assert int(payload["request_known"]) == 0
    assert int(payload["requested_blocks"]) == -1
    assert payload["value_utf8"].tobytes() == bytes(256)


@pytest.mark.parametrize("level", ["off", "low", "medium"])
def test_target_only_scans_descriptors_at_medium_without_telemetry(
    recording, monkeypatch, caplog, level
):
    caplog.set_level(logging.INFO, logger="kvcr.runtime.core")
    monkeypatch.setenv("KVCR_NVTX_LEVEL", level)
    calls = []
    monkeypatch.setattr(_nvtx, "tier", lambda refs: calls.append("tier") or 1)
    monkeypatch.setattr(
        _nvtx, "memory_kind", lambda refs, regions: calls.append("memory") or 1
    )
    kvcr, agent, control = make_target()
    grouped_bytes = kvcr._core._grouped_descriptor_bytes
    monkeypatch.setattr(
        kvcr._core,
        "_grouped_descriptor_bytes",
        lambda groups: calls.append("bytes") or grouped_bytes(groups),
    )
    kvcr.submit_hint(_router_hint("tcp://source:1"), "request")
    blocks = {
        BlockKey(b"a"): [_mem_descriptor(0)],
        BlockKey(b"b"): [_mem_descriptor(1), _mem_descriptor(2)],
    }
    handle = kvcr.deliver(blocks, "request")
    _start_write_sent(control)
    assert bool(calls) == (level == "medium")
    calls.clear()
    agent.notifs["source"] = [_write_done_notification(handle, completed_indices=(1,))]
    assert handle in dict(_poll_until(kvcr, bool))
    assert calls == (["bytes"] if level == "medium" else [])
    if level == "off":
        assert not recording.events
        return
    [event] = payloads(recording, "target.write_done.received")
    assert int(event["completed_blocks"]) == 1
    assert int(event["completed_bytes"]) == (32 if level == "medium" else -1)
