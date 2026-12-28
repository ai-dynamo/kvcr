# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Completions are repeated under a name that carries the memory kind."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _kvcr_test_utils import (
    _HintAction,
    _HintEnvelope,
    _record_hint_results,
)
from _nvtx_test_utils import payloads, spans
from test_kvcr_remote_target import _Pair

from kvcr import _nvtx
from kvcr.hints.results import HintStatus
from kvcr.types import BlockKey


def _target(monkeypatch, kind, *, completed=True):
    monkeypatch.setattr(_nvtx, "tier", lambda refs: 1)
    monkeypatch.setattr(_nvtx, "memory_kind", lambda refs, regions: kind)
    kvcr = SimpleNamespace(
        nixl_agent_name="target",
        _memory_regions=({}, {}),
        _remote_fw_dram=SimpleNamespace(
            _dangling_ops=SimpleNamespace(incarnation="inc")
        ),
        _descriptor_bytes=lambda refs: 16,
    )
    trace = _nvtx.create_tracer().operation(kvcr, 41, {b"key": (object(),)}, "request")
    op = SimpleNamespace(
        completed_keys={b"key"} if completed else set(),
        keys={b"key"},
        success=True,
        ordered_keys=(b"key",),
        dst_descriptors=((object(),),),
        _backend=SimpleNamespace(_kvcr=kvcr),
    )
    trace.target_result(op, _nvtx.Reason.NONE)


@pytest.mark.parametrize(("kind", "name"), [(1, "dram"), (2, "vram"), (3, "file")])
def test_target_repeats_its_result_by_destination_memory(
    recording, monkeypatch, kind, name
):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    _target(monkeypatch, kind)
    (marked,) = payloads(recording, f"target.memory.{name}")
    (result,) = payloads(recording, "target.write_done.received")
    for field in ("status", "completed_blocks", "completed_bytes"):
        assert int(marked[field]) == int(result[field])
    assert int(marked["completed_bytes"]) == 16
    assert {m for _, m, _, _ in recording.events if ".memory." in m} == {
        f"target.memory.{name}"
    }


@pytest.mark.parametrize(("kind", "name"), [(1, "dram"), (2, "vram"), (3, "file")])
def test_source_repeats_its_result_by_source_memory(recording, monkeypatch, kind, name):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    tracer = _nvtx.create_tracer()
    tracer.lifecycle(
        requested_blocks=2, selected_bytes=32, source_memory=kind
    ).complete_source(True, 2)
    (marked,) = payloads(recording, f"source.memory.{name}")
    (result,) = payloads(recording, "source.write.completed")
    for field in ("status", "completed_blocks", "completed_bytes"):
        assert int(marked[field]) == int(result[field])
    assert int(marked["completed_bytes"]) == 32


def test_no_memory_mark_at_low_or_for_unknown_kind(recording, monkeypatch):
    tracer = _nvtx.create_tracer()
    tracer.lifecycle(
        requested_blocks=2, selected_bytes=32, source_memory=1
    ).complete_source(True, 2)
    _target(monkeypatch, 2)
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    medium = _nvtx.create_tracer()
    medium.lifecycle(requested_blocks=2, source_memory=0).complete_source(True, 2)
    assert not [m for _, m, _, _ in recording.events if ".memory." in m]


def test_a_failed_source_write_does_not_overwrite_the_cause(recording, monkeypatch):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    trace = _nvtx.create_tracer().lifecycle(requested_blocks=2, source_memory=1)
    trace.failure_reason = _nvtx.Reason.NOT_RESIDENT
    trace.complete_source(True, 1, reason=_nvtx.Reason.UNKNOWN)
    assert trace.failure_reason == _nvtx.Reason.NOT_RESIDENT


def test_memory_marks_become_metrics_by_event_name(monkeypatch):
    otlp_export = pytest.importorskip("kvcr._nvtx.otlp_export")
    metric_pipeline = pytest.importorskip("kvcr._nvtx.metric_pipeline")
    exporter = Mock(**{"export.return_value": otlp_export.MetricExportResult.SUCCESS})
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    monkeypatch.setenv("KVCR_TRACER_EXPORTER", "otlp")
    monkeypatch.setattr(metric_pipeline, "Thread", Mock())
    monkeypatch.setattr(metric_pipeline, "_PIPELINE", None)
    monkeypatch.setattr(otlp_export, "OTLPMetricExporter", Mock(return_value=exporter))
    tracer = _nvtx.create_tracer()
    tracer.lifecycle(
        requested_blocks=2, selected_bytes=64, source_memory=1
    ).complete_source(True, 2)
    assert metric_pipeline._PIPELINE._flush()
    metrics = exporter.export.call_args.args[0].resource_metrics[0].scope_metrics[0]
    series = {
        (m.name, p.attributes["event"], p.attributes.get("field")): p.value
        for m in metrics.metrics
        for p in m.data.data_points
        if m.name != "kvcr.trace.span.duration"
    }
    assert series[("kvcr.trace.bytes", "source.memory.dram", "completed")] == 64
    assert series[("kvcr.trace.blocks", "source.memory.dram", "completed")] == 2
    assert series[("kvcr.trace.events", "source.memory.dram", None)] == 1


def test_source_repeats_its_result_by_target_agent(recording, monkeypatch):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    tracer = _nvtx.create_tracer()
    tracer.lifecycle(
        target_agent="worker-b", requested_blocks=2, selected_bytes=32, source_memory=1
    ).complete_source(True, 2)
    (marked,) = payloads(recording, "source.peer.worker-b")
    (result,) = payloads(recording, "source.write.completed")
    for field in ("status", "completed_blocks", "completed_bytes"):
        assert int(marked[field]) == int(result[field])
    assert int(marked["completed_bytes"]) == 32


def test_peer_name_is_made_safe_and_bounded(recording, monkeypatch):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    tracer = _nvtx.create_tracer()
    tracer.lifecycle(
        target_agent="a b/c:" + "x" * 100, requested_blocks=1, selected_bytes=8
    ).complete_source(True, 1)
    (name,) = {m for _, m, _, _ in recording.events if m.startswith("source.peer.")}
    assert name.removeprefix("source.peer.").startswith("a_b_c_xxx")
    assert len(name.removeprefix("source.peer.")) == 48


def test_no_peer_mark_at_low_or_without_a_target(recording, monkeypatch):
    tracer = _nvtx.create_tracer()
    tracer.lifecycle(
        target_agent="worker-b", requested_blocks=1, selected_bytes=8
    ).complete_source(True, 1)
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    _nvtx.create_tracer().lifecycle(
        requested_blocks=1, selected_bytes=8
    ).complete_source(True, 1)
    assert not [m for _, m, _, _ in recording.events if m.startswith("source.peer.")]


def test_worker_names_itself_once(recording):
    tracer = _nvtx.create_tracer()
    tracer.identity("KVCR-abc/def")
    names = [m for _, m, _, _ in recording.events if m.startswith("worker.identity.")]
    assert names == ["worker.identity.KVCR-abc_def"]


def test_source_repeats_its_result_by_source_owner(recording, monkeypatch):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    monkeypatch.setattr(_nvtx, "tier", lambda refs: 1)
    monkeypatch.setattr(_nvtx, "memory_kind", lambda refs, regions: 1)
    kvcr = SimpleNamespace(
        _memory_regions=({}, {}), _descriptor_bytes=lambda refs: 10 * len(refs)
    )
    op = SimpleNamespace(
        route=("peer", 0),
        op_handle=1,
        op_id=(0, 5),
        source_keys=(b"a", b"b", b"c"),
        src_descriptors=((1,), (2, 3), (4,)),
        dst_descriptors=((1,), (2,), (3,)),
        nvtx_state=SimpleNamespace(
            requested_blocks=3,
            target_incarnation=None,
            source_kinds=("managed", "framework", "framework"),
        ),
    )
    _nvtx.create_tracer().source(op, kvcr).complete_source(True, 3)
    (managed,) = payloads(recording, "source.kind.managed")
    (framework,) = payloads(recording, "source.kind.framework")
    assert (int(managed["completed_blocks"]), int(managed["completed_bytes"])) == (
        1,
        10,
    )
    assert (int(framework["completed_blocks"]), int(framework["completed_bytes"])) == (
        2,
        30,
    )


def test_no_source_owner_mark_without_kinds_or_when_nothing_completed(
    recording, monkeypatch
):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    tracer = _nvtx.create_tracer()
    tracer.lifecycle(requested_blocks=1).complete_source(True, 1)
    failed = tracer.lifecycle(requested_blocks=1)
    failed.source_kinds = {"managed": (1, 8)}
    failed.complete_source(False, 0)
    assert not [m for _, m, _, _ in recording.events if m.startswith("source.kind.")]


def _fetch(monkeypatch, *, ok):
    kvcr = SimpleNamespace(nixl_agent_name="me")
    trace = _nvtx.create_tracer().fetch_operation(kvcr, 7, "request", 2)
    entries = {
        b"a": SimpleNamespace(success=ok, status=_nvtx.OpEntryStatus.SUCCESS),
        b"b": SimpleNamespace(success=ok, status=_nvtx.OpEntryStatus.SUCCESS),
    }
    trace.completed(entries)
    trace.returned()


def test_fetch_is_timed_under_its_own_names(recording, monkeypatch):
    _fetch(monkeypatch, ok=True)
    assert len(spans(recording, "op.fetch.lifecycle")) == 1
    assert len(spans(recording, "op.fetch.lifecycle", "end")) == 1
    (queued,) = payloads(recording, "op.fetch.completion_queued")
    (returned,) = payloads(recording, "op.fetch.completion_returned")
    assert int(queued["completed_blocks"]) == int(returned["completed_blocks"]) == 2
    names = {m for _, m, _, _ in recording.events}
    assert not names & {
        "op.completion_queued",
        "op.completion_returned",
        "op.deliver.lifecycle",
    }


def test_a_failed_fetch_still_closes_its_range(recording, monkeypatch):
    _fetch(monkeypatch, ok=False)
    (returned,) = payloads(recording, "op.fetch.completion_returned")
    assert int(returned["completed_blocks"]) == 0
    assert len(spans(recording, "op.fetch.lifecycle", "end")) == 1


@pytest.mark.parametrize("action_type", ["kv.prefetch", "kv.move"])
def test_independent_hint_fetch_closes_its_lifecycle(
    recording, monkeypatch, action_type
):
    """An internal hint completion is traced even though callers never receive it."""
    pair = _Pair()
    key = BlockKey((123).to_bytes(8, "big") + b"hint-fetch")
    pair.source.deposit(key)
    source_results = _record_hint_results(monkeypatch, pair.source.kvcr)
    target_results = _record_hint_results(monkeypatch, pair.target.kvcr)
    hint = _HintAction(
        "action",
        action_type,
        "1.0",
        {
            "destination_control_endpoint": pair.target.control.endpoint,
            "block_hashes": [123],
        },
    )

    pair.source.kvcr.submit_hint(_HintEnvelope("0.1", "message", [hint]))
    pair.source.agent.state = "DONE"
    pair.until(lambda: bool(target_results))

    assert [result.status for result in source_results] == [HintStatus.ACCEPTED]
    assert [result.status for result in target_results] == [HintStatus.COMPLETED]
    assert len(payloads(recording, "op.fetch.completion_queued")) == 1
    assert len(payloads(recording, "op.fetch.completion_returned")) == 1
    assert len(spans(recording, "op.fetch.lifecycle", "end")) == 1
    assert not pair.target.results
    pair.until(pair.idle)


def test_a_source_served_from_managed_dram_marks_its_kind(recording, monkeypatch):
    """A write served only from KVCR-managed DRAM skips the framework pin path."""
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    pair = _Pair()
    key = BlockKey((321).to_bytes(8, "big") + b"managed-src")
    pair.source.deposit(key)
    target_results = _record_hint_results(monkeypatch, pair.target.kvcr)
    hint = _HintAction(
        "action",
        "kv.prefetch",
        "1.0",
        {
            "destination_control_endpoint": pair.target.control.endpoint,
            "block_hashes": [321],
        },
    )

    pair.source.kvcr.submit_hint(_HintEnvelope("0.1", "message", [hint]))
    pair.source.agent.state = "DONE"
    pair.until(lambda: bool(target_results))

    assert [result.status for result in target_results] == [HintStatus.COMPLETED]
    (managed,) = payloads(recording, "source.kind.managed")
    assert int(managed["completed_blocks"]) == 1
    assert int(managed["completed_bytes"]) > 0
    assert not payloads(recording, "source.kind.framework")
    pair.until(pair.idle)
