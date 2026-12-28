# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Transfers are repeated under names carrying their locality and size."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from _nvtx_test_utils import payloads, spans

from kvcr import _nvtx

HERE = "tcp://10.0.0.1:5555"
SAME_HOST = "tcp://10.0.0.1:5556"
OTHER_NODE = "tcp://10.0.0.2:5555"


@pytest.fixture
def medium(monkeypatch):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "medium")
    monkeypatch.setattr(_nvtx, "tier", lambda refs: 1)
    monkeypatch.setattr(_nvtx, "memory_kind", lambda refs, regions: 1)


@pytest.mark.parametrize(
    ("blocks", "size"),
    [
        (1, "1"),
        (2, "2-7"),
        (7, "2-7"),
        (8, "8-31"),
        (31, "8-31"),
        (32, "32-127"),
        (127, "32-127"),
        (128, "128+"),
        (4096, "128+"),
    ],
)
def test_size_buckets(blocks, size):
    assert _nvtx.transfer_tags(blocks) == (("size", size),)


@pytest.mark.parametrize(
    ("own", "peer", "tags"),
    [
        (HERE, SAME_HOST, (("locality", "same-host"),)),
        (HERE, OTHER_NODE, (("locality", "cross-node"),)),
        ("tcp://[fd00::1]:5555", "tcp://[fd00::1]:6000", (("locality", "same-host"),)),
        (HERE, None, ()),
        (None, OTHER_NODE, ()),
        (HERE, "not-an-endpoint", ()),
    ],
)
def test_locality_only_when_both_endpoints_are_known(own, peer, tags):
    assert _nvtx.transfer_tags(0, own, peer) == tags


def _kvcr(endpoint=HERE):
    return SimpleNamespace(
        nixl_agent_name="target",
        framework_control=SimpleNamespace(endpoint=endpoint),
        _memory_regions=({}, {}),
        _remote_fw_dram=SimpleNamespace(
            _dangling_ops=SimpleNamespace(incarnation="inc")
        ),
        _descriptor_bytes=lambda refs: 16 * len(tuple(refs)),
    )


def _pull(tracer, peer, blocks):
    """A target pull of ``blocks`` keys from ``peer`` that completes in full."""
    keys = [bytes([i]) * 4 for i in range(blocks)]
    kvcr = _kvcr()
    trace = tracer.operation(
        kvcr,
        41,
        {key: (object(),) for key in keys},
        "request",
        range_name="target.remote",
        peer_endpoint=peer,
    )
    op = SimpleNamespace(
        completed_keys=set(keys),
        keys=set(keys),
        success=True,
        ordered_keys=tuple(keys),
        dst_descriptors=tuple((object(),) for _ in keys),
        _backend=SimpleNamespace(_kvcr=kvcr),
    )
    trace.target_result(op, _nvtx.Reason.NONE)
    trace.end("target.remote")
    return trace


def test_each_transfer_kind_gets_its_suffix(recording, medium):
    tracer = _nvtx.create_tracer()
    assert _pull(tracer, OTHER_NODE, 8).suffix == "cross-node.8-31"
    op = SimpleNamespace(
        src_descriptors=((object(),),),
        dst_descriptors=((object(),),),
        route=("target", 1),
        op_handle=41,
        op_id=("source", 9),
        nvtx_state=SimpleNamespace(
            target_incarnation="inc", requested_blocks=1, target_endpoint=SAME_HOST
        ),
        source_keys=(b"key",),
    )
    assert tracer.source(op, _kvcr()).suffix == "same-host.1"
    # A deliver has not chosen its sources yet, and a fetch may need no pull:
    # both are named by size; their pulls carry the locality.
    assert tracer.operation(_kvcr(), 42, {b"k": (object(),)}, None).suffix == "1"
    assert tracer.fetch_operation(_kvcr(), 43, None, 2).suffix == "2-7"


def test_pull_repeats_its_result_and_range_by_name(recording, medium):
    _pull(_nvtx.create_tracer(), OTHER_NODE, 8)
    (tagged,) = payloads(recording, "target.write_done.received.cross-node.8-31")
    (result,) = payloads(recording, "target.write_done.received")
    for field in ("status", "completed_blocks", "completed_bytes"):
        assert int(tagged[field]) == int(result[field])
    assert int(tagged["completed_blocks"]) == 8
    assert len(spans(recording, "target.remote.cross-node.8-31")) == 1
    assert len(spans(recording, "target.remote.cross-node.8-31", "end")) == 1
    assert len(spans(recording, "target.remote", "end")) == 1


def test_deliver_repeats_its_return_and_range_by_size(recording, medium):
    trace = _nvtx.create_tracer().operation(_kvcr(), 42, {b"k": (object(),)}, None)
    entry = SimpleNamespace(success=True, status=None, reason=None)
    trace.completed({b"k": entry})
    trace.returned()
    (tagged,) = payloads(recording, "op.completion_returned.1")
    assert int(tagged["completed_blocks"]) == 1
    assert len(spans(recording, "op.deliver.lifecycle.1", "end")) == 1


@pytest.mark.parametrize("route", ["local", "remote", "g3", "mixed"])
def test_deliver_repeats_its_range_by_route_at_low(recording, route):
    trace = _nvtx.create_tracer().operation(_kvcr(), 42, {b"k": (object(),)}, None)
    trace.routed(route)
    trace.routed("remote" if route != "remote" else "local")  # the first route wins
    entry = SimpleNamespace(success=True, status=None, reason=None)
    trace.completed({b"k": entry})
    trace.returned()
    names = {name for _, name, _, _ in recording.events}
    assert {name for name in names if name.startswith("op.deliver.lifecycle.")} == {
        f"op.deliver.lifecycle.{route}"
    }
    assert len(spans(recording, f"op.deliver.lifecycle.{route}", "end")) == 1
    assert not recording.ranges


def test_no_route_after_the_lifecycle_ended(recording):
    trace = _nvtx.create_tracer().operation(_kvcr(), 42, {b"k": (object(),)}, None)
    trace.end(trace.range_name)
    trace.routed("local")
    assert not spans(recording, "op.deliver.lifecycle.local")


def test_no_tagged_names_at_low(recording):
    _pull(_nvtx.create_tracer(), OTHER_NODE, 8)
    names = {name for _, name, _, _ in recording.events}
    assert "target.write_done.received" in names
    assert not [name for name in names if "cross-node" in name]


def test_one_export_splits_transfers_by_name(medium, monkeypatch):
    otlp_export = pytest.importorskip("kvcr._nvtx.otlp_export")
    metric_pipeline = pytest.importorskip("kvcr._nvtx.metric_pipeline")
    exporter = Mock(**{"export.return_value": otlp_export.MetricExportResult.SUCCESS})
    monkeypatch.setenv("KVCR_TRACER_EXPORTER", "otlp")
    monkeypatch.setattr(metric_pipeline, "Thread", Mock())
    monkeypatch.setattr(metric_pipeline, "_PIPELINE", None)
    monkeypatch.setattr(otlp_export, "OTLPMetricExporter", Mock(return_value=exporter))
    tracer = _nvtx.create_tracer()
    _pull(tracer, OTHER_NODE, 8)
    _pull(tracer, OTHER_NODE, 9)
    _pull(tracer, SAME_HOST, 1)
    assert metric_pipeline._PIPELINE._flush()
    metrics = exporter.export.call_args.args[0].resource_metrics[0].scope_metrics[0]
    series = {}
    for m in metrics.metrics:
        for p in m.data.data_points:
            key = (m.name, p.attributes.get("event") or p.attributes["span"])
            series[key] = series.get(key, 0) + (getattr(p, "value", None) or p.count)
    received = "target.write_done.received"
    assert series[("kvcr.trace.events", f"{received}.cross-node.8-31")] == 2
    assert series[("kvcr.trace.events", f"{received}.same-host.1")] == 1
    assert series[("kvcr.trace.blocks", f"{received}.cross-node.8-31")] == 17
    assert series[("kvcr.trace.bytes", f"{received}.cross-node.8-31")] == 17 * 16
    span = "kvcr.trace.span.duration"
    assert series[(span, "target.remote.cross-node.8-31")] == 2
    assert series[(span, "target.remote.same-host.1")] == 1
    # The untagged names still count every transfer.
    assert series[(span, "target.remote")] == 3
    assert series[("kvcr.trace.events", received)] == 3
