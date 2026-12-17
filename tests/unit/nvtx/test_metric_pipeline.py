# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The tracer's metrics for OTLP export (KVCR_TRACER_EXPORTER=otlp)."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from kvcr import _nvtx
from kvcr._nvtx import metric_pipeline
from kvcr._nvtx.payload import Status
from kvcr.types import Reason


@pytest.fixture
def otlp(monkeypatch):
    """A tracer and its pipeline, exporting to a mock; no export thread starts."""
    export = Mock()
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "low")
    monkeypatch.setenv("KVCR_TRACER_EXPORTER", "otlp")
    monkeypatch.setattr(metric_pipeline, "Thread", Mock())
    pipeline = metric_pipeline.MetricPipeline(export, 1000)
    monkeypatch.setattr(metric_pipeline, "_PIPELINE", pipeline)
    return _nvtx.create_tracer(), pipeline, export


def _totals(export):
    """The exported totals summed over all exports; a span counts its ranges."""
    totals = Counter()
    for call in export.call_args_list:
        exported = call.args[0]
        totals.update(exported.events)
        totals.update(exported.counts)
        totals.update({name: stats[0] for name, stats in exported.spans.items()})
    return totals


def test_totals_are_exact_across_threads_and_exports(otlp):
    tracer, pipeline, export = otlp
    domain, fields = tracer.domain, {"local_blocks": 0, "completed_bytes": 2**40}

    def emit(_):
        for i in range(2000):
            trace = tracer.begin(4)
            tracer.pop(trace.push())
            trace.finish("success", completed_blocks=3)
            tracer._emit("op.dispatched", 1, fields, method=domain.mark)
            tracer._emit("request.ctx", 7, {}, method=domain.mark, context=True)
            range_id = tracer._emit("nixl.write", 8, {}, method=domain.start_range)
            domain.end_range(range_id)
            if i % 100 == 0:
                pipeline._flush()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(emit, range(4)))
    pipeline._flush()

    assert export.call_count > 4
    # Zero counts and context marks add nothing.
    assert _totals(export) == {
        ("source.pin.completed", Status.PARTIAL, Reason.UNKNOWN): 8000,
        ("op.dispatched", Status.PENDING, Reason.NONE): 8000,
        ("source.pin.completed", "completed_blocks"): 3 * 8000,
        ("op.dispatched", "completed_bytes"): 2**40 * 8000,
        "source.pin.framework": 8000,
        "source.pin.wait": 8000,
        "nixl.write": 8000,
    }


def test_each_export_carries_only_its_interval(otlp):
    _, pipeline, export = otlp
    pipeline._add_span("op.deliver", 1.0)
    export.side_effect = TimeoutError
    assert not pipeline._flush()
    export.side_effect = None
    pipeline._add_span("op.deliver", 0.25)
    pipeline._add_span("op.deliver", 0.5)
    assert pipeline._flush() and pipeline._flush()
    assert export.call_count == 2
    (_, _, failed_end), (totals, start, end) = (c.args for c in export.call_args_list)
    assert failed_end == start < end
    assert totals.spans == {"op.deliver": (2, 0.75, 0.25, 0.5)}


def test_invalid_setting_disables_tracing(otlp, monkeypatch, caplog):
    monkeypatch.setenv("OTEL_METRIC_EXPORT_TIMEOUT", "soon")
    monkeypatch.setattr(metric_pipeline, "_PIPELINE", None)
    monkeypatch.setattr(_nvtx, "_WARNED", set())
    assert _nvtx.create_tracer() is None
    assert "KVCR OTLP metrics unavailable" in caplog.text
