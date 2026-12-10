# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Sends the tracer's metric totals over OTLP/gRPC; the only KVCR module that
imports OpenTelemetry.

The OpenTelemetry SDK reads the endpoint, headers and resource attributes from
the standard ``OTEL_*`` environment. See docs/otlp-trace-export.md.
"""

from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    Histogram,
    HistogramDataPoint,
    Metric,
    MetricExportResult,
    MetricsData,
    NumberDataPoint,
    ResourceMetrics,
    ScopeMetrics,
    Sum,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.util.instrumentation import InstrumentationScope

from .payload import Status

_STATUS_NAMES = {int(status): status.name.lower() for status in Status}
_DELTA = AggregationTemporality.DELTA


def create_export(timeout_ms):
    """Returns ``export(totals, start_ns, end_ns)``, which sends one interval's
    totals and raises if they were not delivered."""
    # OTLP over gRPC, as Dynamo exports. The SDK exporter ignores the timeout
    # passed to export() and reads its own timeout variables in seconds, so set
    # its deadline here.
    exporter = OTLPMetricExporter(timeout=timeout_ms / 1000)
    resource = Resource.create()

    def export(totals, start, end):
        marks, sums = [], {"blocks": [], "bytes": []}
        for (name, status, reason), value in totals.events.items():
            attributes = {
                "event": name,
                "status": _STATUS_NAMES.get(status, "unknown"),
                "reason": getattr(reason, "value", str(reason)),
            }
            marks.append(NumberDataPoint(attributes, start, end, value))
        for (name, field), value in totals.counts.items():
            label, _, unit = field.rpartition("_")
            attributes = {"event": name, "field": label}
            sums[unit].append(NumberDataPoint(attributes, start, end, value))
        # Count, sum, minimum and maximum without buckets: Datadog keeps those
        # exactly and computes no percentiles.
        durations = [
            HistogramDataPoint({"span": name}, start, end, n, total, (), (), low, high)
            for name, (n, total, low, high) in totals.spans.items()
        ]
        metrics = [
            Metric(
                name="kvcr.trace.events",
                description="KVCR trace marks by event, status and reason.",
                unit="{event}",
                data=Sum(marks, _DELTA, True),
            ),
            Metric(
                name="kvcr.trace.blocks",
                description="Known block counts on KVCR trace marks.",
                unit="{block}",
                data=Sum(sums["blocks"], _DELTA, True),
            ),
            Metric(
                name="kvcr.trace.bytes",
                description="Known byte counts on KVCR trace marks.",
                unit="By",
                data=Sum(sums["bytes"], _DELTA, True),
            ),
            Metric(
                name="kvcr.trace.span.duration",
                description="KVCR trace range durations by range.",
                unit="s",
                data=Histogram(durations, _DELTA),
            ),
        ]
        present = [metric for metric in metrics if metric.data.data_points]
        scope = ScopeMetrics(InstrumentationScope("kvcr"), present, "")
        result = exporter.export(MetricsData([ResourceMetrics(resource, [scope], "")]))
        if result is not MetricExportResult.SUCCESS:
            raise RuntimeError(result)

    return export
