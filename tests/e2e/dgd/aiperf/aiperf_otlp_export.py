# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Send one AIPerf run's results to an OpenTelemetry collector over OTLP/gRPC.

Each metric in ARTIFACT_DIR/profile_export_aiperf.json becomes the gauge
aiperf.<name>, once per statistic, with a stat attribute (avg, min, max, std,
p50, p90, p95, p99). The values are AIPerf's own, in its units, over its
measured window, so the backend holds the numbers AIPerf reports. Every point
carries benchmark.run and benchmark.case. Each value also goes out as
aiperf.result, with aiperf.metric set to the name and aiperf.unit to the unit
(% as pct), so one query can select metrics by attribute.

The OpenTelemetry SDK reads the collector address and the resource from the
standard OTEL_* variables, which the Job manifest sets; without
OTEL_EXPORTER_OTLP_METRICS_ENDPOINT nothing is sent. A failed export is tried
again on a new connection, up to ATTEMPTS times. runner.sh embeds this
script through Jinja and runs it in the AIPerf Job, in a venv with
opentelemetry-sdk and opentelemetry-exporter-otlp-proto-grpc. Because Jinja
renders the file, it must not contain Jinja delimiters. --dry-run prints the
points instead and needs only the standard library.

    python aiperf_otlp_export.py ARTIFACT_DIR --run RUN --case CASE
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

ENDPOINT = "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT"
STATS = ("avg", "min", "max", "std", "p50", "p90", "p95", "p99")
ATTEMPTS = 4


def metrics(export):
    for name, entry in export.items():
        is_metric = isinstance(entry, dict) and "unit" in entry
        if not is_metric or name.startswith("http_req_"):
            continue
        for stat in STATS:
            value = entry.get(stat)
            if isinstance(value, (int, float)):
                yield name, entry["unit"], value, stat
    # AIPerf leaves error_request_count out when no request failed.
    if "error_request_count" not in export:
        yield "error_request_count", "requests", 0, "avg"


def points(export, common):
    for name, unit, value, stat in metrics(export):
        if math.isfinite(value):
            attributes = {**common, "stat": stat}
            yield f"aiperf.{name}", unit, value, attributes
            row = {
                **attributes,
                "aiperf.metric": name,
                "aiperf.unit": unit.replace("%", "pct"),
            }
            yield "aiperf.result", "", value, row


def send(all_points):
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
        OTLPMetricExporter,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import (
        InMemoryMetricReader,
        MetricExportResult,
    )

    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader]).get_meter("kvcr.aiperf")
    gauges = {}
    for name, unit, value, attributes in all_points:
        if name not in gauges:
            gauges[name] = meter.create_gauge(name, unit=unit)
        gauges[name].set(value, attributes)
    data = reader.get_metrics_data()
    for attempt in range(1, ATTEMPTS + 1):
        # The exporter's own retries reuse its connection, which a Service routes to
        # one collector pod; a new exporter opens a new connection.
        exporter = OTLPMetricExporter()
        try:
            if exporter.export(data) is MetricExportResult.SUCCESS:
                return True
        finally:
            exporter.shutdown()
        print(f"OTLP export attempt {attempt} of {ATTEMPTS} failed", file=sys.stderr)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--run", required=True, help="benchmark.run attribute")
    parser.add_argument("--case", required=True, help="benchmark.case, e.g. n01-native")
    parser.add_argument("--dry-run", action="store_true", help="print, send nothing")
    args = parser.parse_args()

    summary = args.artifact_dir / "profile_export_aiperf.json"
    export = json.loads(summary.read_text())
    common = {"benchmark.run": args.run, "benchmark.case": args.case}
    out = list(points(export, common))
    if args.dry_run:
        for name, _, value, attributes in out:
            print(name, repr(value), json.dumps(attributes))
        return

    endpoint = os.environ.get(ENDPOINT)
    if not endpoint:
        raise SystemExit(f"{ENDPOINT} is not set, so no AIPerf results were sent")
    if not send(out):
        raise SystemExit(f"Sending {len(out)} AIPerf values to {endpoint} failed")
    print(
        f"sent {len(out)} AIPerf values to {endpoint}: {json.dumps(common)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
