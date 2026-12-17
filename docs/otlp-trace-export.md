<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Trace export over OTLP: design and overhead

With `KVCR_TRACER_EXPORTER=otlp`, KVCR's tracer aggregates its annotations in process and pushes them as OpenTelemetry metrics over OTLP/gRPC, in place of NVTX. [Profiling](profiling.md#export-as-otlp-metrics) covers the metrics and the configuration. The aggregation is in `src/kvcr/_nvtx/metric_pipeline.py`; `otlp_export.py`, the only module that imports OpenTelemetry, builds and sends the OTLP message.

## Design

An emitting thread only adds numbers to memory it alone writes. A background thread does everything else once per export interval.

```mermaid
sequenceDiagram
  participant Code as KVCR code
  participant Pipeline as MetricPipeline
  participant Shard as Calling thread's shard
  participant Flush as kvcr-otlp thread
  participant Exp as OTel SDK metric exporter
  Code->>Pipeline: mark, push_range, pop_range, start_range or end_range with field values
  Pipeline->>Shard: add to counts, or to a span's count, sum, min and max
  loop every OTEL_METRIC_EXPORT_INTERVAL
    Flush->>Shard: swap in empty dictionaries
    Flush->>Flush: merge shards, build MetricsData
    Flush->>Exp: export
  end
```

- **Emitting thread.** `MetricPipeline`, one per process, takes the NVTX domain's place in the tracer, so the tracer calls stay the same and no NVTX payload is built. A mark adds 1 to the count for its name, status and reason, and adds its `*_blocks` and `*_bytes` fields above 0. A range keeps its start time; when it ends, its duration goes to the count, sum, minimum and maximum for its name. Context marks, trace IDs and identity fields are dropped.
- **No lock shared between emitting threads.** Each emitting thread writes to its own shard, and only the export thread also takes that shard's lock, once per interval. One lock shared by the emitting threads forms a lock convoy under the GIL: once two threads emit, each annotation costs a context switch (see [Overhead](#overhead)). In KVCR the caller's thread, such as vLLM's scheduler, and `kvcr-progress` both emit.
- **Export thread.** One daemon thread, `kvcr-otlp`, per process, shared by every KVCR instance in it. Each interval it swaps every shard's dictionaries for empty ones, merges them and passes the totals to `otlp_export`, which builds `MetricsData` and exports it with the SDK's OTLP gRPC exporter. Attribute strings, protobuf encoding, the network and retries stay on this thread.
- **Delta, no buckets.** Each export carries what was recorded since the previous export, and an idle interval sends nothing. Span points carry count, sum, minimum and maximum, so a backend shows the exact average, minimum and maximum per interval, but no percentiles. Datadog recommends delta: with cumulative histograms it knows an interval's minimum or maximum only when it is a new all-time extreme.
- **Failures and exit.** The SDK exporter retries until `OTEL_METRIC_EXPORT_TIMEOUT`. After that, the interval's data is dropped and a warning is logged once. Nothing exports at exit, so up to one interval is lost. A child process forked after the pipeline exists exports nothing; Dynamo and vLLM spawn processes instead.

## Overhead

Per call on `swx-proton01` (AMD EPYC 7343, Python 3.12, OpenTelemetry SDK 1.46.1, load average about 15), one thread:

| Configuration | A mark | A push/pop range |
| --- | --- | --- |
| `KVCR_NVTX_LEVEL=off` | 0.03 µs | 0.03 µs |
| NVTX payload, discarded | 1.06 µs | 0.73 µs |
| OTLP exporter | 1.13 µs | 0.93 µs |
| OpenTelemetry SDK instruments, for comparison | about 15 µs | about 5 µs |

- A local delivery makes 5 annotations, about 5 µs; a remote delivery about 26, under 30 µs. The count does not grow with the number of blocks.
- Two threads emitting back to back while the export thread runs: a median of 1.1 µs and a 99.9th percentile of 3 µs per annotation, and under 1 voluntary context switch per 1000 annotations, as with tracing off. With one lock shared by the two threads instead of shards: 5.4 µs, 43 µs and about 900 context switches per 1000 annotations; with 60 µs of other Python work between annotations, a median of 70 µs and 1300 context switches.
- Each export takes 2 to 3 ms of Python for 200 series, and 50 to 70 ms the first time, which imports the protobuf modules. Once per interval an emitting thread can wait one 5 ms GIL slice; this shows in the maximum latency, not in the percentiles.

### Threads and CPU

- The pipeline starts one Python thread, `kvcr-otlp`, per process. The SDK's gRPC channel adds 18 native threads (16 event-engine workers, a timer and a lifeguard) that sleep while idle.
- With a 1-second interval over gRPC to a local receiver, the export thread used 0% of a core with no annotations, 0.07% at 50 annotations per second and 0.10% at 500. The whole process, emitting included, used 0.30% and 0.43%, against 0.10% without the tracer.
- End to end, with Dynamo and vLLM on a GB300 node (Qwen3-0.6B, a 1-second interval, three seeds at concurrency 1, 4, 16 and 32), requests per second changed by −3.3% to +2.0% and median inter-token latency by −1.6% to +3.6% against `KVCR_NVTX_LEVEL=off`. That is within the run-to-run variation, a coefficient of variation of up to 5.7%.

To measure the overhead in a benchmark, repeat the run with `KVCR_NVTX_LEVEL=off` and compare.
