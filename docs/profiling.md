<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVTX remote-delivery tracing

Start here to enable and capture generic KVCR/NIXL tracing for framework pins, source writes, target processing, hints and caller completion. The example uses synthetic framework bindings. Use the [event reference](nvtx-events.md) for event/payload semantics and identity availability.

## Enable tracing

On Linux, install the optional Python bindings and structured-payload dependency:

```bash
uv sync --extra profiling
```

`KVCR_NVTX_LEVEL` is read when a KVCR remote-memory backend is constructed:

| Value | Behavior |
| --- | --- |
| `off` (default) | No optional NVTX backend loading, trace objects, or payload construction. |
| `low` | Essential identities, pin/transfer/target/caller lifetimes, hints, transitions and outcomes. |
| `medium` | Low plus descriptor byte/tier/memory diagnostics, bounded request display labels, waiter detachment and native release retries. |

Without the optional dependencies, tracing is a no-op. An explicit request for tracing with an unavailable backend warns once. An unsupported level warns once and disables tracing. There is no `high` level in this checkpoint.

Tracing is independent of KVCR telemetry and is not gated on profiler attachment. Consequently, low/medium payload construction also costs work outside a profiler. Use `off` as the baseline when measuring overhead. Annotation failures are kept out of KVCR's result and resource-ownership paths.

To aggregate the same annotations into metrics instead of NVTX, see [Export as OTLP metrics](#export-as-otlp-metrics).

## Capture an application run

Launch the application that already uses KVCR under Nsight Systems, replacing `python app.py` below with its normal command:

```bash
KVCR_NVTX_LEVEL=low nsys profile \
  --trace=nvtx,cuda --sample=none --cpuctxsw=none \
  --output=/tmp/kvcr-application python app.py
```

Set the level before constructing KVCR in each worker. Capture independently launched workers separately, using distinct report names. Open the `.nsys-rep` in Nsight Systems and follow the `KVCR` ranges using the [event reference](nvtx-events.md).

## Capture a real pin and transfer

The example starts two real KVCR/NIXL UCX agents in **one process**, with registered host memory and a small framework binding that completes pins after a configured delay. It checks transferred bytes and pin release. It requires Linux and NIXL; it does not run a model, Dynamo, vLLM, or a GPU transfer.

```bash
KVCR_NVTX_LEVEL=low nsys profile \
  --trace=nvtx,cuda --sample=none --cpuctxsw=none \
  --output=kvcr-pin-success \
  uv run --extra profiling python examples/nvtx_pin_capture.py \
    --blocks 2 --delay-ms 20

nsys export --type=sqlite --include-json=true \
  --output=kvcr-pin-success.sqlite kvcr-pin-success.nsys-rep
```

For controlled failed results and timeouts, use `--scenario failure` and `--scenario timeout` with distinct report names. Timeout deliberately delays the pin beyond the 10-second operation deadline. These are correctness examples, not throughput benchmarks. Keep the reports outside the source checkout.

Extended payloads require a collector/viewer with support for them. The initial probe used Python 3.12, `nvtx` 0.2.16, NumPy 2.5.3, and Nsight Systems 2025.3.2. Verify decoding in your environment before relying on a capture. The CUDA runtime package `nvidia-nvtx` does not supply the Python `nvtx` annotation API.

In the SQLite export, inspect `NVTX_EVENTS.jsonText` (enabled by `--include-json`) and join its `textId` to `StringIds.id` for the event name. For example:

```sql
SELECT e.start, e.end, s.value AS event, e.jsonText
FROM NVTX_EVENTS AS e JOIN StringIds AS s ON s.id = e.textId
WHERE s.value LIKE 'source.pin.%'
ORDER BY e.start;
```

## Export as OTLP metrics

With `KVCR_TRACER_EXPORTER=otlp`, KVCR aggregates the annotations in process and pushes them as OpenTelemetry metrics in place of NVTX; no profiler and no `nvtx` package are involved. [Trace export over OTLP](otlp-trace-export.md) covers the design and the overhead. Install the exporter with the `otlp` extra:

```bash
uv sync --extra otlp
```

| `KVCR_NVTX_LEVEL` | `KVCR_TRACER_EXPORTER` | What KVCR sends |
| --- | --- | --- |
| `off` | any | Nothing. |
| `low` or `medium` | unset, or anything but `otlp` | NVTX annotations, seen only by a profiler such as Nsight Systems. |
| `low` or `medium` | `otlp` | `kvcr.trace.*` metrics, pushed every export interval. No NVTX. |

The level selects the same events for NVTX and the OTLP exporter.

### Metrics

| Metric | Type | Attributes |
| --- | --- | --- |
| `kvcr.trace.events` (`{event}`) | Monotonic sum | `event`, `status`, `reason` |
| `kvcr.trace.blocks` (`{block}`) | Monotonic sum | `event`, `field` |
| `kvcr.trace.bytes` (`By`) | Monotonic sum | `event`, `field` |
| `kvcr.trace.span.duration` (`s`) | Histogram without buckets | `span` |

Each mark adds 1 to `kvcr.trace.events`, using the names in the [event reference](nvtx-events.md). Its `*_blocks` and `*_bytes` fields above 0 add to `kvcr.trace.blocks` and `kvcr.trace.bytes`, with `field` set to the name without the suffix: `completed_blocks` adds to `field=completed`. Byte counts are known only at `medium`, so at `low` `kvcr.trace.bytes` stays empty. Each range, push/pop or start/end, adds its duration to `kvcr.trace.span.duration` by name, which carries the interval's count, sum, minimum and maximum, but no percentiles.

All values are per export interval (delta). Context marks, trace IDs and identity fields are not exported, so nothing identifies a request, peer or operation; for one request's history, record with NVTX instead.

### Configuration

KVCR reads only the standard `OTEL_*` variables, the same ones as Dynamo, and always exports over gRPC.

| Variable | Default | Use |
| --- | --- | --- |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4317` | Collector or agent to export to. |
| `OTEL_METRIC_EXPORT_INTERVAL` | 60000 ms | Time between exports. |
| `OTEL_METRIC_EXPORT_TIMEOUT` | 30000 ms | Deadline for one export, retries included. |
| `OTEL_SERVICE_NAME` | `unknown_service:python` | The resource's `service.name`. |
| `OTEL_RESOURCE_ATTRIBUTES` | none | Static tags, such as a run ID. |

- An interval or timeout that is not a positive integer leaves tracing off with a warning.
- The SDK also reads the headers, compression and TLS variables. `OTEL_METRICS_EXPORTER`, the protocol variables, `OTEL_EXPORTER_OTLP_TIMEOUT`, `OTEL_EXPORTER_OTLP_METRICS_TIMEOUT` and `OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE` do not apply.
- In a Dynamo worker these variables are shared with Dynamo's export, so the interval and the tags apply to both.
- Nothing exports at exit, so up to one interval is lost: with the 60-second default, that can be the last minute of a run.

### Benchmark recipe

```bash
KVCR_NVTX_LEVEL=low KVCR_TRACER_EXPORTER=otlp \
OTEL_METRICS_EXPORTER=otlp \
OTEL_EXPORTER_OTLP_ENDPOINT=http://<collector>:4317 \
OTEL_SERVICE_NAME=kvcr-worker \
OTEL_METRIC_EXPORT_INTERVAL=1000 OTEL_METRIC_EXPORT_TIMEOUT=3000 \
OTEL_RESOURCE_ATTRIBUTES="deployment.environment.name=dev,benchmark.run=<run-id>,kvcr.mode=inproc" \
python3 -m dynamo.vllm ...
```

- `OTEL_METRICS_EXPORTER=otlp` turns on Dynamo's export of `dynamo_*` and `vllm:*` too; KVCR exports without it. The 1-second interval then also applies to Dynamo's export.
- With the KVCR Guard, set the same variables on the `kvcr-service` container, with `OTEL_SERVICE_NAME=kvcr-guard` and `kvcr.mode=guard`. Its stream stays empty until the Guard is promoted.
- Repeat the run with `KVCR_NVTX_LEVEL=off` for the overhead baseline.

## Interpretation

All annotations use the `KVCR` domain: pin events use `framework_pin`, and lifecycle events use `remote_deliver`. Event names are bounded static strings. IDs and counts are payloads, never registered names.

| Event | Meaning |
| --- | --- |
| `source.pin.framework` | Same-thread push/pop around the framework's `request_pin` callback, including exceptions. |
| `source.pin.wait` | Start/end range from before the callback until KVCR observes the result or stops waiting. Shared waiters use one range. |
| `source.pin.context` | One identity mapping with the accepted framework request ID, or an unknown ID on callback failure. |
| `source.pin.registered` | A new physical request was accepted into KVCR's pending-pin state. |
| `source.pin.waiter` | Association between that pin and one source operation/target operation handle. Waiters per registered pin is the number of logical requests served by one physical pin. |
| `source.pin.reused` | A source write found all its blocks already pinned and asked the framework for no new pin; `completed_blocks` is the block count. The cold case is `source.pin.registered`. Every detail level. |
| `source.pin.completed` | KVCR observed a usable/failed result, deadline, cancellation, or shutdown. Exactly one terminal observation per pin trace. |
| `source.pin.detached` | One source operation stopped waiting; other waiters may remain. Medium detail only. |
| `source.pin.release` | Start/end range around one call to the framework's `release_pin` callback. `source.pin.release.completed` marks success with the pin's blocks, or failure when the framework refused or raised; a refused release is retried and timed again. Every detail level. |
| `setup.register_memory` | Start/end range over NIXL registration of KVCR's memory regions at startup. `setup.register_memory.completed` carries the registered bytes. Every detail level. |
| `peer.connect`, `peer.connect.reused` | Start/end range over loading a peer's NIXL metadata and preparing its regions, with `peer.connect.completed` marking success or failure. `peer.connect.reused` counts each peer lookup that found it already connected; one transfer can look up its peer more than once. Every detail level. |
| `source.memory.<kind>`, `target.memory.<kind>` | The source or target completion repeated under its verified memory kind (`dram`, `vram`, `file`). Medium detail only; see the [event reference](nvtx-events.md). |
| `source.kind.managed`, `source.kind.framework` | A successful source write split by who owns the memory it read, KVCR-managed DRAM or a framework pin, with that owner's blocks and bytes. Medium detail only; see the [event reference](nvtx-events.md). |
| `source.peer.<agent>`, `worker.identity.<agent>` | A source write repeated under the target worker's agent name, and one mark per worker naming its own agent, to map agent names to pods. Agent names change each time a worker starts. Medium detail only; see the [event reference](nvtx-events.md). |
| `<completion or range>.<locality>.<size>` | A transfer's completion and range repeated under its locality (`same-host`, `cross-node`) and requested-block bucket (`1` to `128+`), such as `target.remote.cross-node.8-31`. Medium detail only; see the [event reference](nvtx-events.md). |
| `dram.evict`, `dram.alloc.waiting`, `dram.alloc.failed` | KVCR DRAM allocation outcomes other than free slots: blocks evicted to make room (with blocks and bytes), a block queued until a pending eviction completes, or a block not stored because nothing could be evicted. Every detail level; see the [event reference](nvtx-events.md#kvcr-dram-capacity). |
| `op.deposit.skipped.resident`, `op.deposit.skipped.inflight` | Deposit blocks that needed no copy: already complete in KVCR DRAM, or completed by another deposit's copy that was still in flight. Blocks and bytes, once per kind each time a deposit starts blocks. Every detail level; see the [event reference](nvtx-events.md#kvcr-dram-capacity). |
| `op.completion_wait`, `op.deposit.completion_wait`, `op.fetch.completion_wait` | Start/end range from `completion_queued` to `completion_returned`: how long a finished operation waits for the caller to collect it with `poll_completed`. Every detail level. |
| `op.deliver.lifecycle.<route>`, `local.copy.fill`, `local.copy.deliver` | A deliver's lifecycle repeated by where its blocks went (`local`, `remote`, `g3`, `mixed`), and each local copy repeated by direction, with `.completed` marks carrying bytes. Every detail level, so local delivery latency and fill or deliver GB/s split by name. |
| `local.copy.<direction>.<kind>` | A local copy repeated again under the verified memory kind of its framework side (`dram`, `vram`, `file`): the source of a fill, the destination of a deliver. Same payload and `.completed` mark. Medium detail only, and only when the kind is known, so GPU and host-memory copies split by name. |

The wait range includes the callback and observed asynchronous wait, including delay until KVCR polls the framework. It is not the framework's internal execution time. A cancellation marker reports KVCR's decision; it does not establish native transfer quiescence or permission to reuse a buffer. Late results are still discarded/released by the existing lifecycle and do not emit a second completion.

Pin events use the [schema 4 context join](nvtx-events.md#payloads-and-identities); `pin_id` equals the independent `trace_id`. Context can follow the callback's range start, so collect context before reconstructing events.

| Field | Interpretation |
| --- | --- |
| `instance_hi`, `instance_lo` | Two uint64 halves of a UUID assigned to this KVCR tracer instance. |
| `pin_id` | Independent uint64 sequence within that instance; distinguishes framework request-ID reuse. |
| `pin_request_known`, `pin_request_id` | Context records the accepted signed int64 request ID and availability flag. The flag is zero if no ID was returned or its integer is outside int64. Zero is a valid request ID when known. |
| `source_op_id`, `op_handle` | Signed int64 source and target operation handles. Zero denotes unavailable context in direct helper calls. The source path carries these even if the pin callback fails before registration. |
| `requested_blocks`, `completed_blocks` | Requested count and count of non-missing entries in an accepted result. `-1` means the completed count is unavailable. |
| `status` | Bounded code below. |
| `reason` | Reason name as zero-padded ASCII bytes (24), e.g. `pin_failed`; `none` on success, `unknown` when no cause is known. |
| `fw_dram_utilization_known` | Always zero in this checkpoint: no framework utilization source is exposed by the current bindings. |

Join pins by `(instance_hi, instance_lo, pin_id)`, not framework request ID alone. Handles are not globally unique across targets; no request, session or parent identity is inferred from them.

Status codes: `1=pending`, `2=success`, `3=partial`, `4=failed`, `5=timeout`, `6=cancelled`, `10=miss`. For a nonempty request, a pin or source that answered with zero usable blocks is a miss when the reason is a miss (not resident or unknown) and failed when it is the framework's or source's fault (pin failed, layout mismatch); a positive subset is partial. An empty request with zero completed blocks remains success. The reason carries the most common reason the source reported for missing blocks (`not_resident`, `pin_failed`, `layout_mismatch`), or `unknown` when none was reported.

Reasons include `unknown`, `none`, `callback_error`, `duplicate_request`, `invalid_result`, `deadline`, `cancelled`, `shutdown` and `no_waiters`; the full list is `kvcr.types.Reason`. A framework result of `None` gives no failure cause: it is **not** evidence of cache pressure. Callback errors identify the stage, not an underlying diagnosis. Exception strings are not recorded.

The pin hooks can also be encountered by remote fetch. They do not provide full fetch fan-out correlation. No production-overhead acceptance threshold has been established by this example.

References: [NVTX Python best practices](https://nvidia.github.io/NVTX/python/best_practices.html) and [extended payload examples](https://nvidia.github.io/NVTX/python/annotation_attributes.html).
