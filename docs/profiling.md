<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NVTX remote-delivery tracing

Start here to enable and capture KVCR/NIXL tracing for framework pins, source writes, target processing, hints and caller completion. The framework recipes below reuse the vLLM and SGLang quick starts; the standalone pin example uses synthetic framework bindings. Use the [event reference](nvtx-events.md) for event/payload semantics and identity availability.

## Enable tracing

On Linux, install the optional Python bindings and structured-payload dependency:

```bash
uv sync --extra profiling
```

`KVCR_NVTX_LEVEL` is read when a KVCR remote-memory backend is constructed:

| Value | Behavior |
| --- | --- |
| `off` (default) | No optional NVTX backend loading, trace objects, payload construction, or NIXL trace-info queries. |
| `low` | Essential identities, pin/source/target/caller lifetimes, transfer correlation, hints and outcomes. |
| `medium` | Low plus descriptor byte/tier/memory diagnostics, bounded request display labels, waiter detachment and native release retries. |

Without the optional dependencies, tracing is a no-op. An explicit request for tracing with an unavailable backend warns once. An unsupported level warns once and disables tracing. There is no `high` level in this checkpoint.

Tracing is independent of KVCR telemetry and is not gated on profiler attachment. Consequently, low/medium payload construction also costs work outside a profiler. Use `off` as the baseline when measuring overhead. Annotation failures are kept out of KVCR's result and resource-ownership paths.

With the NIXL 1.6.0 Linux wheel, add `NIXL_TRACE_BACKENDS=nvtx NIXL_TRACE_SAMPLE_RATIO=1` to the capture command for native transport events and `nixl.write.correlated`. These controls are independent of `KVCR_NVTX_LEVEL`. For source builds, include [#2526](https://github.com/ai-dynamo/nixl/pull/2526), build with `-Dwith_trace=true -Dtrace_backends=nvtx`, and set `NIXL_PLUGIN_DIR` if needed to locate the installed plugins. With NIXL 1.5.x, KVCR still records operation lifetimes and outcomes without native correlation.

Native events supply creation/post and completion/error detail; KVCR retains source/target/caller lifetimes, failure causes, correlation and medium-detail release retries. There is no separate KVCR `nixl.write` range or DONE/error/successful-release marker. Without native tracing, transfer detail is reduced; operation lifetimes, outcomes and safe cleanup remain. See the [event reference](nvtx-events.md) for release ownership and native tracing boundaries.

## Capture an application run

Launch the application that already uses KVCR under Nsight Systems, replacing `python app.py` below with its normal command:

```bash
KVCR_NVTX_LEVEL=low nsys profile \
  --trace=nvtx,cuda --sample=none --cpuctxsw=none \
  --output=/tmp/kvcr-application python app.py
```

Set the level before constructing KVCR in each worker. Capture independently launched workers separately, using distinct report names. Open the `.nsys-rep` in Nsight Systems and follow the `KVCR` ranges using the [event reference](nvtx-events.md).

## Capture vLLM and SGLang workers

Use the pinned images, model, router, transfer configuration and verification requests from the [vLLM quick start](quick-start-vllm.md) or the [SGLang HiCache quick start](quick-start-sglang.md). These recipes require two GPUs. Profiling the frontend or state agent alone does not capture the KVCR worker processes.

Before the quick start's container launch, prepare these optional mounts in the **host terminal** (adjust `NSYS_ROOT` to your installation):

```bash
export NSYS_ROOT=/opt/nvidia/nsight-systems/2025.3.2
export KVCR_HOST_CAPTURE_DIR="$(mktemp -d /tmp/kvcr-framework-capture.XXXXXX)"
KVCR_PROFILE_MOUNTS=(--volume "$NSYS_ROOT:/opt/kvcr-nsys:ro"
  --volume "$KVCR_HOST_CAPTURE_DIR:/traces")
```

The quick-start `docker run` command expands this array. The host directory is private by default. Grant the container’s serving user write access to it if the UIDs differ, then check `test -w /traces` as that user. In each **worker terminal**, add the mounted CLI to `PATH`, then verify the dependencies. If `nvtx` is absent, run the installation as the container's root user, then return to its normal serving user:

```bash
export PATH=/opt/kvcr-nsys/bin:$PATH
python3 -m pip install 'nvtx>=0.2.16,<0.3'
python3 -c 'import nvtx, numpy; from importlib.metadata import version; print("nvtx", version("nvtx"), "numpy", numpy.__version__)'
nsys --version
```

In the **worker terminal**, before running the quick start's worker block, set a fresh report path. Set `REPORT_NAME=vllm-ranks` for the two-rank vLLM launch. For SGLang, run this in both worker terminals with `REPORT_NAME=sglang-source` and `REPORT_NAME=sglang-target` respectively:

```bash
export REPORT_NAME=vllm-ranks
export KVCR_NVTX_LEVEL=low
KVCR_PROFILE=(nsys profile --trace=nvtx,cuda --sample=none --cpuctxsw=none
  --start-later=true --session-new="$REPORT_NAME" --kill=none
  --output="/traces/$REPORT_NAME")
```

The quick-start launch expands this Bash array immediately before `python3`. Leave it unset or use `KVCR_PROFILE=()` for an ordinary launch. Confirm vLLM's engine ranks or SGLang's scheduler children appear in the report: those processes own the KVCR instances.

After readiness, warm up each worker with a different unrelated prefix so warm-up does not prefetch from its peer. Then start collection from another terminal in the same container:

```bash
export PATH=/opt/kvcr-nsys/bin:$PATH
export REPORT_NAME=vllm-ranks
nsys start --session="$REPORT_NAME"
# For SGLang, start both sessions instead:
# nsys start --session=sglang-source
# nsys start --session=sglang-target
```

Run the quick start's forced-destination request pair with a fresh shared prefix on every attempt. Retry HiCache in a fresh container so the cumulative telemetry excludes earlier transfers. Save both workers' logs and responses. A cache hit alone can come from a warm destination.

- For vLLM, match the source-write and destination-read block and byte totals. Require only successful remote deliveries.
- For [SGLang HiCache](quick-start-sglang.md#hicache), check identical output token IDs, 1,984 prefetched tokens on worker 1 and 31 blocks written and received with no failures. These checks establish peer reuse without proving byte-for-byte equality.

After the transfer's telemetry interval drains, stop each named capture and export it with the same Nsight version. Set `REPORT_NAME` to the corresponding session name in this terminal. `--kill=none` leaves workers running; stop only this run's processes/container after collecting evidence.

```bash
nsys stop --session="$REPORT_NAME"
nsys export --type=sqlite --include-json=true \
  --output="/traces/$REPORT_NAME.sqlite" \
  "/traces/$REPORT_NAME.nsys-rep"
```

Inspect the following lanes using the [event identities](nvtx-events.md#payloads-and-identities), rather than proximity on the timeline:

- Source: `source.write` and `source.write.completed`. Both pinned quick-start images use NIXL 1.5.x, so the native transfer correlation marker `nixl.write.correlated` is absent. See [source transfers](nvtx-events.md#source-transfers) for transfer-level events.
- Target: `hint.submitted`/`hint.used`, `target.queued`, `target.start_write.enqueued`, `target.write_done.received`, and `target.main.consume`.
- Caller: `op.deliver.lifecycle`, `op.completion_queued`, and `op.completion_returned`.
- Framework pins, when the source uses framework-owned memory: `source.pin.framework`, `source.pin.wait`, and `source.pin.completed`. HiCache's KVCR-owned source pool need not emit framework-pin events.

Check the report's collector diagnostics as well as the expected events. Missing-event or CUDA collection warnings limit trace coverage even when the tested KVCR operations close successfully; preserve the warnings and do not describe that capture as lossless.

Join local events by `(instance_hi, instance_lo, trace_id)`, and cross-worker operations by the target agent/incarnation plus signed `op_handle`. Low-detail byte counts may be unknown; use the quick-start telemetry checks above. These spans describe KVCR's observation boundaries. They do not time router lookup, internal framework scheduling or the complete model request. Missing inference identities or framework hand-back spans are evidence gaps to record, not identities to infer from operation handles.

### Short tracing-off/low comparison

Start a fresh container for each case, using the same image, model, memory settings, request sizes and verification checks. This also resets SGLang's multiprocess metrics and discovery state. Set `KVCR_PROFILE=()` in both cases and alternate `KVCR_NVTX_LEVEL=off` and `low`. Warm up each worker with a different unrelated prefix, then use a fresh shared prefix for the measured source/target pair. Record elapsed times and matching transfer results; keep startup/JIT time separate. This short annotation-cost comparison is a functional check, not a production-overhead result. Nsight collection adds separate overhead.

Save the KVCR revision, image ID, GPU layout and launch commands alongside the reports.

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

## Interpretation

All annotations use the `KVCR` domain: pin events use `framework_pin`, and lifecycle events use `remote_deliver`. Event names are bounded static strings. IDs and counts are payloads, never registered names.

| Event | Meaning |
| --- | --- |
| `source.pin.framework` | Same-thread push/pop around the framework's `request_pin` callback, including exceptions. |
| `source.pin.wait` | Start/end range from before the callback until KVCR observes the result or stops waiting. Shared waiters use one range. |
| `source.pin.context` | One identity mapping with the accepted framework request ID, or an unknown ID on callback failure. |
| `source.pin.registered` | A new physical request was accepted into KVCR's pending-pin state. |
| `source.pin.waiter` | Association between that pin and one source operation/target operation handle. |
| `source.pin.completed` | KVCR observed a usable/failed result, deadline, cancellation, or shutdown. Exactly one terminal observation per pin trace. |
| `source.pin.detached` | One source operation stopped waiting; other waiters may remain. Medium detail only. |

The wait range includes the callback and observed asynchronous wait, including delay until KVCR polls the framework. It is not the framework's internal execution time. A cancellation marker reports KVCR's decision; it does not establish native transfer quiescence or permission to reuse a buffer. Late results are still discarded/released by the existing lifecycle and do not emit a second completion.

Pin events use the [schema 5 context join](nvtx-events.md#payloads-and-identities); `pin_id` equals the independent `trace_id`. Context can follow the callback's range start, so collect context before reconstructing events.

| Field | Interpretation |
| --- | --- |
| `instance_hi`, `instance_lo` | Two uint64 halves of a UUID assigned to this KVCR tracer instance. |
| `pin_id` | Independent uint64 sequence within that instance; distinguishes framework request-ID reuse. |
| `pin_request_known`, `pin_request_id` | Context records the accepted signed int64 request ID and availability flag. The flag is zero if no ID was returned or its integer is outside int64. Zero is a valid request ID when known. |
| `source_op_id`, `op_handle` | Signed int64 source and target operation handles. Zero denotes unavailable context in direct helper calls. The source path carries these even if the pin callback fails before registration. |
| `requested_blocks`, `completed_blocks` | Requested count and count of non-missing entries in an accepted result. `-1` means the completed count is unavailable. |
| `status` | Bounded code below. |
| `reason` | Reason name as zero-padded ASCII bytes (24), e.g. `pin_failed`; `none` on success, `unknown` when no cause is known. |

Join pins by `(instance_hi, instance_lo, pin_id)`, not framework request ID alone. Handles are not globally unique across targets; no request, session or parent identity is inferred from them.

Status codes: `1=pending`, `2=success`, `3=partial`, `4=failed`, `5=timeout`, `6=cancelled`, `10=miss`. For a nonempty request, a pin or source that answered with zero usable blocks is a miss when the reason is a miss (not resident or unknown) and failed when it is the framework's or source's fault (pin failed, layout mismatch); a positive subset is partial. An empty request with zero completed blocks remains success. The reason carries the most common reason the source reported for missing blocks (`not_resident`, `pin_failed`, `layout_mismatch`), or `unknown` when none was reported.

Reasons include `unknown`, `none`, `callback_error`, `duplicate_request`, `invalid_result`, `deadline`, `cancelled`, `shutdown` and `no_waiters`; the full list is `kvcr.types.Reason`. A framework result of `None` gives no failure cause: it is **not** evidence of cache pressure. Callback errors identify the stage, not an underlying diagnosis. Exception strings are not recorded.

The pin hooks can also be encountered by remote fetch. They do not provide full fetch fan-out correlation. No production-overhead acceptance threshold has been established by this example.

References: [NVTX Python best practices](https://nvidia.github.io/NVTX/python/best_practices.html) and [extended payload examples](https://nvidia.github.io/NVTX/python/annotation_attributes.html).
