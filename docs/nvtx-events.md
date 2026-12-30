<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Remote delivery NVTX events

See [profiling](profiling.md) for installation, detail levels and capture commands.

## Source transfers

`nixl.write.correlated` links a KVCR source lifecycle to NIXL through unsigned 64-bit `nixl_request_id` and `nixl_execution` fields, read once after posting and before release. In a Nsight SQLite export, join the request ID to native `NVTX_EVENTS.uint64Value` within the same source agent/process. SQLite can represent this value as signed: normalize it with exact integer `value % (2**64)`, never floating point. Execution is the getter's accepted-post ordinal (zero before an accepted post); native execution attributes are exporter-dependent and were not present in the Nsight 2025.3.2 capture. The IDs are not application request IDs. An older binding, disabled native tracing, or a getter error omits correlation without affecting KVCR ownership or outcomes.

Native creation/post spans and `nixl::xfer.complete`/`nixl::xfer.error` supply transfer detail. KVCR no longer emits `nixl.write`, `nixl.done_observed`, `nixl.write.error`, `nixl.write.submit`, `nixl.write.posted`, `nixl.write.rejected`, or `nixl.write.released`. Native spans time native calls, not Python descriptor preparation, the entire `submit_transfer` call, or a creation-to-release interval. NIXL 1.6.0 provides the [trace getter](https://github.com/ai-dynamo/nixl/pull/2526) for correlation. Creation, rejected/ambiguous submission, and progress failure causes remain on `source.write.completed`, including Python failures without a native error event. A later polling error preserves the original submission failure reason.

Native `nixl::releaseXferReq` records each release attempt and its `nixl.status`. KVCR emits `nixl.write.release_retry` at medium detail when release fails, including Python-side failures that may never reach NIXL. `source.write.completed` records the logical source result, which can fail after native completion due to an earlier error or cancellation.

`source.write` spans the progress-owned source operation through successful cleanup, including transfer-handle release. Native completion, timeout and a failed release attempt do not end it. Unresolved shutdown leaves it open with an unresolved mark. There is no separate KVCR transfer range or timestamp for when Python first observes native DONE.

Source ranges start and end on the progress thread. Before another thread can complete a range, its owner must finish starting it and then publish the trace/work. The helper synchronizes competing ends, not overlapping start/end.

`source.write.cancel_requested` and `source.write.shutdown_unresolved` preserve timeout/cancellation and unresolved ownership boundaries. Elapsed time does not prove DMA quiescence. `source.write.refused` identifies a stale route before posting. KVCR does not emit numeric native errors or infer them from exception text. Source completion also preserves deadline and stale-route causes detected while pinning is pending; a known deadline is retained if the route has also changed.

## Payloads and identities

Schema 5 adds `nixl_request_id` and `nixl_execution` for native correlation. It drops the unused session, native error and framework utilization placeholders. Use `schema_version` to identify the layout even when the trace has no correlation marker.

KVCR stores immutable lifecycle fields once in `request.context`. Compact events carry `(instance_hi, instance_lo, trace_id)`, status, reason and only the changing fields supplied by that transition. Reconstruct context before joining events. Pin context uses `source.pin.context`; waiter marks override its source operation/target handle because a physical pin can have several waiters. Framework `request_pin()` callback IDs are not inference request IDs; the independent local `pin_id` (equal to `trace_id`) distinguishes reused framework IDs. Across workers use `(target_agent_hi, target_agent_lo, target_incarnation_hi, target_incarnation_lo, op_handle)`; incarnation is taken from existing control metadata, without extending the wire protocol. Zero identity fields mean unavailable. Handles remain signed, including local fills. Transfer IDs are local to the source instance. Unknown counts/bytes are `-1`.

Attributes and arrays are reused per emitting thread, with separate storage for reentrant calls. NVTX consumes values synchronously; arrays are not shared between threads or reassigned through the attributes' payload setter.

At medium detail, `source_tier`/`destination_tier` describe memory ownership: 0 unknown, 1 framework, 2 KVCR-owned, 3 mixed. `source_memory`/`destination_memory` describe a verified registration: 0 unknown, 1 DRAM, 2 VRAM, 3 FILE. Ownership alone does not identify the physical memory tier; remote registration facts are left unknown when absent. Low skips descriptor scans and optional byte calculations; uncomputed byte counts remain `-1` and classification fields remain unknown.

Application-supplied request identities are known on caller/target events and use a stable 128-bit BLAKE2b digest of the complete UTF-8 string. Source request IDs remain unknown; join to target context using the agent/incarnation/operation tuple above. The digest remains available at low detail. At medium, `request.context` also carries `request_display_known=1` and a display prefix as an unsigned byte array, explicit byte length (up to 256), and a truncation flag. Decode exactly `length` bytes as UTF-8 when the display is known; a truncated prefix may end inside a character. Join by the digest, never by the display prefix. Empty strings and unavailable IDs are distinct via `request_known`. Request strings never become registered event names. Session, parent-session and framework DRAM utilization fields are omitted because the current bindings do not provide them; registered capacity, pin counts and local G2 occupancy are not utilization substitutes. Only worker agent/incarnation identities use a bounded cache; request identities are hashed directly to avoid request churn evicting those reusable entries.

## Target and caller

`hint.submitted`, `hint.used`, `hint.replaced`, `hint.rejected`, and `hint.discarded` describe the request-scoped hint. Each newly stored hint gets a new trace identity, including same-source replacements; a conflicting source submission marks the existing hint rejected with its old identity. Hint, caller and target trace identities are separate. The target's `request.context` identifies the consumed hint via `hint_trace_id` in the remote backend's tracer instance.

`op.deliver` covers the synchronous dispatch portion of the public call, after descriptor normalization and tracing setup. `op.dispatched` describes its local-G2, G3 and remote block counts. `target.queued` and `target.start_write.enqueued` distinguish local progress queueing from successful control-channel enqueueing; enqueueing is not acknowledgement by the source. `target.rejected` marks a delivery that never starts a pull, with reason hint unavailable, hint invalidated or remembered miss. `target.queued.rejected` closes an unaccepted target range when dependency setup or progress submission raises, before remote work can begin. `target.write_done.received` is the validated logical result observed by target progress. `target.main.consume` is a synchronous main-thread consumption scope. `op.completion_queued` waits for **all** branches of a mixed-tier operation; `op.completion_returned` records the completion batch returned by `poll_completed`. These boundaries expose delay between progress completion and caller polling.

`op.deliver.lifecycle` is an independent start/end range from dispatch through caller-visible completion return. Rejected dispatch and successful shutdown with an unreturned result also close it, with their distinct status marks. `target.remote` spans target queueing through a validated terminal result or confirmed quiescence. It normally starts on the main thread and ends on progress. It remains open during timeout/quarantine even if a failed caller result has already been returned. These process-local range IDs never replace payload `trace_id` or the existing cross-worker agent/incarnation/operation join.

`target.cancel_requested`, `target.quarantined`, `target.quiesced`, and `target.shutdown_unresolved` describe uncertainty and eventual proof of safe cleanup. A late success after cancellation cannot create a second successful caller completion. `op.shutdown_unreturned` records operations whose results were not returned before successful shutdown; it is not a DMA-state assertion.

Incidental remote local-fill events retain negative handles and `local_fill=1`; this is not full public-fetch fan-out instrumentation.

Additional status codes: 7 rejected, 8 reserved (ambiguous), 9 unresolved, 10 miss (the source or framework answered but held none of the blocks; nothing broke). The `reason` field is the lower-case name from `kvcr.types.Reason` as zero-padded ASCII bytes (24); decode it up to the first NUL. The names are also the `write_done` reasons and `kvcr_unserved_blocks` labels; a target accepts only these names from a peer. Partial and zero-block results carry the most common reason the source reported for its unserved blocks; a failed target result carries the source's reported failure reason when it is a known reason. Unknown remote/framework causes remain unknown rather than guessed.

Nonempty source, pin and target requests with zero completed blocks report MISS when the reason is a miss (not resident, remembered miss, or unknown) and FAILED otherwise, such as a pin failure or layout mismatch; positive incomplete results report PARTIAL. This is a diagnostic convention and does not change control notifications or transfer ownership.
