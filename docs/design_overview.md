# KV Cache Runner (KVCR): Design and API

Inference engines manage KV caches across GPU memory, host DRAM, local SSD, and remote object storage, both within a single node and across large clusters. Current approaches suffer from one of two failure modes: tight GPU coupling, where external entities manage GPU-side KV blocks and compete for kernel launch bandwidth, requiring continuous synchronization with the engine; or naive simplicity, where eviction happens reactively under peak memory pressure with no admission filtering and no cross-node coordination. Neither scales cleanly. In multi-node disaggregated serving, the problem compounds: prefix caches are distributed, routing decisions affect hit rates, and coordination without a clear authority creates either duplicated state or missed reuse.

**KV Cache Runner (KVCR)** uses capabilities already present in the KV router to simplify the cache-management boundary. The router tracks cache placement for routing, can incorporate harness-level context such as relationships among sub-agent requests, and passes relevant hints to KVCR. KVCR can therefore focus on local cache policy, residency, and data movement without duplicating the router's global view.

**Contents**

- [Goals and Design Principles](#goals-and-design-principles)
- [Architecture](#architecture)
- [Framework-KVCR API](#framework-kvcr-api)
- [Router-KVCR API](#router-kvcr-api)
- [Policy API](#policy-api)
- [Telemetry API](#telemetry-api)

---

## Goals and Design Principles

### Non-Intrusiveness

**Goal:** The KVCR must not put blocking work on the engine's hot path or interfere with memory the framework uses for execution. Cache data that the framework depends on must retain a local, fast-access guarantee, whether the framework holds the bytes directly or delegates that guarantee to the cache layer. Framework-facing calls either read local metadata, enqueue work, or complete asynchronously, while internal caching remains transparent to the engine.

**Resulting principle - The framework owns and orchestrates GPU memory; it delegates transfer execution to purpose-built tools.**

Adding GPU management to the KVCR introduces coordination on the hot path, shared GPU state between two entities, and the need to continuously synchronize scheduling context. The framework already has all the context needed: scheduling state, active requests, decode step count. Any external entity would need to be told this continuously.

The framework's orchestration role extends across both caching and disaggregated serving. For prefill/decode (P/D) transfers, it delegates the physical DMA to NIXL. For KV caching, it delegates host-side movement and cross-node transfers to the KVCR - providing GPU pointers when needed so the KVCR can execute GPU<->host DMA via NIXL on its behalf. Framework-owned memory movement and GPU scheduling remain framework decisions; the KVCR decides KVCR-owned tier movement in response to framework calls, router hints, and policy. GPU-bound bandwidth is not exclusively local: in disaggregated serving, remote writes into GPU memory are already in the picture. The invariant that matters is GPU memory ownership and scheduling, not who physically issues the DMA.

### Scalability and Locality

**Goal:** Only the KV router's global inventory should scale with the cluster. It receives partial, eventually-consistent information from each KVCR - enough to make good decisions without requiring a complete, strongly consistent global view. A KVCR's role and behavior are the same on a single node and in a thousand-node cluster; adding a node adds its inventory to the router without changing existing KVCR instances.

**Resulting principle - Separating cross-node coordination as a global inventory where KVCR instances have no peer block inventory; same-node and cross-node reuse use the same source model.**

Each KVCR manages only its own local DRAM and SSD and has no knowledge of peer block inventories. The KV router holds the cross-node mapping - kept as minimal as possible, keyed by `BlockKey` and optional prefix-path metadata - and provides request-scoped source hints. KVCR instances execute transfers directly via NIXL.

This design uses the same router-directed source model for same-node and cross-node reuse. A shared node-level pool would add another ownership, coherence, isolation, and recovery boundary. Instead, the router identifies the source and NIXL selects the appropriate transport - for example, directly from one process's host memory into another process's GPU. Colocation changes the transport, not the ownership or coordination model.

### Extensibility and Adoptability

**Goals:** Frameworks can plug in caching policies through the standard control-plane interface without knowing or modifying the underlying data-movement mechanism. Framework hints bridge the gap between scheduling context known to the engine and storage policy owned by the KVCR.

Frameworks can adopt the KVCR incrementally, with each integration level delivering independent value. A framework can use the KVCR to offload cache data into KVCR-owned DRAM or storage, or pair it with a KV router to share framework-owned memory and KVCR-managed data across instances. These capabilities can be combined without replacing the framework's routing or scheduling layers.

**Resulting principle - Separation of Control and Data Plane: Mechanism is stable, policy is pluggable.**

All host-side data movement - slot management, SSD writes, object-store operations, cross-node transfers - is the KVCR's data plane and does not change across deployments. The policy governing admission, eviction, placement, and hint-guided staging is the control plane and is fully replaceable.

### Resilience

**Goal:** The normal KVCR remains in the inference-engine process for efficiency. Deployments may optionally preserve KVCR-owned memory across an engine or GPU failure; framework-owned GPU and host memory remain outside this guarantee.

**Resulting principle - KVCR-owned memory can outlive the in-process KVCR without moving the normal path out of process.**

KVCR-Guard provides this resilience by owning the memory and hosting a backup KVCR without changing the normal cache-management interface. The active KVCR maps the pool directly. After fencing a failed owner, the backup can take ownership and serve committed KV data. A restarted in-process KVCR attaches, recovers the full committed state, and takes ownership back through a fenced handoff.

---

## Architecture

### Component Roles

Figure 1 summarizes the component boundaries.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/kv-architecture-detailed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="figures/kv-architecture-detailed-light.svg">
  <img src="figures/kv-architecture-detailed-light.svg" alt="KV Cache Runner Design Diagram">
</picture>

**Framework / Engine**
- Sole owner of GPU memory: all block allocation, eviction decisions, scheduling
- Decides which blocks enter or leave framework-owned memory and when; performs transfers directly or delegates to the KVCR for caching and cross-node serving
- During framework initialization, supplies runtime-provided configuration, including the NIXL listen port that peers reach this KVCR's control endpoint on, and the model and KV-layout information required by KVCR.
- Exposes framework-owned GPU and host memory to the KVCR through descriptors and an optional pinning interface; the KVCR registers exposed memory with its NIXL agent
- Reports framework-owned memory to the router

**KV Router**
- Maintains eventually-consistent global `BlockKey` inventory from all engine and KVCR instances, with tier labels
- Makes cache-aware routing decisions based on KV overlap score and node load
- Sends hints to destination KVCR instances - for cross-node retrieval with a source node and peer control endpoint, or optionally for same-node local-disk or shared-storage retrieval

**KVCR**
- Main runtime component linked directly into the engine as an in-process library
- Manages KVCR-owned DRAM (`LOCAL_G2`) and local-disk (`G3`) residency, plus configured shared storage (`G4`): a file root, an S3-compatible object store, or a DOCA MEMOS device
- Treats shared storage as unmanaged. It writes blocks there, checks their presence, and reads them back, but does not own, reclaim, or evict them; a published block stays until its owner removes it
- Reports KVCR-tier inventory to the router
- Executes data movement through NIXL, which provides a common abstraction across tiers for both local and remote transfers
- Enforces a user-supplied or built-in policy: admission, eviction, tier placement, and hint-guided staging
- Responds to framework queries about block availability
- Avoids blocking the engine's hot path

**Optional KVCR-Guard**
- Owns the KVCR-owned DRAM allocation when engine-failure resilience is enabled
- Exposes one socket endpoint through which the active KVCR attaches and recovers the full committed state
- Makes the pool available for direct access after attachment, so normal cache operations do not require an IPC round trip
- Hosts a backup KVCR with its own NIXL agent; after fencing the failed active owner, the backup may serve already committed KVCR-owned KV data
- Preserves committed state for hot start and transfers ownership back to a restarted in-process KVCR through a fenced handoff
- Does not preserve framework-owned memory

### Memory Ownership and Recovery

A KVCR-owned DRAM pool may be allocated by the framework and passed to KVCR, or owned by KVCR-Guard. This choice changes the pool lifetime and recovery guarantee, but not the cache API or policy semantics. The pool should remain near the GPUs it serves when the NUMA topology permits. When KVCR-Guard owns the pool, the active in-process KVCR attaches through a socket endpoint and then accesses the pool directly through shared memory, so normal cache operations require no IPC round trip.

A `compatibility_digest` stands for the framework, model, KV layout, and host representation needed to interpret cached data. A pool may contain multiple internal pools for different attention-head requirements. When a `KVCRGuardConfig` is supplied - the guard service socket path, the guard index, and that digest - KVCR attaches to the preserved pool that index names and verifies that the digest, the pool shapes, and the mapping all match; initialization fails if the pool is unavailable or incompatible.

If the engine or GPU fails, KVCR-Guard verifies that the owning process has died before activating its backup KVCR; a timeout alone is not sufficient. A replacement in-process KVCR can attach to the preserved pool, recover the committed state, resynchronize inventory if needed, and assume ownership through a fenced handoff. Partial writes, in-flight operations, and framework-owned GPU or host memory are not recovered. Recovery and handoff must preserve committed-data integrity and prevent concurrent ownership.

### State Model

The memory, routing, and policy flows share a node-local state and operation model. Its central lookup structure is the `block_index`, which maps each `BlockKey` to a `BlockRecord`. The `BlockRecord` is the authority for that block's known locations and residency state. A block may be present in several locations at once, for example KVCR-owned DRAM and SSD, or KVCR-owned and framework-owned memory while a transfer is in flight. Because this map contains only local state, it does not grow with the cluster; the router owns the global inventory.

Framework-owned memory and KVCR-owned memory use different residency types. Framework residency carries the framework descriptor and pin. KVCR residency carries the KVCR allocation, readiness, claims, and eviction state. Storage tiers likewise use location types suited to their own behavior. Remote endpoints and request-scoped hints belong to operation state rather than the block record.

Residency state and operation state are deliberately disjoint. A `BlockRecord` does not embed or own operation lifecycle state; it only keeps references to related operation IDs when needed. The progress thread's polymorphic `in_flight_ops` collection owns the operations it advances and their progress-side lifecycle; each operation type defines how completion affects its resources. This lets block lookup remain stable while operations are created, coalesced, completed, cancelled, or removed independently.

Evictable KVCR-owned residencies are tracked by a policy-scored eviction queue, while available pool slots are tracked separately for allocation. Auxiliary structures may support completion polling, pins that cover multiple keys, and reuse of established peer connections.

Claims are attached to concrete residencies. They prevent KVCR-owned memory from being evicted while in use and keep framework-owned memory pinned until all dependent operations finish. Concurrent operations may share existing residencies, pins, or in-flight work; cancellation of one caller must not invalidate resources still needed by another. When an operation needs a KVCR residency that is currently evictable, the KVCR removes it from the evictable queue and acquires a claim before using it, making it non-evictable. Complete retained residencies become evictable after the last claim is released and any grace period for partial deliveries expires. Incomplete retained residencies stay allocated and non-evictable. Discarded or wholly uncommitted residencies are freed.

### Asynchronous Execution

The event loop owns most KVCR metadata mutations and never performs blocking external calls. A dedicated progress thread owns the NIXL agent, submits and polls transfers, and posts completions back to the event loop. It may also claim ready local DRAM sources under a shared lock. Framework-agent and storage work follow the same asynchronous completion pattern. G4 read, write, and check workers share the progress thread's NIXL agent and reuse the storage plugins' memory registrations; the agent is created in NIXL's reader-writer synchronization mode when G4 is configured, so those workers can call it from their own threads.

The active in-process KVCR owns the NIXL agent used for KVCR-owned memory and framework memory exposed through the KVCR bindings. A future integration may instead coordinate with a framework-owned agent. When resilience is enabled, the backup KVCR has its own agent but uses it only after a fenced takeover.

Each operation is bounded by a deadline. When an operation times out or is cancelled, KVCR begins failure handling and cleanup. Logical failure and memory reuse are separate: backing allocations and NIXL registrations remain valid until native access has quiesced. Framework pins may be handed back under the uncertainty contract below; KVCR-owned memory stays claimed while unresolved. Expired pins are not reused; any still-needed keys are acquired again. Cleanup beyond the deadline does not schedule further work for the failed operation.

### Failed Peers and Dangling Operations

When a framework instance goes down, its peers can be left waiting on dangling operations. KVCR must bound that wait while protecting memory that outstanding transfers may still access. It uses two deadlines, both measured from operation start:

- **Operation deadline:** KVCR stops unsubmitted work and begins cancellation. The target probes the source once while transfer cleanup continues.
- **Abandonment deadline:** if cleanup is still unresolved at this later deadline, the target sends a second probe to the source. KVCR notifies the local framework that affected memory may remain in use before returning a failed completion or handing that memory back.

If a Guard handoff interrupts cleanup, the target can retry probes for a known writer after reporting failure. Intermediate replies do not extend either deadline, and late transfer completion cannot turn a failed operation into a success.

Until safety is established, KVCR prevents affected allocations in its own pool from being evicted or reused, and the framework controls quarantine of its own memory. KVCR reports uncertain regions and notifies the framework if it later confirms that a transfer can no longer access them. A region is safe to reuse only after every transfer that could access it has stopped.

A transport error, a missed heartbeat, or a replacement peer at the same address does not prove that access has stopped. Confirmed death of the original source, for example through its KVCR Guard, permits reclamation only when the transport guarantees that its accesses have ended.

Some underlying failures may require restarting the affected process. KVCR makes a best effort to complete cleanup without a restart, but unresolved memory may remain unavailable indefinitely. After progress resumes, expired operations fail while fresh requests remain eligible. If a Guard takes over, it serves new requests and fails old operations without replaying them.

---

## Framework-KVCR API

The framework and KVCR interact through the following API.

```python
# Python-style pseudocode
# Framework -> KVCR
kvcr = KVCR(
    config=KVCRConfig(nixl_agent_name, pool_layouts=[(pool_name, block_size_bytes), ...],
                      nixl_listen_port=..., operation_timeout_ms=..., abandon_timeout_ms=...),
    bindings=KVCRBindings(key_adapter=..., inventory_sink=..., policy=None, ...),
    backend_configs=KVCRBackendConfigs(framework_regions=[...], local_dram=..., g3=None, g4=None),
    guard_config=None,  # KVCRGuardConfig(service socket path, guard index, compatibility digest)
)

kvcr.deposit(blocks, no_evict=False, hints=None, expected_layout=None)  # completion includes per-key status and, with no_evict, a release handle
kvcr.query(block_key_list, request_id=None, expected_layout=None) -> list[tuple[Status, CacheTier | None]] # HIT/MISS/FETCHING/FETCHABLE with known location
kvcr.probe(block_key_list, request_id=None, expected_layout=None) -> OperationHandle # async availability check with optional layout specification
kvcr.fetch(block_key_list, request_id=None, expected_layout=None, hints=None) -> OperationHandle # completion includes per-key status, locations, and a release handle
kvcr.deliver(blocks, request_id=None) -> OperationHandle
kvcr.release(release_handle_list) -> list[Result[None, Error]]      # release fetch/no-evict claims
kvcr.align_sequence(ordered_keys: list[BlockKey], use_current_time=False) -> None

kvcr.poll_completed() -> list[Completion]                          # drain individual completions
kvcr.abort(operation_handle, block_key_list=None)                  # cancel this fetch/deliver operation, optionally for selected keys
kvcr.close()                                                       # synchronous teardown after framework-submitted jobs are drained

# KVCR -> Framework
framework.capacity_needed([(pool_name, num_slots), ...])           # last-resort capacity pressure signal
framework.schedule_poll()                                          # optional non-blocking request to run poll_completed() on the owner thread

framework.request_pin(block_key_list) -> PinRequestId                             # enqueue a framework-owned source pin request
framework.poll_pin_results() -> list[tuple[PinRequestId, PinResult]]               # drain completed requests; one pin may cover the full list
framework.cancel_pin_request(pin_request_id)                                      # cancel an unresolved request
framework.release_pin(pin_handle)                                                 # release an acquired framework-owned source pin
```

Frameworks register named buffers through `framework_regions` using `RegionDescriptor`. Registration names (`label`) must be unique and use `pool`, `pool:part`, or `pool:*` for a buffer shared across parts; buffers sharing a pool prefix share allocation and eviction.

`deposit`, `deliver`, and framework pin results use `MemoryRef` values identifying an agent, concrete label, and element index. The label identifies the piece within a key and selects a framework buffer by exact name; a `pool:part` reference without an exact registration requires `pool:*`. A key may span multiple pools. `fetch` accepts the expected layout as an ordered list of labels and returns per-key status, KVCR-owned locations as `MemoryRef` values, and a release handle. Repeated pool names represent multiple elements from one pool. A single-pool caller may use the empty label.

`deposit` and `deliver` accept a mapping from keys to `MemoryRef` lists or a `MemoryRefBatch`. Use the mapping when layouts or per-label indices differ. When all keys share an endpoint and ordered labels, `MemoryRefBatch` lets the caller supply one element index per key without constructing a `MemoryRef` for every piece.

Callers must ensure that `deliver()` destinations do not overlap within a request or across concurrent operations, including when labels share a `pool:*` registration. `deposit()` permits repeated sources.

For valid inputs describing the same ordered references, both forms use the same routing, admission, claims, and per-key completion rules.

### Operating flow

**Using KVCR-owned DRAM**

`deposit`/`deliver` - the framework initiates both; `deposit` pushes a block into the KVCR-owned pool and may retain an evictable copy, while `deliver` places a block into a framework-provided GPU or host-memory destination. `poll_completed` drives owner-thread KVCR work and reports outcomes, optionally paired with `schedule_poll` to arrange a poll turn when work is ready. A successful deposit means the source memory is safe to reuse; a successful delivery means the destination is ready.

Partial deposits use `expected_layout` to declare the full, fixed key layout. A leading `!` excludes a piece from local storage; a fetch can exclude additional pieces without changing an existing reservation. Concrete `MemoryRef` labels carry no marker, and excluding repeated pools requires named pieces. Immutable named pieces can be deposited across calls and delivered as they become ready. Incomplete local shares remain non-evictable; only complete local shares are recovered and advertised to the router.

`fetch`/`release` - the framework asks KVCR to make a block resident in its DRAM pool and keep it pinned. After successful completion, the framework can use `deliver` to copy it into a framework-provided destination and call `release` when the pool claim is no longer needed.

`align_sequence` lets the framework supply sequence order and align the recency of ready blocks in KVCR-managed storage. It uses the newest access time among those blocks, or the current time when `use_current_time=True`. Missing or non-ready blocks are ignored. Alignment does not increment access counts or reserve residency.

`deposit` also accepts a `no_evict` flag (batch-level, applies to all entries): when set, the KVCR keeps every completed slot non-evictable and returns a release handle per entry. A framework that wants guaranteed local DRAM residency behavior for selected KV blocks can get that behavior through `no_evict`, while the KVCR still handles sharing, routing visibility, transfer setup, and tiering policy. The framework calls `release` with the corresponding handle to clear the no-evict claim.

The tradeoff is backpressure: when policy cannot free enough capacity - for example, because `no_evict` claims occupy a pool or an attempted eviction does not free its source - KVCR may invoke `capacity_needed` as a last-resort pressure signal. Each `(pool_name, num_slots)` request identifies the pool-local release batch the framework should satisfy. Pressure and its configured low watermark are tracked independently per pool. If sufficient capacity remains unavailable, affected committed entries complete with errors. Pool size and the free-slot threshold that triggers `capacity_needed` are deployment knobs.

**Block availability query**

When the framework asks the KVCR whether a block is available, the KVCR responds with one of:
- `HIT(tier)` - locally available at the reported tier at the time of the query (some pieces may be pending or excluded)
- `FETCHING(destination_tier)` - a fill into the reported tier is in progress, or, for `G4`, a shared-storage presence check that has not answered yet; the framework should ask again rather than treat the key as missing
- `FETCHABLE(source_tier)` - not started, but the KVCR knows a source tier
- `MISS(None)` - no known source or the local DRAM block does not satisfy `expected_layout`

These statuses describe current KVCR knowledge, not a reservation or guarantee. A local DRAM `HIT` may be evicted before a later operation claims it, and a `FETCHABLE` result for peer DRAM means a request-scoped router hint identifies a peer KVCR that may source the block. The peer may ultimately serve it from KVCR-owned or pinned framework-owned DRAM; actual readability is confirmed only when the transfer and any required `request_pin` succeed. Framework-owned HBM can follow the same path if a deployment exposes GPU KV through the pin API. The framework may use the query result to decide whether to issue either call. To obtain the data, the framework calls `fetch` or `deliver` and waits for completion; either operation may return an error. A remote `FETCHABLE` result also records a source preference for later deliveries of that key within the request.

`query` is fast and non-blocking because it reads local KVCR knowledge rather than calling the router. Remote source information arrives through `submit_hint`. When shared storage is configured, `query` also enqueues a presence check for the keys no nearer tier already serves, and answers from checks that have already landed; it does not allocate memory, acquire pins, change residency, or start a transfer. After the first `MISS` or `FETCHING(G4)`, the framework can issue a follow-up `query` to get an updated evaluation.

`probe` asynchronously checks availability at the source `deliver` would select for each key at submission. It checks for a complete block by default. `probe` returns a handle, and `poll_completed` reports a result per key.

With `expected_layout`, both `query` and `probe` accept a subset of pieces directly or a full layout with exclusions marked by `!`. For local DRAM, `query` reports `HIT` when all requested pieces are ready, `FETCHING` when every missing piece is being written, and `MISS` otherwise. For remote blocks, `query` reports `FETCHABLE` based on an eligible hint without contacting the peer. `probe` checks current availability and reports `UNAVAILABLE` if the requested pieces are still being written, locally or remotely.

Results are advisory. Each key may be checked at a different time, and availability or source identity may change before delivery. Probing does not reserve memory, acquire pins, transfer block data, update transfer metadata, or change subsequent routing. A remote probe still waiting for a reply at its deadline reports `TIMEOUT / deadline`. A G4 probe reuses the presence check behind `query`: it reports `SUCCESS` for a stored block, `UNAVAILABLE / not_resident` for an absent one, and `TIMEOUT / deadline` if the check has not settled by the deadline. It does not read the object, so `expected_layout` is not checked against it.

**Data movement and framework pins**

`deposit` copies from framework-owned memory into the KVCR's pool, while `deliver` places data into a framework-provided destination. `deliver` does not name a source; source selection remains with the KVCR and router. The KVCR does not allocate or free framework memory. A delivery sourced from shared storage reads straight into a registered framework host buffer whose size matches a configured block size; any other destination is staged through the KVCR-owned pool.

To serve from framework-owned memory, the KVCR acquires a pin asynchronously through `request_pin` and `poll_pin_results`, reusing covered keys and requesting only the remainder; the framework keeps it valid until `release_pin` accepts release. `release_pin` must be safely retryable: `False` or an exception leaves release pending; `True` means the framework accepts responsibility for completing release, including retaining uncertain allocations until the matching `quiesced` event.

When a peer reads a key one layer at a time, the source can briefly keep its KVCR-owned DRAM copy readable between deliveries. If the source processes a move's removal request during this grace period, the move leaves the source copy in place even if the transfer finishes later. Once readers finish and the grace period expires, ordinary eviction resumes.

If framework pinning is not needed, for example when framework DRAM is used only for staging, omit the pin callbacks from `KVCRBindings`.

A deployment may choose to use only framework-owned memory. In that case, it uses the pinning mechanism together with `deliver` and does not use `deposit`, `fetch`, or `release`.

**Completion and cancellation**

`fetch`, `deposit`, and `deliver` report per-entry outcomes through `poll_completed()`. Frameworks may register an optional `schedule_poll` hook to arrange a future poll on the KVCR owner thread whenever owner-side work is needed. The hook may run on another thread and must be non-blocking and non-reentrant.

Notifications are coalesced and rescheduled when work remains. A poll may return no results while processing internal work.

`abort` is best effort and may target selected entries. Shared acquisition or transfer work continues while other operations still depend on it.

---

## Router-KVCR API

The router and KVCR interact through inventory events and request-scoped source hints.

```python
# Python-style pseudocode
class InventoryEvent:
    keys: tuple[BlockKey, ...]
    tier: CacheTier
    removed: bool

# KVCR -> integration
inventory_sink(event: InventoryEvent)

# Router -> KVCR, directly or through the framework
kvcr.submit_hint(hints, request_id=None) # hints must conform to the defined hint protocol
kvcr.discard_hint(request_id) # request is over or its hints should be discarded early
```

### Inventory and block identity

The router maintains an eventually-consistent global prefix inventory for cache-aware request routing. The router is the routing-key authority and supplies the hash of a request's content-derived `BlockKey` values. A `BlockKey` identifies one cacheable KV unit, while a `BlockKeyList` is an ordered exact request path rather than an implicit prefix expansion. The framework normally passes these keys unchanged to the KVCR; an integration with distinct local hashes translates them at its boundary. The key space may be namespaced by model version, quantization, KV layout, tenant, or hash algorithm, and the KVCR treats each full key as opaque.

Framework-owned memory is reported through the framework's existing router event path. If needed, `tier_enter`/`tier_exit` reporting or `inventory_snapshot()` can be added to the KVCR API later.

KVCR-owned inventory events use the same `BlockKey` values as fetch and `submit_hint` in the normal case. KVCR deliberately reports only the affected keys, tier, and whether the residency was removed. KVCR delivers each event to `inventory_sink`; the framework or local indexer owns any buffering or batching for publication. Each event may contain multiple keys and is tier-specific because one block may be present in several tiers at once. Shared-storage events only report a block becoming present: KVCR never removes a block there, so it never reports one removed.

`SharedBlockId` describes a stored block with record version 1, the framework `BlockKey`, the block size in bytes, and a required, non-empty storage prefix. All four identify the block in storage, and every one of them appears in the stored name, so workers that disagree on any of them read nothing rather than an incompatible payload. The framework determines the prefix from compatibility attributes such as the model name and revision, data type, partition, and cache layout. Compatible workers must reuse the same prefix across restarts. The framework must choose a different prefix when a change makes existing cached data incompatible.

Prefix is an opaque compatibility label that the framework generates and keeps stable (model revision, dtype, partition and cache layout), and KVCR treats it as a namespace. Prefix is validated to contain only letters, digits, `_`, or `-`, with a maximum of 255 UTF-8 bytes. A block is named by `digest()`, the lowercase hex SHA-256 of its block key, which keeps every name the same fixed length whatever the key holds. KVCR does not read payload bytes to determine identity.

File and object storage name a block identically. `SharedBlockId.object_key(dir_widths)` generates `<prefix>/<version>/<block size>/<layout>/<fan-out>/<digest tail>`, and `file_path(root, dir_widths)` places those same segments as directories under the file storage root: the `<prefix>/<version>/<block size>/` namespace, then the layout spelling with the colons removed, then one segment per entry in `dir_widths` and the remaining digest as the file name. An object keyspace is flat, so the fan-out saves no listing cost there; it is kept so that one set of blocks reads the same under a file root or under a bucket, and so that one backend can be filled from the other without renaming anything. The directory fan-out is configured as `DEFAULT_DIR_LAYOUT`, a run of digest byte widths that defaults to `2b:`: one directory of two digest bytes, so `<root>/<prefix>/1/655360/2b/020b/5468de679b...`. One level of 65,536 entries keeps a leaf small until millions of blocks share one prefix, version, block size and layout, and a deployment can create all 65,536 up front. A second level of the same width would be 4.3 billion directories, which cannot be pre-created and so would be built one leaf at a time on the write path. Call `parse_dir_layout()` once where the layout is configured and pass the widths to `file_path`. Hosts that disagree on the layout look under different directories and never read each other's blocks.

For a block that spans several slots, the first slot uses `SharedBlockId` and serves as the publication marker. For each later slot, `SharedBlockId` uses the slot's byte size, and the optional `piece_index` and `pool_name` fields add a suffix reserved for pieces.


### KV transfer hints

For data shared among engines on the same node, the router can use one KVCR as the source in hints sent to the other local KVCRs. A destination may retain a local copy when replication is worthwhile. Otherwise, the router includes `no_retain` in `submit_hint`. The destination still satisfies any committed framework request; `no_retain` marks the advertised hashes so later deposits of those blocks are dropped, except when filling an existing partial copy.

The router may choose not to send a hint based on its internal cost model. The router also considers sending hints for matching TP layouts, meaning prefill-to-prefill, decode-to-decode, and aggregated deployments, which cover many use cases. A TP-independent host representation further removes that constraint.

#### Request-scoped hints

KVCR-to-KVCR movement is destination-initiated for request-scoped hints. A request-scoped `kv.fetch` gives the destination the source node, KVCR control endpoint, and advertised hashes. It provides advice for copying and does not request source removal. When the hint has no source control endpoint, the destination uses its local storage information or checks shared storage when configured. The router does not need shared-storage inventory for locality decisions, but may track block presence there to issue source hints.

`submit_hint` may establish the peer connection, but does not start data movement or remote pinning yet. The framework initiates copying through `fetch()` or `deliver()` with the same request ID; the configured key adapter matches its full `BlockKey` values against the hint hashes.

`kv.evict_on_fetch` uses the same payload and request ID, but removes the source's eligible local DRAM copies of whole keys successfully retrieved through `fetch()` or `deliver()`. Destination cache hits and `deliver()` calls that request only part of a key leave the source unchanged. Framework-owned memory can supply the data and is always retained. G3 copies and local DRAM copies protected by `no_evict` are also retained.

`kv.fetch` and `kv.evict_on_fetch` accept optional `no_retain`: `true` sets the mark, `false` clears it, and omission or `null` leaves it unchanged. The setting applies to all advertised hashes when the hint arrives, even if the request fails or never uses those hashes.

Each hint in an envelope is parsed and handled independently. `discard_hint` normally reports that the relevant request is over, and also permits an integration to discard the request-scoped hint early. A route-time `submit_hint` may carry a whole request's block hashes from one source. In the future, if necessary, multi-source assembly can be added by splitting the list into multiple hinted operations.

#### Independent hints

`kv.prefetch` copies cached KV blocks; `kv.move` also requests removal of the source copy. Hints are sent to the source with `destination_control_endpoint` and `block_hashes` as advertised by the router. They run independently of their carrier request's keys and lifetime, work without a request ID, and can share an envelope with request advice.

During submission, the source resolves hashes into full keys and sends one control message asking the destination to fetch them. The destination reuses cached copies and allocates KVCR-owned DRAM space for missing data, then asks the source to write into those locations through the existing transfer path. Both peers must have KVCR-owned DRAM pools configured and use compatible cache layouts.

KVCR records a block’s router-advertised `block_hash` with its `BlockKey` when a DRAM fill completes. When resolving `block_hashes` for `kv.prefetch` or `kv.move`, KVCR looks up each hash independently. If no local `BlockKey` matches, KVCR reports `not_found` for that hash. If two or more distinct `BlockKey` values map to the same hash, KVCR reports `ambiguous_hash` and skips that hash.


`kv.no_retain` acts on the receiving KVCR immediately: `no_retain: true` marks the supplied `block_hashes`, and `false` clears them, without starting a transfer. It also accepts hashes not stored locally. Keys sharing a hash share the rule.

`kv.invalidate` removes complete local DRAM copies identified by `block_hashes`, without transferring data. It honors `no_evict` and the grace period for partial peer deliveries, and waits for existing readers to drain.

### Peer control and liveness

The router is never on the data path: KVCR instances execute transfers peer-to-peer via NIXL. Source endpoints remain request-scoped rather than becoming part of global block state, so this coordination adds no KVCR-side peer inventory.

Peer transfers use a separate control channel for connection metadata, acknowledgements, and transfer control; payload bytes move directly through NIXL and never traverse the router or control channel. Peer-protocol versioning and compatibility checks may be added as needed.

The engine and router already maintain engine liveness, so loss of an in-process KVCR is covered by the engine's existing heartbeat path and does not require another periodic KVCR heartbeat. If a future recovery design requires KVCR-Guard to advertise liveness or takeover directly to the router, that channel can be added then.

---

## Policy API

Policies implement the following interface.

```python
# Python-style pseudocode
class KVCachePolicy:
    required_tiers: frozenset[CacheTier] = frozenset()

    def decide_ingest(self, meta, source, required_local,
                      router_hints=None, framework_hints=None) -> PlacementDecision: ...
    def eviction_score(self, meta, source) -> float: ...
    def decide_eviction(self, meta, source) -> PlacementDecision: ...

    # Optional lifecycle hooks.
    def on_ingest(self, meta, source) -> None: ...
    def on_remove(self, meta) -> None: ...
    def on_align_sequence(self, blocks: list[BlockMeta], use_current_time: bool) -> None: ...

    # Optional recovery override.
    def decide_recovery(self, meta, failure) -> PlacementDecision:
        return (PlacementAction.DROP, None)

class PlacementAction:
    KEEP = "keep"
    DROP = "drop"
    COPY_TO = "copy_to"
    MOVE_TO = "move_to"

PlacementDecision = tuple[PlacementAction, CacheTier | None]
```

At initialization, an integration selects one built-in policy or supplies an external `KVCachePolicy` instance; otherwise the default policy is LRU, spilling local DRAM into G3 when G3 is configured, or into G4 when G4 and local DRAM are configured and G3 is not. A policy declares its configuration dependencies through `required_tiers`; KVCR rejects initialization if any declared tier is not configured. `CacheTier` identifies the relevant framework memory, KVCR-managed storage, peer memory, or shared-storage tier.

KVCR calls policy methods synchronously. They may update the policy's own state and must return promptly without blocking or calling back into the same KVCR instance. Calling `fetch` from `on_remove`, for example, would reenter KVCR while it is still removing blocks.

`meta` is a read-only snapshot of the block's identity, size, access history, ordering `position`, and current managed residency. `failure` describes the attempted placement, its source, the failure reason, and the number of previous failures.

Eviction scores are finite floats. LRU favors evicting later sequence keys at comparable recency. Custom policies may use ordering position or ignore it.

Policy decides whether to stage, retain, move, or drop data within KVCR-owned DRAM and downstream storage. Fetch and `no_evict` deposit claims are hard mechanism constraints: while they exist, policy cannot evict the entry. `no_retain` is a router retention rule enforced ahead of policy: marked deposits are dropped before `decide_ingest` runs unless `no_evict` protects them or they fill an existing incomplete copy. Existing copies stay intact, and marks persist until cleared, including across deposits and request cleanup.

The policy methods are invoked as follows:

- **Admission - `decide_ingest`:** Called before KVCR creates a managed residency. `required_local` means the admission cannot be dropped, as required for a `no_evict` deposit or a fetch. `KEEP` admits it locally, while `DROP` declines optional admission and completes it as `DROPPED`. `COPY_TO` retains the local residency and also writes to the destination; `MOVE_TO` removes the local residency only after committing the destination. Framework hints and any policy-relevant router hints may inform this decision.
- **Eviction - `eviction_score` and `decide_eviction`:** When a ready, unclaimed residency enters or re-enters the evictable queue, KVCR calls `eviction_score` and stores the result. When capacity is needed, candidates with lower finite scores are considered first and KVCR calls `decide_eviction`: `KEEP` declines that eviction, `DROP` removes the residency, and `MOVE_TO` removes it after committing the destination. A `MOVE_TO` into shared storage that storage already holds is resolved to `DROP`, because the copy there is as good as the one being written. Shared storage has no capacity limit of its own, so the built-in G4 policies keep whatever is already there rather than reclaiming it. `align_sequence` refreshes queued scores; broader dynamic reprioritization may be added if needed.
- **Lifecycle - `on_ingest` and `on_remove`:** These optional hooks notify stateful policies when the first managed residency becomes ready and when the final managed residency disappears. Internal movement between managed tiers does not create another lifecycle event.
- **Alignment - `on_align_sequence`:** When sequence alignment is requested, KVCR passes the affected blocks' updated metadata in caller order to this optional hook, allowing policies to update their own state before eviction scores are refreshed.
- **Recovery - `decide_recovery`:** Called when a policy-requested copy or move fails. The default decision logs the failure and drops the source residency.

---

## Telemetry API

```python
# Python-style pseudocode
kvcr.get_stats() -> TelemetryStats | None
```

`get_stats` returns the current snapshot when telemetry is enabled. This snapshot covers:

- operation outcomes and end-to-end latency;
- control-channel setup latency, message counts, acknowledgements, and failures;
- framework pin acquisition latency and acquisition/release outcomes;
- NIXL setup, submission, transfer, and notification latency, plus failures;
- shared-storage phase latency, separating presence checks, registration, submission, waiting for storage, and publication;
- blocks and bytes transferred by bounded source and destination tier;
- failures such as unavailable sources, timeouts, capacity errors, and incompatible peer metadata; and
- current resource counts, including known blocks, in-flight operations, pins, claims, peer connections, and available capacity.

Telemetry is optional and cheap when disabled. Labels use bounded categories rather than block keys, request IDs, or raw endpoints.
