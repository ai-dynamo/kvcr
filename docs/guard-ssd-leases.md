# Guard SSD Pooling leases

Each Guard group owns its G2 pool and listener lease independently of its
SSD Pooling lease. The service binds grants to the existing claimant
generation, which is the current accepted connection and its verified pidfd.
The SSD fence retains a duplicate pidfd across G2 release, heartbeat takeover,
and socket EOF. Guard-owned SSD leases end only on explicit release after Agent
close. A promoted Guard withdraws its G3 capability and drains the native
Agent on a background worker while the replacement takes the G2 pool and
control listener. The Guard retains the Agent, native staging, index mapping
and fence until clean close and resource retirement succeed.

| Event | G2 pool and listener | G3 owner and readiness | Cleanup |
| --- | --- | --- | --- |
| Standby before first claim | Guard retains the pool and listener when bound. | No SSD owner or region exists yet. | No SSD opens are authorized. |
| Primary claim | The current generation receives its G2 grant first. | An opted-in claimant can request the SSD assignment. It can open after the grant acknowledgement. Readiness follows Agent recovery and memory registration. | Allocation runs outside the G2 transition and heartbeat paths. |
| Startup failure or abandoned claim | G2 remains governed by its own lease. | Before authorization the pending reservation may be retired. After authorization the claimant retains the fence until safe release or confirmed exit. | Cancelled allocation closes its unpublished region. After native startup failure, release only after confirming all native access has stopped. |
| Primary exit | Existing Guard takeover transfers G2. | The Guard can open the retained assignment only after the prior claimant's pidfd is readable. A queued heartbeat termination alone leaves G3 fenced. | The Guard retains the original region FD. |
| Replacement claim | Guard returns the listener and pool after G2 drains. | The Guard keeps the SSD lease while its Agent drains. The replacement can use G2 and retry the SSD request while the prior owner closes. | Failed or stalled close retains the Agent, its resources and the SSD fence. |
| Handback after Agent close | The replacement continues on the same listener. | The Guard releases the fence. The service revalidates the replacement's generation before granting SSD. The replacement advertises readiness after registration. | If the replacement exited, the Guard or next live claimant can acquire the assignment. Old tokens cannot retire subsequent leases. |
| Group teardown | Stop G2 access and release the listener and pool. | Retire the SSD owner through explicit release or confirmed claimant death before closing the retained region. | Preserve v2 media for the next owner. |

## Assignment and index region

The client supplies an opaque native group identifier, namespace, 32-byte
layout compatibility digest, and ordered device descriptors. The configured
G2 compatibility string is checked separately during the pool claim. The
service associates the SSD assignment with the numeric Guard index of the
connection and checks it against the exact retained assignment. Within a
service, an SSD device identity can belong to only one retained assignment.

Each device descriptor carries the native media identity and incarnation,
capacity, unit size, minimum object size, maximum key length, post-v2 data-unit
count, data offset, and snapshot region size. Construct them from verified
media. The native Agent independently validates the actual media, assignment
and region on open. The wire assignment digest is SHA-256 over the MessagePack
array of the domain tag `kvcr-ssd-assignment-v1`, group, namespace, compatibility
digest, and the device tuples in that field order.

The Guard uses `nixl.ssd_pooling.live_index_region_bytes(ordered_data_units)`
to size each region. A private candidate can be allocated while G2 is in use.
The Guard publishes it only while the request still belongs to the current
live generation. The Guard retains the region across grants and seals its
memfd against growing or shrinking. The client receives a close-on-exec FD
through `SCM_RIGHTS` and constructs the native descriptor with the same length
and offset zero. The caller retains the received FD through Agent close and
reader retirement. The native Agent duplicates the supplied FD when it opens.

## Wire and acknowledgement

The initial version 1 claim accepts the optional `shared_ssd` flag. File G3
and shared SSD are mutually exclusive. After a group's first SSD grant is authorized,
later claimants of that group must opt in. Existing file-G3 and G2-only groups
continue to use the version 1 claim and release. A G2 grant transfers the
listener as before. SSD messages use version 2 on the held connection.

| Message | Fields and effect |
| --- | --- |
| `ssd_claim` | Assignment and fresh request nonce. The service checks the connection's claimant, opted-in mode and assignment before reservation. |
| `ssd_pending` | Echoes the nonce while allocation runs or the promoted Guard still holds the SSD fence. The client retries with the same nonce. The service rechecks the live claimant each time. |
| `ssd_cancel`, `ssd_cancelled` | Echo the nonce to retire unpublished preparation. The client cancels after its allocation wait budget. |
| `ssd_granted` | Echoes the nonce with a fresh grant token, full assignment, digest, region length and exactly one FD. It reserves ownership pending acknowledgement. |
| `ssd_ack`, `ssd_acked` | Bind the token and nonce to the held claimant. The service rechecks liveness, generation and the current reservation before confirming. The client may open after confirmation. |
| `ssd_release`, `ssd_released` | Release presents the exact current token after all local Agent access stops. The service retires that fence and leaves the region available for a later grant. |

The client checks the nonce, assignment, digest, region length and seals
before acknowledging. Framing rejects surplus descriptors and closes them.
A deferred replacement can wait for the Guard fence for the lifetime of its
G2 claim. Closing the replacement cancels its pending request over the held
connection. A stalled or failed native close leaves the fence with the Guard
and the replacement can continue serving G2.
The request transaction serializes responses while heartbeat writes can pass
during preparation. A stale token or nonce cannot change the current grant.

If delivery fails before the service authorizes an open, it closes its
transient FD and can retire that pending reservation. If acknowledgement
confirmation may have reached the client, the fence remains until an exact
release or confirmed death. The caller treats acknowledgement as permission
to start the Agent. Peer readiness is a separate publication after recovery
and registration.

## Guard restart and disk-only writers

A fresh Guard starts with an empty lease table. Ensure every prior owner has
closed or been fenced under the existing claimant-death policy before granting
the assignment. Until exclusive ownership is established, G3 remains
unavailable and G2 follows its own recovery rules. With the old anonymous region
gone, native startup rebuilds a new region from the committed v2 snapshot.
Changes since the last checkpoint may be lost.

All writers of an assignment must participate in its ownership protocol.
Before a coordinated disk-only writer uses the media, retire the retained
region under the same SSD fence. Seed a fresh region for the next shared
claim. Uncoordinated opens in another service or outside Guard are outside
the lease authority. The protocol uses the existing claimant liveness and
takeover assumptions for those deployments.

### Guarded SSD Pooling startup configuration

Passing `KVCRGuardConfig` enables takeover for G2 and for configured NIXL SSD
Pooling G3. Configure the disks once in the SSD Pooling backend. The disks must
already be provisioned as v2. KVCR resolves placement if configured and derives
the assignment from the Guard pool, SSD Pooling namespace, layout compatibility
digest, and the identities and geometries of all configured disks in order.

The default `"shared"` mode supplies the granted live-index region to the Agent.
Set `KVCRGuardConfig.ssd_mode` to `"disk"` to reopen from the v2 snapshot. Both
modes acquire the same exclusive SSD grant. A retained group rejects a mode or
assignment change. G2 starts before asynchronous G3 recovery. A failed or
unavailable G3 remains unavailable through the control endpoint.

Restart the Guard service and its workers together when upgrading a group that
previously ran SSD Pooling only in the primary. The first claim after the restart
establishes the group's guarded SSD assignment.
