# Coordinated persistent placement

Coordinated placement is opt-in. It uses a shared advisory directory to avoid
persisting another copy when an existing owner has confirmed persistent storage,
and to find alternate owners when a selected source no longer has a key.
Uncommitted reservations do not advertise ready data. Failed directory or owner
verification falls back to a normal local deposit.

Start the reference, in-memory metadata directory:

```bash
python examples/coordinated_placement/directory.py \
  --host 127.0.0.1 --port 24186 \
  --status-file /tmp/kvcr-directory-status.json
```

Use a reachable address when workers run on different hosts. The example serves
metadata over HTTP without authentication and is intended for a trusted network.
It does not store KV payloads or provide durable, replicated storage.

Enable placement in each participating runner's existing configuration:

```python
from kvcr.config import KVCRConfig

config = KVCRConfig(
    nixl_agent_name="worker-a",
    pool_layouts=[("", 16 * 1024 * 1024)],
    coordinated_placement=True,
    directory_endpoint="http://127.0.0.1:24186",
    directory_namespace="model-revision/tp4/layout-v1",
)
```

Use the runner's normal backend and framework-control bindings, with a control
endpoint reachable by its peers. Peers must support the exact-key metadata
protocol. Share a namespace only between compatible model revisions, ranks,
layouts and key encodings. An optional `KVCRBindings.query_framework` callback
can report which requested exact keys are currently available from the framework;
it must not allocate, transfer or pin buffers.

Batch `query_exact(keys, request_id)` before directory-based delivery to populate
owner advice. Ordinary `query()` reuses that advice and its existing hint/local
paths; adapters that only call `query()` need this additional metadata step to
discover directory owners. Exact queries are asynchronous: continue calling
`poll_completed()` as usual. `FETCHABLE` describes a candidate source at query
time; it does not acquire a read lease or guarantee subsequent delivery.

## Handling an owner that has evicted a key

After a completed `UNAVAILABLE` result, placement remembers that endpoint for
the request and key. Cached directory and exact-query positives cannot select it
again for that request. Remaining confirmed-ready owners are tried while the
operation has time; if its deadline has elapsed, the next operation starts with
an untried owner instead of restarting at the failed one.

When selected confirmed-ready owners are exhausted, the key becomes a
request-local `MISS`, including its router-hint fallback, so the framework can
recompute missing KV. Other keys and complete local copies remain usable.
Discard request advice with `discard_hint(request_id)` when the request ends.
A scope token prevents late completions from recreating advice after discard or
poisoning a new request that reuses the same ID.

Only definitive unavailability creates this negative advice. Failed, timed-out,
aborted or uncertain writes retain their native ownership rules and are not
redirected into the same destination buffer. The policy is conservative: pending
owners and replacement generations at the same endpoint can be forgone until
the next request. Calls without a request ID do not create a global negative
cache.
