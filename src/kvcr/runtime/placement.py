# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Choose where to store a KV block and which worker to read it from.

The external directory is an address book: it says which workers claim to have
a key. It does not hold KV bytes or guarantee that a worker still has them.
Actual storage checks and native transfers remain responsible for that.

There are two paths:

* Store: ask who should keep the key. Skip a duplicate copy only after checking
  that another worker really has a complete persistent copy. Otherwise perform
  the normal local store. Advertise ownership only after storage becomes ready.
* Read: ask the directory and candidate workers about the exact keys. Remember
  confirmed candidates for the request, then use the existing native transfer
  path to obtain their bytes.

An address can become stale between lookup and delivery. If a worker definitively
reports UNAVAILABLE, remember that failure for this request and key. Later
lookups must not revive its cached FETCHABLE answer, and a new delivery must try
an untried worker rather than starting over at the failed one. When selected
confirmed-ready workers are exhausted, return a request-local MISS so the caller
can recompute. Pending workers and replacements at the same address can be
forgone until the next request.

DirectoryClient performs HTTP work in one background thread. CoordinatedPlacement
is driven by the normal KVCR caller and its polling loop. It never treats failed,
timed-out, aborted or uncertain writes as proof of a missing key, and it never
uses that shortcut to redirect an in-flight writer into the same buffer.
"""

import json
import queue
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import Future
from dataclasses import dataclass, replace

from ..types import CacheTier, OpEntryResult, OpEntryStatus, QueryStatus


class DirectoryClient:
    """Send directory requests in order without blocking the KVCR caller.

    Callers enqueue a request and receive a Future to check later. This thread
    registers the worker, renews its lease, and sends the queued HTTP requests.
    The generation identifies this worker process, so an old process cannot
    renew ownership after a replacement takes over the same address. After a
    directory restart, known-ready keys are announced again.
    """

    def __init__(self, endpoint, namespace, owner, generation):
        self.endpoint = endpoint.rstrip("/") + "/v1/batch"
        self.identity = dict(namespace=namespace, owner=owner, generation=generation)
        self._queue = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="kvcr-directory"
        )
        self._thread.start()

    def submit(self, op, **fields):
        future = Future()
        self._queue.put((dict(self.identity, op=op, **fields), future))
        return future

    def _request(self, payload):
        field = (
            "keys" if "keys" in payload else "entries" if "entries" in payload else None
        )
        if field is not None and len(payload[field]) > 8192:
            entries = {}
            for offset in range(0, len(payload[field]), 8192):
                part = dict(payload, **{field: payload[field][offset : offset + 8192]})
                response = self._request(part)
                entries.update(response["entries"])
            return dict(response, entries=entries)
        request = urllib.request.Request(
            self.endpoint,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=1.0) as response:
            result = json.load(response)
        if not result.get("ok"):
            raise ConnectionError("directory rejected request")
        return result

    def _run(self):
        started = fenced = False
        renew_at = 0.0
        known_ready = set()
        reconcile = False
        while True:
            try:
                item = self._queue.get(timeout=max(0.01, renew_at - time.monotonic()))
            except queue.Empty:
                item = None
            if item is False:
                return
            if item is not None:
                payload, future = item
                if payload["op"] in ("announce", "commit"):
                    known_ready.update(payload.get("keys", ()))
                    known_ready.update(e["key"] for e in payload.get("entries", ()))
                elif payload["op"] == "remove":
                    known_ready.difference_update(payload["keys"])
            try:
                if fenced:
                    raise ConnectionError("directory fenced owner generation")
                if time.monotonic() >= renew_at:
                    op = "heartbeat" if started else "register"
                    # Never re-register an incarnation after a transient error:
                    # a later process may already own this endpoint.
                    started = True
                    response = self._request(dict(self.identity, op=op, ttl_s=30))
                    if response.get("status") == "unknown":
                        response = self._request(
                            dict(self.identity, op="register", ttl_s=30)
                        )
                        reconcile = True
                    if response.get("status") == "stale":
                        fenced = True
                        raise ConnectionError("directory fenced owner generation")
                    renew_at = time.monotonic() + 5
                    if reconcile and known_ready:
                        self._request(
                            dict(self.identity, op="announce", keys=sorted(known_ready))
                        )
                    reconcile = False
                if item is not None:
                    future.set_result(self._request(payload))
            except Exception as error:
                reconcile = True
                renew_at = time.monotonic() + 1
                if item is not None:
                    future.set_exception(error)

    def close(self):
        self._queue.put(False)
        self._thread.join(timeout=2)


@dataclass
class _Deposit:
    """A store awaiting the directory's decision; the caller keeps input valid."""

    blocks: dict
    no_evict: bool
    hints: object
    layout: object
    future: Future
    deadline: float
    response: dict | None = None
    retry_at: float = 0.0
    exact_deadline: float | None = None


class CoordinatedPlacement:
    """Avoid unnecessary stored copies and remember usable remote candidates.

    The aim is one confirmed persistent copy; framework-local copies keep their
    normal lifetime.

    A directory reservation means permission to try a store, not stored data.
    Only a persistent-only check can justify skipping another local copy. If
    that cannot be confirmed, the input remains valid until a local store ends.

    Read advice belongs to a request. Failed endpoints are excluded for that
    request and key; other keys and requests remain usable. Discarding advice
    clears it, while a scope token keeps late completions from changing a new
    request that happens to reuse the same request ID.
    """

    def __init__(self, core):
        self._core = core
        config = core.config
        endpoint = getattr(core.framework_control, "endpoint", None)
        if (
            core._local_dram is None
            or not endpoint
            or not config.directory_endpoint
            or not config.directory_namespace
        ):
            raise ValueError(
                "coordinated placement requires owner, directory and namespace"
            )
        self.generation = core._remote_fw_dram._dangling_ops.incarnation
        self._client = DirectoryClient(
            config.directory_endpoint,
            config.directory_namespace,
            endpoint,
            self.generation,
        )
        self._pending = {}  # Stores waiting for directory or owner checks.
        self._tokens = {}  # Reservations to commit when local bytes become ready.
        self._lookups = {}  # Directory replies cached by request and key batch.
        self._selected = {}  # Confirmed candidate endpoints for each request/key.
        self._fanout = {}  # Native child transfers and their original request.
        self._next_child = -1
        self._statuses = {}  # Last lookup answers; remembered misses take priority.
        self._key_lookup = {}  # Find the batch lookup that contains a given key.
        self._exhausted_keys = {}  # Keys whose selected candidates all missed.
        self._unavailable_owners = {}  # Endpoints that definitively missed a key.
        self._request_scopes = {}  # Unique tokens, replaced after request discard.
        self._metrics = {}

    def _count(self, name, value=1):
        self._metrics[name] = self._metrics.get(name, 0) + value

    def deposit(self, handle, blocks, no_evict, hints, layout):
        """Request a storage decision; do not copy or report success yet."""
        future = self._client.submit(
            "reserve", keys=[key.hex() for key in blocks], ttl_s=30, owner_ttl_s=30
        )
        self._pending[handle] = _Deposit(
            blocks,
            no_evict,
            hints,
            layout,
            future,
            self._core._clock() + self._core.config.operation_timeout_ms / 1000,
        )
        self._count("admission_keys", len(blocks))

    def poll(self):
        """Advance pending stores, falling back locally when checks fail or expire."""
        for handle, item in list(self._pending.items()):
            if item.response is None:
                if not item.future.done():
                    if self._core._clock() < item.deadline:
                        continue
                    self._finish_deposit(handle, item, item.blocks, ())
                    continue
                try:
                    item.response = item.future.result()["entries"]
                except Exception:
                    self._count("directory_failures")
                    self._finish_deposit(handle, item, item.blocks, ())
                    continue
            local, duplicate = {}, []
            waiting = busy = False
            by_source = defaultdict(list)
            generations = {}
            for key in item.blocks:
                entry = item.response.get(key.hex(), {})
                if entry.get("status") == "reserved":
                    self._tokens[key] = entry["token"]
                    local[key] = item.blocks[key]
                elif entry.get("status") == "ready":
                    for owner in entry.get("owners", ()):
                        by_source[owner["owner"]].append(key)
                        generations[owner["owner"]] = owner["generation"]
                elif (
                    entry.get("status") == "busy"
                    and self._core._clock() < item.deadline
                ):
                    waiting = busy = True
                else:
                    local[key] = item.blocks[key]
            confirmed = set()
            exact_waiting = False
            if by_source and item.exact_deadline is None:
                # Owner polling can resume long after the directory replied.
                # Give the first actual native probe one bounded stage budget.
                item.exact_deadline = (
                    self._core._clock() + self._core.config.operation_timeout_ms / 1000
                )
            for source, keys in by_source.items():
                statuses = self._core._remote_fw_dram.query_exact(
                    tuple(keys),
                    f"placement:{handle}",
                    source,
                    persistent_only=True,
                    expected_incarnation=generations[source],
                )
                for key, status in zip(keys, statuses, strict=True):
                    if status is QueryStatus.FETCHABLE:
                        confirmed.add(key)
                    elif status is QueryStatus.FETCHING:
                        exact_waiting = True
            if (waiting and self._core._clock() < item.deadline) or (
                exact_waiting
                and item.exact_deadline is not None
                and self._core._clock() < item.exact_deadline
            ):
                if busy and self._core._clock() >= item.retry_at:
                    item.retry_at = self._core._clock() + 0.025
                    item.future = self._client.submit(
                        "reserve",
                        keys=[k.hex() for k in item.blocks],
                        ttl_s=30,
                        owner_ttl_s=30,
                    )
                    item.response = None
                continue
            for key in item.blocks:
                if key in confirmed:
                    duplicate.append(key)
                else:
                    local[key] = item.blocks[key]
            self._finish_deposit(handle, item, local, duplicate)

    def _finish_deposit(self, handle, item, local, duplicate):
        self._pending.pop(handle)
        self._core._remote_fw_dram.discard_hint(f"placement:{handle}")
        self._count("duplicate_admissions_avoided", len(duplicate))
        if duplicate:
            if local:
                self._core._joined_completions[handle] = (set(item.blocks), {})
            success = OpEntryResult(OpEntryStatus.SUCCESS)
            self._core._complete(handle, dict.fromkeys(duplicate, success))
        if local:
            self._core._deposit_local(
                handle,
                local,
                no_evict=item.no_evict,
                hints=item.hints,
                declaration=item.layout,
            )
        elif not item.blocks:
            self._core._complete(handle, {})

    def inventory(self, keys, tier, removed):
        """Tell the directory only what native storage has made ready or removed."""
        if tier is not CacheTier.LOCAL_G2:
            return
        if removed:
            self._client.submit("remove", keys=[key.hex() for key in keys])
        else:
            entries = []
            for key in keys:
                token = self._tokens.pop(key, None)
                if token is not None:
                    entries.append(dict(key=key.hex(), token=token))
            if entries:
                self._client.submit("commit", entries=entries)
            # Announce also repairs an expired reservation after a slow copy.
            self._client.submit("announce", keys=[key.hex() for key in keys])

    def _scope(self, request_id):
        if request_id is None:
            return None
        return self._request_scopes.setdefault(request_id, object())

    def _eligible_sources(self, key, request_id, sources):
        missed = self._unavailable_owners.get((request_id, key), ())
        return tuple(source for source in sources if source not in missed)

    def query_exact(self, keys, request_id):
        """Check supplied keys at candidate workers without pinning or copying."""
        self._scope(request_id)
        exhausted = self._exhausted_keys.get(request_id, ())
        if any(key in exhausted for key in keys):
            active = tuple(key for key in keys if key not in exhausted)
            statuses = iter(self.query_exact(active, request_id) if active else ())
            return [
                QueryStatus.MISS if key in exhausted else next(statuses) for key in keys
            ]
        identity = (request_id, keys)
        pending = self._lookups.get(identity)
        if pending is None:
            self._lookups[identity] = self._client.submit(
                "lookup", keys=[key.hex() for key in keys]
            )
            for key in keys:
                self._key_lookup[(request_id, key)] = identity
            return [QueryStatus.FETCHING] * len(keys)
        if not pending.done():
            return [QueryStatus.FETCHING] * len(keys)
        try:
            entries = pending.result()["entries"]
        except Exception:
            self._count("directory_failures")
            entries = {}
        by_source = defaultdict(list)
        generations = {}
        for key in keys:
            for owner in entries.get(key.hex(), {}).get("owners", ()):
                by_source[owner["owner"]].append(key)
                generations[owner["owner"]] = owner["generation"]
        hint = getattr(self._core._remote_fw_dram, "_request_hints", {}).get(request_id)
        if hint is not None and hint.source is not None and not hint.failed:
            by_source[hint.source] = list(keys)
            generations.pop(hint.source, None)
        available = defaultdict(list)
        waiting = set()
        for source, source_keys in by_source.items():
            source_keys = [
                key
                for key in source_keys
                if source not in self._unavailable_owners.get((request_id, key), ())
            ]
            if not source_keys:
                continue
            statuses = self._core._remote_fw_dram.query_exact(
                tuple(source_keys),
                request_id,
                source,
                expected_incarnation=generations.get(source),
            )
            for key, status in zip(source_keys, statuses, strict=True):
                if status is QueryStatus.FETCHABLE:
                    available[key].append(source)
                elif status is QueryStatus.FETCHING:
                    waiting.add(key)
        result = []
        for key in keys:
            self._selected[(request_id, key)] = tuple(available[key])
            status = (
                QueryStatus.FETCHABLE
                if available[key]
                else QueryStatus.FETCHING
                if key in waiting
                else QueryStatus.MISS
            )
            result.append(status)
            self._statuses[(request_id, key)] = status
        return result

    def query(self, key, request_id):
        """Reuse lookup advice, but never let an old positive hide a known miss."""
        self._scope(request_id)
        if key in self._exhausted_keys.get(request_id, ()):
            return QueryStatus.MISS
        status = self._statuses.get((request_id, key))
        known_miss = bool(self._unavailable_owners.get((request_id, key)))
        if (
            status is not None
            and status is not QueryStatus.FETCHING
            and not (known_miss and status is QueryStatus.FETCHABLE)
        ):
            return status
        selected = self._eligible_sources(
            key, request_id, self._selected.get((request_id, key), ())
        )
        if selected:
            return QueryStatus.FETCHABLE
        identity = self._key_lookup.get((request_id, key))
        if identity is not None:
            statuses = self.query_exact(identity[1], request_id)
            return statuses[identity[1].index(key)]
        return QueryStatus.MISS

    def discard(self, request_id):
        """Forget this request's advice and invalidate its old completion tokens."""
        self._exhausted_keys.pop(request_id, None)
        self._request_scopes.pop(request_id, None)
        for identity in tuple(self._unavailable_owners):
            if identity[0] == request_id:
                del self._unavailable_owners[identity]
        for cache in (self._lookups, self._selected, self._statuses, self._key_lookup):
            for identity in tuple(cache):
                if identity[0] == request_id:
                    del cache[identity]

    def close(self):
        self._exhausted_keys.clear()
        self._unavailable_owners.clear()
        self._request_scopes.clear()
        self._client.close()

    def deliver(self, handle, blocks, request_id, deadline):
        """Group keys by eligible workers and start their native transfers."""
        self._scope(request_id)
        selected = {
            key: self._eligible_sources(
                key, request_id, self._selected.get((request_id, key), ())
            )
            for key in blocks
        }
        if not any(selected.values()):
            return False
        grouped = defaultdict(dict)
        for key, refs in blocks.items():
            grouped[selected[key]][key] = refs
        self._core._joined_completions.setdefault(handle, (set(blocks), {}))
        for sources, subset in grouped.items():
            self._start_delivery(handle, subset, request_id, deadline, sources)
        return True

    def _start_delivery(self, parent, blocks, request, deadline, sources):
        child = self._next_child
        self._next_child -= 1
        attempted = sources[0] if sources else None
        self._fanout[child] = (
            parent,
            blocks,
            request,
            deadline,
            sources[1:],
            attempted,
            self._scope(request),
        )
        remote = self._core._remote_fw_dram
        reason = remote._start_target_pull(
            blocks,
            request,
            deadline,
            child,
            local_fill=False,
            evict_on_finish=False,
            explicit_source=attempted,
        )
        if reason is not None:
            from ..backends.remote_ops import _failed_result

            self._core._complete(child, dict.fromkeys(blocks, _failed_result(reason)))

    def _remember_unavailable(self, request, key, attempted):
        if request is None:
            return
        if attempted is not None:
            # Endpoint-conservative for this request: a replacement incarnation
            # on the same URI is reconsidered only after request advice release.
            self._unavailable_owners.setdefault((request, key), set()).add(attempted)
            selected = self._eligible_sources(
                key, request, self._selected.get((request, key), ())
            )
            self._selected[(request, key)] = selected
            self._statuses.pop((request, key), None)
        hints = getattr(self._core._remote_fw_dram, "_request_hints", {})
        hint = hints.get(request)
        if hint is not None and hint.source == attempted:
            hints[request] = replace(hint, missing_keys=hint.missing_keys.union((key,)))

    def _remember_exhausted(self, request, key):
        if request is None:
            return
        self._exhausted_keys.setdefault(request, set()).add(key)
        self._selected.pop((request, key), None)
        self._statuses[(request, key)] = QueryStatus.MISS
        hints = getattr(self._core._remote_fw_dram, "_request_hints", {})
        hint = hints.get(request)
        if hint is not None:
            # Core.query() can also consult the router hint. Clear its positive
            # advice for this key so that fallback cannot resurrect FETCHABLE.
            hints[request] = replace(hint, missing_keys=hint.missing_keys.union((key,)))

    def complete(self, handle, entries):
        """Settle a child transfer and retry only keys definitively unavailable."""
        item = self._fanout.pop(handle, None)
        if item is None:
            return False
        parent, blocks, request, deadline, remaining, attempted, scope = item
        if request is not None and self._request_scopes.get(request) is not scope:
            # The native operation still settles its owned buffers, but retired
            # advice must not be recreated or poison a reused request ID.
            self._core._complete(parent, entries)
            return True
        retry, final = defaultdict(dict), {}
        for key, result in entries.items():
            if result.status is OpEntryStatus.UNAVAILABLE:
                self._remember_unavailable(request, key, attempted)
                eligible = self._eligible_sources(key, request, remaining)
                if eligible and self._core._clock() < deadline:
                    retry[eligible][key] = blocks[key]
                    continue
                # If time ran out with an untried candidate, retain progress:
                # the next delivery will skip the endpoint that already missed.
                # Also preserve candidates confirmed since this transfer began.
                if not eligible and not self._eligible_sources(
                    key, request, self._selected.get((request, key), ())
                ):
                    self._remember_exhausted(request, key)
            # FAILED/TIMEOUT/ABORTED do not prove a source miss or authorize
            # redirecting an uncertain native writer into the same buffer.
            final[key] = result
        if final:
            self._core._complete(parent, final)
        for sources, subset in retry.items():
            self._count("source_fallback_keys", len(subset))
            self._start_delivery(parent, subset, request, deadline, sources)
        return True
