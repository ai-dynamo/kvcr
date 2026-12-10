# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Known-unavailable endpoints cannot restart every fresh request fanout."""

from concurrent.futures import Future

from test_placement_exhausted_advice import placement

from kvcr.types import OpEntryResult, OpEntryStatus, QueryStatus


def setup():
    p, key, messages, completed, pulls, probes = placement()
    p._unavailable_owners = {}
    p._selected[("request", key)] = ("stale", "alternate")
    future = Future()
    future.set_result(
        {
            "entries": {
                key.hex(): {
                    "status": "ready",
                    "owners": [
                        {"owner": "stale", "generation": "g1"},
                        {"owner": "alternate", "generation": "g2"},
                    ],
                }
            }
        }
    )
    p._lookups[("request", (key,))] = future
    return p, key, messages, completed, pulls, probes


def fail_first_after_deadline(p, key):
    assert p.deliver(1, {key: ["dst"]}, "request", 1)
    child = next(iter(p._fanout))
    p._core._clock = lambda: 2
    p.complete(child, {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})


def test_delayed_first_owner_is_not_retried_in_next_fresh_fanout():
    p, key, _, _, pulls, _ = setup()
    fail_first_after_deadline(p, key)
    assert not p._exhausted_keys, "alternate was never tried"
    assert p.query(key, "request") is QueryStatus.FETCHABLE
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHABLE]
    assert p.deliver(2, {key: ["dst"]}, "request", 20)
    assert pulls[-1][1]["explicit_source"] == "alternate"
    child = next(iter(p._fanout))
    p.complete(child, {key: OpEntryResult(OpEntryStatus.SUCCESS)})
    assert not p._exhausted_keys


def test_cached_metadata_and_selected_tuple_cannot_resurrect_known_miss():
    p, key, _, _, pulls, probes = setup()
    fail_first_after_deadline(p, key)
    p._selected[("request", key)] = ("stale", "alternate")
    p._statuses[("request", key)] = QueryStatus.FETCHABLE
    before = len(probes)
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHABLE]
    assert all(call[0][2] != "stale" for call in probes[before:])
    assert p._selected[("request", key)] == ("alternate",)
    p.deliver(2, {key: ["dst"]}, "request", 20)
    assert pulls[-1][1]["explicit_source"] == "alternate"


def test_attempted_endpoint_is_immutable_when_selected_metadata_changes():
    p, key, _, _, pulls, _ = setup()
    p.deliver(1, {key: ["dst"]}, "request", 1)
    child = next(iter(p._fanout))
    assert pulls[-1][1]["explicit_source"] == "stale"
    p._selected[("request", key)] = ("newer", "stale", "alternate")
    p._core._clock = lambda: 2
    p.complete(child, {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert p._unavailable_owners[("request", key)] == {"stale"}
    assert p._selected[("request", key)] == ("newer", "alternate")


def test_all_owners_definitively_missing_across_fanouts_eventually_returns_miss():
    p, key, _, _, pulls, _ = setup()
    fail_first_after_deadline(p, key)
    p.deliver(2, {key: ["dst"]}, "request", 20)
    assert pulls[-1][1]["explicit_source"] == "alternate"
    p.complete(next(iter(p._fanout)), {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert p.query(key, "request") is QueryStatus.MISS
    assert p.query_exact((key,), "request") == [QueryStatus.MISS]
    assert p._unavailable_owners[("request", key)] == {"stale", "alternate"}


def test_same_endpoint_new_generation_is_conservative_until_next_request():
    p, key, _, _, _, probes = setup()
    fail_first_after_deadline(p, key)
    future = Future()
    future.set_result(
        {
            "entries": {
                key.hex(): {
                    "status": "ready",
                    "owners": [
                        {"owner": "stale", "generation": "replacement-generation"}
                    ],
                }
            }
        }
    )
    p._lookups[("request", (key,))] = future
    assert p.query_exact((key,), "request") == [QueryStatus.MISS]
    p.discard("request")
    assert not p._unavailable_owners
    p._client.submit = lambda *a, **k: future
    assert p.query_exact((key,), "next-request") == [QueryStatus.FETCHING]
    assert p.query_exact((key,), "next-request") == [QueryStatus.FETCHABLE]
    assert probes[-1][1]["expected_incarnation"] == "replacement-generation"


def test_close_releases_endpoint_miss_memo():
    p, key, _, _, _, _ = setup()
    fail_first_after_deadline(p, key)
    assert p._unavailable_owners
    p.close()
    assert not p._unavailable_owners


def test_late_completion_after_discard_only_settles_parent_without_new_advice():
    p, key, _, completed, pulls, _ = setup()
    p.deliver(1, {key: ["dst"]}, "request", 10)
    child = next(iter(p._fanout))
    p.discard("request")
    before = len(pulls)
    p.complete(child, {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert completed[-1][0] == 1 and len(pulls) == before
    assert not p._exhausted_keys and not p._unavailable_owners


def test_late_old_scope_cannot_poison_new_scope_with_same_request_id():
    from kvcr.backends.remote_fw_dram import _RequestHint

    p, key, _, completed, _, _ = setup()
    p.deliver(1, {key: ["dst"]}, "request", 10)
    child = next(iter(p._fanout))
    p.discard("request")
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHING]
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHABLE]
    hint = _RequestHint(source="stale", block_hashes=frozenset({1}), submitted_at=None)
    p._core._remote_fw_dram._request_hints = {"request": hint}
    p.complete(child, {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert completed[-1][0] == 1
    assert p.query(key, "request") is QueryStatus.FETCHABLE
    assert p._core._remote_fw_dram._request_hints["request"] is hint
    assert not p._exhausted_keys and not p._unavailable_owners


def test_new_distinct_confirmed_owner_is_not_hidden_by_old_fanout_exhaustion():
    p, key, _, _, pulls, _ = setup()
    p._selected[("request", key)] = ("stale",)
    p.deliver(1, {key: ["dst"]}, "request", 10)
    child = next(iter(p._fanout))
    p._selected[("request", key)] = ("stale", "new-confirmed")
    p.complete(child, {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert not p._exhausted_keys
    assert p.query(key, "request") is QueryStatus.FETCHABLE
    p.deliver(2, {key: ["dst"]}, "request", 20)
    assert pulls[-1][1]["explicit_source"] == "new-confirmed"


def test_unconfirmed_pending_alternative_is_conservatively_forgone_until_release():
    p, key, _, _, _, _ = setup()
    p._core._remote_fw_dram.query_exact = lambda keys, request, source, **kw: (
        [QueryStatus.FETCHABLE if source == "stale" else QueryStatus.FETCHING]
        * len(keys)
    )
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHABLE]
    assert p._selected[("request", key)] == ("stale",)
    p.deliver(1, {key: ["dst"]}, "request", 10)
    p.complete(next(iter(p._fanout)), {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert p.query_exact((key,), "request") == [QueryStatus.MISS]
    p.discard("request")
    assert not p._exhausted_keys and not p._unavailable_owners
