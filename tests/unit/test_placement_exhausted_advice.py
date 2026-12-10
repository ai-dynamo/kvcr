# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Definitive exhausted-owner misses must terminate request-scoped advice."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from kvcr.runtime.placement import CoordinatedPlacement
from kvcr.types import BlockKey, OpEntryResult, OpEntryStatus, QueryStatus


def placement():
    p = CoordinatedPlacement.__new__(CoordinatedPlacement)
    p._exhausted_keys = {}
    p._unavailable_owners, p._request_scopes = {}, {}
    p._lookups, p._selected, p._statuses, p._key_lookup = {}, {}, {}, {}
    p._fanout, p._metrics = {}, {}
    p._next_child = -1
    messages, completed, pulls, probes = [], [], [], []
    key = BlockKey(b"full-group-key")
    future = Future()
    future.set_result(
        {
            "entries": {
                key.hex(): {
                    "status": "ready",
                    "owners": [{"owner": "stale", "generation": "gen"}],
                }
            }
        }
    )
    p._client = SimpleNamespace(
        submit=lambda *a, **k: messages.append((a, k)) or future, close=lambda: None
    )
    p._core = SimpleNamespace(
        _clock=lambda: 0,
        _joined_completions={},
        _complete=lambda *a: completed.append(a),
        _remote_fw_dram=SimpleNamespace(
            query_exact=lambda *a, **k: (
                probes.append((a, k)) or [QueryStatus.FETCHABLE] * len(a[0])
            ),
            _start_target_pull=lambda *a, **k: pulls.append((a, k)),
        ),
    )
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHING]
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHABLE]
    return p, key, messages, completed, pulls, probes


def exhausted(p, key, status=OpEntryStatus.UNAVAILABLE, remaining=()):
    p._fanout[12] = (
        1,
        {key: ["dst"]},
        "request",
        10,
        remaining,
        "stale",
        p._scope("request"),
    )
    assert p.complete(12, {key: OpEntryResult(status)})


def test_definitive_exhaustion_masks_both_cached_query_paths_without_new_probe():
    p, key, messages, completed, _, probes = placement()
    exhausted(p, key)
    before = (len(messages), len(probes))
    for _ in range(5):
        assert p.query(key, "request") is QueryStatus.MISS
        assert p.query_exact((key,), "request") == [QueryStatus.MISS]
    assert before == (len(messages), len(probes))
    assert completed[0][1][key].status is OpEntryStatus.UNAVAILABLE


def test_alternate_owner_success_is_not_prematurely_marked_missing():
    p, key, _, completed, pulls, _ = placement()
    p._selected[("request", key)] = ("stale", "alternate")
    future = Future()
    future.set_result(
        {
            "entries": {
                key.hex(): {
                    "status": "ready",
                    "owners": [
                        {"owner": "stale", "generation": "gen"},
                        {"owner": "alternate", "generation": "other-gen"},
                    ],
                }
            }
        }
    )
    p._lookups[("request", (key,))] = future
    exhausted(p, key, remaining=("alternate",))
    assert not completed and pulls[-1][1]["explicit_source"] == "alternate"
    assert p.query(key, "request") is QueryStatus.FETCHABLE
    child = next(iter(p._fanout))
    assert p.complete(child, {key: OpEntryResult(OpEntryStatus.SUCCESS)})
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHABLE]
    assert completed[0][1][key].success


@pytest.mark.parametrize(
    "status", [OpEntryStatus.FAILED, OpEntryStatus.TIMEOUT, OpEntryStatus.ABORTED]
)
def test_uncertain_or_fault_results_never_become_definitive_miss_or_retry(status):
    p, key, _, completed, pulls, _ = placement()
    exhausted(p, key, status, remaining=("alternate",))
    assert not pulls and completed[0][1][key].status is status
    assert p.query(key, "request") is QueryStatus.FETCHABLE
    assert p.query_exact((key,), "request") == [QueryStatus.FETCHABLE]
    assert not p._exhausted_keys and not p._unavailable_owners


def test_partial_exhaustion_masks_only_missing_keys_and_preserves_input_order():
    p, key, _, _, _, _ = placement()
    other = BlockKey(b"other-group-key")
    p._statuses[("request", other)] = QueryStatus.FETCHABLE
    p._client.submit = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("all-miss should not probe")
    )
    exhausted(p, key)
    assert p.query(other, "request") is QueryStatus.FETCHABLE
    assert p.query_exact((key, key), "request") == [QueryStatus.MISS, QueryStatus.MISS]
    # A separate exact subset can still resolve while exhausted keys stay MISS.
    future = Future()
    future.set_result(
        {
            "entries": {
                other.hex(): {
                    "status": "ready",
                    "owners": [{"owner": "new", "generation": "new-gen"}],
                }
            }
        }
    )
    p._client.submit = lambda *a, **k: future
    assert p.query_exact((key, other), "request") == [
        QueryStatus.MISS,
        QueryStatus.FETCHING,
    ]
    assert p.query_exact((key, other), "request") == [
        QueryStatus.MISS,
        QueryStatus.FETCHABLE,
    ]


def test_request_discard_clears_negative_and_all_advisory_entries():
    p, key, _, _, _, _ = placement()
    exhausted(p, key)
    p.discard("request")
    assert not p._exhausted_keys
    assert not p._selected and not p._statuses and not p._lookups and not p._key_lookup
    assert p.query_exact((key,), "new-request") == [QueryStatus.FETCHING]
    assert p.query_exact((key,), "new-request") == [QueryStatus.FETCHABLE]


def test_close_clears_exhausted_state():
    p, key, _, _, _, _ = placement()
    exhausted(p, key)
    p.close()
    assert not p._exhausted_keys


def test_exhaustion_reconciles_only_that_key_in_original_router_hint():
    from kvcr.backends.remote_fw_dram import _RequestHint

    p, key, _, _, _, _ = placement()
    other = BlockKey(b"other-key")
    hint = _RequestHint(source="stale", block_hashes=frozenset({1}), submitted_at=None)
    p._core._remote_fw_dram._request_hints = {"request": hint}
    exhausted(p, key)
    current = p._core._remote_fw_dram._request_hints["request"]
    assert (
        current.missing_keys == frozenset({key}) and other not in current.missing_keys
    )
    assert current.source == hint.source and not current.failed


def test_untried_alternate_after_deadline_does_not_create_exhaustion():
    p, key, _, completed, pulls, _ = placement()
    p._core._clock = lambda: 11
    exhausted(p, key, remaining=("untried-alternate",))
    assert completed and not pulls and not p._exhausted_keys


def test_anonymous_operation_does_not_create_unbounded_global_negative_advice():
    p, key, _, _, _, _ = placement()
    p._fanout[12] = (1, {key: ["dst"]}, None, 10, (), "stale", None)
    assert p.complete(12, {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert not p._exhausted_keys


def test_every_alternate_must_definitively_miss_before_key_is_exhausted():
    p, key, _, completed, _, _ = placement()
    exhausted(p, key, remaining=("alternate",))
    assert not completed and not p._exhausted_keys
    child = next(iter(p._fanout))
    p.complete(child, {key: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert p.query(key, "request") is QueryStatus.MISS
    assert p.query_exact((key,), "request") == [QueryStatus.MISS]
