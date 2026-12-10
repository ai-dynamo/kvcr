# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from concurrent.futures import Future
from types import SimpleNamespace

from kvcr.types import BlockKey, QueryStatus


def test_directory_failure_retains_and_persists_primary_source():
    from kvcr.runtime.placement import CoordinatedPlacement

    writes = []
    core = SimpleNamespace(
        config=SimpleNamespace(operation_timeout_ms=1000),
        _clock=lambda: 0,
        _deposit_local=lambda *args, **kwargs: writes.append((args, kwargs)),
        _remote_fw_dram=SimpleNamespace(discard_hint=lambda _: None),
    )
    future = Future()
    future.set_exception(ConnectionError("directory down"))
    placement = CoordinatedPlacement.__new__(CoordinatedPlacement)
    placement._exhausted_keys = {}
    placement._unavailable_owners, placement._request_scopes = {}, {}
    placement._core = core
    placement._pending = {}
    placement._tokens = {}
    placement._metrics = {}
    placement._statuses, placement._key_lookup = {}, {}
    placement._client = SimpleNamespace(submit=lambda *a, **k: future)
    blocks = {BlockKey(b"exact-group-key"): ["primary descriptor"]}
    placement.deposit(42, blocks, False, None, None)
    assert not writes
    placement.poll()
    assert writes[0][0] == (42, blocks)


def test_multiowner_metadata_checks_all_sources_without_bulk_transfer():
    from kvcr.runtime.placement import CoordinatedPlacement

    probes = []
    key = BlockKey(b"model-rank-group-key")

    def probe(keys, request, source, **kwargs):
        probes.append((keys, source))
        return [QueryStatus.MISS if source == "stale" else QueryStatus.FETCHABLE]

    future = Future()
    future.set_result(
        {
            "entries": {
                key.hex(): {
                    "status": "ready",
                    "owners": [
                        {"owner": "stale", "generation": "old"},
                        {"owner": "live", "generation": "new"},
                    ],
                }
            }
        }
    )
    placement = CoordinatedPlacement.__new__(CoordinatedPlacement)
    placement._exhausted_keys = {}
    placement._unavailable_owners, placement._request_scopes = {}, {}
    placement._core = SimpleNamespace(
        _remote_fw_dram=SimpleNamespace(query_exact=probe)
    )
    placement._lookups = {}
    placement._selected = {}
    placement._metrics = {}
    placement._statuses, placement._key_lookup = {}, {}
    placement._client = SimpleNamespace(submit=lambda *a, **k: future)
    assert placement.query_exact((key,), "r") == [QueryStatus.FETCHING]
    assert placement.query_exact((key,), "r") == [QueryStatus.FETCHABLE]
    assert probes == [((key,), "stale"), ((key,), "live")]
    assert placement._selected[("r", key)] == ("live",)


def test_reserved_admission_waits_for_real_persistence_and_publishes():
    from kvcr.runtime.placement import CoordinatedPlacement
    from kvcr.types import CacheTier

    writes, messages = [], []
    key = BlockKey(b"exact-key")
    future = Future()
    future.set_result({"entries": {key.hex(): {"status": "reserved", "token": "t"}}})

    def submit(op, **kw):
        messages.append((op, kw))
        return future

    placement = CoordinatedPlacement.__new__(CoordinatedPlacement)
    placement._exhausted_keys = {}
    placement._unavailable_owners, placement._request_scopes = {}, {}
    placement._core = SimpleNamespace(
        config=SimpleNamespace(operation_timeout_ms=1000),
        _clock=lambda: 0,
        _deposit_local=lambda *a, **kw: writes.append((a, kw)),
        _remote_fw_dram=SimpleNamespace(discard_hint=lambda _: None),
    )
    placement._pending, placement._tokens, placement._metrics = {}, {}, {}
    placement._client = SimpleNamespace(submit=submit)
    placement.deposit(4, {key: ["pin held"]}, False, None, None)
    placement.poll()
    assert writes[0][0] == (4, {key: ["pin held"]})
    assert [op for op, _ in messages] == ["reserve"]
    placement.inventory((key,), CacheTier.LOCAL_G2, False)
    assert ("commit", {"entries": [{"key": key.hex(), "token": "t"}]}) in messages


def test_duplicate_drop_requires_persisted_exact_key_not_transient_primary():
    from kvcr.runtime.placement import CoordinatedPlacement

    key = BlockKey(b"model-rank-group-key")
    future = Future()
    future.set_result(
        {
            "entries": {
                key.hex(): {
                    "status": "ready",
                    "owners": [{"owner": "peer", "generation": "generation"}],
                }
            }
        }
    )
    writes, probes = [], []

    def probe(keys, request, source, *, persistent_only, expected_incarnation):
        probes.append(persistent_only)
        return [QueryStatus.MISS]

    placement = CoordinatedPlacement.__new__(CoordinatedPlacement)
    placement._exhausted_keys = {}
    placement._unavailable_owners, placement._request_scopes = {}, {}
    placement._core = SimpleNamespace(
        config=SimpleNamespace(operation_timeout_ms=1000),
        _clock=lambda: 0,
        _deposit_local=lambda *a, **kw: writes.append((a, kw)),
        _remote_fw_dram=SimpleNamespace(query_exact=probe, discard_hint=lambda r: None),
    )
    placement._pending, placement._tokens, placement._metrics = {}, {}, {}
    placement._client = SimpleNamespace(submit=lambda *a, **kw: future)
    placement.deposit(4, {key: ["pin held"]}, False, None, None)
    placement.poll()
    assert probes == [True]
    assert writes[0][0][1] == {key: ["pin held"]}


def test_multiowner_delivery_joins_bytes_and_retries_only_unavailable():
    from kvcr.runtime.placement import CoordinatedPlacement
    from kvcr.types import OpEntryResult, OpEntryStatus

    placement = CoordinatedPlacement.__new__(CoordinatedPlacement)
    placement._exhausted_keys = {}
    placement._unavailable_owners, placement._request_scopes = {}, {}
    placement._fanout, placement._metrics = {}, {}
    placement._statuses, placement._key_lookup, placement._lookups = {}, {}, {}
    placement._next_child = -1
    key0, key1 = BlockKey(b"g0"), BlockKey(b"g1")
    placement._selected = {("r", key0): ("first", "fallback"), ("r", key1): ("other",)}
    pulls, returned = [], []

    def complete(handle, entries):
        if not placement.complete(handle, entries):
            returned.append((handle, entries))

    placement._core = SimpleNamespace(
        _next_op_handle=10,
        _joined_completions={},
        _clock=lambda: 0,
        _complete=complete,
        _remote_fw_dram=SimpleNamespace(
            _start_target_pull=lambda *a, **kw: pulls.append((a, kw))
        ),
    )
    blocks = {key0: ["dst0"], key1: ["dst1"]}
    assert placement.deliver(1, blocks, "r", 1)
    assert [kw["explicit_source"] for _, kw in pulls] == ["first", "other"]
    complete(-1, {key0: OpEntryResult(OpEntryStatus.UNAVAILABLE)})
    assert pulls[-1][1]["explicit_source"] == "fallback"
    assert not returned
    complete(-2, {key1: OpEntryResult(OpEntryStatus.SUCCESS)})
    complete(-3, {key0: OpEntryResult(OpEntryStatus.SUCCESS)})
    assert all(handle == 1 for handle, _ in returned)
    assert {key for _, entries in returned for key in entries} == {key0, key1}


def test_uncertain_or_failed_write_never_retries_into_destination():
    from kvcr.runtime.placement import CoordinatedPlacement
    from kvcr.types import OpEntryResult, OpEntryStatus

    placement = CoordinatedPlacement.__new__(CoordinatedPlacement)
    placement._exhausted_keys = {}
    placement._unavailable_owners, placement._request_scopes = {}, {}
    key = BlockKey(b"k")
    placement._fanout = {
        2: (
            1,
            {key: ["destination"]},
            "r",
            10,
            ("fallback",),
            "first",
            placement._scope("r"),
        )
    }
    returned = []
    placement._core = SimpleNamespace(
        _clock=lambda: 0, _complete=lambda *a: returned.append(a)
    )
    failure = OpEntryResult(OpEntryStatus.FAILED, reason="transfer_failed")
    assert placement.complete(2, {key: failure})
    assert returned == [(1, {key: failure})]
