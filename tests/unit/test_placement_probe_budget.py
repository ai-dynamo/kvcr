# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Placement stages have bounded budgets measured from their actual dispatch."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from kvcr.runtime.placement import CoordinatedPlacement
from kvcr.types import BlockKey, QueryStatus


def make_placement(entry):
    clock = [0.0]
    future = Future()
    future.set_result({"entries": {"6b": entry}})
    writes, probes, messages = [], [], []
    status = [QueryStatus.FETCHING]

    def probe(*args, **kwargs):
        probes.append((clock[0], args, kwargs))
        return list(status)

    def submit(op, **kwargs):
        messages.append((clock[0], op, kwargs))
        return future

    p = CoordinatedPlacement.__new__(CoordinatedPlacement)
    p._exhausted_keys = {}
    p._unavailable_owners, p._request_scopes = {}, {}
    p._core = SimpleNamespace(
        config=SimpleNamespace(operation_timeout_ms=1000),
        _clock=lambda: clock[0],
        _deposit_local=lambda *a, **kw: writes.append((a, kw)),
        _remote_fw_dram=SimpleNamespace(query_exact=probe, discard_hint=lambda _: None),
        _complete=lambda *a: None,
    )
    p._pending, p._tokens, p._metrics = {}, {}, {}
    p._client = SimpleNamespace(submit=submit)
    p.deposit(7, {BlockKey(b"k"): ["native source pin"]}, False, None, None)
    return p, clock, status, writes, probes, messages, future


READY = {"status": "ready", "owners": [{"owner": "peer", "generation": "gen"}]}


def test_expired_directory_budget_does_not_expire_newly_dispatched_exact_probe():
    p, clock, status, writes, probes, _, _ = make_placement(READY)
    clock[0] = 10
    p.poll()
    assert not writes and 7 in p._pending
    assert len(probes) == 1 and probes[0][2]["persistent_only"]
    status[0] = QueryStatus.FETCHABLE
    clock[0] = 10.1
    p.poll()
    assert not writes and not p._pending
    assert p._metrics["duplicate_admissions_avoided"] == 1


def test_exact_stage_deadline_is_not_rebased_by_repeated_owner_polls():
    p, clock, _, writes, _, _, _ = make_placement(READY)
    clock[0] = 10
    p.poll()
    for now in [10.25, 10.5, 10.99]:
        clock[0] = now
        p.poll()
        assert not writes
    clock[0] = 11
    p.poll()
    assert len(writes) == 1 and not p._pending
    assert p._metrics["duplicate_admissions_avoided"] == 0


@pytest.mark.parametrize("entry", [{"status": "busy"}, {"status": "absent"}])
def test_busy_or_absent_directory_entry_still_falls_back_by_enqueue_deadline(entry):
    p, clock, _, writes, probes, _, _ = make_placement(entry)
    clock[0] = 1.1
    p.poll()
    assert len(writes) == 1 and not p._pending and not probes


def test_unfinished_directory_future_keeps_original_bounded_fallback():
    p, clock, _, writes, probes, _, _ = make_placement(READY)
    p._pending[7].future = Future()
    clock[0] = 1.1
    p.poll()
    assert len(writes) == 1 and not probes


def test_directory_failure_still_falls_back_without_exact_stage():
    p, _, _, writes, probes, _, _ = make_placement(READY)
    future = Future()
    future.set_exception(ConnectionError("down"))
    p._pending[7].future = future
    p.poll()
    assert len(writes) == 1 and not probes
    assert p._metrics["directory_failures"] == 1


def test_missing_persistent_key_still_falls_back_immediately():
    p, _, status, writes, probes, _, _ = make_placement(READY)
    status[0] = QueryStatus.MISS
    p.poll()
    assert len(writes) == 1 and len(probes) == 1 and not p._pending
