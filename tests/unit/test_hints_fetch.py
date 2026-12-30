# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Request advice and independent prefetch/move hint execution."""

import threading
from collections import deque
from functools import partial
from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock, Mock

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _await_control_turn,
    _ConstantHashAdapter,
    _decode_control_message,
    _HintAction,
    _HintEnvelope,
    _invalidate,
    _new_kvcr,
    _poll_until,
    _record_hint_results,
    _router_hint,
    _wait_until,
)
from test_kvcr_remote_target import _Pair

from kvcr.backends.local_disk import _G3Residency
from kvcr.backends.remote_ops import _FetchGroup, _KeysToFetch, _TargetPullOp
from kvcr.config import KVCRConfig, RemoteFWDramOptions
from kvcr.hints.dispatcher import _INBOX_CAPACITY, _LOGGED_HANDLER_ERRORS
from kvcr.hints.hint_handler import _IndependentHintHandler
from kvcr.hints.hint_types import _KVInvalidateHint
from kvcr.hints.parser import _LOGGED_HINT_ISSUES
from kvcr.hints.results import HintResult, HintStatus
from kvcr.runtime.core import _KVCRCore
from kvcr.runtime.progress import _wait_for_wake
from kvcr.service.recovery_journal import _attach_journal, _decode_recovery_record
from kvcr.types import BlockKey, CacheTier, InventoryEvent, OpEntryStatus, QueryStatus


@pytest.fixture(autouse=True)
def _reset_once_logs():
    # Once-per-issue warnings are process-global; reset so tests that count
    # warnings do not depend on run order.
    _LOGGED_HANDLER_ERRORS.clear()
    _LOGGED_HINT_ISSUES.clear()


def _take(results) -> list[tuple[str | None, HintStatus, str | None]]:
    """Statuses reported since the previous take."""
    taken = [(r.action_id, r.status, r.reason) for r in results]
    results.clear()
    return taken


def _key(block_hash: int) -> BlockKey:
    return BlockKey(block_hash.to_bytes(8, "big"))


def _fetch_kvcr(monkeypatch):
    kvcr = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        FakeBytesControl(),
        KVCRConfig(nixl_agent_name="target", pool_layouts=[("", 16)]),
        remote_options=RemoteFWDramOptions(
            eager_ctrl_connect=False, opportunistic_query=False
        ),
    )
    return kvcr, _record_hint_results(monkeypatch, kvcr)


def _fetch(action_id: str, source: str, hashes, action_type="kv.fetch") -> _HintAction:
    return _HintAction(
        action_id, action_type, "1.0",
        {"source_control_endpoint": source, "block_hashes": list(hashes)},
    )  # fmt: skip


def _independent(action_id: str, destination: str, hashes, action_type) -> _HintAction:
    return _HintAction(
        action_id, action_type, "1.0",
        {"destination_control_endpoint": destination, "block_hashes": list(hashes)},
    )  # fmt: skip


def _envelope(*hints: _HintAction) -> _HintEnvelope:
    return _HintEnvelope("0.1", "m1", list(hints))


_FETCHABLE = (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
_MISS = (QueryStatus.MISS, None)
_HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)


@pytest.mark.parametrize(
    "no_retain,expected", [(None, {1}), (False, set()), (True, {1, 2})]
)
def test_fetch_hint_without_managed_dram(monkeypatch, no_retain, expected):
    kvcr, results = _fetch_kvcr(monkeypatch)
    assert kvcr._core._local_dram is None
    kvcr._core._no_retain.add(1)
    hint = _router_hint("tcp://a:1", (1, 2))
    if no_retain is not None:
        hint.actions[0].payload["no_retain"] = no_retain
    with monkeypatch.context() as patch:
        lock = MagicMock()
        patch.setattr(kvcr._core, "_state_lock", lock)
        kvcr.submit_hint(hint, "req")
        assert lock.mock_calls == []

    assert kvcr._core._no_retain == expected
    assert kvcr.query((_key(1),), "req") == [_FETCHABLE]
    assert [(r.status, r.request_id) for r in results] == [(HintStatus.ACCEPTED, "req")]
    kvcr.submit_hint(_router_hint("tcp://b:1"), "req")  # Conflicting source.
    kvcr.discard_hint("req")
    assert kvcr._core._no_retain == expected


def test_independent_hint_on_a_request_wakes_progress(monkeypatch):
    idle = threading.Event()

    def wait_for_input(_control, wake_fd, _timeout):
        idle.set()
        return _wait_for_wake(wake_fd, 5)

    monkeypatch.setattr(FakeBytesControl, "wait_for_input", wait_for_input)
    kvcr, results = _fetch_kvcr(monkeypatch)
    assert idle.wait(2)
    kvcr.submit_hint(_router_hint(None, action_type="kv.invalidate"), "req")
    _wait_until(lambda: results)  # Within its second, not the wait's five.


@pytest.mark.parametrize("one_envelope", [True, False], ids=["envelope", "calls"])
@pytest.mark.parametrize(
    ("second_source", "expected"),
    [("tcp://a:1", [_MISS, _FETCHABLE]), ("tcp://b:1", [_MISS, _MISS])],
    ids=["same_source_replaces", "other_source_fails"],
)
def test_second_fetch_for_a_request(monkeypatch, one_envelope, second_source, expected):
    kvcr, results = _fetch_kvcr(monkeypatch)
    first, second = _fetch("a1", "tcp://a:1", [1]), _fetch("a2", second_source, [2])
    second.payload["no_retain"] = True  # Applied whether the store replaces or fails.
    for hints in [(first, second)] if one_envelope else [(first,), (second,)]:
        kvcr.submit_hint(_envelope(*hints), "req")
    # The store's rules apply within an envelope as across calls, and it reports
    # neither the replacement nor the failure.
    assert _take(results) == [
        ("a1", HintStatus.ACCEPTED, None),
        ("a2", HintStatus.ACCEPTED, None),
    ]
    assert kvcr.query((_key(1), _key(2)), "req") == expected
    assert kvcr._core._no_retain == {2}


def test_mixed_valid_and_unknown_hints(monkeypatch):
    kvcr, results = _fetch_kvcr(monkeypatch)
    kvcr.submit_hint(
        _envelope(
            _fetch("a1", "tcp://a:1", [1]),
            _HintAction("f1", "kv.future_action", "1.0", {}),
        ),
        "req",
    )
    assert kvcr.query((_key(1),), "req") == [_FETCHABLE]
    assert set(_take(results)) == {
        ("a1", HintStatus.ACCEPTED, None),
        ("f1", HintStatus.REJECTED, "unsupported_action_type"),
    }


def test_all_invalid_envelope_does_not_raise_from_submit_hint(monkeypatch):
    kvcr, results = _fetch_kvcr(monkeypatch)
    bad = _HintAction("a1", "kv.fetch", "1.0", {"block_hashes": []})
    kvcr.submit_hint(_envelope(bad), "req")
    assert [r.status for r in results] == [HintStatus.REJECTED]


def test_fetch_hint_without_request_id_is_accepted(monkeypatch):
    kvcr, results = _fetch_kvcr(monkeypatch)
    envelope = _router_hint("tcp://a:1", (1,))
    envelope.actions[0].payload.update(scope="independent", mode="move")
    kvcr.submit_hint(envelope)
    assert [(r.status, r.request_id) for r in results] == [(HintStatus.ACCEPTED, None)]
    assert not kvcr._core._remote_fw_dram._request_hints
    assert not kvcr._core._hints_dispatcher._inbox


_KEY = _key(123) + b"full-key-with-group"
_TAIL_KEY = _key(124) + b"tail-piece-key"


def _group(**changes):
    return msgspec.structs.replace(
        _FetchGroup(keys=(_KEY,), block_hashes=(123,), key_layout=("",), sizes=(16,)),
        **changes,
    )


@pytest.fixture
def pair(monkeypatch):
    """The source holds _KEY and both peers record their hint results."""
    pair = _Pair()
    pair.source.deposit(_KEY)
    pair.source_reports, pair.target_reports = (
        _record_hint_results(monkeypatch, peer.kvcr)
        for peer in (pair.source, pair.target)
    )
    return pair


def _submit(pair, action, carrier=None, hashes=(123,)):
    """Submit to the source and await admission without owner polling."""
    hint = _independent("action", pair.target.control.endpoint, hashes, action)
    before = len(pair.source_reports)
    pair.source.kvcr.submit_hint(_envelope(hint), carrier)
    _wait_until(lambda: len(pair.source_reports) > before)


def _idle(pair, *, poll=True):
    pair.until(pair.idle, poll=poll)
    for peer in (pair.source, pair.target):
        core = peer.kvcr._core
        assert not core._local_dram._pools._public_claims
        assert not core._framework_pin_keys and not core._local_dram_sources_by_op
        for record in core._block_record_map.values():
            if record.local_dram is not None:
                assert (
                    record.local_dram.claim_count
                    == record.local_dram.source_readers
                    == 0
                )
    assert not pair.target.results


@pytest.mark.parametrize("operation", ["fetch", "deliver"])
@pytest.mark.parametrize("succeeds", [False, True])
def test_evict_on_fetch_filters_hashes_and_handles_transfer_failure(
    pair, operation, succeeds
):
    source, target = pair.source, pair.target
    source.deposit(_TAIL_KEY, 1)
    marked = target.kvcr._core._no_retain
    remote = target.kvcr._core._remote_fw_dram
    remote._options = msgspec.structs.replace(remote._options, opportunistic_query=True)
    hint = _fetch("action", source.control.endpoint, [123], "kv.evict_on_fetch")
    hint.payload["no_retain"] = True
    target.kvcr.submit_hint(_envelope(hint), "req")
    assert marked == {123}
    blocks = {_KEY: [target.ref()], _TAIL_KEY: [target.ref(1)]}
    writes = len(source.agent.xfers)
    handle = getattr(target.kvcr, operation)(blocks, "req")
    pair.until(lambda: len(source.agent.xfers) > writes)
    if operation == "fetch":
        hint.payload["no_retain"] = False
        target.kvcr.submit_hint(_envelope(hint), "req")
    else:
        target.kvcr.discard_hint("req")
    expected = set() if operation == "fetch" else {123}
    assert marked == expected
    target.kvcr._core._clock = lambda: 0.9
    source.agent.state = "DONE" if succeeds else "ERR"
    if not succeeds:
        pair.until(lambda: bool(source.agent.sent_notifs))
        source.agent.state = "DONE"  # Native cleanup settles after reporting failure.
    pair.until(lambda: handle in target.results and pair.idle())
    results = target.results.pop(handle)
    assert results[_KEY].success is succeeds and not results[_TAIL_KEY].success
    assert marked == expected
    if operation == "deliver":
        # Never attempted, whatever happened to the block that was.
        assert results[_TAIL_KEY].reason == "hint_unavailable"
    kept = (QueryStatus.HIT, CacheTier.LOCAL_G2)
    assert source.kvcr.query(blocks) == [_MISS if succeeds else kept, kept]
    claim = results[_KEY].release_handle
    if claim is not None:
        assert target.kvcr.release([claim]) == [(claim, True)]
    _idle(pair)


@pytest.mark.parametrize(
    "source_pieces,pieces",
    [(2, (0,)), (1, (0,)), (2, (0, 1)), (2, (1, 0))],
    ids=["move-between-layers", "partial-source", "whole-key", "reordered"],
)
def test_evict_on_fetch_delivery_removes_only_complete_keys(
    source_pieces, pieces, monkeypatch
):
    pair = _Pair(
        source_config=KVCRConfig("source", [("", 16)], partial_delivery_grace_ms=10)
    )
    source, target = pair.source, pair.target
    source.agent.state = "DONE"
    layout = ["", ":tail"]
    refs = [source.ref(), source.ref(1, ":tail")][:source_pieces]
    stored = source.kvcr.deposit({_KEY: refs}, expected_layout=layout)
    assert dict(_poll_until(source.kvcr, bool))[stored][_KEY].success
    hint = _fetch("action", source.control.endpoint, [123], "kv.evict_on_fetch")
    target.kvcr.submit_hint(_envelope(hint), "req")
    destinations = [target.ref(i, layout[piece]) for i, piece in enumerate(pieces)]
    handle = target.kvcr.deliver({_KEY: destinations}, "req")
    pair.until(lambda: handle in target.results and pair.idle())
    assert target.results.pop(handle)[_KEY].success
    pair.until(lambda: (source.kvcr.query([_KEY]) == [_MISS]) is (len(pieces) == 2))
    if len(pieces) == source_pieces:
        _idle(pair)
        return

    # Another layer remains. Admit the move now and finish it after grace expires.
    pair.source_reports = _record_hint_results(monkeypatch, source.kvcr)
    reports = _record_hint_results(monkeypatch, target.kvcr)
    source.agent.state = "PROC"
    before = len(source.agent.transfers)
    _submit(pair, "kv.move")
    pair.until(lambda: len(source.agent.transfers) > before)
    source.now = 0.020
    source.agent.state = "DONE"
    pair.until(lambda: reports and pair.idle())
    assert reports[-1].status is HintStatus.COMPLETED
    assert target.local.raw == source.primary.raw[:16] + source.pieces.raw[16:]
    assert source.kvcr.query([_KEY]) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]

    # The same request must still be able to read the next layer from the source.
    before = len(source.agent.transfers)
    tail = target.kvcr.deliver({_KEY: [target.ref(0, ":tail")]}, "req")
    pair.until(lambda: tail in target.results)
    assert target.results.pop(tail)[_KEY].success
    assert len(source.agent.transfers) == before + 1
    assert target.pieces.raw[:16] == source.pieces.raw[16:]
    _idle(pair)


@pytest.mark.parametrize("move", [False, True], ids=["evict_on_fetch", "move"])
@pytest.mark.parametrize("ack", ["lost", "delayed_owner", "partial"])
def test_source_eviction_waits_for_destination_acceptance(pair, monkeypatch, move, ack):
    source, target = pair.source, pair.target
    source.deposit(_TAIL_KEY, 1)
    keys = (_KEY, _TAIL_KEY)
    core = target.kvcr._core
    endpoint = source.control.endpoint
    hint = _fetch("action", endpoint, (123, 124), "kv.evict_on_fetch")
    target.kvcr.submit_hint(_envelope(hint), "req")
    held, send = [], target.control.send

    def hold_ack(endpoint, raw):
        message = _decode_control_message(raw)
        if message["type"] == "write_accepted":
            held.append(message)
            return True
        return send(endpoint, raw)

    finish = core._remote_fw_dram._finish_target_pull

    def finish_at_owner(op):
        assert op.success  # Native success is already queued for the owner.
        if ack == "delayed_owner":
            core._clock = lambda: op.deadline + 1
            core._local_dram._expire_pending_ops(core._clock())
        elif ack == "partial":
            core._local_dram.discard_fill((_TAIL_KEY,))
        finish(op)

    monkeypatch.setattr(target.control, "send", hold_ack)
    monkeypatch.setattr(core._remote_fw_dram, "_finish_target_pull", finish_at_owner)
    handle = core.fetch(
        keys, "req", source_endpoint=endpoint if move else None, move=move
    )
    source.agent.state = "DONE"
    pair.until(lambda: handle in target.results and held)
    results = target.results.pop(handle)
    accepted = keys[:1] if ack == "partial" else keys
    assert {key for key, result in results.items() if result.success} == set(accepted)
    [message] = held
    assert set(message["keys"]) == set(accepted)
    for key in keys:
        residency = source.kvcr._core._block_record_map[key].local_dram
        assert residency is not None and residency.source_readers == 0
    if ack == "lost":
        source.kvcr._core._clock = lambda: 100
    else:
        # Stale destination/source incarnations must not consume the one ACK slot.
        source.control.incoming.extend(
            msgspec.msgpack.encode(dict(message, **{field: "stale", "keys": ()}))
            for field in ("sender_incarnation", "source_incarnation")
        )
        source.control.incoming.append(msgspec.msgpack.encode(message))
    claims = [results[key].release_handle for key in accepted]
    assert target.kvcr.release(claims) == [(claim, True) for claim in claims]
    _idle(pair)
    expected = [
        _MISS
        if key in accepted and ack != "lost"
        else (QueryStatus.HIT, CacheTier.LOCAL_G2)
        for key in keys
    ]
    assert source.kvcr.query(keys) == expected
    # Duplicate/late ACKs cannot remove keys rejected by the owner or reopened.
    source.control.incoming.append(msgspec.msgpack.encode(dict(message, keys=keys)))
    pair.until(lambda: not source.control.incoming)
    assert source.kvcr.query(keys) == expected


@pytest.mark.parametrize(
    "existing,protected", [(False, False), (False, True), (True, False), (True, True)]
)
def test_independent_no_retain_controls_full_and_partial_deposits(
    pair, existing, protected, caplog
):
    target, core = pair.target, pair.target.kvcr._core
    kvcr, layout = target.kvcr, ["", ":tail"]

    def submit(hint, status=HintStatus.COMPLETED):
        before = len(pair.target_reports)
        kvcr.submit_hint(_envelope(hint), "unrelated-request")
        _wait_until(lambda: len(pair.target_reports) == before + 1)
        assert pair.target_reports[-1].status is status
        assert pair.target_reports[-1].request_id == "unrelated-request"

    target.agent.state = "DONE"
    if existing:
        handle = kvcr.deposit({_KEY: [target.ref()]}, expected_layout=layout)
        assert dict(_poll_until(kvcr, bool))[handle][_KEY].success
    assert core.resolve_hashes((123,)) == ({}, {123: "not_found"})
    action = _HintAction("nr", "kv.no_retain", "1.0", {
        "block_hashes": [123, 999, 123], "no_retain": True,
    })  # fmt: skip
    submit(action)
    claims = []
    for refs in ([target.ref(1, ":tail")], [target.ref(), target.ref(1, ":tail")]):
        handle = kvcr.deposit(
            {_KEY: refs}, expected_layout=layout, no_evict=protected and not claims
        )
        entry = dict(_poll_until(kvcr, bool))[handle][_KEY]
        expected = (
            OpEntryStatus.SUCCESS
            if protected or existing and len(refs) == 1
            else OpEntryStatus.DROPPED
        )
        assert entry.status is expected and core._no_retain == {123, 999}
        if entry.release_handle is not None:
            claims.append(entry.release_handle)
    assert not caplog.records
    invalidate = _HintAction("i", "kv.invalidate", "1.0", {"block_hashes": [123, 999]})
    failures = {999: "not_found"}
    if protected or not existing:
        failures[123] = "protected" if protected else "not_found"
    submit(invalidate, HintStatus.FAILED if 123 in failures else HintStatus.COMPLETED)
    assert pair.target_reports.pop().failures == failures
    kvcr.release(claims)
    kvcr.discard_hint("unrelated-request")
    assert core._no_retain == {123, 999}
    assert bool(core._block_record_map) is protected
    action.payload.update(block_hashes=[123], no_retain=False)
    submit(action)
    handle = kvcr.deposit({_KEY: [target.ref(), target.ref(1, ":tail")]})
    assert dict(_poll_until(kvcr, bool))[handle][_KEY].success
    assert core._no_retain == {999}
    action.payload["no_retain"] = True
    submit(action)
    submit(invalidate)  # Complete and unprotected: removal is queued.
    assert pair.target_reports[-1].failures == {999: "not_found"}
    _wait_until(lambda: not core._block_record_map)
    assert core._no_retain == {123, 999}
    assert all(r.status is HintStatus.COMPLETED for r in pair.target_reports)
    _idle(pair, poll=False)


@pytest.mark.parametrize("shutdown", [False, True])
def test_control_hint_backpressure_preserves_peer_control(pair, shutdown, monkeypatch):
    core = pair.source.kvcr._core
    destination = pair.target.kvcr._core
    pending = destination._background_items
    dispatcher = core._hints_dispatcher
    inbox = dispatcher._inbox
    envelope = _envelope(
        _fetch("fetch", "tcp://replacement:9", [123]),
        _fetch("evict", "tcp://replacement:9", [123], "kv.evict_on_fetch"),
        _independent("good", pair.target.control.endpoint, [123], "kv.move"),
        _HintAction("set", "kv.no_retain", "1.0", {
            "block_hashes": [999], "no_retain": True,
        }),
        _HintAction("drop", "kv.invalidate", "1.0", {"block_hashes": [999]}),
    )  # fmt: skip
    prefix = [
        ("fetch", HintStatus.REJECTED, "request_scoped_hint"),
        ("evict", HintStatus.REJECTED, "request_scoped_hint"),
        ("set", HintStatus.COMPLETED, None),
        ("good", HintStatus.ACCEPTED, None),
    ]
    overflow = _envelope(
        _independent("overflow", pair.target.control.endpoint, [999], "kv.prefetch")
    )
    with core._state_lock, destination._state_lock:
        with monkeypatch.context() as patch:
            queued_per_turn = []
            patch.setattr(
                dispatcher, "poll", lambda: queued_per_turn.append(len(dispatcher._raw))
            )
            patch.setattr("kvcr.backends.remote_fw_dram._CONTROL_POLL_BYTES", 1024)
            pair.source.control.incoming.extend(
                [msgspec.msgpack.encode(envelope)]
                + [msgspec.msgpack.encode(overflow)] * (_INBOX_CAPACITY + 1)
            )
            _await_control_turn(pair.source.kvcr, pair.source.control, "queued")
            # Routing is bounded per turn and decodes nothing before a poll.
            assert len(dispatcher._raw) == _INBOX_CAPACITY + 2 and not inbox
            assert any(0 < count < 64 for count in queued_per_turn)
        pair.until(
            lambda: any(isinstance(item, _KeysToFetch) for item in pending), poll=False
        )
        # Only the blocked socket envelope is decoded. API slots stay available.
        assert dispatcher._socket_batch and not inbox
        assert len(dispatcher._raw) == _INBOX_CAPACITY + 1
        # Both locks are held: the invalidation and the destination's admission
        # wait, the rule is set without a lock, peer control stays responsive.
        for peer in (pair.source, pair.target):
            _await_control_turn(peer.kvcr, peer.control, "admission")
        assert not pair.target_reports and core._no_retain == {999}
        assert _take(pair.source_reports) == prefix
        if shutdown:
            for peer in (pair.source, pair.target):
                peer.kvcr.close()
            # Queued hints are discarded, not run: nothing more is reported.
            assert not dispatcher.needs_progress_poll() and not pending
            assert not pair.source_reports and not pair.target_reports
            return
    _wait_until(lambda: len(pair.source_reports) == _INBOX_CAPACITY + 2)
    reports = _take(pair.source_reports)
    assert reports[0] == ("drop", HintStatus.FAILED, None)
    assert set(reports[1:]) == {("overflow", HintStatus.FAILED, None)}
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    assert pair.target_reports[-1].status is HintStatus.COMPLETED
    _idle(pair, poll=False)


@pytest.mark.parametrize(
    "reason",
    [
        "source_has_no_managed_dram",
        "self_destination",
        "destination-less hints are not currently supported",
        "no_retain is not supported by this hint",
    ],  # fmt: skip
)
@pytest.mark.parametrize("action_type", ["kv.prefetch", "kv.move"])
def test_independent_hints_are_rejected_at_the_source_before_resolution(
    monkeypatch, pair, reason, action_type
):
    kvcr, results = pair.source.kvcr, pair.source_reports
    destination = pair.target.control.endpoint
    request_id = None if reason == "source_has_no_managed_dram" else "req"
    if reason == "source_has_no_managed_dram":
        kvcr, results = _fetch_kvcr(monkeypatch)
    elif reason == "self_destination":
        destination = pair.source.control.endpoint
    hint = _independent("a1", destination, [(1 << 64) - 1], action_type)
    if reason.startswith("no_retain"):
        hint.payload["no_retain"] = False
    if reason.startswith("destination-less"):
        hint.payload["source_control_endpoint"] = hint.payload.pop(
            "destination_control_endpoint"
        )
    remote = kvcr._core._remote_fw_dram
    if request_id is None:
        raw = msgspec.msgpack.encode(_envelope(hint))
        peer = msgspec.msgpack.encode(_KeysToFetch("x", None, False, ()))
        # Undecodable strings are dropped, at ingress and at the deferred parse.
        remote._control.incoming += [
            peer.replace(b"\xa1x", b"\xa1\xff"),
            raw.replace(b"\xa2a1", b"\xa2\xff\xfe"),
            raw,
        ]
    else:
        kvcr.submit_hint(_envelope(hint), request_id)
    _wait_until(lambda: results)
    assert [
        (r.action_type, r.status, r.reason, r.request_id, r.message_id) for r in results
    ] == [(action_type, HintStatus.REJECTED, reason, request_id, "m1")]
    assert not remote._request_hints and not remote._control.sent
    assert kvcr._core._outstanding_operations == 0 and not kvcr.poll_completed()


@pytest.mark.parametrize("incarnation", ["current", None, ""])
def test_request_returning_to_its_sender_fails_by_incarnation(pair, incarnation):
    """An alias of the node's own endpoint passes the string check; a move must
    still not invalidate the node's own copies."""
    hint = _independent("action", "tcp://alias-of-source:1", (123,), "kv.move")
    pair.source.kvcr.submit_hint(_envelope(hint))
    _wait_until(lambda: pair.source.control.sent)
    [(endpoint, raw)] = pair.source.control.sent
    payload = msgspec.msgpack.decode(raw)
    payload["sender_control_endpoint"] = endpoint  # an alias in either direction
    if incarnation != "current":
        payload["sender_incarnation"] = incarnation
    raw = msgspec.msgpack.encode(payload)
    pair.source.control.incoming.append(raw)  # delivered back to the sender
    _poll_until(pair.source.kvcr, lambda _: len(pair.source_reports) == 2)
    assert endpoint == "tcp://alias-of-source:1"
    assert [r.status for r in pair.source_reports] == [
        HintStatus.ACCEPTED,
        HintStatus.FAILED,
    ]
    assert pair.source_reports[-1].failures == {
        123: "self_source" if incarnation else "invalid_request"
    }
    assert pair.source.kvcr.query((_KEY,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]


@pytest.mark.parametrize(
    "changes,reason",
    [
        (None, "destination_has_no_managed_dram"),
        ({"sender_control_endpoint": None}, "invalid_request"),
        ({"groups": ()}, "invalid_request"),
        ({"groups": (_group(block_hashes=(-1,)),)}, "invalid_request"),
        ({"groups": (_group(keys=(), block_hashes=()),)}, "invalid_request"),
        (
            {"groups": (_group(keys=(_KEY, _KEY), block_hashes=(123, 124)),)},
            "invalid_request",
        ),
        (
            {"groups": (_group(keys=(_KEY, _TAIL_KEY), block_hashes=(123, 123)),)},
            "invalid_request",
        ),
        ({"groups": (_group(block_hashes=(123, 124)),)}, "invalid_request"),
        ({"groups": (_group(), _group(block_hashes=(124,)))}, "invalid_request"),
        ({"groups": (_group(), _group(keys=(_TAIL_KEY,)))}, "invalid_request"),
        ({"groups": (_group(sizes=(32,)),)}, "incompatible_layout"),
        ({"groups": (_group(key_layout=(":*",)),)}, "incompatible_layout"),
    ],
)
def test_destination_rejects_unusable_requests(pair, changes, reason, monkeypatch):
    kvcr, reports = (
        _fetch_kvcr(monkeypatch)
        if changes is None
        else (pair.target.kvcr, pair.target_reports)
    )
    request = _KeysToFetch(
        action_id="action", message_id="m1", move=True, groups=(_group(),),
        sender_control_endpoint=pair.source.control.endpoint, sender_incarnation="peer",
    )  # fmt: skip
    request = msgspec.structs.replace(request, **(changes or {}))
    fetch = Mock()
    monkeypatch.setattr(kvcr._core, "fetch", fetch)
    kvcr._core._remote_fw_dram._control.incoming.append(msgspec.msgpack.encode(request))
    _poll_until(kvcr, lambda _: bool(reports))
    [result] = reports
    assert result.status is HintStatus.FAILED
    if reason != "incompatible_layout":
        assert result.reason == reason
    hashes = (h for group in request.groups for h in group.block_hashes)
    assert result.failures == (dict.fromkeys(hashes, reason) or None)
    fetch.assert_not_called()
    _idle(pair)


def test_unresolved_prefetch_is_reported_without_forwarding(pair):
    _submit(pair, "kv.prefetch", hashes=(999,))
    [result] = pair.source_reports
    assert result.status is HintStatus.FAILED and result.failures == {999: "not_found"}
    assert not pair.source.control.sent and not pair.target_reports
    _idle(pair, poll=False)


def test_query_keeps_remote_selection_after_duplicate_local_hit(pair, monkeypatch):
    target = pair.target.kvcr
    pair.target.deposit(_KEY)
    target.submit_hint(_router_hint(pair.source.control.endpoint), "req")
    lookup = Mock(wraps=target._core._remote_fw_dram.query)
    monkeypatch.setattr(target._core._remote_fw_dram, "query", lookup)
    assert target.query([_KEY, _KEY], "req") == [_HIT, _HIT] and not lookup.called
    invalidate = _router_hint(None, action_type="kv.invalidate")
    removal = InventoryEvent((_KEY,), CacheTier.LOCAL_G2, True)

    class Keys(list):
        def __iter__(self):
            yield self[0]
            pair.target.control.incoming.append(msgspec.msgpack.encode(invalidate))
            # Progress queues the removal for this caller, who is inside query().
            _wait_until(lambda: removal in target._core._inventory_events)
            yield self[1]

    assert target.query(Keys([_KEY, _KEY]), "req") == [_HIT, _FETCHABLE]
    pair.target.deposit(_KEY)
    assert target.query([_KEY], "req") == [_FETCHABLE]
    writes = len(pair.source.agent.xfers)
    pair.source.agent.state = "DONE"
    delivery = target.deliver({_KEY: [pair.target.ref()]}, "req")
    pair.until(lambda: delivery in pair.target.results)
    assert pair.target.results[delivery][_KEY].success
    assert len(pair.source.agent.xfers) == writes + 1  # Not from the local copy.


@pytest.mark.parametrize("selected", [False, True])
def test_query_sees_a_prefetch_that_finishes_during_lookup(pair, monkeypatch, selected):
    target = pair.target.kvcr
    target.submit_hint(_router_hint(pair.source.control.endpoint), "req")
    if selected:
        assert target.query([_KEY], "req") == [_FETCHABLE]
        target.submit_hint(_router_hint("tcp://conflict:1"), "req")

    pair.target_reports.clear()
    # Delay the remote answer until progress has published the local copy.
    _submit(pair, "kv.prefetch")
    pair.source.agent.state = "DONE"

    remote = target._core._remote_fw_dram
    lookup = remote.query

    def finish_prefetch(key, request_id):
        pair.until(lambda: pair.target_reports, poll=False)
        return lookup(key, request_id)

    monkeypatch.setattr(remote, "query", finish_prefetch)
    assert target.query([_KEY], "req") == [_HIT]
    assert target.query([_KEY], "req") == [_HIT]


@pytest.mark.parametrize("action", ["kv.prefetch", "kv.move"])
@pytest.mark.parametrize(
    "carrier", [None, "unrelated-request"], ids=["direct", "piggyback"]
)
@pytest.mark.parametrize("first", ["cached", "hint", "framework"])
def test_independent_transfer_preserves_carrier_and_releases_claims(
    pair, action, carrier, first, monkeypatch
):
    source, target = pair.source, pair.target.kvcr
    core = target._core
    journal = Mock()
    _attach_journal(core._local_dram._pools, journal)
    cached = first == "cached"
    if cached:
        pair.target.deposit(_KEY)
        assert core._block_record_map[_KEY].block_hash == 123
        handle = target.fetch((_KEY,))
    source.events.clear()
    pair.target.events.clear()
    remote = source.kvcr._core._remote_fw_dram
    if carrier:
        remote.submit_hint("tcp://unrelated:9", frozenset({456}), carrier)
    advice = dict(remote._request_hints)
    before = len(source.agent.xfers)
    if first == "framework":
        target.submit_hint(_router_hint(source.control.endpoint), "req")
        pair.target_reports.clear()
        hint = core._remote_fw_dram._request_hints["req"]
        remember = Mock(wraps=hint.remember_misses)
        monkeypatch.setattr(hint, "remember_misses", remember)
        handle = target.fetch((_KEY,), "req")
        pair.until(lambda: len(source.agent.xfers) > before, poll=False)
    with source.kvcr._core._state_lock:
        if carrier is None:
            hint = _independent(
                "action", pair.target.control.endpoint, [123, 999], action
            )
            source.control.incoming.append(msgspec.msgpack.encode(_envelope(hint)))
            _wait_until(lambda: pair.source_reports)
        else:
            _submit(pair, action, carrier, (123, 999))
    assert remote._request_hints == advice
    if carrier:
        source.kvcr.discard_hint(carrier)
    if first == "hint":
        pair.until(lambda: pair.target.local.raw[:16] == b"a" * 16, poll=False)
        handle = target.fetch((_KEY,))
    elif first == "framework":
        pair.until(
            lambda: core._independent_hint_handler._pending_operations, poll=False
        )

    source.agent.state = "DONE"
    expected = _MISS if action == "kv.move" else _HIT
    pair.until(lambda: pair.target_reports and pair.idle(), poll=False)
    pair.until(lambda: source.kvcr.query((_KEY,)) == [expected], poll=False)
    assert not pair.target.events
    if first == "framework":
        remember.assert_not_called()
    [(completed, entries)] = target.poll_completed()
    assert completed == handle and entries[_KEY].success
    if first == "framework":
        remember.assert_called_once()
    claim = entries[_KEY].release_handle
    assert target.poll_completed() == []
    assert target.release([claim]) == [(claim, True)]
    _idle(pair, poll=False)
    [accepted], [result] = pair.source_reports, pair.target_reports
    assert accepted.status is HintStatus.ACCEPTED and accepted.request_id == carrier
    assert accepted.failures == {999: "not_found"}
    assert result == HintResult("action", action, HintStatus.COMPLETED, message_id="m1")
    assert not remote._request_hints
    assert core.resolve_hashes((123,)) == ({(("",), (16,)): {_KEY: 123}}, {})
    _, key, frame = journal.publish.call_args.args
    assert key == _KEY and _decode_recovery_record(frame, ("",)).block_hash == 123
    assert len(source.agent.xfers) - before == (0 if cached else 1)
    stored = InventoryEvent((_KEY,), CacheTier.LOCAL_G2, False)
    removed = InventoryEvent((_KEY,), CacheTier.LOCAL_G2, True)
    assert pair.target.events == ([] if cached else [stored])
    # The source's owner has not called in; its next poll hands the removal over.
    assert not source.events
    assert source.kvcr.poll_completed() == []
    assert source.events == ([removed] if action == "kv.move" else [])


@pytest.mark.parametrize("pressure", [False, True])
def test_prefetch_defers_capacity_scan_to_owner(pair, pressure, monkeypatch):
    target, core = pair.target, pair.target.kvcr._core
    pools = core._local_dram._pools
    core._capacity_needed_callback = Mock()
    if pressure:
        core._capacity_low_watermarks = {"": 2}
        claim = target.deposit(b"pinned", protected=True)
        target.deposit(b"victim")
        assert core._capacity_pressure_pools == {""}
    scan = Mock(wraps=pools._reclaimable_slots)
    monkeypatch.setattr(pools, "_reclaimable_slots", scan)

    before = len(pair.source.agent.xfers)
    _submit(pair, "kv.prefetch")
    pair.until(lambda: len(pair.source.agent.xfers) > before, poll=False)
    scan.assert_not_called()
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    assert pair.target_reports[-1].status is HintStatus.COMPLETED
    if pressure:
        # A claim release can clear pressure after admission.
        assert target.kvcr.release([claim]) == [(claim, True)]
    else:
        scan.assert_not_called()
        assert target.kvcr.poll_completed() == []
        scan.assert_called()


@pytest.mark.parametrize("sliced", [False, True])
def test_move_retry_preserves_an_earlier_hit(pair, monkeypatch, sliced):
    source, target = pair.source, pair.target
    if sliced:
        monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
        source.deposit(_TAIL_KEY, 1)
    else:
        source.agent.state = "DONE"
        tail = source.kvcr.deposit({_TAIL_KEY: [source.ref(1, ":tail")]})
        assert dict(_poll_until(source.kvcr, bool))[tail][_TAIL_KEY].success
    claim = target.deposit(b"occupied", protected=True)
    target.deposit(_KEY)
    local = target.kvcr._core._local_dram
    local._pools._capacity_eviction_key = b"occupied"
    local._pools.retire_sources((b"occupied",))
    # An older deposit takes the retiring slot. The retry cannot take _KEY either.
    first = target.kvcr.deposit({b"new": [target.ref()]}, no_evict=True)
    _submit(pair, "kv.move", hashes=(123, 124))
    pair.until(lambda: len(local._capacity_waiters) == 2, poll=False)
    source.agent.state = target.agent.state = "DONE"
    target.kvcr.release([claim])
    entry = dict(_poll_until(target.kvcr, bool))[first][b"new"]
    pair.until(lambda: pair.target_reports, poll=False)
    assert target.kvcr.release([entry.release_handle]) == [(entry.release_handle, True)]
    assert pair.target_reports[0].failures == {124: "operation_failed"}
    assert target.kvcr.query((_KEY, _TAIL_KEY)) == [_HIT, _MISS]
    pair.until(
        lambda: source.kvcr.query((_KEY, _TAIL_KEY)) == [_MISS, _HIT], poll=False
    )


@pytest.mark.parametrize("side", ["source", "target"])
def test_prefetch_wakes_owner_for_new_pressure(pair, side):
    peer = getattr(pair, side)
    core = peer.kvcr._core
    claim = peer.deposit(b"pinned", protected=True)
    core._inventory_sink_callback = None
    core._capacity_low_watermarks = {"": 1}
    core._capacity_needed_callback = pressure = Mock()
    core._schedule_poll_callback = wake = Mock()
    core.enable_poll_scheduling()

    before = len(pair.source.agent.xfers)
    _submit(pair, "kv.prefetch")
    pair.until(lambda: len(pair.source.agent.xfers) > before, poll=False)
    _wait_until(lambda: wake.called)
    pressure.assert_not_called()
    assert peer.kvcr.poll_completed() == []
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    wake.assert_called_once()
    pressure.assert_called_once_with([("", 1)])
    assert peer.kvcr.release([claim]) == [(claim, True)]


@pytest.mark.parametrize("action", ["kv.prefetch", "kv.move"])
@pytest.mark.parametrize("sliced", [False, True])
def test_finished_layout_group_can_be_evicted_while_another_transfers(
    pair, action, sliced, monkeypatch
):
    if sliced:
        monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
    source, target = pair.source, pair.target
    source.agent.state = "DONE"
    tail = source.kvcr.deposit({_TAIL_KEY: [source.ref(1, ":tail")]})
    assert dict(_poll_until(source.kvcr, bool))[tail][_TAIL_KEY].success
    target.deposit(_KEY)
    before = len(source.agent.xfers)
    source.agent.state = "PROC"
    try:
        _submit(pair, action, hashes=(123, 124))
        pair.until(lambda: len(source.agent.xfers) > before, poll=False)
        target.deposit(b"caller")  # Can evict the hit while the tail owns slot two.
    finally:
        source.agent.state = target.agent.state = "DONE"
        pair.until(pair.idle)
    [report] = pair.target_reports
    assert report.status is HintStatus.COMPLETED and not report.failures


def test_large_move_is_admitted_in_slices_that_cannot_evict_each_other(
    pair, monkeypatch
):
    """One message and one report; a later slice finds the earlier one claimed."""
    monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
    pair.source.deposit(_TAIL_KEY, 1)
    claim = pair.target.deposit(b"occupied", protected=True)
    pair.target.deposit(_KEY, 1)  # The other slot caches the first slice already.
    core = pair.target.kvcr._core
    fetch, slices = core.fetch, []

    def admit(keys, **kwargs):
        queued = len(core._background_items)
        slices.append((keys, queued))
        return fetch(keys, **kwargs)

    monkeypatch.setattr(core, "fetch", admit)
    _submit(pair, "kv.move", hashes=(123, 124, 999))
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    assert pair.target.kvcr.release([claim]) == [(claim, True)]
    _idle(pair, poll=False)
    assert slices == [((_KEY,), 1), ((_TAIL_KEY,), 0)]  # One slice per hold.
    sent = [_decode_control_message(raw)["type"] for _, raw in pair.source.control.sent]
    assert sent.count("keys_to_fetch") == 1
    [report] = pair.target_reports
    assert report.status is HintStatus.FAILED
    assert report.failures == {124: "operation_failed"}
    keys = (_KEY, _TAIL_KEY)
    assert pair.target.kvcr.query(keys) == [_HIT, _MISS]
    pair.until(lambda: pair.source.kvcr.query(keys) == [_MISS, _HIT], poll=False)


@pytest.mark.parametrize("pressure", ["first_slice", "caller"])
def test_sliced_move_preserves_a_later_cached_key(pair, monkeypatch, pressure):
    monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
    source, target = pair.source, pair.target
    source.deposit(_TAIL_KEY, 1)
    target.deposit(_TAIL_KEY, 1)  # Oldest destination resident.
    if pressure == "first_slice":
        target.deposit(b"unrelated")  # The first slice must make room for _KEY.

    _submit(pair, "kv.move", hashes=(123, 124))
    _invalidate(source.kvcr, (_TAIL_KEY,))  # The destination now holds the only copy.
    assert source.kvcr.query((_TAIL_KEY,)) == [_MISS]
    source.agent.state = target.agent.state = "DONE"
    if pressure == "caller":
        core = target.kvcr._core
        consume = core._progress._consume_completed
        paused, resume = threading.Event(), threading.Event()

        def between_slices(items):
            result = consume(items)
            if core._independent_hint_handler._slices and not resume.is_set():
                paused.set()
                assert resume.wait(3)
            return result

        monkeypatch.setattr(core._progress, "_consume_completed", between_slices)
        try:
            pair.until(paused.is_set, poll=False)
            fetched = target.kvcr.fetch((_TAIL_KEY,))
            hit = dict(_poll_until(target.kvcr, bool))[fetched][_TAIL_KEY]
            target.kvcr.release([hit.release_handle])  # Still not evictable.
            handle = target.kvcr.deposit({b"caller": [target.ref()]})
            assert core._local_dram._pools._reclaimable_slots() == {"": 0}
        finally:
            resume.set()
        # The first slice reserved the other slot, so this caller cannot fit.
        pair.until(lambda: handle in target.results)
        assert not target.results.pop(handle)[b"caller"].success

    pair.until(lambda: pair.target_reports, poll=False)
    _idle(pair, poll=False)
    [report] = pair.target_reports
    assert report.status is HintStatus.COMPLETED
    assert target.kvcr.query((_KEY, _TAIL_KEY)) == [_HIT, _HIT]
    assert target.kvcr._core._local_dram._pools._reclaimable_slots() == {"": 2}


def test_interrupted_slice_preserves_another_hints_reservation(pair, monkeypatch):
    monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
    target = pair.target
    core = target.kvcr._core
    handler = core._independent_hint_handler
    target.deposit(_TAIL_KEY)
    claim = target.deposit(b"occupied", 1, protected=True)
    target.agent.state = "DONE"
    groups = (_group(sizes=(32,)), _group(keys=(_TAIL_KEY,), block_hashes=(124,)))
    with core._state_lock:
        for name in ("first", "second"):
            request = _KeysToFetch(
                name, None, False, groups, sender_incarnation="source",
                sender_control_endpoint=pair.source.control.endpoint,
            )  # fmt: skip
            handler.requested(request)
        # Interrupt the first continuation before the second can claim the hit.
        handler._finish_slices([core._background_items.popleft()])
        deposit = target.kvcr.deposit({b"caller": [target.ref()]})
    pair.until(lambda: deposit in target.results)
    assert not target.results[deposit][b"caller"].success
    assert target.kvcr.query((_TAIL_KEY,)) == [_HIT]
    target.kvcr.release([claim])


def test_sliced_prefetch_can_evict_a_replacement_with_another_layout(pair, monkeypatch):
    monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
    source, target = pair.source, pair.target
    source.deposit(_TAIL_KEY, 1)
    target.deposit(_TAIL_KEY, 1)
    core = target.kvcr._core
    queued = core._background_items
    fetch, later = core.fetch, []

    def hold_continuation(keys, **kwargs):
        if keys == (_KEY,):
            later.append(queued.pop())  # Allow caller transfers to finish first.
        return fetch(keys, **kwargs)

    monkeypatch.setattr(core, "fetch", hold_continuation)
    _submit(pair, "kv.prefetch", hashes=(123, 124))
    pair.until(lambda: later, poll=False)
    _invalidate(target.kvcr, (_TAIL_KEY,))
    target.agent.state = "DONE"
    handle = target.kvcr.deposit(
        {_TAIL_KEY: [target.ref(1, ":tail")]}, expected_layout=[":tail"]
    )
    assert dict(_poll_until(target.kvcr, bool))[handle][_TAIL_KEY].success
    assert core._local_dram._pools._reclaimable_slots() == {"": 1}
    target.deposit(b"caller")  # Only the incompatible replacement can be evicted.
    assert target.kvcr.query((_TAIL_KEY,)) == [_MISS]
    with core._state_lock:
        queued.appendleft(later.pop())
    source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    _idle(pair, poll=False)
    [report] = pair.target_reports
    assert report.status is HintStatus.COMPLETED


@pytest.mark.parametrize("cause", ["hash", "invalid_score", "interrupted"])
def test_failed_slice_preserves_the_older_eviction_candidate(pair, monkeypatch, cause):
    monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
    source, target = pair.source, pair.target
    core = target.kvcr._core
    local, policy = core._local_dram, core._policy._policy
    poll_main, score = local.poll_main, policy.eviction_score

    def interrupt(items):
        if any(id(item) in core._independent_hint_handler._slices for item in items):
            raise RuntimeError("interrupted slice")
        return poll_main(items)

    def rescore(meta, tier):
        return float("nan") if meta.block_key == _TAIL_KEY else score(meta, tier)

    if cause != "interrupted":
        core._key_adapter = _ConstantHashAdapter()  # Rejects hash 124.
    source.deposit(_TAIL_KEY, 1)
    target.deposit(_TAIL_KEY, 1)
    claim = None
    if cause == "interrupted":
        monkeypatch.setattr(local, "poll_main", interrupt)
    else:
        claim = target.deposit(_KEY, protected=cause == "invalid_score")
    if cause == "invalid_score":
        monkeypatch.setattr(policy, "eviction_score", rescore)
    _submit(pair, "kv.move", hashes=(123, 124))
    source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    if cause == "interrupted":
        with pytest.raises(RuntimeError, match="interrupted slice"):
            target.kvcr.poll_completed()
        assert not local._pools._public_claims
    [report] = pair.target_reports  # A lost slice fails like a rejected one.
    assert report.failures == {124: "operation_failed"}
    # The cached key is the older block: the next caller can evict it again.
    target.deposit(b"new")
    assert target.kvcr.query((_KEY, _TAIL_KEY)) == [_HIT, _MISS]
    if claim is not None:
        assert target.kvcr.release([claim]) == [(claim, True)]
    _idle(pair, poll=False)  # The first slice's claim ended with the hint.


def test_interrupted_slice_still_settles_if_restoring_a_hit_fails(monkeypatch):
    monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 2)
    core = Mock(_state_lock=threading.Lock(), _g3=None, _background_error=None)
    core._background_items, core._finalized_on_progress = deque(), {}
    core._poll_backends = partial(_KVCRCore._poll_backends, core)
    core._record_background_error = partial(_KVCRCore._record_background_error, core)
    core._block_sizes = {"": 16}
    core._validate_expected_layout = partial(_KVCRCore._validate_expected_layout, core)
    core._progress._stop_requested = core._progress._close_requested = False
    hit_keys = (_TAIL_KEY, b"another-hit")
    hit = SimpleNamespace(key_layout=("",), claim_count=0)
    core._block_record_map = dict.fromkeys(
        hit_keys, SimpleNamespace(local_dram=hit, pending_invalidation=False)
    )
    handler = core._independent_hint_handler = _IndependentHintHandler(core)
    groups = (
        _group(keys=(_KEY, b"another-miss"), block_hashes=(1, 2), sizes=(32,)),
        _group(keys=hit_keys, block_hashes=(3, 4)),
    )
    request = _KeysToFetch(
        "action", None, False, groups,
        sender_incarnation="source", sender_control_endpoint="tcp://source:1",
    )  # fmt: skip
    handler.requested(request)
    # The first slice failed its layout check. Interrupt the queued slice, then
    # make restoring its first hit fail as well.
    local = core._local_dram
    first_error = RuntimeError("interrupted slice")
    local.poll_main.side_effect = first_error
    restore = local._pools._make_evictable
    restore.side_effect = [RuntimeError("restoring hit"), None]

    assert _KVCRCore._consume_completed(core, []) == ([], False)
    assert not core._state_lock.locked()
    assert core._background_error is first_error
    assert [call.args[0] for call in restore.call_args_list] == list(hit_keys)
    assert not handler._slices and not handler._reserved_hits
    [((result,), _)] = core._hints_dispatcher.report.call_args_list  # Reported once.
    assert result.status is HintStatus.FAILED
    expected = dict.fromkeys((1, 2), "incompatible_layout")
    assert result.failures == expected | dict.fromkeys((3, 4), "operation_failed")


def test_one_hold_finalizes_a_bounded_number_of_keys(pair, monkeypatch):
    monkeypatch.setattr("kvcr.hints.hint_handler._HOLD_KEYS", 1)
    pair.source.deposit(_TAIL_KEY, 1)
    core = pair.target.kvcr._core
    handler = core._independent_hint_handler
    requested, queued = handler.requested, []

    def admit(request):
        queued.append(len(core._background_items))
        requested(request)

    monkeypatch.setattr(handler, "requested", admit)
    with core._state_lock:  # Both hints wait for the same locked pass.
        for block_hash in (123, 124):
            _submit(pair, "kv.prefetch", hashes=(block_hash,))
        pair.until(lambda: len(core._background_items) == 2, poll=False)
    pair.source.agent.state = "DONE"
    pair.until(lambda: len(pair.target_reports) == 2, poll=False)
    _idle(pair, poll=False)
    assert queued == [1, 0]


@pytest.mark.parametrize("withdrawn", [False, True])
def test_move_target_rejects_invalidation_until_each_key_is_handed_off(
    pair, withdrawn, monkeypatch
):
    target = pair.target.kvcr
    publish = target._core._publish_inventory
    pair.source.deposit(_TAIL_KEY, 1)
    victim = b"admission-victim"
    if withdrawn:
        pair.target.deposit(victim, 1)
    pair.target.deposit(_KEY)

    def invalidate_at_inventory(keys, tier, *, removed):
        hashes = ()
        if removed and victim in keys:
            hashes = (123,)  # The cached key still awaits handoff during admission.
        elif not withdrawn and not removed and _TAIL_KEY in keys:
            hashes = (124,)  # The pulled key is readable before its handoff.
        if hashes:
            # submit_hint() would queue the hint until progress leaves this lock hold.
            target._core._independent_hint_handler.submit(
                _KVInvalidateHint("at-inventory", frozenset(hashes)), None, None
            )
        return publish(keys, tier, removed=removed)

    # The sink runs later, on the owner's thread, so hook where progress reports.
    monkeypatch.setattr(target._core, "_publish_inventory", invalidate_at_inventory)
    both = _router_hint(None, (123, 124), action_type="kv.invalidate")
    writes = len(pair.source.agent.xfers)
    _submit(pair, "kv.move", hashes=(123, 124))
    pair.until(lambda: len(pair.source.agent.xfers) > writes, poll=False)
    reports = len(pair.target_reports)
    target.submit_hint(both)  # The cached hit has handed off already.
    _wait_until(lambda: len(pair.target_reports) > reports)
    mixed = pair.target_reports.pop()
    if withdrawn:
        _invalidate(target, (_TAIL_KEY,))  # A peer handoff withdraws the destination.
    pair.source.agent.state = "DONE"
    _idle(pair, poll=False)
    protected, move = pair.target_reports
    assert protected.status is HintStatus.FAILED
    assert protected.failures == {(123 if withdrawn else 124): "protected"}
    assert mixed.status is HintStatus.COMPLETED and mixed.failures == {124: "protected"}
    tail = _HIT if withdrawn else _MISS
    assert pair.source.kvcr.query((_KEY, _TAIL_KEY)) == [_MISS, tail]
    assert move.status is (HintStatus.FAILED if withdrawn else HintStatus.COMPLETED)
    assert move.failures == ({124: "operation_failed"} if withdrawn else None)
    target.submit_hint(both)
    _wait_until(lambda: len(pair.target_reports) == 3)
    missing = (123, 124) if withdrawn else (123,)
    assert pair.target_reports[-1].failures == dict.fromkeys(missing, "not_found")
    assert target.query((_KEY, _TAIL_KEY)) == [_MISS, _MISS]


@pytest.mark.parametrize("at_submit", [False, True])
def test_nonfatal_error_reports_once_and_allows_later_work(
    pair, at_submit, monkeypatch
):
    owner, name = (
        (pair.source.kvcr._core._progress, "submit")
        if at_submit
        else (pair.target.kvcr._core, "fetch")
    )
    original = getattr(owner, name)
    monkeypatch.setattr(owner, name, Mock(side_effect=RuntimeError("nonfatal")))
    _submit(pair, "kv.prefetch")
    if at_submit:
        # The queue failure raised before ACCEPTED: admission reported once.
        assert _take(pair.source_reports) == [
            ("action", HintStatus.REJECTED, "handler_error")
        ]
    else:
        pair.until(lambda: pair.target_reports)
        assert pair.target_reports.pop().failures == {123: "operation_failed"}
    _idle(pair)
    monkeypatch.setattr(owner, name, original)
    _submit(pair, "kv.prefetch")
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports)
    assert pair.target_reports[-1].status is HintStatus.COMPLETED
    _idle(pair)


def test_fatal_background_fetch_failure_propagates_to_owner(pair, monkeypatch):
    """A fatal failure after destination reservation is visible to the owner."""
    core = pair.target.kvcr._core
    progress = core._progress
    submit = progress.submit
    failure = RuntimeError("fatal fetch submit")

    def fail_reserved(item):
        if isinstance(item, _TargetPullOp):
            assert core._block_record_map[_KEY].local_dram.remote_indices is not None
            progress._failure = failure
        return submit(item)

    monkeypatch.setattr(progress, "submit", fail_reserved)
    _submit(pair, "kv.prefetch")
    with pytest.raises(RuntimeError, match="fatal fetch submit") as error:
        pair.until(lambda: pair.target_reports)
    assert error.value is failure and not pair.target_reports
    with pytest.raises(RuntimeError, match="fatal fetch submit"):
        pair.target.kvcr.close()
    assert core.is_quiescent()


@pytest.mark.parametrize(
    "action,outcome",
    [
        ("kv.prefetch", "ready"),
        ("kv.prefetch", "vanished"),
        ("kv.prefetch", "newcomer"),
        ("kv.move", "ready"),
    ],
)
def test_named_g2_source_after_capacity_wait(pair, action, outcome, monkeypatch):
    """A pending eviction delays admission; resumption preserves source and policy."""
    occupied = (b"occupied-first", b"occupied-second")
    target = pair.target.kvcr
    if action == "kv.move":
        target._core._key_adapter = _ConstantHashAdapter()
    claim = pair.target.deposit(occupied[0], protected=True)
    other_claim = pair.target.deposit(occupied[1], 1, protected=outcome == "newcomer")
    core = target._core
    pools = core._local_dram._pools
    pools._capacity_eviction_key = occupied[0]
    pools.retire_sources(occupied[:1])
    pins = Mock(wraps=pair.source.kvcr._core._request_pin_callback)
    monkeypatch.setattr(pair.source.kvcr._core, "_request_pin_callback", pins)
    _submit(pair, action)
    pair.until(lambda: bool(core._local_dram._capacity_waiters), poll=False)
    _await_control_turn(target, pair.target.control)
    assert not pair.target_reports
    if action == "kv.move":
        invalidate = _router_hint(None, (123,), action_type="kv.invalidate")
        target.submit_hint(invalidate)
        _wait_until(lambda: pair.target_reports)
        assert pair.target_reports.pop().failures == {123: "ambiguous_hash"}
    assert all(
        _decode_control_message(raw)["type"] != "start_write"
        for _, raw in pair.target.control.sent
    )
    if outcome == "vanished":
        _invalidate(pair.source.kvcr, (_KEY,))
    start_fill, fill_threads = core._start_local_fill, []

    def resumed_fill(*args, **kwargs):
        fill_threads.append(threading.get_ident())
        assert core._state_lock._is_owned()
        return start_fill(*args, **kwargs)

    monkeypatch.setattr(core, "_start_local_fill", resumed_fill)
    # Releasing on the caller must hand the independent waiter back to progress.
    with core._state_lock:
        assert target.release([claim]) == [(claim, True)]
        if outcome == "newcomer":
            newcomer = BlockKey(b"newcomer")
            deposit = target.deposit({newcomer: [pair.target.ref(1)]}, no_evict=True)
    if action == "kv.move":
        target.submit_hint(invalidate)
        _wait_until(lambda: pair.target_reports)
        removed = pair.target_reports.pop()
        assert removed.status is HintStatus.COMPLETED and not removed.failures
        assert target.query(occupied[1:]) == [_MISS]
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    assert fill_threads == [core._progress._thread.ident]
    [result] = pair.target_reports
    vanished = outcome == "vanished"
    assert result.status is (HintStatus.FAILED if vanished else HintStatus.COMPLETED)
    assert result.failures == ({123: "operation_failed"} if vanished else None)
    assert target.query((_KEY,)) == [_MISS if vanished else _HIT]
    requests = [_decode_control_message(raw) for _, raw in pair.target.control.sent]
    writes = [request for request in requests if request["type"] == "start_write"]
    assert len(writes) == 1 and writes[0]["g2_only"] is True
    assert writes[0]["source_control_endpoint"] == pair.source.control.endpoint
    pins.assert_not_called()
    if outcome == "newcomer":
        result = dict(_poll_until(target, bool))[deposit][newcomer]
        assert not result.success and newcomer not in core._block_record_map
        assert target.release([other_claim]) == [(other_claim, True)]
    _idle(pair, poll=False)


@pytest.mark.parametrize(
    "actions",
    [
        ("kv.prefetch", "kv.move"),
        ("kv.move", "kv.prefetch"),
        ("kv.prefetch", "kv.prefetch"),
    ],
)
def test_overlapping_actions_share_one_transfer(pair, actions):
    """Joining an existing fill still completes each hint and releases its claim."""
    core = pair.target.kvcr._core
    before = len(pair.source.agent.xfers)
    for action in actions:
        _submit(pair, action)
    pair.until(
        lambda: len(core._independent_hint_handler._pending_operations) == 2, poll=False
    )
    pair.source.agent.state = "DONE"
    pair.until(lambda: len(pair.target_reports) == 2, poll=False)
    assert all(r.status is HintStatus.COMPLETED for r in pair.target_reports)
    assert sorted(r.action_type for r in pair.target_reports) == sorted(actions)
    assert len(pair.source.agent.xfers) - before == 1
    _idle(pair, poll=False)


def test_failed_move_reopens_source(pair):
    source = pair.source.kvcr._core
    before = len(pair.source.agent.xfers)
    _submit(pair, "kv.move")
    pair.until(lambda: len(pair.source.agent.xfers) > before, poll=False)
    assert source.resolve_hashes((123,)) == ({}, {123: "source_not_transferable"})
    pair.source.agent.state = "ERR"
    pair.until(lambda: pair.target_reports, poll=False)
    assert pair.target_reports[-1].status is HintStatus.FAILED
    pair.source.agent.state = "DONE"
    _idle(pair, poll=False)
    assert source.resolve_hashes((123,)) == ({(("",), (16,)): {_KEY: 123}}, {})
    assert pair.target.kvcr._core.resolve_hashes((123,)) == ({}, {123: "not_found"})


@pytest.mark.parametrize("action", ["kv.prefetch", "kv.move"])
@pytest.mark.parametrize(
    "failure", [None, "vanished", "layout", "fetch", "hash", "guard"]
)
def test_layout_groups_share_one_message_and_final_result(pair, action, failure):
    """A failed group cannot finish the hint while another group is transferring."""
    source, target = pair.source, pair.target.kvcr._core
    source.agent.state = "DONE"
    handle = source.kvcr.deposit(
        {_TAIL_KEY: [source.ref(1, ":tail")]}, expected_layout=["!:head", ":tail"]
    )
    assert dict(_poll_until(source.kvcr, bool))[handle][_TAIL_KEY].success
    before = len(source.agent.xfers)
    source.agent.state = "PROC"
    _submit(pair, action, hashes=(123, 124))
    _wait_until(lambda: source.control.sent)
    [(endpoint, raw)] = source.control.sent
    request = msgspec.msgpack.decode(raw, type=_KeysToFetch)
    groups = request.groups
    assert sorted(g.key_layout for g in groups) == [("",), ("!:head", ":tail")]

    # Deliver the failing group first, before the other group's async copy.
    tail, head = sorted(groups, key=lambda g: _TAIL_KEY not in g.keys)
    if failure == "vanished":
        _invalidate(source.kvcr, (_TAIL_KEY,))
    elif failure == "layout":
        tail = msgspec.structs.replace(tail, sizes=(32,))
    elif failure == "fetch":
        error = ValueError if action == "kv.move" else RuntimeError
        target.fetch = Mock(wraps=target.fetch, side_effect=[error(), DEFAULT])
    elif failure == "hash":
        target._key_adapter = _ConstantHashAdapter()  # Disagrees on the tail.
    elif failure == "guard":
        # A promoted Guard must preserve both disk layouts for handback.
        target._retained_g3 = {
            _KEY: _G3Residency(("",), (0,)),
            _TAIL_KEY: _G3Residency((":head", ":tail"), (1, 2)),
        }
    request = msgspec.structs.replace(request, groups=(tail, head))
    source.control.sent[0] = endpoint, msgspec.msgpack.encode(request)
    pair.until(lambda: len(source.agent.xfers) > before, poll=False)
    assert not pair.target_reports
    source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports, poll=False)
    _idle(pair, poll=False)
    assert len(pair.source_reports) == 1
    [result] = pair.target_reports
    reason = "incompatible_layout" if failure == "layout" else "operation_failed"
    assert result.status is (HintStatus.FAILED if failure else HintStatus.COMPLETED)
    assert result.failures == ({124: reason} if failure else None)
    head = _MISS if action == "kv.move" else _HIT
    tail = _MISS if failure == "vanished" else (_HIT if failure else head)
    assert source.kvcr.query((_KEY, _TAIL_KEY)) == [head, tail]
    stored = (_KEY,) if failure else (_KEY, _TAIL_KEY)
    assert pair.target.kvcr.poll_completed() == []  # Hands the inventory over.
    assert sorted(pair.target.events, key=lambda event: event.keys) == [
        InventoryEvent((key,), CacheTier.LOCAL_G2, False) for key in stored
    ]
    if failure:
        assert pair.target.kvcr.query((_TAIL_KEY,)) == [_MISS]
        assert target.resolve_hashes((124,)) == ({}, {124: "not_found"})
    else:
        peer = pair.target
        peer.agent.state = "DONE"
        handle = peer.kvcr.deliver({_TAIL_KEY: [peer.ref(0, ":tail")]})
        assert dict(_poll_until(peer.kvcr, bool))[handle][_TAIL_KEY].success
        assert peer.pieces.raw[:16] == source.pieces.raw[16:]
