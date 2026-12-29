# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Request advice and independent prefetch/move hint execution."""

import os
from unittest.mock import DEFAULT, MagicMock, Mock, patch

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _ConstantHashAdapter,
    _decode_control_message,
    _HintAction,
    _HintEnvelope,
    _hold_capacity_spill,
    _invalidate,
    _new_kvcr,
    _poll_until,
    _record_hint_results,
    _router_hint,
    _wait_until,
)
from test_g3 import _FakeG3Agent, _invalidate_g3, _LifecyclePolicy
from test_kvcr_remote_target import _Pair, _Peer

from kvcr.backends.local_disk import _G3Residency
from kvcr.backends.remote_ops import (
    _FetchGroup,
    _Invalidate,
    _KeysToFetch,
    _TargetPullOp,
)
from kvcr.config import G3Options, KVCRConfig, RemoteFWDramOptions
from kvcr.hints.dispatcher import _LOGGED_HANDLER_ERRORS
from kvcr.hints.parser import _LOGGED_HINT_ISSUES
from kvcr.hints.results import HintStatus
from kvcr.service.recovery_journal import _attach_journal, _decode_recovery_record
from kvcr.types import BlockKey, CacheTier, OpEntryStatus, QueryStatus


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
    kvcr._core._remote_fw_dram._fail_request_hint("req")
    kvcr.discard_hint("req")
    assert kvcr._core._no_retain == expected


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
    assert not kvcr._core._independent_hint_handler._received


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
    """Independent hints reach the source and name the target as destination."""
    hint = _independent("action", pair.target.control.endpoint, hashes, action)
    pair.source.kvcr.submit_hint(_envelope(hint), carrier)


def _idle(pair):
    pair.until(pair.idle)
    for peer in (pair.source, pair.target):
        core = peer.kvcr._core
        handler = core._independent_hint_handler
        assert not handler._received and not handler._pending_operations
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
    target.agent.state = "DONE"
    if existing:
        handle = kvcr.deposit({_KEY: [target.ref()]}, expected_layout=layout)
        assert dict(_poll_until(kvcr, bool))[handle][_KEY].success
    assert core.resolve_hashes((123,)) == ({}, {123: "not_found"})
    action = _HintAction("nr", "kv.no_retain", "1.0", {
        "block_hashes": [123, 999, 123], "no_retain": True,
    })  # fmt: skip
    kvcr.submit_hint(_envelope(action), "unrelated-request")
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
    kvcr.submit_hint(_envelope(invalidate))
    report = pair.target_reports.pop()
    failures = {999: "not_found"}
    if protected or not existing:
        failures[123] = "protected" if protected else "not_found"
    assert report.failures == failures
    assert report.status is (
        HintStatus.FAILED if 123 in failures else HintStatus.COMPLETED
    )
    kvcr.release(claims)
    kvcr.discard_hint("unrelated-request")
    assert core._no_retain == {123, 999}
    assert bool(core._block_record_map) is protected
    action.payload.update(block_hashes=[123], no_retain=False)
    kvcr.submit_hint(_envelope(action))
    handle = kvcr.deposit({_KEY: [target.ref(), target.ref(1, ":tail")]})
    assert dict(_poll_until(kvcr, bool))[handle][_KEY].success
    assert core._no_retain == {999}
    action.payload["no_retain"] = True
    kvcr.submit_hint(_envelope(action))
    kvcr.submit_hint(_envelope(invalidate))  # Complete and unprotected: removed.
    assert pair.target_reports[-1].failures == {999: "not_found"}
    assert not core._block_record_map
    assert core._no_retain == {123, 999}
    assert all(r.status is HintStatus.COMPLETED for r in pair.target_reports)
    _idle(pair)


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
    if reason == "source_has_no_managed_dram":
        kvcr, results = _fetch_kvcr(monkeypatch)
    elif reason == "self_destination":
        destination = pair.source.control.endpoint
    hint = _independent("a1", destination, [1], action_type)
    if reason.startswith("no_retain"):
        hint.payload["no_retain"] = False
    if reason.startswith("destination-less"):
        hint.payload["source_control_endpoint"] = hint.payload.pop(
            "destination_control_endpoint"
        )
    kvcr.submit_hint(_envelope(hint), "req")
    assert [
        (r.action_type, r.status, r.reason, r.request_id, r.message_id) for r in results
    ] == [(action_type, HintStatus.REJECTED, reason, "req", "m1")]
    remote = kvcr._core._remote_fw_dram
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
    _idle(pair)


@pytest.mark.parametrize("action,cached", [("kv.prefetch", False), ("kv.move", True)])
def test_independent_transfer_preserves_carrier_and_releases_claims(
    pair, action, cached
):
    core = pair.target.kvcr._core
    journal = Mock()
    _attach_journal(core._local_dram._pools, journal)
    if cached:
        pair.target.deposit(_KEY)
        assert core._block_record_map[_KEY].block_hash == 123
    remote = pair.source.kvcr._core._remote_fw_dram
    carrier = "unrelated-request"
    remote.submit_hint("tcp://unrelated:9", frozenset({456}), carrier)
    advice = dict(remote._request_hints)
    before = len(pair.source.agent.xfers)
    _submit(pair, action, carrier, (123, 999))
    assert remote._request_hints == advice
    pair.source.kvcr.discard_hint(carrier)
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports)
    [accepted], [result] = pair.source_reports, pair.target_reports
    assert accepted.status is HintStatus.ACCEPTED and accepted.request_id == carrier
    assert accepted.failures == {999: "not_found"}
    assert result.status is HintStatus.COMPLETED and result.request_id is None
    assert (result.action_id, result.action_type, result.message_id) == (
        "action",
        action,
        "m1",
    )
    assert result.failures is None
    assert not remote._request_hints
    assert core.resolve_hashes((123,)) == ({(("",), (16,)): {_KEY: 123}}, {})
    _, key, frame = journal.publish.call_args.args
    assert key == _KEY and _decode_recovery_record(frame, ("",)).block_hash == 123
    assert len(pair.source.agent.xfers) - before == (0 if cached else 1)
    expected = _MISS if action == "kv.move" else _HIT
    pair.until(lambda: pair.source.kvcr.query((_KEY,)) == [expected])
    _idle(pair)
    assert len(pair.source_reports) == len(pair.target_reports) == 1


@pytest.mark.parametrize("withdrawn", [False, True])
def test_move_target_rejects_invalidation_until_each_key_is_handed_off(pair, withdrawn):
    target = pair.target.kvcr
    pair.source.deposit(_TAIL_KEY, 1)
    victim = b"admission-victim"
    if withdrawn:
        pair.target.deposit(victim, 1)
    pair.target.deposit(_KEY)

    def invalidate_at_inventory(event):
        if event.removed and victim in event.keys:
            hashes = (123,)  # The cached key still awaits handoff during admission.
        elif not withdrawn and not event.removed and _TAIL_KEY in event.keys:
            hashes = (124,)  # The pulled key is readable before its handoff.
        else:
            return
        target.submit_hint(_router_hint(None, hashes, action_type="kv.invalidate"))

    target._core._inventory_sink_callback = invalidate_at_inventory
    both = _router_hint(None, (123, 124), action_type="kv.invalidate")
    writes = len(pair.source.agent.xfers)
    _submit(pair, "kv.move", hashes=(123, 124))
    pair.until(lambda: len(pair.source.agent.xfers) > writes)
    target.submit_hint(both)  # The cached hit has handed off already.
    mixed = pair.target_reports.pop()
    if withdrawn:
        _invalidate(target, (_TAIL_KEY,))  # A peer handoff withdraws the destination.
    pair.source.agent.state = "DONE"
    _idle(pair)
    protected, move = pair.target_reports
    assert protected.status is HintStatus.FAILED
    assert protected.failures == {(123 if withdrawn else 124): "protected"}
    assert mixed.status is HintStatus.COMPLETED and mixed.failures == {124: "protected"}
    tail = _HIT if withdrawn else _MISS
    assert pair.source.kvcr.query((_KEY, _TAIL_KEY)) == [_MISS, tail]
    assert move.status is (HintStatus.FAILED if withdrawn else HintStatus.COMPLETED)
    assert move.failures == ({124: "operation_failed"} if withdrawn else None)
    target.submit_hint(both)
    missing = (123, 124) if withdrawn else (123,)
    assert pair.target_reports[-1].failures == dict.fromkeys(missing, "not_found")
    assert target.query((_KEY, _TAIL_KEY)) == [_MISS, _MISS]


def _disk_pair(tmp_path, slots, policy=None):
    page = os.sysconf("SC_PAGE_SIZE")
    layout = [("", page)]
    peer = _Peer(
        "target",
        slots=slots,
        config=KVCRConfig("target", layout),
        agent=_FakeG3Agent(),
        g3=G3Options(
            paths=(tmp_path / "g3.data",),
            capacity_bytes_per_file=page * slots,
            backend="MOCK",
        ),
        policy=policy,
    )
    return _Pair(KVCRConfig("source", layout), target=peer)


def test_move_protects_target_disk_copy_until_handoff(tmp_path, monkeypatch):
    policy = _LifecyclePolicy()
    pair = _disk_pair(tmp_path, slots=1, policy=policy)
    peer = pair.target
    page = len(peer.local)
    target = peer.kvcr
    pair.source.deposit(_KEY)
    peer.deposit(_KEY)
    peer.deposit(_TAIL_KEY, 1)  # Spill the move target to disk.
    _invalidate_g3(target, _TAIL_KEY, include_g3=False)
    assert target.query([_KEY]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]

    reports = _record_hint_results(monkeypatch, target)
    writes = len(pair.source.agent.transfers)
    _submit(pair, "kv.move")
    pair.until(lambda: len(pair.source.agent.transfers) > writes)
    _invalidate_g3(target, _KEY)
    [rejected] = reports
    assert rejected.status is HintStatus.FAILED
    assert rejected.failures == {123: "protected"}
    pair.source.agent.state = "DONE"
    _idle(pair)
    assert reports[-1].status is HintStatus.COMPLETED
    assert pair.source.kvcr.query([_KEY]) == [_MISS]
    assert target.query([_KEY]) == [_HIT]
    assert peer.local.raw == b"a" * page

    # Overwrite the DRAM slot so only the protected disk copy can supply the bytes.
    _invalidate_g3(target, _KEY, include_g3=False)
    peer.deposit(_TAIL_KEY, 1)
    assert peer.local.raw == b"b" * page
    assert target.query([_KEY]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    peer.agent.state = "DONE"
    handle = target.deliver({_KEY: [peer.ref(1)]})
    assert dict(_poll_until(target, bool))[handle][_KEY].success
    assert peer.primary.raw[page:] == b"a" * page
    assert policy.events_for(_KEY) == ["ingest"]
    _invalidate_g3(target, _KEY)
    assert reports[-1].status is HintStatus.COMPLETED
    assert target.query([_KEY]) == [_MISS]
    assert policy.events_for(_KEY) == ["ingest", "remove"]


def test_move_inventory_poll_during_split_handoff(tmp_path, monkeypatch):
    pair = _disk_pair(tmp_path, slots=2)
    target = pair.target.kvcr
    keys = (_KEY, _TAIL_KEY)
    for index, key in enumerate(keys):
        pair.source.deposit(key, index)

    # Leave one free slot. Spilling the other occupant splits MOVE into two writes.
    spare = _key(126)
    for key in (_KEY, _key(125), spare):
        pair.target.deposit(key)
    _invalidate_g3(target, spare)
    assert target.query([_KEY]) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    pair.target.agent.state = "DONE"
    reports = _record_hint_results(monkeypatch, target)
    agent = pair.source.agent
    writes = len(agent.xfers)
    _submit(pair, "kv.move", hashes=(123, 124))
    pair.until(lambda: len(agent.xfers) == writes + 2)

    # Queue both completions in one owner batch and leave unrelated work for
    # the nested poll in the first inventory callback.
    progress = target._core._progress
    queued = progress._completed.qsize
    agent.state = "DONE"
    with patch.object(target, "poll_completed", return_value=[]):
        pair.until(lambda: queued() == 2)
    pair.target.control.incoming.append(
        msgspec.msgpack.encode(_Invalidate(keys=(spare,), key_layout=("",)))
    )
    _wait_until(lambda: queued() == 3)
    nested = []

    def on_store(event):
        if not nested and not event.removed and event.tier is CacheTier.LOCAL_G2:
            key = event.keys[0]
            nested.append((key, target.poll_completed(), list(reports)))
            _invalidate_g3(target, key)

    target._core._inventory_sink_callback = on_store
    with patch.object(progress, "_batch_size", 2):
        pair.pump()
    _idle(pair)
    [(key, completed, early_reports)] = nested
    assert not completed and not early_reports
    protected, move = reports
    assert protected.status is HintStatus.FAILED
    assert protected.failures == {int.from_bytes(key[:8], "big"): "protected"}
    assert move.status is HintStatus.COMPLETED and not move.failures
    assert pair.source.kvcr.query(keys) == [_MISS] * 2
    assert target.query(keys) == [_HIT] * 2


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


def test_fatal_fetch_submit_error_escapes_the_same_poll(pair, monkeypatch):
    """Fail after real destination reservation, after poll's initial fatal check."""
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
    "action,vanished",
    [("kv.prefetch", False), ("kv.prefetch", True), ("kv.move", False)],
)
def test_named_g2_source_after_capacity_wait(pair, action, vanished, monkeypatch):
    """A pending eviction delays admission; resumption preserves source and policy."""
    occupied = (b"occupied-first", b"occupied-second")
    target = pair.target.kvcr
    if action == "kv.move":
        target._core._key_adapter = _ConstantHashAdapter()
    for index, key in enumerate(occupied):
        pair.target.deposit(key, index)
    pools = target._core._local_dram._pools
    _hold_capacity_spill(pools, occupied[0])
    pools.retire_sources(occupied[:1])
    pins = Mock(wraps=pair.source.kvcr._core._request_pin_callback)
    monkeypatch.setattr(pair.source.kvcr._core, "_request_pin_callback", pins)
    _submit(pair, action)
    pair.until(lambda: bool(target._core._local_dram._capacity_waiters))
    assert not pair.target_reports
    if action == "kv.move":
        invalidate = _router_hint(None, (123,), action_type="kv.invalidate")
        target.submit_hint(invalidate)
        assert pair.target_reports.pop().failures == {123: "ambiguous_hash"}
    assert all(
        _decode_control_message(raw)["type"] != "start_write"
        for _, raw in pair.target.control.sent
    )
    if vanished:
        _invalidate(pair.source.kvcr, (_KEY,))
    pools.release_sources(occupied[:1])
    if action == "kv.move":
        target.submit_hint(invalidate)
        removed = pair.target_reports.pop()
        assert removed.status is HintStatus.COMPLETED and not removed.failures
        assert target.query(occupied[1:]) == [_MISS]
    pair.source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports)
    [result] = pair.target_reports
    assert result.status is (HintStatus.FAILED if vanished else HintStatus.COMPLETED)
    assert result.failures == ({123: "operation_failed"} if vanished else None)
    assert target.query((_KEY,)) == [_MISS if vanished else _HIT]
    requests = [_decode_control_message(raw) for _, raw in pair.target.control.sent]
    writes = [request for request in requests if request["type"] == "start_write"]
    assert len(writes) == 1 and writes[0]["g2_only"] is True
    assert writes[0]["source_control_endpoint"] == pair.source.control.endpoint
    pins.assert_not_called()
    _idle(pair)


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
    pair.until(lambda: len(core._independent_hint_handler._pending_operations) == 2)
    pair.source.agent.state = "DONE"
    pair.until(lambda: len(pair.target_reports) == 2)
    assert all(r.status is HintStatus.COMPLETED for r in pair.target_reports)
    assert sorted(r.action_type for r in pair.target_reports) == sorted(actions)
    assert len(pair.source.agent.xfers) - before == 1
    _idle(pair)


@pytest.mark.parametrize("failure", [None, "fetch", "hash", "guard"])
def test_layout_groups_share_one_message_and_final_result(pair, failure):
    """A failed group cannot finish the hint while another group is transferring."""
    source, target = pair.source, pair.target.kvcr._core
    source.agent.state = "DONE"
    handle = source.kvcr.deposit(
        {_TAIL_KEY: [source.ref(1, ":tail")]}, expected_layout=["!:head", ":tail"]
    )
    assert dict(_poll_until(source.kvcr, bool))[handle][_TAIL_KEY].success
    before = len(source.agent.xfers)
    source.agent.state = "PROC"
    _submit(pair, "kv.move", hashes=(123, 124))
    _wait_until(lambda: source.control.sent)
    [(_, raw)] = source.control.sent
    groups = msgspec.msgpack.decode(raw, type=_KeysToFetch).groups
    assert sorted(g.key_layout for g in groups) == [("",), ("!:head", ":tail")]
    failures = {}
    if failure == "fetch":
        failures[groups[0].block_hashes[0]] = "operation_failed"
        target.fetch = Mock(wraps=target.fetch, side_effect=[ValueError(), DEFAULT])
    elif failure == "hash":
        target._key_adapter = _ConstantHashAdapter()  # Disagrees on the tail.
        failures[124] = "operation_failed"
    elif failure == "guard":
        # A promoted Guard must preserve both disk layouts for handback.
        target._retained_g3 = {
            _KEY: _G3Residency(("",), (0,)),
            _TAIL_KEY: _G3Residency((":head", ":tail"), (1, 2)),
        }
        failures[124] = "operation_failed"
    pair.until(lambda: len(source.agent.xfers) > before)
    assert not pair.target_reports
    source.agent.state = "DONE"
    pair.until(lambda: pair.target_reports)
    [result] = pair.target_reports
    assert result.status is (HintStatus.FAILED if failure else HintStatus.COMPLETED)
    assert result.failures == (failures or None)
    _idle(pair)
    assert len(pair.target_reports) == 1
    assert source.kvcr.query((_KEY, _TAIL_KEY)) == [
        _HIT if h in failures else _MISS for h in (123, 124)
    ]
    if failure is None:
        peer = pair.target
        peer.agent.state = "DONE"
        handle = peer.kvcr.deliver({_TAIL_KEY: [peer.ref(0, ":tail")]})
        assert dict(_poll_until(peer.kvcr, bool))[handle][_TAIL_KEY].success
        assert peer.pieces.raw[:16] == source.pieces.raw[16:]
