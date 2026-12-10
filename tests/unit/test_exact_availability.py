# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import msgspec
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _ConstantHashAdapter,
    _new_kvcr,
    _poll_until,
    _router_hint,
)

from kvcr.types import BlockKey, CacheTier, QueryStatus


def test_exact_query_defers_then_preserves_group_identity():
    control = FakeBytesControl()
    kv = _new_kvcr(
        FakeNixlAgent(),
        FakePrimaryPinning(),
        control,
        key_adapter=_ConstantHashAdapter(),
    )
    kv.submit_hint(_router_hint("tcp://source:1", (1,)), request_id="r")
    keys = (BlockKey(b"hash\x00"), BlockKey(b"hash\x01"))
    assert kv.query_exact(keys, "r") == [(QueryStatus.FETCHING, None)] * 2
    _poll_until(
        kv,
        lambda _: any(
            msgspec.msgpack.decode(m).get("type") == "exact_query"
            for _, m in control.sent
        ),
    )
    wire = next(
        msgspec.msgpack.decode(m)
        for _, m in control.sent
        if msgspec.msgpack.decode(m).get("type") == "exact_query"
    )
    assert tuple(wire["keys"]) == keys
    control.incoming.append(
        msgspec.msgpack.encode(
            dict(
                type="exact_reply",
                query_id=wire["query_id"],
                keys=keys,
                present=(True, False),
                source_incarnation="source-epoch",
                sender_control_endpoint="tcp://source:1",
            )
        )
    )
    _poll_until(kv, lambda _: kv.query_exact(keys, "r")[0][0] is QueryStatus.FETCHABLE)
    assert kv.query_exact(keys, "r") == [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2),
        (QueryStatus.MISS, None),
    ]
    assert not kv._core._remote_delivery_keys
    assert (
        kv._core._remote_fw_dram.query_exact(
            keys, "r", "tcp://source:1", expected_incarnation="different-generation"
        )
        == [QueryStatus.MISS] * 2
    )


def test_exact_query_without_source_is_miss():
    kv = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
    assert kv.query_exact((BlockKey(b"k"),), "r") == [(QueryStatus.MISS, None)]


def test_exact_source_metadata_does_not_pin_or_transfer():
    control = FakeBytesControl("tcp://source:1")
    agent = FakeNixlAgent()
    pinning = FakePrimaryPinning()
    kv = _new_kvcr(agent, pinning, control)
    keys = (BlockKey(b"group0"), BlockKey(b"group1"))
    kv._core._query_framework_callback = lambda requested: (requested[0],)
    control.incoming.append(
        msgspec.msgpack.encode(
            dict(
                type="exact_query",
                query_id=42,
                keys=keys,
                sender_control_endpoint="tcp://target:1",
            )
        )
    )
    _poll_until(
        kv,
        lambda _: any(
            msgspec.msgpack.decode(m).get("type") == "exact_reply"
            for _, m in control.sent
        ),
    )
    wire = next(
        msgspec.msgpack.decode(m)
        for _, m in control.sent
        if msgspec.msgpack.decode(m).get("type") == "exact_reply"
    )
    assert wire["present"] == [True, False]
    assert not agent.transfers
    assert not kv._core._framework_pin_keys
    assert not kv._core._block_record_map


def test_exact_timeout_and_untrusted_reply_fail_closed():
    control = FakeBytesControl()
    kv = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), control)
    keys = (BlockKey(b"k"),)
    assert kv.query_exact(keys, "r", "tcp://source:1")[0][0] is QueryStatus.FETCHING
    identity = next(iter(kv._core._remote_fw_dram._exact_queries))
    query_id, sent_at, _ = kv._core._remote_fw_dram._exact_queries[identity]
    control.incoming.append(
        msgspec.msgpack.encode(
            dict(
                type="exact_reply",
                query_id=query_id,
                keys=keys,
                present=(True,),
                source_incarnation="wrong",
                sender_control_endpoint="tcp://other:1",
            )
        )
    )
    _poll_until(kv, lambda _: not control.incoming)
    assert kv.query_exact(keys, "r", "tcp://source:1")[0][0] is QueryStatus.FETCHING
    kv._core._clock = lambda: sent_at + 2
    assert kv.query_exact(keys, "r", "tcp://source:1") == [(QueryStatus.MISS, None)]


def test_persistent_probe_excludes_primary():
    control = FakeBytesControl("tcp://source:1")
    kv = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), control)
    kv._core._query_framework_callback = lambda keys: (_ for _ in ()).throw(
        AssertionError("persistent metadata must not query primary")
    )
    control.incoming.append(
        msgspec.msgpack.encode(
            dict(
                type="exact_query",
                query_id=42,
                keys=(b"k",),
                persistent_only=True,
                sender_control_endpoint="tcp://target:1",
            )
        )
    )
    _poll_until(
        kv,
        lambda _: any(
            msgspec.msgpack.decode(m).get("type") == "exact_reply"
            for _, m in control.sent
        ),
    )
    reply = next(
        msgspec.msgpack.decode(m)
        for _, m in control.sent
        if msgspec.msgpack.decode(m).get("type") == "exact_reply"
    )
    assert reply["present"] == [False]
